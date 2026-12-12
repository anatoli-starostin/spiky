// The ladder cartridge's CUDA kernels: FusedLadderLUT's training forward and backward, DeployedLadderLUT's inference
// read, the effective-table preparation and the ladder cell-TV. The maths is defined in cartridges/_ladder_math.py.
//
// FORWARD (training and deployment, one kernel, fwd_kernel; row-major). A CTA serves one group g -- CTAs are ordered
// group-major, so the tables the running CTAs read (one group's) stay resident in L2 -- S samples and the group's
// tables (or a share of them, with a table split for small batches), in rounds:
//   * items: ONE THREAD PER (sample, table) gathers the table's nap margins and ranks them in registers with a
//     sorting network (net_size(nap) inputs; no shuffles), giving the steps in rank order: cell = suffix OR of the
//     probe bits, weight = gap of the sorted margins. The threshold tau (b2 merge), the power-of-two rounding, the
//     dropout scale and (deployment, row scales) the dequantisation scale are applied there; the non-zero steps go
//     to shared memory as (row, weight) items, compacted per sample (segmented scan: deterministic order).
//   * rows: the CTA's lanes form stripes of d_out / 4 lanes (all busy; d_out % 4 != 0: d_out lanes, one channel
//     each); a stripe reads one item's row with one 16-byte load per lane (8 bytes bfloat16, 4 / 2 for the int8 /
//     int4 tables) and accumulates in registers; SP stripes share a sample, their partials are summed in shared
//     memory at the end (fixed order). Pruned steps, steps rounded to 0 and dropped tables make no items.
//   The per-table affine multiplier is applied to the rows as they are read (no effective table is written); a
//   quantised table is read as its int8 copy with (table, channel) scales.
//
// BACKWARD (table-major): a TEAM of 16 lanes (half a warp) handles one (sample, table) of the CTA's table: lane
// j < nap holds probe j; an all-pairs comparison over the team (nap shuffles; ties by probe index, as a stable
// sort) gives each lane its probe's rank mask, step weight and step cell. Lane l owns the 4-channel chunks l, l + 16,
// ... of d_out. The teams stride over a chunk of the samples (the next sample's margins are prefetched). For every
// positive probe's step the team reads the row once (with the affine multiplier folded in when the forward folded
// it): the dot product R_i = row_i . go (a 16-lane reduction) gives the margin gradients [u > 0] (R_i - R_(i+1)),
// added to the input gradient with global reductions, and w_i * go is added to the gradient of the effective table
// with one vector reduction per lane (red.global.add.v4.f32 on sm_90+; the table-major order keeps the tables in
// flight in L2), or, with bwd_mode 2, into a shared-memory copy of the table's gradient (float atomics, a
// compare-and-swap loop). The epilogue / finalize kernel applies the straight-through backward of the folded affine
// multiplier: gW = gE a (in the latent dtype), ga = sum over cells of gE W.
//
// EFFECTIVE TABLE: with table quantisation, prep_kernel writes the table the backward reads, Q(W a), and the int8
// copy the forward reads, once per forward call (one pass over the table; the (table, channel) or row absmax scales
// computed inside). Inference without grad caches it.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int TW = 16;                       // team width (lanes)
constexpr unsigned FULL = 0xffffffffu;       // full-warp mask: both teams of a warp run every shuffle in step

__device__ __forceinline__ float ldf(const float* p) { return __ldg(p); }
__device__ __forceinline__ float ldf(const __nv_bfloat16* p) { return __bfloat162float(p[0]); }
__device__ __forceinline__ void stf(float* p, float v) { *p = v; }
__device__ __forceinline__ void stf(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }

// Four consecutive table values (16-byte aligned for float32, 8-byte for bfloat16).
__device__ __forceinline__ float4 ld4(const float* p) { return __ldg(reinterpret_cast<const float4*>(p)); }
__device__ __forceinline__ float4 ld4(const __nv_bfloat16* p) {
    const uint2 r = __ldg(reinterpret_cast<const uint2*>(p));
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&r.x), b = *reinterpret_cast<const __nv_bfloat162*>(&r.y);
    const float2 fa = __bfloat1622float2(a), fb = __bfloat1622float2(b);
    return make_float4(fa.x, fa.y, fb.x, fb.y);
}

struct LP {
    const void* z; const int32_t* fa; const int32_t* fb;         // z [B, D]; flat probe coordinates [G*tph*nap]
    const void* W;                                                // the table the read uses [G*tph*K, d_out]
    const uint8_t* keep; float keep_scale;                        // [B, G, tph] or null
    float tau, frac; int shift_on, shift_lo, shift_hi;            // frac: the table-level cut (0 = off)
    const float* bias;                                            // [G, d_out] or null
    int B, G, D, tph, nap, d_out;
};

// Fire-and-forget add of 4 consecutive floats to global memory (one vector reduction on sm_90+, 16-byte aligned).
__device__ __forceinline__ void red4(float* dst, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    atomicAdd(reinterpret_cast<float4*>(dst), v);
#else
    atomicAdd(dst, v.x); atomicAdd(dst + 1, v.y); atomicAdd(dst + 2, v.z); atomicAdd(dst + 3, v.w);
#endif
}

// Power-of-two step weight (log rounding; see _ladder_math.shift_po2).
__device__ __forceinline__ float po2(float w, int lo, int hi) {
    if (!(w >= ldexpf(1.f, lo - 1))) return 0.f;
    int e;
    const float m = frexpf(w, &e);
    int r = (m >= 0.70710678118654752f) ? e : e - 1;
    r = min(max(r, lo), hi);
    return ldexpf(1.f, r);
}

// This lane's margin for table gt of the sample whose z row is zr (global memory).
template <typename T>
__device__ __forceinline__ float margin(const LP& p, const T* zr, int gt, int lane) {
    if (lane >= p.nap) return 0.f;
    const int k = gt * p.nap + lane;
    float u = ldf(zr + __ldg(p.fa + k));
    if (p.fb) u -= ldf(zr + __ldg(p.fb + k));
    return u;
}
// The ladder of one table, team-wide, from this lane's margin u (lane j < nap holds probe j; other lanes: no probe).
// Out, for this lane's probe: m = clamped margin, w = step weight (0 for no probe), cell = step cell, below = the
// probes ranked below it (bit l = probe l), mmax = the largest clamped margin of the table.
__device__ __forceinline__ void ladder_ranks(float u, int lane, int nap, float& m, float& w, int& cell,
                                             unsigned& below, float& mmax) {
    const bool valid = lane < nap;
    m = valid ? fmaxf(u, 0.f) : 0.f;
    const unsigned pos = (__ballot_sync(FULL, valid && u > 0.f) >> (threadIdx.x & 16)) & 0xFFFFu;   // bit l: probe l > 0
    float prev = 0.f, mx = 0.f;
    unsigned bl = 0u;                                    // bit l: probe l ranks below this lane's probe
#pragma unroll 4
    for (int l = 0; l < nap; ++l) {
        const float ml = __shfl_sync(FULL, m, l, TW);
        const bool lt = ml < m || (ml == m && l < lane);
        bl |= (unsigned)lt << l;
        prev = lt ? fmaxf(prev, ml) : prev;
        mx = fmaxf(mx, ml);
    }
    w = valid ? m - prev : 0.f;
    cell = (int)(__brev(pos & ~bl) >> (32 - nap));      // probe l -> bit nap-1-l (probe 0 = MSB)
    below = bl;
    mmax = mx;
}

// The steps the two teams of a warp read, as one mask over probe slots (bit j: either team has step j).
__device__ __forceinline__ unsigned union_steps(bool mine) {
    const unsigned b = __ballot_sync(FULL, mine);
    return (b | (b >> 16)) & 0xFFFFu;
}

// Load chunk ch of a row as 4 floats (VEC = 4) or its single channel (VEC = 1, in .x).
template <int VEC, typename T>
__device__ __forceinline__ float4 ldc(const T* row, int ch) {
    if (VEC == 4) return ld4(row + 4 * ch);
    return make_float4(ldf(row + ch), 0.f, 0.f, 0.f);
}


// ------------------------------------------------------------------------------------------------------ forward

// Compare-exchange of a sorting network on (clamped margin, probe bit): ascending margins. Ties are not ordered by
// probe index: tied probes only reorder zero-weight steps, which the forward does not read (the backward ranks
// stably). Generated (Batcher's odd-even merge sort pruned to n inputs, Waksman's 29-comparator network for 10) and
// checked with the 0-1 principle.
#define CX(a, b) { const bool s_ = v[a] > v[b]; const float lo_ = fminf(v[a], v[b]), hi_ = fmaxf(v[a], v[b]); \
                   const unsigned ka_ = s_ ? k[b] : k[a], kb_ = s_ ? k[a] : k[b];                       \
                   v[a] = lo_; v[b] = hi_; k[a] = ka_; k[b] = kb_; }
template <int NM> __device__ __forceinline__ void sort_net(float (&v)[NM], unsigned (&k)[NM]);
template <> __device__ __forceinline__ void sort_net<4>(float (&v)[4], unsigned (&k)[4]) {   // 5 compare-exchanges
    CX(0, 1) CX(2, 3) CX(0, 2) CX(1, 3) CX(1, 2)
}
template <> __device__ __forceinline__ void sort_net<8>(float (&v)[8], unsigned (&k)[8]) {   // 19
    CX(0, 1) CX(2, 3) CX(4, 5) CX(6, 7) CX(0, 2) CX(1, 3) CX(4, 6) CX(5, 7) CX(1, 2) CX(5, 6) CX(0, 4) CX(1, 5)
    CX(2, 6) CX(3, 7) CX(2, 4) CX(3, 5) CX(1, 2) CX(3, 4) CX(5, 6)
}
template <> __device__ __forceinline__ void sort_net<10>(float (&v)[10], unsigned (&k)[10]) {   // 29
    CX(0, 8) CX(1, 9) CX(2, 7) CX(3, 5) CX(4, 6) CX(0, 2) CX(1, 4) CX(5, 8) CX(7, 9) CX(0, 3) CX(2, 4) CX(5, 7)
    CX(6, 9) CX(0, 1) CX(3, 6) CX(8, 9) CX(1, 5) CX(2, 3) CX(4, 8) CX(6, 7) CX(1, 2) CX(3, 5) CX(4, 6) CX(7, 8)
    CX(2, 3) CX(4, 5) CX(6, 7) CX(3, 4) CX(5, 6)
}
template <> __device__ __forceinline__ void sort_net<12>(float (&v)[12], unsigned (&k)[12]) {   // 42
    CX(0, 1) CX(2, 3) CX(4, 5) CX(6, 7) CX(8, 9) CX(10, 11) CX(0, 2) CX(1, 3) CX(4, 6) CX(5, 7) CX(8, 10)
    CX(9, 11) CX(1, 2) CX(5, 6) CX(9, 10) CX(0, 4) CX(1, 5) CX(2, 6) CX(3, 7) CX(2, 4) CX(3, 5) CX(1, 2) CX(3, 4)
    CX(5, 6) CX(9, 10) CX(0, 8) CX(1, 9) CX(2, 10) CX(3, 11) CX(4, 8) CX(5, 9) CX(6, 10) CX(7, 11) CX(2, 4)
    CX(3, 5) CX(6, 8) CX(7, 9) CX(1, 2) CX(3, 4) CX(5, 6) CX(7, 8) CX(9, 10)
}
template <> __device__ __forceinline__ void sort_net<16>(float (&v)[16], unsigned (&k)[16]) {   // 63
    CX(0, 1) CX(2, 3) CX(4, 5) CX(6, 7) CX(8, 9) CX(10, 11) CX(12, 13) CX(14, 15) CX(0, 2) CX(1, 3) CX(4, 6)
    CX(5, 7) CX(8, 10) CX(9, 11) CX(12, 14) CX(13, 15) CX(1, 2) CX(5, 6) CX(9, 10) CX(13, 14) CX(0, 4) CX(1, 5)
    CX(2, 6) CX(3, 7) CX(8, 12) CX(9, 13) CX(10, 14) CX(11, 15) CX(2, 4) CX(3, 5) CX(10, 12) CX(11, 13) CX(1, 2)
    CX(3, 4) CX(5, 6) CX(9, 10) CX(11, 12) CX(13, 14) CX(0, 8) CX(1, 9) CX(2, 10) CX(3, 11) CX(4, 12) CX(5, 13)
    CX(6, 14) CX(7, 15) CX(4, 8) CX(5, 9) CX(6, 10) CX(7, 11) CX(2, 4) CX(3, 5) CX(6, 8) CX(7, 9) CX(10, 12)
    CX(11, 13) CX(1, 2) CX(3, 4) CX(5, 6) CX(7, 8) CX(9, 10) CX(11, 12) CX(13, 14)
}
#undef CX

// The sorting network for nap probes: the smallest of 4, 8, 10, 12, 16 >= nap (the padding probes have margin 0 and
// no cell bit, so they never make a step).
__host__ __device__ constexpr int net_size(int nap) { return nap <= 4 ? 4 : nap <= 8 ? 8 : nap <= 10 ? 10 : nap <= 12 ? 12 : 16; }

// Power-of-two step weight from the float's bits (= po2: the exponent rounded up when the mantissa is >= the float32
// 2**0.5, clamped to [lo, hi]; below 2**(lo-1) zero).
__device__ __forceinline__ float po2_bits(float w, float zero_below, int lo, int hi) {
    if (!(w >= zero_below)) return 0.f;
    const unsigned b = __float_as_uint(w);
    int r = (int)(b >> 23) - 127 + ((b & 0x7FFFFFu) >= 0x3504F3u ? 1 : 0);
    r = min(max(r, lo), hi);
    return __uint_as_float((unsigned)(r + 127) << 23);
}

// One table's forward steps in registers, from its probe margins u (thread-per-table): clamp, sort ascending (the
// network), step i = sorted position i: cell[i] = the probe bits of positions >= i (suffix OR), weight
// w[i] = v_i - v_(i-1); then the threshold (b2 merge: a kept step's weight telescopes to v_i - v_(previous kept),
// the highest kept step's to v_max - v_(previous kept)), the power-of-two rounding and the dropout / validity scale ks.
// The table-level cut frac (instead of tau): of the n active steps (w > 0) the c = floor(frac * n + 0.5) smallest are
// not kept; a step's place = the active steps ordered before it by (weight, rank) -- NM * (NM - 1) register compares,
// skipped when c = 0 -- and it is kept when its place is >= c. Same b2 merge.
// Returns the number of steps to read (w != 0).
template <int NM>
__device__ __forceinline__ int table_steps(const float (&u)[NM], int nap, float tau, float frac, int shift_on, float zero_below,
                                           int lo, int hi, float ks, unsigned (&cell)[NM], float (&w)[NM]) {
    float v[NM];
#pragma unroll
    for (int j = 0; j < NM; ++j) { v[j] = j < nap ? fmaxf(u[j], 0.f) : 0.f; cell[j] = j < nap ? 1u << (nap - 1 - j) : 0u; }
    sort_net<NM>(v, cell);
#pragma unroll
    for (int i = NM - 2; i >= 0; --i) cell[i] |= cell[i + 1];
#pragma unroll
    for (int i = 0; i < NM; ++i) w[i] = v[i] - (i ? v[i - 1] : 0.f);
    int cut = 0;
    if (frac > 0.f) {
        int na = 0;
#pragma unroll
        for (int i = 0; i < NM; ++i) na += w[i] > 0.f ? 1 : 0;
        cut = (int)floorf(__fadd_rn(__fmul_rn(frac, (float)na), 0.5f));
    }
    if (tau > 0.f || cut > 0) {
        bool kept[NM], top[NM];
        bool seen = false;
#pragma unroll
        for (int i = 0; i < NM; ++i) {
            int place = 0;
            if (cut > 0) {
#pragma unroll
                for (int j = 0; j < NM; ++j)
                    if (j != i) place += (w[j] > 0.f && (j < i ? w[j] <= w[i] : w[j] < w[i])) ? 1 : 0;
            }
            kept[i] = w[i] > 0.f && w[i] >= tau && place >= cut;
        }
#pragma unroll
        for (int i = NM - 1; i >= 0; --i) { top[i] = kept[i] && !seen; seen = seen || kept[i]; }
        float mk = 0.f;
#pragma unroll
        for (int i = 0; i < NM; ++i) {
            w[i] = kept[i] ? (top[i] ? v[NM - 1] : v[i]) - mk : 0.f;
            mk = kept[i] ? v[i] : mk;
        }
    }
    int n = 0;
#pragma unroll
    for (int i = 0; i < NM; ++i) {
        float x = w[i];
        if (shift_on) x = po2_bits(x, zero_below, lo, hi);
        w[i] = x * ks;
        n += w[i] != 0.f ? 1 : 0;
    }
    return n;
}

// Launch geometry of the row-major forward / deploy kernel.
struct FG {
    int S;          // samples per CTA
    int TCS;        // tables of its group per CTA (the table split: ceil(tph / nsplit))
    int TC;         // tables per round (S * TC <= threads)
    int nsplit;     // CTAs per (group, sample block)
    int nsb;        // sample blocks
    int SW;         // stripe width (lanes) = d_out / VEC
    int SP;         // stripes per sample
    float* part;    // nsplit > 1: per-split partial outputs [nsplit, B, G, d_out]
};

// The float table reader of the training forward: VEC = 4 channels per lane (16-byte loads; 8 for bfloat16) or 1.
// AFF: the rows are the latent table's, multiplied by the per-table affine multiplier here (= the effective table
// W a, bit for bit; the multiplier of a group's tables stays in L1), so no effective table is written.
template <typename WT, int VEC, bool AFF>
struct FRead {
    static constexpr int V = VEC;
    const WT* W; const float* aff;
    __device__ __forceinline__ float rowscale(int, int, int) const { return 1.f; }
    __device__ __forceinline__ void acc(float (&a)[4], int gt0, int row, int c, float w, int nap, int d_out) const {
        const WT* r = W + ((size_t)gt0 << nap) * d_out + (size_t)row * d_out;
        const float* ap = AFF ? aff + (size_t)(gt0 + (row >> nap)) * d_out : nullptr;
        if (VEC == 4) {
            float4 x = ld4(r + 4 * c);
            if (AFF) {
                const float4 m = __ldg(reinterpret_cast<const float4*>(ap) + c);
                x.x *= m.x; x.y *= m.y; x.z *= m.z; x.w *= m.w;
            }
            a[0] = fmaf(w, x.x, a[0]); a[1] = fmaf(w, x.y, a[1]); a[2] = fmaf(w, x.z, a[2]); a[3] = fmaf(w, x.w, a[3]);
        } else {
            float x = ldf(r + c);
            if (AFF) x *= __ldg(ap + c);
            a[0] = fmaf(w, x, a[0]);
        }
    }
};

// THE FORWARD (training and deployment; RD reads the rows). A CTA serves group g (CTAs ordered group-major: the
// running CTAs read one group's tables, which stay in L2), S samples and the tables [sp * TCS, ...) of the group, in
// rounds of TC tables:
//   1. items: thread (s, t) gathers table t's nap margins of sample s, ranks them in registers (table_steps) and
//      writes its steps as items (group-local row, weight) to shared memory, compacted per sample (a segmented
//      scan of the counts: deterministic order -- tables ascending, then steps ascending);
//   2. rows: the CTA's lanes form stripes of SW = d_out / VEC lanes (lane c owns channels [VEC c, VEC c + VEC));
//      SP stripes per sample walk the sample's items i = sub, sub + SP, ... (one 16-byte load per lane per row, all
//      lanes busy), accumulating in registers.
// At the end the SP stripes' partials are summed in shared memory (fixed order) and written with the bias; with a
// table split (few samples) per-split partials go to f.part and ladder_split_reduce sums them.
template <typename ZT, typename RD, int NM>
__global__ void __launch_bounds__(512) fwd_kernel(LP p, FG f, RD rd, float* __restrict__ out) {
    extern __shared__ int2 smi[];                                  // items [S][TC * nap], then counts / scan scratch
    const int tid = threadIdx.x, T = blockDim.x;
    const int nap = p.nap, d_out = p.d_out, cap = f.TC * nap;
    int* ns = reinterpret_cast<int*>(smi + (size_t)f.S * cap);     // [S] items per sample
    int* wsum = ns + f.S;                                          // [T / 32] warp totals
    const int per_g = f.nsb * f.nsplit;
    const int bid = blockIdx.x;
    const int g = bid / per_g, rem = bid - g * per_g;
    const int sb = rem / f.nsplit, sp = rem - sb * f.nsplit;
    const int b0 = sb * f.S;
    const int t_lo = sp * f.TCS, t_hi = min(p.tph, t_lo + f.TCS);
    const int gt0 = g * p.tph;
    const ZT* zg = static_cast<const ZT*>(p.z);
    // reading role
    const int k = tid / f.SW, c = tid - k * f.SW;
    const bool reader = k < f.S * f.SP;
    const int rs = k / f.SP, rsub = k - rs * f.SP;
    float a[4] = {0.f, 0.f, 0.f, 0.f};
    const float zero_below = ldexpf(1.f, p.shift_lo - 1);
    const int lane = tid & 31, wid = tid >> 5;

    for (int t0 = t_lo; t0 < t_hi; t0 += f.TC) {
        const int tcn = min(f.TC, t_hi - t0);
        const int s = tid / tcn, tl = tid - s * tcn;
        const int b = b0 + s, t = t0 + tl;
        const bool task = s < f.S && b < p.B;
        unsigned cell[NM]; float w[NM];
        int cnt = 0;
        if (task) {
            const int gt = gt0 + t;
            float ks = 1.f;
            if (p.keep) ks = p.keep[(size_t)b * p.G * p.tph + gt] ? p.keep_scale : 0.f;
            float u[NM];
            const ZT* zr = zg + (size_t)b * p.D;
            const int32_t* fa = p.fa + (size_t)gt * nap;
#pragma unroll
            for (int j = 0; j < NM; ++j) {
                u[j] = 0.f;
                if (j < nap) {
                    u[j] = ldf(zr + __ldg(fa + j));
                    if (p.fb) u[j] -= ldf(zr + __ldg(p.fb + (size_t)gt * nap + j));
                }
            }
            if (ks != 0.f) cnt = table_steps<NM>(u, nap, p.tau, p.frac, p.shift_on, zero_below, p.shift_lo, p.shift_hi, ks, cell, w);
        }
        // segmented (per sample) exclusive scan of the counts: warp scan, then the warps' totals
        const int seg = s * tcn;
        int x = cnt;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int y = __shfl_up_sync(FULL, x, d);
            if (lane >= d && tid - d >= seg) x += y;
        }
        if (lane == 31) wsum[wid] = x;
        __syncthreads();
        int off = x - cnt;
        for (int q = wid - 1; q >= 0 && q * 32 + 31 >= seg; --q) off += wsum[q];
        if (task && cnt) {
            int2* dst = smi + (size_t)s * cap + off;
            int o = 0;
#pragma unroll
            for (int i = 0; i < NM; ++i)
                if (w[i] != 0.f) dst[o++] = make_int2((t << nap) | (int)cell[i], __float_as_int(w[i] * rd.rowscale(gt0 + t, (int)cell[i], nap)));
        }
        if (s < f.S && tl == tcn - 1) ns[s] = off + cnt;
        __syncthreads();
        if (reader) {
            const int n = ns[rs];
            const int2* it = smi + (size_t)rs * cap;
#pragma unroll 4
            for (int i = rsub; i < n; i += f.SP) {
                const int2 e = it[i];
                rd.acc(a, gt0, e.x, c, __int_as_float(e.y), nap, d_out);
            }
        }
        __syncthreads();
    }
    // partials of the SP stripes of each sample -> output (+ bias) or the split's partial
    float* ps = reinterpret_cast<float*>(smi);                     // [S * SP][d_out] (the items are consumed)
    constexpr int V = RD::V;
    if (reader && c * V < d_out)
#pragma unroll
        for (int x = 0; x < V; ++x) ps[(size_t)k * d_out + c * V + x] = a[x];
    __syncthreads();
    for (int i = tid; i < f.S * d_out; i += T) {
        const int s = i / d_out, ch = i - s * d_out, b = b0 + s;
        if (b >= p.B) continue;
        float y = 0.f;
        for (int q = 0; q < f.SP; ++q) y += ps[(size_t)(s * f.SP + q) * d_out + ch];
        const size_t o = ((size_t)b * p.G + g) * d_out + ch;
        if (f.nsplit > 1) f.part[(size_t)sp * p.B * p.G * d_out + o] = y;
        else out[o] = y + (p.bias ? __ldg(p.bias + (size_t)g * d_out + ch) : 0.f);
    }
}

// Sum of the per-split partials (fixed order) + bias.
__global__ void split_reduce_kernel(const float* __restrict__ part, const float* __restrict__ bias, float* __restrict__ out,
                                    int64_t n, int nsplit, int G, int d_out) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        float y = 0.f;
        for (int q = 0; q < nsplit; ++q) y += part[(size_t)q * n + i];
        if (bias) y += __ldg(bias + (int)(i % ((int64_t)G * d_out)));
        out[i] = y;
    }
}

// ------------------------------------------------------------------------------------------------------ backward

struct BP {
    const float* go;               // [B, G, d_out] float32
    float* gz;                     // [B, D] float32, zeroed
    float* gE;                     // global gradient of the effective table [G*tph*K, d_out] float32 (zeroed), when
                                   // not direct
    void* gW;                      // [G*tph*K, d_out] in the latent table's dtype (direct mode)
    const void* Wlat;              // the latent table (for ga), its dtype = gW's
    const float* aff;              // [G*tph, d_out] or null
    float* ga;                     // [G*tph, d_out] float32 (zeroed unless direct) or null
    int nchunk, chunk_rows;
    int direct;                    // 1: one chunk and a shared-memory gradient: write gW / ga directly
    int fold;                      // 1: R is the latent table; its rows are multiplied by aff on the fly (= W a)
    int* cnt;                      // [G*tph*K] int32 visit counts (+1 per row that receives a gradient term) or null
};

template <typename ZT, typename RT, typename LT, int VEC, int CPL, bool SMEM>
__global__ void __launch_bounds__(512) bwd_kernel(LP p, BP q) {
    extern __shared__ float sm[];  // SMEM: gradient [K][d_out], then ga [d_out]
    const int lane = threadIdx.x & (TW - 1), team = threadIdx.x / TW, NT = blockDim.x / TW;
    const int nap = p.nap, d_out = p.d_out, K = 1 << nap, nch = d_out / VEC;
    const int bid = blockIdx.x;
    const int gt = bid / q.nchunk, chk = bid - gt * q.nchunk;
    const int g = gt / p.tph;
    float* gEs = sm;
    if (SMEM) {
        for (int k = threadIdx.x; k < K * d_out + d_out; k += blockDim.x) sm[k] = 0.f;
        __syncthreads();
    }
    const RT* Wt = static_cast<const RT*>(p.W) + ((size_t)gt << nap) * d_out;
    float* gEt = SMEM ? gEs : q.gE + ((size_t)gt << nap) * d_out;
    const int b_lo = chk * q.chunk_rows, b_hi = min(p.B, b_lo + q.chunk_rows);
    float4 af[CPL];                                     // the folded affine multiplier of this lane's chunks
#pragma unroll
    for (int i = 0; i < CPL; ++i) {
        const int ch = lane + TW * i;
        af[i] = make_float4(1.f, 1.f, 1.f, 1.f);
        if (q.fold && ch < nch) {
            const float* ap = q.aff + (size_t)gt * d_out + ch * VEC;
            af[i] = VEC == 4 ? __ldg(reinterpret_cast<const float4*>(ap)) : make_float4(__ldg(ap), 1.f, 1.f, 1.f);
        }
    }
    // Warp-uniform sample loop: the two teams of a warp take consecutive samples; one beyond the chunk idles.
    const int tw = team & 1;
    float u_next = 0.f;
    if (b_lo + team < b_hi) u_next = margin(p, static_cast<const ZT*>(p.z) + (size_t)(b_lo + team) * p.D, gt, lane);
    for (int b0 = b_lo + team - tw; b0 < b_hi; b0 += NT) {
        const int b = b0 + tw;
        const bool live = b < b_hi;
        const float u = u_next;
        if (b + NT < b_hi) u_next = margin(p, static_cast<const ZT*>(p.z) + (size_t)(b + NT) * p.D, gt, lane);
        float ks = live ? 1.f : 0.f;
        if (p.keep && live) ks = p.keep[(size_t)b * p.G * p.tph + gt] ? p.keep_scale : 0.f;
        float m, w, mmax; int cell; unsigned below;
        __syncwarp();
        ladder_ranks(u, lane, nap, m, w, cell, below, mmax);
        const bool pos = ks != 0.f && lane < nap && m > 0.f;
        float wq = p.shift_on ? po2(w, p.shift_lo, p.shift_hi) : w;
        wq *= ks;
        float4 gv[CPL];
        const float* gor = q.go + ((size_t)(live ? b : b_lo) * p.G + g) * d_out;
#pragma unroll
        for (int i = 0; i < CPL; ++i) {
            const int ch = lane + TW * i;
            gv[i] = (ks != 0.f && ch < nch) ? (VEC == 4 ? __ldg(reinterpret_cast<const float4*>(gor) + ch)
                                                        : make_float4(__ldg(gor + ch), 0.f, 0.f, 0.f))
                                            : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        const unsigned posm = (__ballot_sync(FULL, pos) >> (threadIdx.x & 16)) & 0xFFFFu;
        // Every positive probe's step row (w may be 0 at a tie): the slots are unrolled so that each step's partial
        // dot product has its own register and the rows of all steps are loaded together; one reduce-scatter then
        // gives lane i the full R_i.
        const unsigned upos = union_steps(pos);
        // pass 1: every step's row loads, partial dot products (one register per slot) and gradient reductions;
        // pass 2: one butterfly per step slot. (Shuffles between the loads would serialise them.)
        float part[TW];
#pragma unroll
        for (int st = 0; st < TW; ++st) {
            part[st] = 0.f;
            if ((upos >> st) & 1u) {                          // warp-uniform: a step either team reads
                const int cs = __shfl_sync(FULL, cell, st, TW);
                const float wqs = __shfl_sync(FULL, wq, st, TW);
                float pp = 0.f;
                if ((posm >> st) & 1u) {
                    if (q.cnt && lane == 0 && wqs != 0.f) atomicAdd(q.cnt + ((size_t)gt << nap) + cs, 1);
                    const RT* row = Wt + (unsigned)(cs * d_out);
                    float* grow = gEt + (unsigned)(cs * d_out);
#pragma unroll
                    for (int i = 0; i < CPL; ++i) {
                        const int ch = lane + TW * i;
                        if (ch < nch) {
                            float4 v = ldc<VEC>(row, ch);
                            if (q.fold) { v.x *= af[i].x; v.y *= af[i].y; v.z *= af[i].z; v.w *= af[i].w; }
                            pp = fmaf(v.x, gv[i].x, pp);
                            if (VEC == 4) { pp = fmaf(v.y, gv[i].y, pp); pp = fmaf(v.z, gv[i].z, pp); pp = fmaf(v.w, gv[i].w, pp); }
                            if (wqs != 0.f) {
                                if (VEC == 4) {
                                    const float4 a = make_float4(wqs * gv[i].x, wqs * gv[i].y, wqs * gv[i].z, wqs * gv[i].w);
                                    if (SMEM) { float* d = grow + 4 * ch; atomicAdd(d, a.x); atomicAdd(d + 1, a.y); atomicAdd(d + 2, a.z); atomicAdd(d + 3, a.w); }
                                    else red4(grow + 4 * ch, a);
                                } else {
                                    atomicAdd(grow + ch, wqs * gv[i].x);
                                }
                            }
                        }
                    }
                }
                part[st] = pp;
            }
        }
        float myR = 0.f;
#pragma unroll
        for (int st = 0; st < TW; ++st) {
            if ((upos >> st) & 1u) {
                float pp = part[st];
#pragma unroll
                for (int o = TW / 2; o > 0; o >>= 1) pp += __shfl_xor_sync(FULL, pp, o, TW);
                myR = lane == st ? pp : myR;
            }
        }
        // R of the next rank: the probe whose below-set is this probe's plus itself (none above the top: 0)
        const unsigned succ_below = below | (1u << lane);
        float Rn = 0.f;
#pragma unroll 4
        for (int l = 0; l < nap; ++l) {
            const float Rl = __shfl_sync(FULL, myR, l, TW);
            const unsigned bll = __shfl_sync(FULL, below, l, TW);
            Rn = bll == succ_below ? Rl : Rn;
        }
        if (pos) {
            const float gu = ks * (myR - Rn);
            if (gu != 0.f) {
                const int k = gt * nap + lane;
                atomicAdd(q.gz + (size_t)b * p.D + __ldg(p.fa + k), gu);
                if (p.fb) atomicAdd(q.gz + (size_t)b * p.D + __ldg(p.fb + k), -gu);
            }
        }
    }
    if (!SMEM) return;
    __syncthreads();
    float* gas = sm + (size_t)K * d_out;
    for (int k = threadIdx.x; k < K * d_out; k += blockDim.x) {
        const int c = k % d_out;
        const float ge = gEs[k];
        const size_t gi = ((size_t)gt << nap) * d_out + k;
        if (q.direct) {
            const float av = q.aff ? __ldg(q.aff + (size_t)gt * d_out + c) : 1.f;
            stf(static_cast<LT*>(q.gW) + gi, ge * av);
            if (q.aff && ge != 0.f) atomicAdd(gas + c, ge * ldf(static_cast<const LT*>(q.Wlat) + gi));
        } else if (ge != 0.f) {
            atomicAdd(q.gE + gi, ge);
        }
    }
    if (q.direct && q.aff) {
        __syncthreads();
        for (int c = threadIdx.x; c < d_out; c += blockDim.x) q.ga[(size_t)gt * d_out + c] = gas[c];
    }
}

// gW = gE a (in the latent dtype), ga = sum over cells of gE W. One CTA per table.
template <typename WT>
__global__ void finalize_kernel(const float* __restrict__ gE, const WT* __restrict__ W, const float* __restrict__ aff,
                                WT* __restrict__ gW, float* __restrict__ ga, int nap, int d_out) {
    extern __shared__ float gas[];
    const int gt = blockIdx.x, K = 1 << nap;
    for (int c = threadIdx.x; c < d_out; c += blockDim.x) gas[c] = 0.f;
    __syncthreads();
    const size_t base = ((size_t)gt << nap) * d_out;
    for (int k = threadIdx.x; k < K * d_out; k += blockDim.x) {
        const int c = k % d_out;
        const float ge = gE[base + k];
        const float av = aff ? __ldg(aff + (size_t)gt * d_out + c) : 1.f;
        stf(gW + base + k, ge * av);
        if (aff && ge != 0.f) atomicAdd(gas + c, ge * ldf(W + base + k));
    }
    if (aff) {
        __syncthreads();
        for (int c = threadIdx.x; c < d_out; c += blockDim.x) ga[(size_t)gt * d_out + c] = gas[c];
    }
}

// ------------------------------------------------------------------------------------------------------ prep

// The effective table of one table per CTA: v = W a (aff may be null), quantised when bits > 0:
// q = clamp(rint(v * (qmax / amax)), -qmax, qmax), value q * (amax / qmax), amax = the absmax of v over the cells
// 1..K-1 of each channel (row = 0) or over the channels of each row (row = 1), clamped at 1e-12. Writes the float
// table (E) and/or the integer table and its scales (the deployment form).
template <typename WT>
__global__ void prep_kernel(const WT* __restrict__ W, const float* __restrict__ aff, float* __restrict__ E,
                            int8_t* __restrict__ qout, float* __restrict__ sout, int nap, int d_out, int bits, int row) {
    extern __shared__ unsigned int amax_u[];          // [d_out] (row = 0)
    const int gt = blockIdx.x, K = 1 << nap;
    const size_t base = ((size_t)gt << nap) * d_out;
    const float qmax = (float)((1 << (bits - 1)) - 1);
    auto val = [&](int k) {
        float v = ldf(W + base + k);
        if (aff) v = v * __ldg(aff + (size_t)gt * d_out + k % d_out);
        return v;
    };
    if (bits == 0) {
        for (int k = threadIdx.x; k < K * d_out; k += blockDim.x) E[base + k] = val(k);
        return;
    }
    if (!row) {
        for (int c = threadIdx.x; c < d_out; c += blockDim.x) amax_u[c] = 0u;
        __syncthreads();
        for (int k = d_out + threadIdx.x; k < K * d_out; k += blockDim.x)
            atomicMax(amax_u + k % d_out, __float_as_uint(fabsf(val(k))));   // non-negative floats order as uints
        __syncthreads();
        for (int c = threadIdx.x; c < d_out; c += blockDim.x) {
            const float a = fmaxf(__uint_as_float(amax_u[c]), 1e-12f);
            if (sout) sout[(size_t)gt * d_out + c] = a / qmax;
        }
        for (int k = threadIdx.x; k < K * d_out; k += blockDim.x) {
            const float a = fmaxf(__uint_as_float(amax_u[k % d_out]), 1e-12f);
            const float qv = fminf(fmaxf(rintf(val(k) * (qmax / a)), -qmax), qmax);
            if (E) E[base + k] = qv * (a / qmax);
            if (qout) qout[base + k] = (int8_t)qv;
        }
        return;
    }
    // row scales: one warp per row
    const int wid = threadIdx.x >> 5, ln = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int r = wid; r < K; r += nw) {
        float a = 0.f;
        for (int c = ln; c < d_out; c += 32) a = fmaxf(a, fabsf(val(r * d_out + c)));
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        a = fmaxf(a, 1e-12f);
        if (sout && ln == 0) sout[((size_t)gt << nap) + r] = a / qmax;
        for (int c = ln; c < d_out; c += 32) {
            const float qv = fminf(fmaxf(rintf(val(r * d_out + c) * (qmax / a)), -qmax), qmax);
            if (E) E[base + (size_t)r * d_out + c] = qv * (a / qmax);
            if (qout) qout[base + (size_t)r * d_out + c] = (int8_t)qv;
        }
    }
}

// ------------------------------------------------------------------------------------------------------ cell TV

// sum over tables, cells c != 0 and bits j clear in c of |W[c] - W[c | 1<<j]|^2 (the pairs touching cell 0 are
// excluded). One thread per element.
template <typename WT>
__global__ void tv_fwd_kernel(const WT* __restrict__ W, float* __restrict__ out, int64_t n, int nap, int d_out) {
    float acc = 0.f;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t r = i / d_out;
        const int c = (int)(r & ((1 << nap) - 1));
        if (c == 0) continue;
        const float w = ldf(W + i);
        for (int j = 0; j < nap; ++j) if (!((c >> j) & 1)) {
            const float d = w - ldf(W + i + (int64_t)(1 << j) * d_out);
            acc = fmaf(d, d, acc);
        }
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    __shared__ float sh[32];
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : 0.f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (threadIdx.x == 0) atomicAdd(out, v);
    }
}

// g[c] = scale * sum over j with c ^ (1<<j) != 0 of (W[c] - W[c ^ 1<<j]) for c != 0, g[0] = 0.
template <typename WT>
__global__ void tv_bwd_kernel(const WT* __restrict__ W, WT* __restrict__ g, int64_t n, int nap, int d_out, float scale) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t r = i / d_out;
        const int c = (int)(r & ((1 << nap) - 1));
        float o = 0.f;
        if (c != 0) {
            const float w = ldf(W + i);
            for (int j = 0; j < nap; ++j) {
                const int c2 = c ^ (1 << j);
                if (c2 == 0) continue;
                o += w - ldf(W + i + (int64_t)(c2 - c) * d_out);
            }
            o *= scale;
        }
        stf(g + i, o);
    }
}

// ------------------------------------------------------------------------------------------------------ deploy

struct DP {
    const int8_t* q;              // int8 [G*tph*K, d_out] or packed int4 [G*tph*K, d_out/2]
    const float* s;               // [G*tph, d_out] (tablecol) or [G*tph*K] (row)
};

// Four int8 / int4 values of chunk ch of a row (int8: one 32-bit load; int4: one 16-bit load, low nibble first) as
// integers (the shift path) ...
template <int BITS>
__device__ __forceinline__ int4 ld4q(const int8_t* row, int ch) {
    if (BITS == 8) {
        const int32_t x = __ldg(reinterpret_cast<const int32_t*>(row) + ch);
        return make_int4((int8_t)x, (int8_t)(x >> 8), (int8_t)(x >> 16), (int8_t)(x >> 24));
    }
    const int32_t x = (int32_t)__ldg(reinterpret_cast<const unsigned short*>(row) + ch);
    return make_int4((x << 28) >> 28, (x << 24) >> 28, (x << 20) >> 28, (x << 16) >> 28);
}

// ... or as floats without the quarter-rate int-to-float conversion: the biased value (q + 128 for int8, q + 8 for
// int4) goes into the mantissa of 2^23 (a byte permute / mask), and one subtraction removes 2^23 + bias. Exact.
template <int BITS>
__device__ __forceinline__ float4 ld4f(const int8_t* row, int ch) {
    if (BITS == 8) {
        const unsigned x = (unsigned)__ldg(reinterpret_cast<const int32_t*>(row) + ch) ^ 0x80808080u;
        const float b = 8388736.f;                                   // 2^23 + 128
        return make_float4(__uint_as_float(__byte_perm(x, 0x4B000000u, 0x7440)) - b,
                           __uint_as_float(__byte_perm(x, 0x4B000000u, 0x7441)) - b,
                           __uint_as_float(__byte_perm(x, 0x4B000000u, 0x7442)) - b,
                           __uint_as_float(__byte_perm(x, 0x4B000000u, 0x7443)) - b);
    }
    const unsigned x = (unsigned)__ldg(reinterpret_cast<const unsigned short*>(row) + ch) ^ 0x8888u;
    const float b = 8388616.f;                                       // 2^23 + 8
    return make_float4(__uint_as_float(0x4B000000u | (x & 0xFu)) - b, __uint_as_float(0x4B000000u | ((x >> 4) & 0xFu)) - b,
                       __uint_as_float(0x4B000000u | ((x >> 8) & 0xFu)) - b, __uint_as_float(0x4B000000u | (x >> 12)) - b);
}

// The integer table reader of the deployment (fwd_kernel with RD = QRead): 4 channels per lane (int8: one 32-bit
// load, int4: one 16-bit load). Row scales fold into the item's weight when the items are built; (table, channel)
// scales multiply the row's 4 values (one cached 16-byte load). With power-of-two step weights the products w q are
// exact (the multiply is a shift), so only the scale and the sums round.
template <int BITS, bool ROW>
struct QRead {
    static constexpr int V = 4;
    const int8_t* q; const float* s;
    __device__ __forceinline__ float rowscale(int gt, int cell, int nap) const {
        return ROW ? __ldg(s + ((size_t)gt << nap) + cell) : 1.f;
    }
    __device__ __forceinline__ void acc(float (&a)[4], int gt0, int row, int c, float w, int nap, int d_out) const {
        const int8_t* r = q + (((size_t)gt0 << nap) + row) * (size_t)(d_out * BITS / 8);
        float4 x = ld4f<BITS>(r, c);
        if (!ROW) {
            const float4 sc = __ldg(reinterpret_cast<const float4*>(s + (size_t)(gt0 + (row >> nap)) * d_out) + c);
            x.x *= sc.x; x.y *= sc.y; x.z *= sc.z; x.w *= sc.w;
        }
        a[0] = fmaf(w, x.x, a[0]); a[1] = fmaf(w, x.y, a[1]); a[2] = fmaf(w, x.z, a[2]); a[3] = fmaf(w, x.w, a[3]);
    }
};

template <typename K>
void set_smem(K k, size_t bytes) {
    if (bytes > 48 * 1024) C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
}

LP make_lp(const torch::Tensor& z, const torch::Tensor& fa, const c10::optional<torch::Tensor>& fb, int nap, int G, int tph) {
    TORCH_CHECK(z.is_cuda() && z.dim() == 2 && z.is_contiguous(), "z: contiguous CUDA [B, D]");
    TORCH_CHECK(z.scalar_type() == torch::kFloat32 || z.scalar_type() == torch::kBFloat16, "z: float32 or bfloat16");
    TORCH_CHECK(fa.scalar_type() == torch::kInt32 && fa.is_contiguous() && fa.numel() == (int64_t)G * tph * nap, "fa: int32 [G*tph*nap]");
    TORCH_CHECK(nap >= 1 && nap <= 16, "nap in [1, 16]");
    LP p{};
    p.z = z.data_ptr(); p.fa = fa.data_ptr<int32_t>();
    if (fb.has_value()) {
        TORCH_CHECK(fb->scalar_type() == torch::kInt32 && fb->is_contiguous() && fb->numel() == fa.numel(), "fb: int32 like fa");
        p.fb = fb->data_ptr<int32_t>();
    }
    p.B = z.size(0); p.D = z.size(1); p.G = G; p.tph = tph; p.nap = nap;
    return p;
}

void set_shift(LP& p, int64_t levels, int64_t exp_max) {
    p.shift_on = levels > 0; p.shift_hi = (int)exp_max; p.shift_lo = (int)(exp_max - levels + 1);
}

// Row layout: VEC = 4 (d_out % 4 == 0) or 1, CPL = chunks per lane (1, 2 or 4): d_out / VEC <= 16 * CPL.
void layout(int d_out, int& vec, int& cpl) {
    vec = d_out % 4 == 0 ? 4 : 1;
    const int nch = d_out / vec;
    cpl = nch <= TW ? 1 : nch <= 2 * TW ? 2 : nch <= 4 * TW ? 4 : 16;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------- host API

// The effective table Q(W a) as float32 [n_tables*K, d_out] (bits = 0: W a). With want_int, also the integer table
// (int8) and the scales ([n_tables * d_out] or [n_tables * K]).
std::vector<torch::Tensor> ladder_prep(torch::Tensor W, c10::optional<torch::Tensor> aff, int64_t n_tables, int64_t nap,
                                       int64_t bits, int64_t row, bool want_float, bool want_int) {
    const c10::cuda::CUDAGuard guard(W.device());
    TORCH_CHECK(W.is_contiguous() && W.dim() == 2 && W.size(0) == n_tables << nap, "W [n_tables*K, d_out]");
    TORCH_CHECK(W.scalar_type() == torch::kFloat32 || W.scalar_type() == torch::kBFloat16, "W float32 / bfloat16");
    TORCH_CHECK(bits > 0 || !want_int, "the integer table needs bits");
    const int d_out = W.size(1);
    const float* ap = nullptr;
    if (aff.has_value()) { TORCH_CHECK(aff->scalar_type() == torch::kFloat32 && aff->is_contiguous(), "aff float32"); ap = aff->data_ptr<float>(); }
    torch::Tensor E, Q, S;
    if (want_float) E = torch::empty(W.sizes(), W.options().dtype(torch::kFloat32));
    if (want_int) {
        Q = torch::empty(W.sizes(), W.options().dtype(torch::kInt8));
        S = torch::empty({row ? (n_tables << nap) : n_tables * d_out}, W.options().dtype(torch::kFloat32));
    }
    const size_t smem = sizeof(unsigned int) * d_out;
    auto st = at::cuda::getCurrentCUDAStream();
    float* ep = want_float ? E.data_ptr<float>() : nullptr;
    int8_t* qp = want_int ? Q.data_ptr<int8_t>() : nullptr;
    float* sp = want_int ? S.data_ptr<float>() : nullptr;
    if (W.size(0) > 0) {
        if (W.scalar_type() == torch::kBFloat16) prep_kernel<__nv_bfloat16><<<(int)n_tables, 512, smem, st>>>((const __nv_bfloat16*)W.data_ptr(), ap, ep, qp, sp, (int)nap, d_out, (int)bits, (int)row);
        else prep_kernel<float><<<(int)n_tables, 512, smem, st>>>(W.data_ptr<float>(), ap, ep, qp, sp, (int)nap, d_out, (int)bits, (int)row);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {E, Q, S};
}

// Launch geometry of the row-major forward (see fwd_kernel): threads (0: auto), table split (0: auto), samples per CTA
// (0: auto). Auto: as many samples per CTA as one round of item builders and the stripes allow; with too few CTAs for
// the GPU (fewer than 2 per SM: small batches) first fewer samples per CTA, then a table split.
FG fwd_geometry(int B, int G, int tph, int nap, int d_out, int vec, int64_t threads, int64_t split, int64_t samples,
                int& T, size_t& smem) {
    const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    // auto: 512 threads (one CTA per SM by registers, the largest L1 share) for large batches, 256 for small ones
    T = threads > 0 ? (int)threads : ((int64_t)B * G >= 8LL * sms ? 512 : 256);
    const int SW = d_out / vec;
    if (T < SW) T = (SW + 31) / 32 * 32;
    TORCH_CHECK(T % 32 == 0 && T <= 512, "fwd threads: a multiple of 32, at most 512");
    const int nstripe = T / SW;
    const int64_t target = 2LL * sms;
    auto samples_for = [&](int sp) {
        const int TCS = (tph + sp - 1) / sp, TC = std::min(TCS, T);
        int S = std::min(T / TC, nstripe);
        if (samples > 0) S = std::min<int>(S, (int)samples);
        return std::max(1, std::min(S, std::max(1, B)));
    };
    int sp = split > 0 ? (int)std::min<int64_t>(split, tph) : 1;
    int S = samples_for(sp);
    if (split <= 0) {
        auto ctas = [&](int S_, int sp_) { return (int64_t)G * ((B + S_ - 1) / S_) * sp_; };
        while (ctas(S, sp) < target && S > 1) S = (S + 1) / 2;
        while (ctas(S, sp) < target && sp < tph) { sp *= 2; S = std::min(S, samples_for(sp)); }
        sp = std::min(sp, tph);
    }
    FG f{};
    f.nsplit = sp;
    f.TCS = (tph + sp - 1) / sp;
    f.nsplit = (tph + f.TCS - 1) / f.TCS;                 // no empty splits
    f.TC = std::min(f.TCS, T);
    f.S = std::max(1, std::min(S, T / f.TC));
    f.nsb = (B + f.S - 1) / f.S;
    f.SW = SW;
    f.SP = std::max(1, nstripe / f.S);
    const size_t items = (size_t)f.S * f.TC * nap * sizeof(int2), parts = (size_t)f.S * f.SP * d_out * sizeof(float);
    smem = (std::max(items, parts) + sizeof(int) * (f.S + T / 32) + 15) / 16 * 16;
    return f;
}

template <typename K, typename RD>
void launch_fwd(K k, int grid, int T, size_t smem, const LP& p, const FG& f, float* out, RD rd) {
    set_smem(k, smem);
    k<<<grid, T, smem, at::cuda::getCurrentCUDAStream()>>>(p, f, rd, out);
}

void split_reduce(const torch::Tensor& part, const float* bias, torch::Tensor& out, int nsplit, int G, int d_out) {
    const int64_t n = out.numel();
    const int blocks = (int)std::min<int64_t>((n + 255) / 256, 4096);
    split_reduce_kernel<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(part.data_ptr<float>(), bias,
                                                                            out.data_ptr<float>(), n, nsplit, G, d_out);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Training forward on the table the read uses (latent or effective). Returns out [B, G, d_out] float32.
torch::Tensor ladder_fwd(torch::Tensor z, torch::Tensor fa, c10::optional<torch::Tensor> fb, torch::Tensor W,
                         c10::optional<torch::Tensor> fold_aff, c10::optional<torch::Tensor> keep, double keep_scale, double tau, double frac, int64_t shift_levels,
                         int64_t shift_exp_max, c10::optional<torch::Tensor> bias, int64_t G, int64_t tph, int64_t nap,
                         int64_t threads, int64_t split, int64_t samples) {
    const c10::cuda::CUDAGuard guard(z.device());
    LP p = make_lp(z, fa, fb, nap, G, tph);
    TORCH_CHECK(W.is_contiguous() && W.dim() == 2 && W.size(0) == (G * tph) << nap, "W: contiguous [G*tph*K, d_out]");
    TORCH_CHECK(W.scalar_type() == torch::kFloat32 || W.scalar_type() == torch::kBFloat16, "W: float32 or bfloat16");
    p.W = W.data_ptr(); p.d_out = W.size(1);
    TORCH_CHECK(p.d_out >= 1 && p.d_out <= 256, "d_out in [1, 256]");
    if (keep.has_value()) { TORCH_CHECK(keep->scalar_type() == torch::kBool && keep->is_contiguous(), "keep bool"); p.keep = reinterpret_cast<const uint8_t*>(keep->data_ptr()); }
    p.keep_scale = (float)keep_scale; p.tau = (float)tau; p.frac = (float)frac;
    set_shift(p, shift_levels, shift_exp_max);
    if (bias.has_value()) { TORCH_CHECK(bias->scalar_type() == torch::kFloat32 && bias->is_contiguous(), "bias float32"); p.bias = bias->data_ptr<float>(); }
    const int vec = p.d_out % 4 == 0 ? 4 : 1;
    const float* ap = nullptr;
    if (fold_aff.has_value()) {
        TORCH_CHECK(fold_aff->scalar_type() == torch::kFloat32 && fold_aff->is_contiguous() && fold_aff->numel() == G * tph * p.d_out, "aff float32 [G*tph, d_out]");
        ap = fold_aff->data_ptr<float>();
    }
    auto out = torch::empty({p.B, G, p.d_out}, z.options().dtype(torch::kFloat32));
    if (p.B == 0) return out;
    int T; size_t smem;
    FG f = fwd_geometry(p.B, (int)G, (int)tph, (int)nap, p.d_out, vec, threads, split, samples, T, smem);
    torch::Tensor part;
    if (f.nsplit > 1) { part = torch::empty({f.nsplit, p.B, G, p.d_out}, out.options()); f.part = part.data_ptr<float>(); }
    const int grid = (int)G * f.nsb * f.nsplit;
    const bool zb = z.scalar_type() == torch::kBFloat16, wb = W.scalar_type() == torch::kBFloat16;
    const int nm = net_size((int)nap);
    float* o = out.data_ptr<float>();
#define LA(ZT, WT, V, NM, A) launch_fwd(fwd_kernel<ZT, FRead<WT, V, A>, NM>, grid, T, smem, p, f, o, FRead<WT, V, A>{static_cast<const WT*>(p.W), ap})
#define LF(ZT, WT, V, NM) (ap ? LA(ZT, WT, V, NM, true) : LA(ZT, WT, V, NM, false))
#define FN(ZT, WT, V) { if (nm == 4) LF(ZT, WT, V, 4); else if (nm == 8) LF(ZT, WT, V, 8); else if (nm == 10) LF(ZT, WT, V, 10); \
                        else if (nm == 12) LF(ZT, WT, V, 12); else LF(ZT, WT, V, 16); }
#define FV(ZT, WT) { if (vec == 4) FN(ZT, WT, 4) else FN(ZT, WT, 1) }
    if (zb) { if (wb) FV(__nv_bfloat16, __nv_bfloat16) else FV(__nv_bfloat16, float) }
    else { if (wb) FV(float, __nv_bfloat16) else FV(float, float) }
#undef FV
#undef FN
#undef LF
#undef LA
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (f.nsplit > 1) split_reduce(part, p.bias, out, f.nsplit, (int)G, p.d_out);
    return out;
}

// Read of an integer table (the deployment's int8 / packed int4 table, or the training forward's int8 copy of the
// quantised effective table, with keep flags). Returns [B, G, d_out] float32.
torch::Tensor ladder_deploy_fwd(torch::Tensor z, torch::Tensor fa, c10::optional<torch::Tensor> fb, torch::Tensor qtab,
                                torch::Tensor scale, int64_t bits, int64_t row, c10::optional<torch::Tensor> bias,
                                c10::optional<torch::Tensor> keep, double keep_scale, double tau, double frac, int64_t shift_levels, int64_t shift_exp_max, int64_t G, int64_t tph,
                                int64_t nap, int64_t d_out, int64_t threads, int64_t split, int64_t samples) {
    const c10::cuda::CUDAGuard guard(z.device());
    LP p = make_lp(z, fa, fb, nap, G, tph);
    TORCH_CHECK(bits == 8 || bits == 4, "bits 8 or 4");
    TORCH_CHECK(d_out % 4 == 0 && d_out <= 256, "the deploy kernel takes d_out a multiple of 4, at most 256");
    TORCH_CHECK(qtab.is_contiguous() && qtab.numel() == ((G * tph) << nap) * d_out * bits / 8, "qtable size");
    TORCH_CHECK(scale.scalar_type() == torch::kFloat32 && scale.is_contiguous(), "scale float32");
    TORCH_CHECK(scale.numel() == (row ? (G * tph) << nap : G * tph * d_out), "scale size");
    if (bias.has_value()) { TORCH_CHECK(bias->scalar_type() == torch::kFloat32 && bias->is_contiguous(), "bias float32"); p.bias = bias->data_ptr<float>(); }
    if (keep.has_value()) { TORCH_CHECK(keep->scalar_type() == torch::kBool && keep->is_contiguous(), "keep bool"); p.keep = reinterpret_cast<const uint8_t*>(keep->data_ptr()); }
    p.keep_scale = (float)keep_scale;
    p.tau = (float)tau; p.frac = (float)frac; p.d_out = (int)d_out;
    set_shift(p, shift_levels, shift_exp_max);
    auto out = torch::empty({p.B, G, d_out}, z.options().dtype(torch::kFloat32));
    if (p.B == 0) return out;
    int T; size_t smem;
    FG f = fwd_geometry(p.B, (int)G, (int)tph, (int)nap, p.d_out, 4, threads, split, samples, T, smem);
    torch::Tensor part;
    if (f.nsplit > 1) { part = torch::empty({f.nsplit, p.B, G, p.d_out}, out.options()); f.part = part.data_ptr<float>(); }
    const int grid = (int)G * f.nsb * f.nsplit;
    const int8_t* qp = reinterpret_cast<const int8_t*>(qtab.data_ptr());
    const float* sp = scale.data_ptr<float>();
    const int nm = net_size((int)nap);
    float* o = out.data_ptr<float>();
#define LQ(ZT, BI, RO, NM) launch_fwd(fwd_kernel<ZT, QRead<BI, RO>, NM>, grid, T, smem, p, f, o, QRead<BI, RO>{qp, sp})
#define QN(ZT, BI, RO) { if (nm == 4) LQ(ZT, BI, RO, 4); else if (nm == 8) LQ(ZT, BI, RO, 8); else if (nm == 10) LQ(ZT, BI, RO, 10); \
                         else if (nm == 12) LQ(ZT, BI, RO, 12); else LQ(ZT, BI, RO, 16); }
#define QR(ZT, BI) { if (row) QN(ZT, BI, true) else QN(ZT, BI, false) }
#define QB(ZT) { if (bits == 8) QR(ZT, 8) else QR(ZT, 4) }
    if (z.scalar_type() == torch::kBFloat16) QB(__nv_bfloat16) else QB(float)
#undef QB
#undef QR
#undef QN
#undef LQ
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (f.nsplit > 1) split_reduce(part, p.bias, out, f.nsplit, (int)G, p.d_out);
    return out;
}

// Training backward. R = the table the forward read (the latent table, float32 / bfloat16, or the float32 effective
// table), Wlat = the latent table (dtype of gW), aff = the affine multiplier. mode: 0 auto (= 3), 2 shared-memory
// gradient (float atomics), 3 global vector reductions. Returns {gz [B, D] float32, gW (latent dtype), ga [G*tph, d_out]
// (or undefined)}. counts (optional, int32 [G*tph*K]): +1 for every (sample, step) whose row receives a non-zero gradient
// weight (the visit counts of TableMuon's row normalisation; accumulates over calls).
std::vector<torch::Tensor> ladder_bwd(torch::Tensor go, torch::Tensor z, torch::Tensor fa, c10::optional<torch::Tensor> fb,
                                      torch::Tensor R, torch::Tensor Wlat, c10::optional<torch::Tensor> aff, bool fold,
                                      c10::optional<torch::Tensor> keep, double keep_scale, int64_t shift_levels,
                                      int64_t shift_exp_max, int64_t G, int64_t tph, int64_t nap, int64_t teams,
                                      int64_t nchunk, int64_t smem_limit, int64_t mode,
                                      c10::optional<torch::Tensor> counts) {
    const c10::cuda::CUDAGuard guard(z.device());
    LP p = make_lp(z, fa, fb, nap, G, tph);
    TORCH_CHECK(go.scalar_type() == torch::kFloat32 && go.is_contiguous(), "go float32 contiguous");
    TORCH_CHECK(R.is_contiguous() && Wlat.is_contiguous() && R.sizes() == Wlat.sizes(), "R / Wlat");
    TORCH_CHECK(R.scalar_type() == torch::kFloat32 || R.scalar_type() == Wlat.scalar_type(), "R: float32 or the latent dtype");
    p.W = R.data_ptr(); p.d_out = R.size(1);
    if (keep.has_value()) p.keep = reinterpret_cast<const uint8_t*>(keep->data_ptr());
    p.keep_scale = (float)keep_scale;
    set_shift(p, shift_levels, shift_exp_max);
    const int d_out = p.d_out, K = 1 << nap;
    int vec, cpl;
    layout(d_out, vec, cpl);
    TORCH_CHECK(cpl <= 4 || vec == 1, "d_out too large");
    TORCH_CHECK(teams >= 2 && teams % 2 == 0 && teams * TW <= 512, "bad teams (even, at most 32)");
    BP q{};
    q.nchunk = (int)std::max<int64_t>(1, nchunk);
    q.chunk_rows = std::max(1, (p.B + q.nchunk - 1) / q.nchunk);
    q.nchunk = std::max(1, (p.B + q.chunk_rows - 1) / q.chunk_rows);
    const size_t smem = sizeof(float) * ((size_t)K * d_out + d_out);
    const bool use_smem = mode == 2 && (int64_t)smem <= smem_limit;
    q.direct = use_smem && q.nchunk == 1;
    q.go = go.data_ptr<float>();
    TORCH_CHECK(!fold || (aff.has_value() && R.data_ptr() == Wlat.data_ptr()), "fold: R is the latent table, aff given");
    q.fold = fold ? 1 : 0;
    auto f32 = z.options().dtype(torch::kFloat32);
    auto gz = torch::zeros({p.B, p.D}, f32);
    auto gW = torch::empty(Wlat.sizes(), Wlat.options());
    torch::Tensor gE, ga;
    if (aff.has_value()) ga = q.direct ? torch::empty({G * tph, d_out}, f32) : torch::zeros({G * tph, d_out}, f32);
    if (!q.direct) gE = torch::zeros({R.size(0), d_out}, f32);
    q.gz = gz.data_ptr<float>(); q.gW = gW.data_ptr(); q.Wlat = Wlat.data_ptr();
    q.gE = q.direct ? nullptr : gE.data_ptr<float>();
    q.aff = aff.has_value() ? aff->data_ptr<float>() : nullptr;
    q.ga = aff.has_value() ? ga.data_ptr<float>() : nullptr;
    if (counts.has_value()) {
        TORCH_CHECK(counts->scalar_type() == torch::kInt32 && counts->is_contiguous() && counts->numel() == R.size(0),
                    "counts: int32 contiguous [G*tph*K]");
        q.cnt = counts->data_ptr<int32_t>();
    }
    auto s = at::cuda::getCurrentCUDAStream();
    const int grid = (int)(G * tph) * q.nchunk, threads = (int)teams * TW;
    const bool zb = z.scalar_type() == torch::kBFloat16, rb = R.scalar_type() == torch::kBFloat16;
    const bool lb = Wlat.scalar_type() == torch::kBFloat16;
    if (p.B > 0) {
#define LB(ZT, RT, LT, V, C) { if (use_smem) { auto k = bwd_kernel<ZT, RT, LT, V, C, true>; set_smem(k, smem); k<<<grid, threads, smem, s>>>(p, q); } \
                               else { auto k = bwd_kernel<ZT, RT, LT, V, C, false>; k<<<grid, threads, 0, s>>>(p, q); } }
#define BWD(ZT, RT, LT) { if (vec == 4) { if (cpl == 1) LB(ZT, RT, LT, 4, 1) else if (cpl == 2) LB(ZT, RT, LT, 4, 2) else LB(ZT, RT, LT, 4, 4) } \
                          else { if (cpl == 1) LB(ZT, RT, LT, 1, 1) else if (cpl == 2) LB(ZT, RT, LT, 1, 2) else if (cpl == 4) LB(ZT, RT, LT, 1, 4) else LB(ZT, RT, LT, 1, 16) } }
#define BWD_L(ZT, RT) { if (lb) BWD(ZT, RT, __nv_bfloat16) else BWD(ZT, RT, float) }
        // the read table is the latent one (same dtype) or the float32 effective table
        if (zb) { if (rb) BWD(__nv_bfloat16, __nv_bfloat16, __nv_bfloat16) else BWD_L(__nv_bfloat16, float) }
        else { if (rb) BWD(float, __nv_bfloat16, __nv_bfloat16) else BWD_L(float, float) }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else if (q.direct) {
        gW.zero_();
        if (aff.has_value()) ga.zero_();
    }
    if (!q.direct) {
        const size_t fs = sizeof(float) * d_out;
        float* gap = aff.has_value() ? ga.data_ptr<float>() : nullptr;
        if (lb) finalize_kernel<__nv_bfloat16><<<(int)(G * tph), 256, fs, s>>>(gE.data_ptr<float>(), (const __nv_bfloat16*)Wlat.data_ptr(), q.aff, (__nv_bfloat16*)gW.data_ptr(), gap, (int)nap, d_out);
        else finalize_kernel<float><<<(int)(G * tph), 256, fs, s>>>(gE.data_ptr<float>(), Wlat.data_ptr<float>(), q.aff, gW.data_ptr<float>(), gap, (int)nap, d_out);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {gz, gW, aff.has_value() ? ga : torch::Tensor()};
}

torch::Tensor ladder_tv_fwd(torch::Tensor W, int64_t nap) {
    const c10::cuda::CUDAGuard guard(W.device());
    TORCH_CHECK(W.is_contiguous(), "W contiguous");
    const int d_out = W.size(-1); const int64_t n = W.numel();
    auto out = torch::zeros({1}, W.options().dtype(torch::kFloat32));
    if (n == 0) return out;
    const int threads = 256; const int blocks = (int)std::min<int64_t>((n + threads - 1) / threads, 8192);
    auto s = at::cuda::getCurrentCUDAStream();
    if (W.scalar_type() == torch::kBFloat16) tv_fwd_kernel<__nv_bfloat16><<<blocks, threads, 0, s>>>((const __nv_bfloat16*)W.data_ptr(), out.data_ptr<float>(), n, (int)nap, d_out);
    else tv_fwd_kernel<float><<<blocks, threads, 0, s>>>(W.data_ptr<float>(), out.data_ptr<float>(), n, (int)nap, d_out);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor ladder_tv_bwd(torch::Tensor W, int64_t nap, double scale) {
    const c10::cuda::CUDAGuard guard(W.device());
    const int d_out = W.size(-1); const int64_t n = W.numel();
    auto g = torch::empty_like(W);
    if (n == 0) return g;
    const int threads = 256; const int blocks = (int)std::min<int64_t>((n + threads - 1) / threads, 65535 * 4);
    auto s = at::cuda::getCurrentCUDAStream();
    if (W.scalar_type() == torch::kBFloat16) tv_bwd_kernel<__nv_bfloat16><<<blocks, threads, 0, s>>>((const __nv_bfloat16*)W.data_ptr(), (__nv_bfloat16*)g.data_ptr(), n, (int)nap, d_out, (float)scale);
    else tv_bwd_kernel<float><<<blocks, threads, 0, s>>>(W.data_ptr<float>(), g.data_ptr<float>(), n, (int)nap, d_out, (float)scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return g;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("ladder_prep", &ladder_prep);
    m.def("ladder_fwd", &ladder_fwd);
    m.def("ladder_bwd", &ladder_bwd);
    m.def("ladder_tv_fwd", &ladder_tv_fwd);
    m.def("ladder_tv_bwd", &ladder_tv_bwd);
    m.def("ladder_deploy_fwd", &ladder_deploy_fwd);
}
