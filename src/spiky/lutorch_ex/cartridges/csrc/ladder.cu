// The ladder cartridge's CUDA kernels: FusedLadderLUT's training forward and backward, DeployedLadderLUT's inference
// read, the effective-table preparation and the ladder cell-TV. The maths is defined in cartridges/_ladder_math.py.
//
// WORK UNIT: a TEAM of 16 lanes (half a warp) handles one (sample, table). Lane j < nap holds probe j: it loads the
// probe's margin from the sample's input row, and an all-pairs comparison over the team (nap independent shuffles,
// registers only; nap <= 16) gives it its probe's rank key (clamped margin, probe index -- ties by probe index, as a
// stable sort), its step weight w_j = m_j - (the largest smaller clamped margin), its step cell (the positive probes
// of rank >= its rank) and the probe of the next rank. The threshold tau (the merge of the pruned steps' weights) and
// the power-of-two rounding are a few more shuffles. Nothing per probe touches global memory.
//
// ROW READS: lane l owns the 4-channel chunks l, l + 16, ... of d_out (one chunk at d_out <= 64; d_out % 4 != 0 reads
// single channels instead). A step is read by the whole team at once -- one coalesced 16-byte load per lane (8 bytes
// for a bfloat16 table, 4 / 2 for the int8 / int4 deployment table) -- and its contribution stays in the lane's
// accumulators: no reductions in the forward. The two teams of a warp step through the union of their steps in lock
// step (full-warp shuffles, no divergence); a team skips the loads of a step it does not have.
//
// FORWARD (row-major): a CTA serves one group g -- CTAs are ordered group-major, so the tables the running CTAs read
// (one group's) stay resident in L2 -- and NT / split samples, whose input rows it first stages in shared memory; a
// team loops over the tables part, part + split, ... of its sample; split > 1 (few samples) reduces the teams' partials
// in shared memory. Steps pruned by tau, steps rounded to 0 and dropped tables are not read.
//
// BACKWARD (table-major): a CTA serves one table and a chunk of the samples; its teams stride over the samples (the
// next sample's margins are prefetched). For every positive probe's step the team reads the row once: the dot product
// R_i = row_i . go (a 16-lane reduction) gives the margin gradients [u > 0] (R_i - R_(i+1)), added to the input
// gradient with global reductions, and w_i * go is added to the gradient of the effective table with one vector
// reduction per lane (red.global.add.v4.f32 on sm_90+; the table-major order keeps the tables in flight in L2), or,
// with bwd_mode 2, into a shared-memory copy of the table's gradient (float atomics, a compare-and-swap loop).
// The epilogue / finalize kernel applies the straight-through backward of the folded affine multiplier:
// gW = gE a (in the latent dtype), ga = sum over cells of gE W.
//
// EFFECTIVE TABLE: with the per-table affine multiplier or table quantisation, prep_kernel writes the table the read
// uses, Q(W a), once per forward call (one pass over the table; the (table, channel) or row absmax scales computed
// inside), and both reads use it.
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
    float tau; int shift_on, shift_lo, shift_hi;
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
// The same from a z row staged in shared memory.
__device__ __forceinline__ float margin_s(const LP& p, const float* zr, int gt, int lane) {
    if (lane >= p.nap) return 0.f;
    const int k = gt * p.nap + lane;
    float u = zr[__ldg(p.fa + k)];
    if (p.fb) u -= zr[__ldg(p.fb + k)];
    return u;
}

// Stage rows [b0, b0 + rpc) of z in shared memory as float32 (zero beyond B).
template <typename ZT>
__device__ __forceinline__ void stage_z(const void* z, float* zs, size_t b0, int rpc, int B, int D) {
    const ZT* zg = static_cast<const ZT*>(z);
    const int n = rpc * D;
    for (int k = threadIdx.x; k < n; k += blockDim.x) zs[k] = b0 + k / D < (size_t)B ? ldf(zg + b0 * D + k) : 0.f;
    __syncthreads();
}

// Reduce-scatter of 16 values over the 16 lanes of a team: afterwards v[0] of lane l = the sum over the lanes of
// their v[l] (8 + 4 + 2 + 1 shuffles).
__device__ __forceinline__ void team_reduce_scatter16(float (&v)[TW], int lane) {
#pragma unroll
    for (int o = TW / 2; o > 0; o >>= 1) {
        // bitwise selects (one LOP3 each): a data-dependent ?: on registers compiles to divergent branches here
        const unsigned lowm = (lane & o) ? 0u : ~0u;
#pragma unroll
        for (int i = 0; i < o; ++i) {
            const unsigned a = __float_as_uint(v[i]), b = __float_as_uint(v[o + i]);
            const float send = __uint_as_float((b & lowm) | (a & ~lowm));
            const float keep = __uint_as_float((a & lowm) | (b & ~lowm));
            v[i] = keep + __shfl_xor_sync(FULL, send, o, TW);
        }
    }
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

// The step-weight threshold (forward only, variant b2): this lane's weight after pruning and merging. The step
// weights are the gaps of the sorted margins, so the merged weights telescope: a kept step receives the gaps of the
// dropped steps between the previous kept step and itself, i.e. its weight becomes m_j - m_pk (m_pk: the margin of
// the previous kept step, 0 if none), and the highest kept step also those above it: m_max - m_pk. (The reference
// sums the gaps one by one; the two agree up to float rounding.)
__device__ __forceinline__ float prune_b2(float w, float m, unsigned below, float mmax, int lane, int nap, float tau) {
    const int tb = threadIdx.x & 16;
    const bool kept = lane < nap && w > 0.f && w >= tau;
    const unsigned keptm = (__ballot_sync(FULL, kept) >> tb) & 0xFFFFu;
    const unsigned kb = keptm & below;                    // kept probes ranked below this lane's
    float mpk = 0.f;
#pragma unroll 4
    for (int l = 0; l < nap; ++l) {
        const float ml = __shfl_sync(FULL, m, l, TW);
        if ((kb >> l) & 1u) mpk = fmaxf(mpk, ml);
    }
    const bool top = (keptm & ~below & ~(1u << lane)) == 0u;
    return kept ? (top ? mmax : m) - mpk : 0.f;
}

// Forward weight of this lane's step: the threshold, the power-of-two rounding, the dropout / validity scale.
__device__ __forceinline__ float fwd_weight(const LP& p, float w, float m, unsigned below, float mmax, int lane,
                                            float ks) {
    if (p.tau > 0.f) w = prune_b2(w, m, below, mmax, lane, p.nap, p.tau);
    if (p.shift_on) w = po2(w, p.shift_lo, p.shift_hi);
    return w * ks;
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


// Write a team's accumulators (chunks lane + 16 i) as output row o (+ bias), or (split > 1) reduce the split teams'
// partials through shared memory first (fixed order).
template <int VEC, int CPL>
__device__ __forceinline__ void write_out(const float (&acc)[CPL][4], float* part_s, float* o, const float* bias,
                                          int d_out, int lane, int team, int split, int prt, bool live) {
    const int nch = d_out / VEC;
    if (split == 1) {
        if (!live) return;
#pragma unroll
        for (int i = 0; i < CPL; ++i) {
            const int ch = lane + TW * i;
            if (ch < nch)
#pragma unroll
                for (int x = 0; x < VEC; ++x) o[ch * VEC + x] = acc[i][x] + (bias ? __ldg(bias + ch * VEC + x) : 0.f);
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < CPL; ++i) {
        const int ch = lane + TW * i;
        if (ch < nch)
#pragma unroll
            for (int x = 0; x < VEC; ++x) part_s[team * d_out + ch * VEC + x] = acc[i][x];
    }
    __syncthreads();
    if (prt == 0 && live) {
        for (int c = lane; c < d_out; c += TW) {
            float y = 0.f;
            for (int q = 0; q < split; ++q) y += part_s[(team + q) * d_out + c];
            o[c] = y + (bias ? __ldg(bias + c) : 0.f);
        }
    }
}

// ------------------------------------------------------------------------------------------------------ forward

template <typename ZT, typename WT, int VEC, int CPL>
__global__ void __launch_bounds__(256) fwd_kernel(LP p, float* __restrict__ out, int split, int nrb) {
    extern __shared__ float sm[];                    // z rows [rpc][D], then (split > 1) partials [NT][d_out]
    const int lane = threadIdx.x & (TW - 1), team = threadIdx.x / TW, NT = blockDim.x / TW;
    const int g = blockIdx.x / nrb, rb = blockIdx.x - g * nrb;
    const int rpc = NT / split, rl = team / split, prt = team - rl * split;
    const int b = rb * rpc + rl;
    const int nap = p.nap, d_out = p.d_out, nch = d_out / VEC;
    float* zs = sm;
    stage_z<ZT>(p.z, zs, (size_t)rb * rpc, rpc, p.B, p.D);
    float acc[CPL][4];
#pragma unroll
    for (int i = 0; i < CPL; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    const float* zr = zs + (size_t)rl * p.D;
    const WT* Wg = static_cast<const WT*>(p.W);
    const bool live = b < p.B;
    // Warp-uniform loop (a sample beyond B reads its zero row; a dropped or out-of-range table gets weight 0).
    for (int t0 = 0; t0 < p.tph; t0 += split) {
        const int t = t0 + prt;
        const bool tv = live && t < p.tph;
        const int gt = g * p.tph + (t < p.tph ? t : 0);
        float ks = tv ? 1.f : 0.f;
        if (p.keep && tv) ks = p.keep[(size_t)b * p.G * p.tph + gt] ? p.keep_scale : 0.f;
        float m, w, mmax; int cell; unsigned below;
        ladder_ranks(margin_s(p, zr, gt, lane), lane, nap, m, w, cell, below, mmax);
        w = fwd_weight(p, w, m, below, mmax, lane, ks);
        const WT* Wt = Wg + ((size_t)gt << nap) * d_out;
        unsigned um = union_steps(w != 0.f);
        while (um) {
            const int st = __ffs(um) - 1;
            um &= um - 1;
            const float ws = __shfl_sync(FULL, w, st, TW);
            const int cs = __shfl_sync(FULL, cell, st, TW);
            if (ws != 0.f) {
                const WT* row = Wt + (unsigned)(cs * d_out);   // within one table: fits 32 bits
#pragma unroll
                for (int i = 0; i < CPL; ++i) {
                    const int ch = lane + TW * i;
                    if (ch < nch) {
                        const float4 v = ldc<VEC>(row, ch);
                        acc[i][0] = fmaf(ws, v.x, acc[i][0]);
                        if (VEC == 4) {
                            acc[i][1] = fmaf(ws, v.y, acc[i][1]);
                            acc[i][2] = fmaf(ws, v.z, acc[i][2]);
                            acc[i][3] = fmaf(ws, v.w, acc[i][3]);
                        }
                    }
                }
            }
        }
    }
    write_out<VEC, CPL>(acc, sm + (size_t)rpc * p.D, out + ((size_t)b * p.G + g) * d_out,
                        p.bias ? p.bias + (size_t)g * d_out : nullptr, d_out, lane, team, split, prt, live);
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
};

template <typename ZT, typename RT, typename LT, int VEC, int CPL, bool SMEM>
__global__ void __launch_bounds__(512) bwd_kernel(LP p, BP q) {
    extern __shared__ float sm[];  // SMEM: gradient [K][d_out], then ga [d_out]
    const int lane = threadIdx.x & (TW - 1), team = threadIdx.x / TW, NT = blockDim.x / TW;
    const int nap = p.nap, d_out = p.d_out, K = 1 << nap, nch = d_out / VEC;
    const int gt = blockIdx.x / q.nchunk, chk = blockIdx.x - gt * q.nchunk;
    const int g = gt / p.tph;
    float* gEs = sm;
    if (SMEM) {
        for (int k = threadIdx.x; k < K * d_out + d_out; k += blockDim.x) sm[k] = 0.f;
        __syncthreads();
    }
    const RT* Wt = static_cast<const RT*>(p.W) + ((size_t)gt << nap) * d_out;
    float* gEt = SMEM ? gEs : q.gE + ((size_t)gt << nap) * d_out;
    const int b_lo = chk * q.chunk_rows, b_hi = min(p.B, b_lo + q.chunk_rows);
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
                    const RT* row = Wt + (unsigned)(cs * d_out);
                    float* grow = gEt + (unsigned)(cs * d_out);
#pragma unroll
                    for (int i = 0; i < CPL; ++i) {
                        const int ch = lane + TW * i;
                        if (ch < nch) {
                            const float4 v = ldc<VEC>(row, ch);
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

// The inference read (row-major, like fwd_kernel) of the integer table. Per table and channel: with power-of-two step
// weights an exact int32 sum of q << (e - e_lo) (the multiply is a shift), else the float sum of w q; then one multiply
// by the (table, channel) scale (times 2^e_lo). With row scales the scale folds into each step's weight.
template <typename ZT, int BITS, bool ROW, bool SHIFT, int CPL>
__global__ void __launch_bounds__(256) deploy_kernel(LP p, DP dp, float* __restrict__ out, int split, int nrb) {
    extern __shared__ float sm[];
    const int lane = threadIdx.x & (TW - 1), team = threadIdx.x / TW, NT = blockDim.x / TW;
    const int g = blockIdx.x / nrb, rb = blockIdx.x - g * nrb;
    const int rpc = NT / split, rl = team / split, prt = team - rl * split;
    const int b = rb * rpc + rl;
    const int nap = p.nap, d_out = p.d_out, nch = d_out / 4;
    const size_t rowbytes = (size_t)d_out * BITS / 8;
    constexpr bool shift = SHIFT && !ROW;
    float* zs = sm;
    stage_z<ZT>(p.z, zs, (size_t)rb * rpc, rpc, p.B, p.D);
    float acc[CPL][4];
#pragma unroll
    for (int i = 0; i < CPL; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    const float* zr = zs + (size_t)rl * p.D;
    const bool live = b < p.B;
    const float lo2 = ldexpf(1.f, p.shift_lo);
    for (int t0 = 0; t0 < p.tph; t0 += split) {
        const int t = t0 + prt;
        const bool tv = live && t < p.tph;
        const int gt = g * p.tph + (t < p.tph ? t : 0);
        float m, w, mmax; int cell; unsigned below;
        ladder_ranks(margin_s(p, zr, gt, lane), lane, nap, m, w, cell, below, mmax);
        w = fwd_weight(p, w, m, below, mmax, lane, tv ? 1.f : 0.f);
        int e = 0;
        if (shift && w != 0.f) { int ee; frexpf(w, &ee); e = ee - 1 - p.shift_lo; }   // w = 2^(e + lo)
        float ta[CPL][4];
        int ti[CPL][4];
#pragma unroll
        for (int i = 0; i < CPL; ++i)
#pragma unroll
            for (int x = 0; x < 4; ++x) { ta[i][x] = 0.f; ti[i][x] = 0; }
        const int8_t* qt = dp.q + ((size_t)gt << nap) * rowbytes;
        unsigned um = union_steps(w != 0.f);
        while (um) {
            const int st = __ffs(um) - 1;
            um &= um - 1;
            const float ws = __shfl_sync(FULL, w, st, TW);
            const int cs = __shfl_sync(FULL, cell, st, TW);
            const int es = __shfl_sync(FULL, e, st, TW);
            if (ws != 0.f) {
                const int8_t* row = qt + (unsigned)(cs * (int)rowbytes);
                const float wr = ROW ? ws * __ldg(dp.s + ((size_t)gt << nap) + cs) : ws;
#pragma unroll
                for (int i = 0; i < CPL; ++i) {
                    const int ch = lane + TW * i;
                    if (ch < nch) {
                        if (shift) {
                            const int4 qi = ld4q<BITS>(row, ch);
                            ti[i][0] += qi.x << es; ti[i][1] += qi.y << es; ti[i][2] += qi.z << es; ti[i][3] += qi.w << es;
                        } else {
                            const float4 qf = ld4f<BITS>(row, ch);
                            ta[i][0] = fmaf(wr, qf.x, ta[i][0]); ta[i][1] = fmaf(wr, qf.y, ta[i][1]);
                            ta[i][2] = fmaf(wr, qf.z, ta[i][2]); ta[i][3] = fmaf(wr, qf.w, ta[i][3]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < CPL; ++i) {
            const int ch = lane + TW * i;
            if (ch < nch) {
                if (ROW) {
#pragma unroll
                    for (int x = 0; x < 4; ++x) acc[i][x] += ta[i][x];
                } else {
                    const float4 s4 = __ldg(reinterpret_cast<const float4*>(dp.s + (size_t)gt * d_out) + ch);
                    const float sv[4] = {s4.x, s4.y, s4.z, s4.w};
#pragma unroll
                    for (int x = 0; x < 4; ++x)
                        acc[i][x] = fmaf(shift ? sv[x] * lo2 : sv[x], shift ? (float)ti[i][x] : ta[i][x], acc[i][x]);
                }
            }
        }
    }
    write_out<4, CPL>(acc, sm + (size_t)rpc * p.D, out + ((size_t)b * p.G + g) * d_out,
                      p.bias ? p.bias + (size_t)g * d_out : nullptr, d_out, lane, team, split, prt, live);
}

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

// Training forward on the table the read uses (latent or effective). Returns out [B, G, d_out] float32.
torch::Tensor ladder_fwd(torch::Tensor z, torch::Tensor fa, c10::optional<torch::Tensor> fb, torch::Tensor W,
                         c10::optional<torch::Tensor> keep, double keep_scale, double tau, int64_t shift_levels,
                         int64_t shift_exp_max, c10::optional<torch::Tensor> bias, int64_t G, int64_t tph, int64_t nap,
                         int64_t teams, int64_t split) {
    const c10::cuda::CUDAGuard guard(z.device());
    LP p = make_lp(z, fa, fb, nap, G, tph);
    TORCH_CHECK(W.is_contiguous() && W.dim() == 2 && W.size(0) == (G * tph) << nap, "W: contiguous [G*tph*K, d_out]");
    TORCH_CHECK(W.scalar_type() == torch::kFloat32 || W.scalar_type() == torch::kBFloat16, "W: float32 or bfloat16");
    p.W = W.data_ptr(); p.d_out = W.size(1);
    if (keep.has_value()) { TORCH_CHECK(keep->scalar_type() == torch::kBool && keep->is_contiguous(), "keep bool"); p.keep = reinterpret_cast<const uint8_t*>(keep->data_ptr()); }
    p.keep_scale = (float)keep_scale; p.tau = (float)tau;
    set_shift(p, shift_levels, shift_exp_max);
    if (bias.has_value()) { TORCH_CHECK(bias->scalar_type() == torch::kFloat32 && bias->is_contiguous(), "bias float32"); p.bias = bias->data_ptr<float>(); }
    TORCH_CHECK(teams >= 2 && teams % 2 == 0 && teams * TW <= 256 && split >= 1 && teams % split == 0, "bad teams / split");
    int vec, cpl;
    layout(p.d_out, vec, cpl);
    TORCH_CHECK(cpl <= 4 || vec == 1, "d_out too large");
    auto out = torch::empty({p.B, G, p.d_out}, z.options().dtype(torch::kFloat32));
    if (p.B == 0) return out;
    const int rpc = teams / split, nrb = (p.B + rpc - 1) / rpc;
    const int grid = (int)G * nrb, threads = (int)teams * TW;
    const size_t smem = sizeof(float) * ((size_t)rpc * p.D + (split > 1 ? teams * p.d_out : 0));
    auto s = at::cuda::getCurrentCUDAStream();
    const bool zb = z.scalar_type() == torch::kBFloat16, wb = W.scalar_type() == torch::kBFloat16;
#define LF(K) { auto k = K; set_smem(k, smem); k<<<grid, threads, smem, s>>>(p, out.data_ptr<float>(), (int)split, nrb); }
#define FWD(ZT, WT) { if (vec == 4) { if (cpl == 1) LF((fwd_kernel<ZT, WT, 4, 1>)) else if (cpl == 2) LF((fwd_kernel<ZT, WT, 4, 2>)) else LF((fwd_kernel<ZT, WT, 4, 4>)) } \
                      else { if (cpl == 1) LF((fwd_kernel<ZT, WT, 1, 1>)) else if (cpl == 2) LF((fwd_kernel<ZT, WT, 1, 2>)) else if (cpl == 4) LF((fwd_kernel<ZT, WT, 1, 4>)) else LF((fwd_kernel<ZT, WT, 1, 16>)) } }
    if (zb) { if (wb) FWD(__nv_bfloat16, __nv_bfloat16) else FWD(__nv_bfloat16, float) }
    else { if (wb) FWD(float, __nv_bfloat16) else FWD(float, float) }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// Training backward. R = the table the forward read (the latent table, float32 / bfloat16, or the float32 effective
// table), Wlat = the latent table (dtype of gW), aff = the affine multiplier. mode: 0 auto (= 3), 2 shared-memory
// gradient (float atomics), 3 global vector reductions. Returns {gz [B, D] float32, gW (latent dtype), ga [G*tph, d_out]
// (or undefined)}.
std::vector<torch::Tensor> ladder_bwd(torch::Tensor go, torch::Tensor z, torch::Tensor fa, c10::optional<torch::Tensor> fb,
                                      torch::Tensor R, torch::Tensor Wlat, c10::optional<torch::Tensor> aff,
                                      c10::optional<torch::Tensor> keep, double keep_scale, int64_t shift_levels,
                                      int64_t shift_exp_max, int64_t G, int64_t tph, int64_t nap, int64_t teams,
                                      int64_t nchunk, int64_t smem_limit, int64_t mode) {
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

// Inference read of the deployed (int8 / int4) table. Returns [B, G, d_out] float32.
torch::Tensor ladder_deploy_fwd(torch::Tensor z, torch::Tensor fa, c10::optional<torch::Tensor> fb, torch::Tensor qtab,
                                torch::Tensor scale, int64_t bits, int64_t row, c10::optional<torch::Tensor> bias,
                                double tau, int64_t shift_levels, int64_t shift_exp_max, int64_t G, int64_t tph,
                                int64_t nap, int64_t d_out, int64_t teams, int64_t split) {
    const c10::cuda::CUDAGuard guard(z.device());
    LP p = make_lp(z, fa, fb, nap, G, tph);
    TORCH_CHECK(bits == 8 || bits == 4, "bits 8 or 4");
    TORCH_CHECK(d_out % 4 == 0 && d_out <= 256, "the deploy kernel takes d_out a multiple of 4, at most 256");
    TORCH_CHECK(qtab.is_contiguous() && qtab.numel() == ((G * tph) << nap) * d_out * bits / 8, "qtable size");
    TORCH_CHECK(scale.scalar_type() == torch::kFloat32 && scale.is_contiguous(), "scale float32");
    DP dp{};
    dp.q = reinterpret_cast<const int8_t*>(qtab.data_ptr()); dp.s = scale.data_ptr<float>();
    if (bias.has_value()) p.bias = bias->data_ptr<float>();
    p.tau = (float)tau; p.d_out = (int)d_out;
    set_shift(p, shift_levels, shift_exp_max);
    TORCH_CHECK(teams >= 2 && teams % 2 == 0 && teams * TW <= 256 && split >= 1 && teams % split == 0, "bad teams / split");
    int vec, cpl;
    layout((int)d_out, vec, cpl);
    auto out = torch::empty({p.B, G, d_out}, z.options().dtype(torch::kFloat32));
    if (p.B == 0) return out;
    const int rpc = teams / split, nrb = (p.B + rpc - 1) / rpc;
    const int grid = (int)G * nrb, threads = (int)teams * TW;
    const size_t smem = sizeof(float) * ((size_t)rpc * p.D + (split > 1 ? teams * d_out : 0));
    auto s = at::cuda::getCurrentCUDAStream();
    const bool zb = z.scalar_type() == torch::kBFloat16;
#define LD(K) { auto k = K; set_smem(k, smem); k<<<grid, threads, smem, s>>>(p, dp, out.data_ptr<float>(), (int)split, nrb); }
#define DEP_C(ZT, BI, RO, SH) { if (cpl == 1) LD((deploy_kernel<ZT, BI, RO, SH, 1>)) else if (cpl == 2) LD((deploy_kernel<ZT, BI, RO, SH, 2>)) else LD((deploy_kernel<ZT, BI, RO, SH, 4>)) }
#define DEP_R(ZT, BI) { if (row) DEP_C(ZT, BI, true, false) else if (p.shift_on) DEP_C(ZT, BI, false, true) else DEP_C(ZT, BI, false, false) }
#define DEP_B(ZT) { if (bits == 8) DEP_R(ZT, 8) else DEP_R(ZT, 4) }
    if (zb) DEP_B(__nv_bfloat16) else DEP_B(float)
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("ladder_prep", &ladder_prep);
    m.def("ladder_fwd", &ladder_fwd);
    m.def("ladder_bwd", &ladder_bwd);
    m.def("ladder_tv_fwd", &ladder_tv_fwd);
    m.def("ladder_tv_bwd", &ladder_tv_bwd);
    m.def("ladder_deploy_fwd", &ladder_deploy_fwd);
}
