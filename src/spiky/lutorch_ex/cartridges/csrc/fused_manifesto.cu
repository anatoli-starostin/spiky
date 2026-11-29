// FusedManifestoHardLUT / FusedManifestoSoftLUT: hand-written CUDA forward + backward for the Manifesto read, both
// uncertainty functions, built the way fused_confidence.cu is (one forward and one backward kernel, nothing per-table in
// global memory).
//
// The Manifesto math (manifesto_base.py, manifesto_hard.py, manifesto_soft.py), per (b, g, t), with the table-dropout
// factor m (the [B, G, tph] mask ManifestoLUT._table_dropout_mask returns, 0 or 1/keep_prob; 1 without dropout):
//   margins u_j = z[a_j] - z[b_j] (single anchors: z[a_j]); address c = MSB-first [u_j > 0]; j* = first argmin |u_j|;
//   neighbour c' = c with bit j* flipped; the uncertainty U of mu = |u_j*|, the deciding margin's magnitude:
//     rational (temps == nullptr)          U = 0.5 / (1 + mu),                         -dU/dmu = 0.5 / (1 + mu)^2;
//     softsign (temps = [T_s, T_sel])      rho = mu / (T_s + mu), U = sigmoid(-2 rho / T_sel),
//                                          -dU/dmu = U (1-U) 2 T_s / (T_sel (T_s + mu)^2),
//                                          dU/dT_s = U (1-U) 2 mu / (T_sel (T_s + mu)^2), dU/dT_sel = U (1-U) 2 rho / T_sel^2.
//   HARD  value  m W[c];                grad W[c] += m go;                  (no table gradient for c')
//   SOFT  value  m ((1-U) W[c] + U W[c']); grad W[c] += m (1-U) go, grad W[c'] += m U go.
//   Both: d value~ / d u_j* = m (W[c] - W[c']) . go * sign(u_j*) (-dU/dmu), scattered +to a_j*, -to b_j* (single
//   anchors: +to a_j* only); softsign also d value~ / d T = m (W[c'] - W[c]) . go * dU/dT, summed over every
//   (b, g, t). For HARD this is the straight-through surrogate (the gradient of the blend whose value is replaced by
//   the hard read); for SOFT it is the exact derivative of the blend.
//
// One CTA owns one group g and `rows_per_cta` consecutive samples b of it. Per (b, g) row:
//   phase A  (thread per table)  margins from the z row in shared memory, c, j*, c', U, the read weights;
//   phase B  (stripe x chunk)    forward: the weighted read sum_t w1 W[c] (+ w2 W[c']); backward: the weight-gradient
//                                scatter and the dot products W[c] . go, W[c'] . go, VEC elements per load;
//   phase C                      forward: reduce the stripes into the output row; backward: the margin gradient of
//                                each table's j* pair into the z row (shared memory), written once, and (softsign)
//                                the two temperature gradients, summed in shared memory and added once per CTA.
// The backward recomputes the addressing from z instead of saving anything per table.
//
// Table dtype T: float32 or bfloat16 (upconverted in registers). Every reduction, the output and the weight-gradient
// buffer are float32 (the caller casts the gradient to the table dtype once).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace {

#ifndef CHUNKS_PER_LANE
#define CHUNKS_PER_LANE 2
#endif
constexpr int MAX_NAP = 16;
constexpr int HARD = 0;
constexpr int SOFT = 1;

struct Params {
    const float* z;          // [B, G, d_in], float32 input (nullptr when the input is bfloat16)
    const __nv_bfloat16* zb; // the same, bfloat16 input, upconverted when staged (nullptr when float32)
    const int16_t* anc_a;    // [G, tph, nap]
    const int16_t* anc_b;    // [G, tph, nap], nullptr in single-anchor mode
    const float* W;          // [G * tph * K, d_out], float32 table (nullptr when the table is bfloat16)
    const __nv_bfloat16* Wb; // the same, bfloat16 table (nullptr when the table is float32)
    const float* mask;       // [B, G, tph] table-dropout factor (ManifestoLUT._table_dropout_mask), nullptr = none
    const float* temps;      // softsign: [T_soft, T_select] (device); nullptr = the rational uncertainty
    int B, G, tph, nap, d_in, d_out, rows_per_cta;
};

__host__ __device__ inline size_t align16(size_t n) { return (n + 15) & ~size_t(15); }

// Shared-memory layout, identical on host (size) and device (pointers).
struct Smem {
    size_t zs, gos, gzs, w1, w2, cs, cas, cf, iab, t1, t2, gt, part, sa, sb, total;
    __host__ __device__ Smem(int tph, int nap, int d_in, int d_out, int nstripe, bool bwd, bool ss, bool soft, bool pairs) {
        size_t o = 0;
        zs = o;   o = align16(o + sizeof(float) * d_in);
        gos = o;  o = align16(o + (bwd ? sizeof(float) * d_out : 0));
        gzs = o;  o = align16(o + (bwd ? sizeof(float) * d_in : 0));
        w1 = o;   o = align16(o + sizeof(float) * tph);
        w2 = o;   o = align16(o + (soft ? sizeof(float) * tph : 0));   // HARD reads only the addressed cell: no w2
        cs = o;   o = align16(o + sizeof(int) * tph);
        cas = o;  o = align16(o + sizeof(int) * tph);
        cf = o;   o = align16(o + (bwd ? sizeof(float) * tph : 0));    // m sign(u*) (-dU/dmu): the margin-gradient coefficient
        iab = o;  o = align16(o + (bwd ? sizeof(int) * tph : 0));      // anchor coordinates of the j* pair, int16 | int16 << 16
        t1 = o;   o = align16(o + (bwd && ss ? sizeof(float) * tph : 0));    // softsign: m dU/dT_s
        t2 = o;   o = align16(o + (bwd && ss ? sizeof(float) * tph : 0));    // softsign: m dU/dT_sel
        gt = o;   o = align16(o + (bwd && ss ? sizeof(float) * 2 : 0));      // softsign: this CTA's [dT_s, dT_sel]
        part = o; o = align16(o + (bwd ? 0 : sizeof(float) * nstripe * d_out));
        sa = o;   o = align16(o + sizeof(int16_t) * tph * nap);
        sb = o;   o = align16(o + (pairs ? sizeof(int16_t) * tph * nap : 0));
        total = o;
    }
};

template <int VEC> struct VecT;
template <> struct VecT<1> { using T = float; };
template <> struct VecT<2> { using T = float2; };
template <> struct VecT<4> { using T = float4; };

template <int VEC>
__device__ inline void load_vec(const float* p, float (&v)[VEC]) {
    typename VecT<VEC>::T x = __ldg(reinterpret_cast<const typename VecT<VEC>::T*>(p));
    const float* f = reinterpret_cast<const float*>(&x);
#pragma unroll
    for (int k = 0; k < VEC; ++k) v[k] = f[k];
}

template <int VEC>
__device__ inline void load_vec(const __nv_bfloat16* p, float (&v)[VEC]) {
    static_assert(VEC == 1 || VEC == 2 || VEC == 4 || VEC == 8, "bf16 vec must be 1, 2, 4 or 8");
    if constexpr (VEC == 1) {
        v[0] = __bfloat162float(__ushort_as_bfloat16(__ldg(reinterpret_cast<const unsigned short*>(p))));
    } else {
        using Raw = std::conditional_t<VEC == 2, unsigned int, std::conditional_t<VEC == 4, uint2, uint4>>;
        const Raw x = __ldg(reinterpret_cast<const Raw*>(p));
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&x);
#pragma unroll
        for (int k = 0; k < VEC / 2; ++k) {
            const float2 f = __bfloat1622float2(h[k]);
            v[2 * k] = f.x;
            v[2 * k + 1] = f.y;
        }
    }
}

// The input row is staged once per row into float32 shared memory; a bfloat16 input is upconverted there (no float32
// copy of the input in global memory). The branch is uniform across the CTA.
__device__ inline float load_z(const Params& p, size_t i) {
    return p.zb ? __bfloat162float(p.zb[i]) : p.z[i];
}

template <typename T> __device__ inline const T* table(const Params& p);
template <> __device__ inline const float* table<float>(const Params& p) { return p.W; }
template <> __device__ inline const __nv_bfloat16* table<__nv_bfloat16>(const Params& p) { return p.Wb; }

template <int VEC>
__device__ inline void atomic_add_vec(float* dst, const float (&v)[VEC], bool vec_atomics) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (vec_atomics) {
        if constexpr (VEC == 8) {
            atomicAdd(reinterpret_cast<float4*>(dst), make_float4(v[0], v[1], v[2], v[3]));
            atomicAdd(reinterpret_cast<float4*>(dst + 4), make_float4(v[4], v[5], v[6], v[7]));
            return;
        }
        if constexpr (VEC == 4) { atomicAdd(reinterpret_cast<float4*>(dst), make_float4(v[0], v[1], v[2], v[3])); return; }
        if constexpr (VEC == 2) { atomicAdd(reinterpret_cast<float2*>(dst), make_float2(v[0], v[1])); return; }
    }
#endif
#pragma unroll
    for (int k = 0; k < VEC; ++k) atomicAdd(dst + k, v[k]);
}

// Phase A, shared by forward and backward: one table's address, neighbour and read weights. When cf != nullptr
// (backward) also the margin-gradient coefficient, the anchor coordinates of the j* pair and (softsign) the two
// temperature-gradient coefficients.
template <int MODE, bool SS>
__device__ inline void address_table(const Params& p, int g, int b, int t, const float* zs, const int16_t* sa,
                                     const int16_t* sb, int* cs, int* cas, float* w1, float* w2,
                                     float* cf, int* iab, float* t1, float* t2) {
    const int nap = p.nap;
    float mstar = INFINITY, ustar = 0.f;
    int c = 0, jstar = 0;
#pragma unroll
    for (int j = 0; j < MAX_NAP; ++j) {
        if (j < nap) {
            const int i = t * nap + j;
            const float u = zs[sa[i]] - (sb ? zs[sb[i]] : 0.f);
            c |= int(u > 0.f) << (nap - 1 - j);
            const float m = fabsf(u);
            if (m < mstar) { mstar = m; ustar = u; jstar = j; }   // first minimum, as torch.min
        }
    }
    const float mk = p.mask ? p.mask[((size_t)b * p.G + g) * p.tph + t] : 1.f;
    const int base = (g * p.tph + t) << nap;
    cs[t] = base + c;
    cas[t] = base + (c ^ (1 << (nap - 1 - jstar)));
    float U, ndU;                                          // the uncertainty and -dU/dmu (see the header)
    float ts = 0.f, tl = 1.f, den = 1.f, rho = 0.f, s = 0.f;
    if constexpr (SS) {
        ts = p.temps[0];
        tl = p.temps[1];
        den = ts + mstar;
        rho = mstar / den;
        U = 1.f / (1.f + expf(2.f * rho / tl));            // sigmoid(-2 rho / T_sel)
        s = U * (1.f - U);
        ndU = s * 2.f * ts / (tl * den * den);
    } else {
        const float q = 1.f + mstar;
        U = 0.5f / q;
        ndU = 0.5f / (q * q);
    }
    if constexpr (MODE == SOFT) {
        w1[t] = mk * (1.f - U);
        w2[t] = mk * U;
    } else {
        w1[t] = mk;
    }
    if (cf) {
        const float sgn = float((ustar > 0.f) - (ustar < 0.f));   // d|u|/du = sign(u), 0 at 0
        if constexpr (SS) cf[t] = mk * sgn * ndU;
        else { const float q = 1.f + mstar; cf[t] = mk * 0.5f * sgn / (q * q); }   // the rational order, unchanged
        const int i = t * nap + jstar;
        iab[t] = (int(uint16_t(sa[i]))) | (int(sb ? sb[i] : int16_t(-1)) << 16);
        if constexpr (SS) {
            t1[t] = mk * s * 2.f * mstar / (tl * den * den);
            t2[t] = mk * s * 2.f * rho / (tl * tl);
        }
    }
}

template <int MODE, int VEC, typename T, bool SS>
__device__ __forceinline__ void manifesto_fwd_body(const Params& p, float* __restrict__ out,
                                                   __nv_bfloat16* __restrict__ outb) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int nchunk = p.d_out / VEC;
    const int nstripe = blockDim.x / nchunk;
    const Smem L(p.tph, p.nap, p.d_in, p.d_out, nstripe, false, SS, MODE == SOFT, p.anc_b != nullptr);
    float* zs = reinterpret_cast<float*>(smem_raw + L.zs);
    float* w1 = reinterpret_cast<float*>(smem_raw + L.w1);
    float* w2 = reinterpret_cast<float*>(smem_raw + L.w2);
    int* cs = reinterpret_cast<int*>(smem_raw + L.cs);
    int* cas = reinterpret_cast<int*>(smem_raw + L.cas);
    float* part = reinterpret_cast<float*>(smem_raw + L.part);
    int16_t* sa = reinterpret_cast<int16_t*>(smem_raw + L.sa);
    int16_t* sb = p.anc_b ? reinterpret_cast<int16_t*>(smem_raw + L.sb) : nullptr;

    const int tid = threadIdx.x, bd = blockDim.x;
    const int g = blockIdx.x % p.G;
    const int b0 = static_cast<int>((static_cast<int64_t>(blockIdx.x) / p.G) * p.rows_per_cta);
    const int an = p.tph * p.nap;
    for (int i = tid; i < an; i += bd) {                 // this group's anchors, once per CTA
        sa[i] = p.anc_a[(size_t)g * an + i];
        if (sb) sb[i] = p.anc_b[(size_t)g * an + i];
    }
    const int stripe = tid / nchunk, chunk = tid % nchunk;

    for (int r = 0; r < p.rows_per_cta; ++r) {
        const int b = b0 + r;
        if (b >= p.B) break;                              // uniform across the CTA
        const size_t row = (size_t)b * p.G + g;
        for (int i = tid; i < p.d_in; i += bd) zs[i] = load_z(p, row * p.d_in + i);
        __syncthreads();
        for (int t = tid; t < p.tph; t += bd)
            address_table<MODE, SS>(p, g, b, t, zs, sa, sb, cs, cas, w1, w2, nullptr, nullptr, nullptr, nullptr);
        __syncthreads();
        if (stripe < nstripe) {
            float acc[VEC] = {};
            for (int t = stripe; t < p.tph; t += nstripe) {
                float v[VEC];
                const float a = w1[t];
                if (MODE == SOFT || a != 0.f) {          // a dropped table (m = 0) reads nothing in hard mode
                    load_vec<VEC>(table<T>(p) + (size_t)cs[t] * p.d_out + chunk * VEC, v);
#pragma unroll
                    for (int k = 0; k < VEC; ++k) acc[k] = fmaf(a, v[k], acc[k]);
                }
                if constexpr (MODE == SOFT) {
                    load_vec<VEC>(table<T>(p) + (size_t)cas[t] * p.d_out + chunk * VEC, v);
                    const float a2 = w2[t];
#pragma unroll
                    for (int k = 0; k < VEC; ++k) acc[k] = fmaf(a2, v[k], acc[k]);
                }
            }
#pragma unroll
            for (int k = 0; k < VEC; ++k) part[stripe * p.d_out + chunk * VEC + k] = acc[k];
        }
        __syncthreads();
        for (int i = tid; i < p.d_out; i += bd) {
            float y = 0.f;
            for (int s = 0; s < nstripe; ++s) y += part[s * p.d_out + i];
            if (outb) outb[row * p.d_out + i] = __float2bfloat16(y);   // bfloat16-output mode: one RNE rounding
            else out[row * p.d_out + i] = y;
        }
        __syncthreads();                                  // part / zs reused by the next row
    }
}

template <int MODE, int VEC, typename T, bool SS>
__device__ __forceinline__ void manifesto_bwd_body(const Params& p, const float* __restrict__ go,
                                                   float* __restrict__ gW, float* __restrict__ gz,
                                                   __nv_bfloat16* __restrict__ gzb, float* __restrict__ gtemps,
                                                   bool vec_atomics) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int nchunk = p.d_out / VEC;
    // Lanes per table row: a power of two, <= 32, such that each lane covers at most CHUNKS_PER_LANE of the row's nchunk
    // vector chunks (4 lanes x 3 chunks for d_out = 48 at VEC 4). Few lanes per row keep the per-table instruction
    // count (the loop is issue-bound: a warp's lanes that do not own a chunk still issue) low, and 4 lanes x 16 B are
    // still a 64 B contiguous run per request for the scatters.
    int lpt = 1;
    while (lpt * CHUNKS_PER_LANE < nchunk && lpt < 32) lpt <<= 1;
    const int nstripe = blockDim.x / lpt;                 // table groups in flight
    const int niter = (p.tph + nstripe - 1) / nstripe;
    const Smem L(p.tph, p.nap, p.d_in, p.d_out, nstripe, true, SS, MODE == SOFT, p.anc_b != nullptr);
    float* zs = reinterpret_cast<float*>(smem_raw + L.zs);
    float* gos = reinterpret_cast<float*>(smem_raw + L.gos);
    float* gzs = reinterpret_cast<float*>(smem_raw + L.gzs);
    float* w1 = reinterpret_cast<float*>(smem_raw + L.w1);
    float* w2 = reinterpret_cast<float*>(smem_raw + L.w2);
    int* cs = reinterpret_cast<int*>(smem_raw + L.cs);
    int* cas = reinterpret_cast<int*>(smem_raw + L.cas);
    float* cf = reinterpret_cast<float*>(smem_raw + L.cf);
    int* iab = reinterpret_cast<int*>(smem_raw + L.iab);
    float* t1 = reinterpret_cast<float*>(smem_raw + L.t1);
    float* t2 = reinterpret_cast<float*>(smem_raw + L.t2);
    float* gt = reinterpret_cast<float*>(smem_raw + L.gt);
    int16_t* sa = reinterpret_cast<int16_t*>(smem_raw + L.sa);
    int16_t* sb = p.anc_b ? reinterpret_cast<int16_t*>(smem_raw + L.sb) : nullptr;

    const int tid = threadIdx.x, bd = blockDim.x;
    // Group-major CTA order, unconditionally (the forward kernels keep g = blockIdx.x % G). This backward is
    // dominated by its gradient atomics: walking the groups put every group's gradient slice in flight at once,
    // and on the H100 the atomic targets were evicted from L2 and written back again and again (75-604 M L2
    // atomic sectors at 14.8 sectors / request, 1-8 GB of DRAM writes for a 50 MB gradient). With one group's
    // CTAs consecutive, the CTAs in flight work on ~1-2 groups' ~3 MiB slices, which stay in L2. Measured faster
    // on both the H100 and the RTX 5090, so it is not a knob.
    const int64_t cta = static_cast<int64_t>(blockIdx.x);
    const int64_t nb = (p.B + p.rows_per_cta - 1) / p.rows_per_cta;          // CTAs per group
    const int g = static_cast<int>(cta / nb);
    const int b0 = static_cast<int>((cta % nb) * p.rows_per_cta);
    const int an = p.tph * p.nap;
    for (int i = tid; i < an; i += bd) {
        sa[i] = p.anc_a[(size_t)g * an + i];
        if (sb) sb[i] = p.anc_b[(size_t)g * an + i];
    }
    if constexpr (SS) {
        if (tid < 2) gt[tid] = 0.f;                       // ordered before first use by the row loop's barriers
    }
    const int stripe = tid / lpt, lane = tid % lpt;
    float gt0 = 0.f, gt1 = 0.f;                           // softsign: this thread's temperature-gradient partial sums

    for (int r = 0; r < p.rows_per_cta; ++r) {
        const int b = b0 + r;
        if (b >= p.B) break;
        const size_t row = (size_t)b * p.G + g;
        for (int i = tid; i < p.d_in; i += bd) { zs[i] = load_z(p, row * p.d_in + i); gzs[i] = 0.f; }
        for (int i = tid; i < p.d_out; i += bd) gos[i] = go[row * p.d_out + i];
        __syncthreads();
        for (int t = tid; t < p.tph; t += bd) {
            address_table<MODE, SS>(p, g, b, t, zs, sa, sb, cs, cas, w1, w2, cf, iab, t1, t2);
        }
        __syncthreads();
        // Phase B: weight-gradient scatter and the dot products W[c] . go, W[c'] . go (both modes need both: the
        // margin gradient is (W[c] - W[c']) . go). `lpt` consecutive lanes (a power of two, a divisor of the warp,
        // >= the chunks of one row; 16 for d_out = 48 at VEC 4) cover one table row; the dots are summed over them
        // by warp shuffles (no shared-memory atomics) and the group's first lane turns them straight into the
        // margin gradient of the table's j* pair (shared-memory atomics into gzs) and the temperature gradients.
        // A dropped table (m = 0) contributes nothing and skips its memory traffic; the loop trip count is the same
        // for every lane (the shuffles need the whole warp).
        {
            // U tables per lane group in flight: their row loads are issued together before any of the scatters (a
            // scatter may alias the table as far as the compiler knows, so it would not hoist the next table's loads
            // above it; one dependent global load per table was the loop's latency).
            constexpr int U = 4;
            for (int it0 = 0; it0 < niter; it0 += U) {
                float wtv[U], wt2v[U], cfv[U], dot[U], dot2[U];
                int tv[U], b1[U], b2[U];
                bool act[U];
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    const int it = it0 + u;
                    const int t = stripe + it * nstripe;
                    const bool valid = it < niter && t < p.tph;
                    tv[u] = valid ? t : -1;
                    wtv[u] = 0.f; cfv[u] = 0.f; wt2v[u] = 0.f; dot[u] = 0.f; dot2[u] = 0.f; b1[u] = 0; b2[u] = 0;
                    if (valid) {
                        wtv[u] = w1[t]; cfv[u] = cf[t];
                        if constexpr (MODE == SOFT) wt2v[u] = w2[t];
                        b1[u] = cs[t] * p.d_out; b2[u] = cas[t] * p.d_out;
                    }
                    act[u] = valid && (cfv[u] != 0.f || wtv[u] != 0.f);   // dropped (or no gradient at all): no traffic
                }
                for (int ch = lane; ch < nchunk; ch += lpt) {
                    float gv[VEC], v1[U][VEC], v2[U][VEC];
#pragma unroll
                    for (int k = 0; k < VEC; ++k) gv[k] = gos[ch * VEC + k];
#pragma unroll
                    for (int u = 0; u < U; ++u) {
                        if (act[u]) {
                            load_vec<VEC>(table<T>(p) + (size_t)b1[u] + ch * VEC, v1[u]);
                            load_vec<VEC>(table<T>(p) + (size_t)b2[u] + ch * VEC, v2[u]);
                        }
                    }
#pragma unroll
                    for (int u = 0; u < U; ++u) {
                        if (act[u]) {
                            float d[VEC];
#pragma unroll
                            for (int k = 0; k < VEC; ++k) { dot[u] = fmaf(v1[u][k], gv[k], dot[u]); d[k] = wtv[u] * gv[k]; }
                            if (wtv[u] != 0.f) atomic_add_vec<VEC>(gW + (size_t)b1[u] + ch * VEC, d, vec_atomics);
#pragma unroll
                            for (int k = 0; k < VEC; ++k) dot2[u] = fmaf(v2[u][k], gv[k], dot2[u]);
                            if constexpr (MODE == SOFT) {
#pragma unroll
                                for (int k = 0; k < VEC; ++k) d[k] = wt2v[u] * gv[k];
                                if (wt2v[u] != 0.f) atomic_add_vec<VEC>(gW + (size_t)b2[u] + ch * VEC, d, vec_atomics);
                            }
                        }
                    }
                }
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    for (int o = lpt >> 1; o > 0; o >>= 1) {
                        dot[u] += __shfl_xor_sync(0xffffffffu, dot[u], o);
                        dot2[u] += __shfl_xor_sync(0xffffffffu, dot2[u], o);
                    }
                    if (tv[u] >= 0 && lane == 0) {
                        const int t = tv[u];
                        const float gu = cfv[u] * (dot[u] - dot2[u]);
                        if (gu != 0.f) {
                            const int ab = iab[t];
                            atomicAdd(&gzs[ab & 0xffff], gu);
                            if (ab >= 0) atomicAdd(&gzs[ab >> 16], -gu);    // ib = -1 (single anchors): high half negative
                        }
                        if constexpr (SS) {
                            const float dv = dot2[u] - dot[u];              // (W[c'] - W[c]) . go
                            gt0 += t1[t] * dv;
                            gt1 += t2[t] * dv;
                        }
                    }
                }
            }
        }
        __syncthreads();
        for (int i = tid; i < p.d_in; i += bd) {           // bfloat16 input: grad z stored as bfloat16 (one RNE)
            if (gzb) gzb[row * p.d_in + i] = __float2bfloat16(gzs[i]);
            else gz[row * p.d_in + i] = gzs[i];
        }
        __syncthreads();
    }
    if constexpr (SS) {
        atomicAdd(&gt[0], gt0);                           // per-thread partials -> this CTA's sum (shared memory)
        atomicAdd(&gt[1], gt1);
        __syncthreads();
        if (tid < 2) atomicAdd(&gtemps[tid], gt[tid]);    // one global atomic each per CTA
    }
}

// The kernels: the rational ones as before; the soft-sign ones with __launch_bounds__(1024), because their extra
// per-table work needs more registers and a d_out that takes a 1024-thread CTA must still fit the register file.
template <int MODE, int VEC, typename T>
__global__ void manifesto_fwd_kernel(Params p, float* __restrict__ out, __nv_bfloat16* __restrict__ outb) {
    manifesto_fwd_body<MODE, VEC, T, false>(p, out, outb);
}
template <int MODE, int VEC, typename T>
__global__ void __launch_bounds__(1024) manifesto_fwd_kernel_ss(Params p, float* __restrict__ out,
                                                                __nv_bfloat16* __restrict__ outb) {
    manifesto_fwd_body<MODE, VEC, T, true>(p, out, outb);
}
template <int MODE, int VEC, typename T>
__global__ void manifesto_bwd_kernel(Params p, const float* __restrict__ go, float* __restrict__ gW,
                                     float* __restrict__ gz, __nv_bfloat16* __restrict__ gzb, float* __restrict__ gtemps,
                                     bool vec_atomics) {
    manifesto_bwd_body<MODE, VEC, T, false>(p, go, gW, gz, gzb, gtemps, vec_atomics);
}
template <int MODE, int VEC, typename T>
__global__ void __launch_bounds__(1024) manifesto_bwd_kernel_ss(Params p, const float* __restrict__ go,
                                                                float* __restrict__ gW, float* __restrict__ gz,
                                                                __nv_bfloat16* __restrict__ gzb,
                                                                float* __restrict__ gtemps, bool vec_atomics) {
    manifesto_bwd_body<MODE, VEC, T, true>(p, go, gW, gz, gzb, gtemps, vec_atomics);
}

Params make_params(const torch::Tensor& z, const torch::Tensor& anc_a, const c10::optional<torch::Tensor>& anc_b,
                   const torch::Tensor& W, const c10::optional<torch::Tensor>& mask,
                   const c10::optional<torch::Tensor>& temps, int nap, int rows_per_cta) {
    TORCH_CHECK(z.is_cuda() && (z.scalar_type() == torch::kFloat32 || z.scalar_type() == torch::kBFloat16) && z.is_contiguous()
                && z.dim() == 3, "z: contiguous fp32 or bf16 CUDA [B, G, d_in]");
    TORCH_CHECK((W.scalar_type() == torch::kFloat32 || W.scalar_type() == torch::kBFloat16) && W.is_contiguous() && W.dim() == 2,
                "W: contiguous fp32 or bf16 [rows, d_out]");
    TORCH_CHECK(anc_a.scalar_type() == torch::kInt16 && anc_a.is_contiguous() && anc_a.dim() == 3, "anchors: contiguous int16 [G, tph, nap]");
    if (anc_b.has_value())
        TORCH_CHECK(anc_b->scalar_type() == torch::kInt16 && anc_b->is_contiguous() && anc_b->sizes() == anc_a.sizes(),
                    "anchor_b: contiguous int16, same shape as anchor_a");
    TORCH_CHECK(nap >= 1 && nap <= MAX_NAP, "nap must be in [1, 16]");
    TORCH_CHECK(rows_per_cta >= 1, "rows_per_cta must be >= 1");
    Params p{};
    const bool zbf16 = z.scalar_type() == torch::kBFloat16;
    p.z = zbf16 ? nullptr : z.data_ptr<float>();
    p.zb = zbf16 ? reinterpret_cast<const __nv_bfloat16*>(z.data_ptr()) : nullptr;
    p.anc_a = anc_a.data_ptr<int16_t>();
    p.anc_b = anc_b.has_value() ? anc_b->data_ptr<int16_t>() : nullptr;
    const bool bf16 = W.scalar_type() == torch::kBFloat16;
    p.W = bf16 ? nullptr : W.data_ptr<float>();
    p.Wb = bf16 ? reinterpret_cast<const __nv_bfloat16*>(W.data_ptr()) : nullptr;
    if (mask.has_value())
        TORCH_CHECK(mask->scalar_type() == torch::kFloat32 && mask->is_contiguous() && mask->numel() == z.size(0) * z.size(1) * anc_a.size(1),
                    "mask: contiguous fp32 [B, G, tph]");
    p.mask = mask.has_value() ? mask->data_ptr<float>() : nullptr;
    if (temps.has_value())
        TORCH_CHECK(temps->is_cuda() && temps->scalar_type() == torch::kFloat32 && temps->is_contiguous()
                    && temps->numel() == 2, "temps: contiguous fp32 CUDA [T_soft, T_select]");
    p.temps = temps.has_value() ? temps->data_ptr<float>() : nullptr;
    p.B = z.size(0); p.G = z.size(1); p.d_in = z.size(2);
    p.tph = anc_a.size(1); p.nap = nap; p.d_out = W.size(1);
    p.rows_per_cta = rows_per_cta;
    TORCH_CHECK(anc_a.size(0) == p.G && anc_a.size(2) == nap, "anchor shape mismatch");
    TORCH_CHECK(W.size(0) == (int64_t)p.G * p.tph << nap, "W rows != G * tph * 2**nap");
    TORCH_CHECK(((int64_t)p.G * p.tph << nap) <= INT32_MAX, "flat cell index must fit int32");
    return p;
}

void check_launch(int threads, int vec, int d_out, bool bf16) {
    TORCH_CHECK(vec == 1 || vec == 2 || vec == 4 || (bf16 && vec == 8),
                bf16 ? "vec must be 1, 2, 4 or 8 for a bf16 table" : "vec must be 1, 2 or 4 for an fp32 table");
    TORCH_CHECK(d_out % vec == 0, "d_out must be divisible by vec");
    TORCH_CHECK(threads % 32 == 0 && threads >= 32 && threads <= 1024, "threads must be a multiple of 32 in [32, 1024]");
    TORCH_CHECK(threads >= d_out / vec, "threads must be >= d_out / vec (one stripe at least)");
}

#define DISPATCH_MODE_VEC(MODE, VEC, ...)                                                       \
    [&] {                                                                                       \
        if (MODE == HARD && VEC == 4) { constexpr int kM = HARD, kV = 4; __VA_ARGS__(); }       \
        else if (MODE == HARD && VEC == 2) { constexpr int kM = HARD, kV = 2; __VA_ARGS__(); }  \
        else if (MODE == HARD && VEC == 1) { constexpr int kM = HARD, kV = 1; __VA_ARGS__(); }  \
        else if (MODE == HARD && VEC == 8) { constexpr int kM = HARD, kV = 8; __VA_ARGS__(); }  \
        else if (MODE == SOFT && VEC == 4) { constexpr int kM = SOFT, kV = 4; __VA_ARGS__(); }  \
        else if (MODE == SOFT && VEC == 2) { constexpr int kM = SOFT, kV = 2; __VA_ARGS__(); }  \
        else if (MODE == SOFT && VEC == 1) { constexpr int kM = SOFT, kV = 1; __VA_ARGS__(); }  \
        else if (MODE == SOFT && VEC == 8) { constexpr int kM = SOFT, kV = 8; __VA_ARGS__(); }  \
        else TORCH_CHECK(false, "mode must be 0 (hard) or 1 (soft)");                           \
    }()

template <typename Fn>
void dispatch_table(const torch::Tensor& W, Fn&& fn) {
    if (W.scalar_type() == torch::kBFloat16) fn(__nv_bfloat16{});
    else fn(float{});
}

}  // namespace

torch::Tensor manifesto_fwd(torch::Tensor z, torch::Tensor anc_a, c10::optional<torch::Tensor> anc_b,
                            torch::Tensor W, c10::optional<torch::Tensor> mask, c10::optional<torch::Tensor> temps,
                            int64_t nap, int64_t mode,
                            int64_t threads, int64_t rows_per_cta, int64_t vec, bool out_bf16) {
    const c10::cuda::CUDAGuard guard(z.device());
    Params p = make_params(z, anc_a, anc_b, W, mask, temps, nap, rows_per_cta);
    check_launch(threads, vec, p.d_out, W.scalar_type() == torch::kBFloat16);
    // float32 output, or bfloat16 when the caller asks (only for a bfloat16 input whose groups map 1:1 onto output
    // heads).
    TORCH_CHECK(!out_bf16 || z.scalar_type() == torch::kBFloat16, "out_bf16 needs a bf16 input");
    auto out = torch::empty({p.B, p.G, p.d_out}, z.options().dtype(out_bf16 ? torch::kBFloat16 : torch::kFloat32));
    if (p.B == 0) return out;
    const int nstripe = threads / (p.d_out / vec);
    const bool ss = p.temps != nullptr;
    const Smem L(p.tph, p.nap, p.d_in, p.d_out, nstripe, false, ss, mode == SOFT, p.anc_b != nullptr);
    const int64_t grid = (int64_t)p.G * ((p.B + rows_per_cta - 1) / rows_per_cta);
    TORCH_CHECK(grid <= INT32_MAX, "grid too large");
    auto stream = at::cuda::getCurrentCUDAStream();
    dispatch_table(W, [&](auto tag) {
        using T = decltype(tag);
        DISPATCH_MODE_VEC(mode, vec, [&] {
            if constexpr (kV == 8 && std::is_same_v<T, float>) {
                TORCH_CHECK(false, "vec 8 is bf16-only");
            } else {
                auto k = ss ? manifesto_fwd_kernel_ss<kM, kV, T> : manifesto_fwd_kernel<kM, kV, T>;
                if (L.total > 48 * 1024) C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L.total));
                k<<<(unsigned)grid, threads, L.total, stream>>>(
                    p, out_bf16 ? nullptr : out.data_ptr<float>(),
                    out_bf16 ? reinterpret_cast<__nv_bfloat16*>(out.data_ptr()) : nullptr);
            }
        });
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> manifesto_bwd(torch::Tensor go, torch::Tensor z, torch::Tensor anc_a,
                                         c10::optional<torch::Tensor> anc_b, torch::Tensor W,
                                         c10::optional<torch::Tensor> mask, c10::optional<torch::Tensor> temps,
                                         int64_t nap, int64_t mode,
                                         int64_t threads, int64_t rows_per_cta, int64_t vec, bool vec_atomics) {
    const c10::cuda::CUDAGuard guard(z.device());
    Params p = make_params(z, anc_a, anc_b, W, mask, temps, nap, rows_per_cta);
    check_launch(threads, vec, p.d_out, W.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(go.is_contiguous() && go.scalar_type() == torch::kFloat32 && go.size(0) == p.B && go.size(1) == p.G
                && go.size(2) == p.d_out, "go: contiguous fp32 [B, G, d_out]");
    auto gW = torch::zeros(W.sizes(), W.options().dtype(torch::kFloat32));
    const bool zbf16 = z.scalar_type() == torch::kBFloat16;   // grad z in the input dtype (one rounding in-kernel)
    auto gz = torch::empty(z.sizes(), z.options().dtype(zbf16 ? torch::kBFloat16 : torch::kFloat32));
    auto gtemps = torch::zeros({2}, z.options().dtype(torch::kFloat32));    // softsign [dT_soft, dT_select]; 0 otherwise
    if (p.B == 0) return {gW, gz, gtemps};
    const int nstripe = threads / (p.d_out / vec);
    const bool ss = p.temps != nullptr;
    const Smem L(p.tph, p.nap, p.d_in, p.d_out, nstripe, true, ss, mode == SOFT, p.anc_b != nullptr);
    const int64_t grid = (int64_t)p.G * ((p.B + rows_per_cta - 1) / rows_per_cta);
    TORCH_CHECK(grid <= INT32_MAX, "grid too large");
    auto stream = at::cuda::getCurrentCUDAStream();
    dispatch_table(W, [&](auto tag) {
        using T = decltype(tag);
        DISPATCH_MODE_VEC(mode, vec, [&] {
            if constexpr (kV == 8 && std::is_same_v<T, float>) {
                TORCH_CHECK(false, "vec 8 is bf16-only");
            } else {
                auto k = ss ? manifesto_bwd_kernel_ss<kM, kV, T> : manifesto_bwd_kernel<kM, kV, T>;
                if (L.total > 48 * 1024) C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L.total));
                // The rational backward's register use (table batching) can cap its CTA below 1024 threads: the lane
                // groups do not depend on the CTA size, so a larger request is clamped to what the kernel can launch.
                cudaFuncAttributes fa;
                C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, k));
                const int bthreads = std::min<int>(threads, fa.maxThreadsPerBlock & ~31);
                k<<<(unsigned)grid, bthreads, L.total, stream>>>(p, go.data_ptr<float>(), gW.data_ptr<float>(),
                                                                 zbf16 ? nullptr : gz.data_ptr<float>(),
                                                                 zbf16 ? reinterpret_cast<__nv_bfloat16*>(gz.data_ptr()) : nullptr,
                                                                 gtemps.data_ptr<float>(), vec_atomics);
            }
        });
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {gW, gz, gtemps};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("manifesto_fwd", &manifesto_fwd, "Manifesto (hard / soft) fused forward (CUDA)");
    m.def("manifesto_bwd", &manifesto_bwd, "Manifesto (hard / soft) fused backward (CUDA)");
}
