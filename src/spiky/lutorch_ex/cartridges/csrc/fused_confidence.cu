// FusedConfidenceLUT: hand-written CUDA forward + backward for the ConfidenceLUT read (read_top_n 1 and 2).
//
// One CTA owns one group g and `rows_per_cta` consecutive samples b of it. Per (b, g) row the CTA
//   phase A  (thread per table)   margins u_j from the z row in shared memory, the MSB-first address c, the
//                                 least-confident bit j*, the confidence score s and (n = 2) the blend weight v;
//   phase B  (stripe x chunk)     the score-weighted read sum_t w_t W[c_t] (forward), or the weight-gradient
//                                 scatter + the per-table dot products W[c_t] . go (backward), VEC floats per load;
//   phase C                       forward: reduce the stripes into the output row; backward: the score / blend
//                                 gradients scattered into the z row (shared memory) and the scalar gradients.
// Nothing per-table goes through global memory: the address, score, mask and margins live in registers / shared
// memory, and the backward recomputes them from z instead of saving them.
//
// Score options (compile-time template parameters MF / NM / GT, see "Score options" below): the margin function m, the
// normalisation D of the margin sum and the gate. The extension is built once per option triple (the Python side picks
// the module; CONF_MF / CONF_NM / CONF_GT are -D macros that default to the default score), so the default module
// instantiates exactly the kernels it always did.
//
// Launch knobs (host side, see _fused_confidence_cuda.py): threads per CTA (forward and backward separately), rows per
// CTA, vector width VEC (1, 2, 4; 8 for bfloat16) and whether the weight-gradient scatter uses vector atomics (sm_90+).
//
// Table dtype T: float32 or bfloat16. A bfloat16 table is loaded and upconverted to float32 in registers; every
// reduction and the weight-gradient buffer stay float32 (a bfloat16 atomic scatter would lose small contributions to
// rounding, and the loss grows with the number of tokens hitting a row).
//
// Input z: float32 or bfloat16. A bfloat16 z is upconverted while its row is staged into float32 shared memory (no
// float32 copy of the input in global memory). The forward output is float32, or bfloat16 when the caller asks
// (out_bf16: one RNE rounding at the store, after the float32 reduction); grad z is stored in z's dtype (one rounding,
// in-kernel).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

// ---- Score options ---------------------------------------------------------------------------------------------
//   s = A * G,  A = (sum_j m(u_j)) / D,  G = exp(gamma * sum_{j in S} logsigmoid(beta |u_j|))  (1 without the gate)
// MF: margin function m (applied to the SIGNED u); NM: D = 1 / max(#{m>0}, 1) / nap; GT: no gate, sigmoid gate over all
// probes, sigmoid gate over the probes with m(u_j) > 0 only.
enum MarginFn { MF_ABS = 0, MF_RELU = 1, MF_RELU2 = 2, MF_SILU = 3, MF_GELU = 4, MF_SQUARE = 5 };
enum MarginNorm { NM_NONE = 0, NM_POPCOUNT = 1, NM_NAP = 2 };
enum ScoreGate { GT_NONE = 0, GT_ALL = 1, GT_POS = 2 };
#ifndef CONF_MF
#define CONF_MF 0
#endif
#ifndef CONF_NM
#define CONF_NM 0
#endif
#ifndef CONF_GT
#define CONF_GT 1
#endif

namespace {

constexpr int MAX_NAP = 16;

// m(u) and m'(u) (m'(0) = 0 for abs and relu, sgn(0) = 0).
template <int MF> __device__ inline float margin_fn(float u, float a) {   // a = |u|
    if constexpr (MF == MF_ABS) return a;
    else if constexpr (MF == MF_RELU) return fmaxf(u, 0.f);
    else if constexpr (MF == MF_RELU2) { const float r = fmaxf(u, 0.f); return r * r; }
    else if constexpr (MF == MF_SILU) return u / (1.f + expf(-u));
    else if constexpr (MF == MF_SQUARE) return u * u;
    else return 0.5f * u * (1.f + erff(u * 0.70710678118654752f));            // exact (erf) GELU
}
template <int MF> __device__ inline float margin_grad(float u) {
    if constexpr (MF == MF_ABS) return float((u > 0.f) - (u < 0.f));
    else if constexpr (MF == MF_RELU) return u > 0.f ? 1.f : 0.f;
    else if constexpr (MF == MF_RELU2) return 2.f * fmaxf(u, 0.f);
    else if constexpr (MF == MF_SILU) { const float sg = 1.f / (1.f + expf(-u)); return sg * (1.f + u * (1.f - sg)); }
    else if constexpr (MF == MF_SQUARE) return 2.f * u;
    else {
        const float cdf = 0.5f * (1.f + erff(u * 0.70710678118654752f));
        return cdf + u * 0.39894228040143268f * expf(-0.5f * u * u);       // Phi(u) + u phi(u)
    }
}

struct Params {
    const float* z;          // [B, G, d_in], float32 input (nullptr when bfloat16)
    const __nv_bfloat16* zb; // the same, bfloat16 input, upconverted when staged (nullptr when float32)
    const int16_t* anc_a;    // [G, tph, nap]
    const int16_t* anc_b;    // [G, tph, nap], nullptr in single-anchor mode
    const float* W;          // [G * tph * K, d_out], float32 table (nullptr when the table is bfloat16)
    const __nv_bfloat16* Wb; // the same, bfloat16 table (nullptr when the table is float32)
    const uint8_t* keep;     // [B, G, tph] table-dropout keep flags, nullptr = no dropout
    const float* log_beta;   // 0-dim device scalars (read in-kernel: no host sync)
    const float* log_gamma;
    const float* log_tau;    // read only when N == 2
    float keep_scale;        // 1 / keep_prob
    int B, G, tph, nap, d_in, d_out, rows_per_cta;
};

__host__ __device__ inline size_t align16(size_t n) { return (n + 15) & ~size_t(15); }

// Shared-memory layout, identical on host (size) and device (pointers).
struct Smem {
    size_t zs, gos, gzs, w1, w2, cs, cas, rc, ra, us, part, sa, sb, total;
    __host__ __device__ Smem(int tph, int nap, int d_in, int d_out, int nstripe, bool bwd) {
        size_t o = 0;
        zs = o;   o = align16(o + sizeof(float) * d_in);
        gos = o;  o = align16(o + (bwd ? sizeof(float) * d_out : 0));
        gzs = o;  o = align16(o + (bwd ? sizeof(float) * d_in : 0));
        w1 = o;   o = align16(o + sizeof(float) * tph);
        w2 = o;   o = align16(o + sizeof(float) * tph);
        cs = o;   o = align16(o + sizeof(int) * tph);
        cas = o;  o = align16(o + sizeof(int) * tph);
        rc = o;   o = align16(o + (bwd ? sizeof(float) * tph : 0));
        ra = o;   o = align16(o + (bwd ? sizeof(float) * tph : 0));
        us = o;   o = align16(o + (bwd ? sizeof(float) * tph * nap : 0));
        part = o; o = align16(o + (bwd ? 0 : sizeof(float) * nstripe * d_out));
        sa = o;   o = align16(o + sizeof(int16_t) * tph * nap);
        sb = o;   o = align16(o + sizeof(int16_t) * tph * nap);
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

// bfloat16 table: one 2/4/8/16-byte read-only load of VEC elements, upconverted to float32 in registers.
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

// The input row is staged once per row into float32 shared memory; a bfloat16 input is upconverted there (exact). The
// branch is uniform across the CTA.
__device__ inline float load_z(const Params& p, size_t i) {
    return p.zb ? __bfloat162float(p.zb[i]) : p.z[i];
}

template <typename T> __device__ inline const T* table(const Params& p);
template <> __device__ inline const float* table<float>(const Params& p) { return p.W; }
template <> __device__ inline const __nv_bfloat16* table<__nv_bfloat16>(const Params& p) { return p.Wb; }

// log(sigmoid(x)), the same formula Inductor emits: min(0, x) - log1p(exp(-|x|)).
__device__ inline float log_sigmoid(float x) { return fminf(0.f, x) - log1pf(expf(-fabsf(x))); }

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

// The per-table reductions shared by the forward and the backward: M = sum_j m(u_j), the popcount k of the probes with
// m > 0 (only counted when needed), L = the gate's sum of logsigmoid(beta |u_j|) over the gate's probes, the least
// confident probe (first minimum of |u|), and the address bits. `us` (if given) stores the margins.
template <int MF, int NM, int GT>
struct TableAcc {
    float M = 0.f, L = 0.f, mstar = INFINITY, sig_m = 0.f;
    int c = 0, jstar = 0, k = 0;
};

template <int MF, int NM, int GT, bool BWD>
__device__ inline TableAcc<MF, NM, GT> reduce_table(int nap, int t, const float* zs, const int16_t* sa, const int16_t* sb,
                                                    float beta, float* us) {
    TableAcc<MF, NM, GT> r;
#pragma unroll
    for (int j = 0; j < MAX_NAP; ++j) {
        if (j < nap) {
            const int i = t * nap + j;
            const float u = us && BWD ? us[i] : zs[sa[i]] - (sb ? zs[sb[i]] : 0.f);
            if (us && !BWD) us[i] = u;
            r.c |= int(u > 0.f) << (nap - 1 - j);
            const float a = fabsf(u);
            const float mj = margin_fn<MF>(u, a);
            const float ga = MF == MF_SQUARE ? mj : a;      // the gate sees |u_j|, except for square: it sees m(u_j) = u_j^2
            r.M += mj;
            if constexpr (NM == NM_POPCOUNT && MF != MF_RELU) r.k += (mj > 0.f);
            if constexpr (GT == GT_ALL) {
                r.L += log_sigmoid(beta * ga);
                if constexpr (BWD) r.sig_m += ga / (1.f + expf(beta * ga));          // sigma(-beta ga) * ga
            } else if constexpr (GT == GT_POS) {
                if (mj > 0.f) {
                    r.L += log_sigmoid(beta * ga);
                    if constexpr (BWD) r.sig_m += ga / (1.f + expf(beta * ga));
                }
            }
            if (a < r.mstar) { r.mstar = a; r.jstar = j; }      // first minimum, as torch.min
        }
    }
    if constexpr (NM == NM_POPCOUNT && MF == MF_RELU) r.k = __popc(r.c);   // relu: m(u) > 0 <=> u > 0 <=> the address bit
    return r;
}

// D, the normaliser of the margin sum (1 for NM_NONE: no division is emitted).
template <int NM>
__device__ inline float norm_divisor(int nap, int k) {
    if constexpr (NM == NM_POPCOUNT) return float(k > 1 ? k : 1);
    else if constexpr (NM == NM_NAP) return float(nap);
    else return 1.f;
}

// Phase A, shared by forward and backward: one table's address, score and blend weight.
// Writes cs/cas (flat W rows), w1/w2 (the read weights) and, when us != nullptr, the margins.
template <int N, int MF, int NM, int GT>
__device__ inline void address_table(const Params& p, int g, int b, int t, const float* zs, const int16_t* sa,
                                     const int16_t* sb, float beta, float gamma, float tau,
                                     int* cs, int* cas, float* w1, float* w2, float* us) {
    const int nap = p.nap;
    const TableAcc<MF, NM, GT> r = reduce_table<MF, NM, GT, false>(nap, t, zs, sa, sb, beta, us);
    float A = r.M;
    if constexpr (NM != NM_NONE) A = A / norm_divisor<NM>(nap, r.k);
    float s = A;
    if constexpr (GT != GT_NONE) s = A * expf(gamma * r.L);
    if (p.keep) s *= p.keep[((size_t)b * p.G + g) * p.tph + t] ? p.keep_scale : 0.f;
    const int base = (g * p.tph + t) << nap;
    cs[t] = base + r.c;
    if constexpr (N == 2) {
        const float v = 1.f / (1.f + expf(2.f * r.mstar / tau));   // sigmoid(-2 |u_j*| / tau)
        cas[t] = base + (r.c ^ (1 << (nap - 1 - r.jstar)));
        w1[t] = s * (1.f - v);
        w2[t] = s * v;
    } else {
        w1[t] = s;
    }
}

template <int N, int VEC, typename T, int MF, int NM, int GT>
__global__ void confidence_fwd_kernel(Params p, float* __restrict__ out, __nv_bfloat16* __restrict__ outb) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int nchunk = p.d_out / VEC;
    const int nstripe = blockDim.x / nchunk;
    const Smem L(p.tph, p.nap, p.d_in, p.d_out, nstripe, false);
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
    const float beta = (GT != GT_NONE) ? expf(*p.log_beta) : 0.f, gamma = (GT != GT_NONE) ? expf(*p.log_gamma) : 0.f;
    const float tau = (N == 2) ? expf(*p.log_tau) : 1.f;
    const int stripe = tid / nchunk, chunk = tid % nchunk;

    for (int r = 0; r < p.rows_per_cta; ++r) {
        const int b = b0 + r;
        if (b >= p.B) break;                              // uniform across the CTA
        const size_t row = (size_t)b * p.G + g;
        for (int i = tid; i < p.d_in; i += bd) zs[i] = load_z(p, row * p.d_in + i);
        __syncthreads();
        for (int t = tid; t < p.tph; t += bd)
            address_table<N, MF, NM, GT>(p, g, b, t, zs, sa, sb, beta, gamma, tau, cs, cas, w1, w2, nullptr);
        __syncthreads();
        if (stripe < nstripe) {
            float acc[VEC] = {};
            for (int t = stripe; t < p.tph; t += nstripe) {
                float v[VEC];
                load_vec<VEC>(table<T>(p) + (size_t)cs[t] * p.d_out + chunk * VEC, v);
                const float a = w1[t];
#pragma unroll
                for (int k = 0; k < VEC; ++k) acc[k] = fmaf(a, v[k], acc[k]);
                if constexpr (N == 2) {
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

__device__ inline float block_sum(float v, float* red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float s = 0.f;
    if (threadIdx.x == 0) for (int w = 0; w < nw; ++w) s += red[w];
    return s;                                             // valid in thread 0
}

template <int N, int VEC, typename T, int MF, int NM, int GT>
__global__ void confidence_bwd_kernel(Params p, const float* __restrict__ go, float* __restrict__ gW,
                                      float* __restrict__ gz, __nv_bfloat16* __restrict__ gzb,
                                      float* __restrict__ gscal, bool vec_atomics) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int nchunk = p.d_out / VEC;
    const int nstripe = blockDim.x / nchunk;
    const Smem L(p.tph, p.nap, p.d_in, p.d_out, nstripe, true);
    float* zs = reinterpret_cast<float*>(smem_raw + L.zs);
    float* gos = reinterpret_cast<float*>(smem_raw + L.gos);
    float* gzs = reinterpret_cast<float*>(smem_raw + L.gzs);
    float* w1 = reinterpret_cast<float*>(smem_raw + L.w1);
    float* w2 = reinterpret_cast<float*>(smem_raw + L.w2);
    int* cs = reinterpret_cast<int*>(smem_raw + L.cs);
    int* cas = reinterpret_cast<int*>(smem_raw + L.cas);
    float* rc = reinterpret_cast<float*>(smem_raw + L.rc);
    float* ra = reinterpret_cast<float*>(smem_raw + L.ra);
    float* us = reinterpret_cast<float*>(smem_raw + L.us);
    int16_t* sa = reinterpret_cast<int16_t*>(smem_raw + L.sa);
    int16_t* sb = p.anc_b ? reinterpret_cast<int16_t*>(smem_raw + L.sb) : nullptr;
    __shared__ float red[32];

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
    const int an = p.tph * p.nap, nap = p.nap;
    for (int i = tid; i < an; i += bd) {
        sa[i] = p.anc_a[(size_t)g * an + i];
        if (sb) sb[i] = p.anc_b[(size_t)g * an + i];
    }
    const float beta = (GT != GT_NONE) ? expf(*p.log_beta) : 0.f, gamma = (GT != GT_NONE) ? expf(*p.log_gamma) : 0.f;
    const float tau = (N == 2) ? expf(*p.log_tau) : 1.f;
    const int stripe = tid / nchunk, chunk = tid % nchunk;
    float g_lbeta = 0.f, g_lgamma = 0.f, g_ltau = 0.f;   // this thread's share of the scalar gradients

    for (int r = 0; r < p.rows_per_cta; ++r) {
        const int b = b0 + r;
        if (b >= p.B) break;
        const size_t row = (size_t)b * p.G + g;
        for (int i = tid; i < p.d_in; i += bd) { zs[i] = load_z(p, row * p.d_in + i); gzs[i] = 0.f; }
        for (int i = tid; i < p.d_out; i += bd) gos[i] = go[row * p.d_out + i];
        __syncthreads();
        for (int t = tid; t < p.tph; t += bd) {
            address_table<N, MF, NM, GT>(p, g, b, t, zs, sa, sb, beta, gamma, tau, cs, cas, w1, w2, us);
            rc[t] = 0.f;
            ra[t] = 0.f;
        }
        __syncthreads();
        // Phase B: weight-gradient scatter (gW[c] += w go) and the dot products r = W[c] . go.
        if (stripe < nstripe) {
            float gv[VEC];
#pragma unroll
            for (int k = 0; k < VEC; ++k) gv[k] = gos[chunk * VEC + k];
            for (int t = stripe; t < p.tph; t += nstripe) {
                float v[VEC], d[VEC];
                const size_t off = (size_t)cs[t] * p.d_out + chunk * VEC;
                load_vec<VEC>(table<T>(p) + off, v);
                float dot = 0.f;
#pragma unroll
                for (int k = 0; k < VEC; ++k) { dot = fmaf(v[k], gv[k], dot); d[k] = w1[t] * gv[k]; }
                atomic_add_vec<VEC>(gW + off, d, vec_atomics);
                atomicAdd(&rc[t], dot);
                if constexpr (N == 2) {
                    const size_t off2 = (size_t)cas[t] * p.d_out + chunk * VEC;
                    load_vec<VEC>(table<T>(p) + off2, v);
                    float dot2 = 0.f;
#pragma unroll
                    for (int k = 0; k < VEC; ++k) { dot2 = fmaf(v[k], gv[k], dot2); d[k] = w2[t] * gv[k]; }
                    atomic_add_vec<VEC>(gW + off2, d, vec_atomics);
                    atomicAdd(&ra[t], dot2);
                }
            }
        }
        __syncthreads();
        // Phase C: score / blend gradients -> margins -> the z row; scalar gradients.
        for (int t = tid; t < p.tph; t += bd) {
            const TableAcc<MF, NM, GT> r = reduce_table<MF, NM, GT, true>(nap, t, zs, sa, sb, beta, us);
            const int jstar = r.jstar;
            const float mstar = r.mstar;
            float A = r.M;
            float invD = 1.f;
            if constexpr (NM != NM_NONE) {
                const float D = norm_divisor<NM>(nap, r.k);    // an integer count: no gradient
                A = A / D;
                invD = 1.f / D;
            }
            float E = 1.f;
            if constexpr (GT != GT_NONE) E = expf(gamma * r.L);
            const float s = A * E;
            float mk = 1.f;
            if (p.keep) mk = p.keep[row * p.tph + t] ? p.keep_scale : 0.f;
            float g_s, g_v = 0.f, v = 0.f;
            if constexpr (N == 2) {
                v = 1.f / (1.f + expf(2.f * mstar / tau));
                g_s = ((1.f - v) * rc[t] + v * ra[t]) * mk;
                g_v = s * mk * (ra[t] - rc[t]);
            } else {
                g_s = rc[t] * mk;
            }
            float gsg = 0.f;                                   // g_s * s * gamma: the gate's gradient scale
            if constexpr (GT != GT_NONE) {
                gsg = g_s * s * gamma;
                g_lbeta += gsg * beta * r.sig_m;
                g_lgamma += gsg * r.L;
            }
            const float dv_dm = (N == 2) ? g_v * (-2.f / tau) * v * (1.f - v) : 0.f;
            if constexpr (N == 2) g_ltau += g_v * v * (1.f - v) * 2.f * mstar / tau;
            float gA = g_s;                                    // d s / d m_j, before the m'(u_j) factor, without the gate
            if constexpr (GT != GT_NONE) gA *= E;
            if constexpr (NM != NM_NONE) gA *= invD;
#pragma unroll
            for (int j = 0; j < MAX_NAP; ++j) {
                if (j < nap) {
                    const int i = t * nap + j;
                    const float u = us[i];
                    const float a = fabsf(u);
                    const float sgn = float((u > 0.f) - (u < 0.f));        // d|u|/du, 0 at 0
                    const float ga = MF == MF_SQUARE ? u * u : a;          // the gate's argument (see reduce_table)
                    const float gd = MF == MF_SQUARE ? 2.f * u : sgn;      // d ga / du
                    // gate term, over the gate's probes only: gamma beta (1 - sigma(beta |u_j|)) * (A G) * sgn(u_j)
                    float gate = 0.f;
                    if constexpr (GT == GT_ALL) gate = gsg * beta / (1.f + expf(beta * ga));
                    else if constexpr (GT == GT_POS) gate = margin_fn<MF>(u, a) > 0.f ? gsg * beta / (1.f + expf(beta * ga)) : 0.f;
                    float gu;
                    if constexpr (MF == MF_ABS) {                  // m'(u) = sgn(u): one factor, the original expression
                        float gm = gA + gate;
                        if (j == jstar) gm += dv_dm;
                        gu = gm * sgn;
                    } else {
                        float gm = gate;
                        if (j == jstar) gm += dv_dm;
                        if constexpr (MF == MF_SQUARE) gu = gA * margin_grad<MF>(u) + gate * gd + (j == jstar ? dv_dm * sgn : 0.f);
                        else gu = gA * margin_grad<MF>(u) + gm * sgn;
                    }
                    atomicAdd(&gzs[sa[i]], gu);
                    if (sb) atomicAdd(&gzs[sb[i]], -gu);
                }
            }
        }
        __syncthreads();
        for (int i = tid; i < p.d_in; i += bd) {
            if (gzb) gzb[row * p.d_in + i] = __float2bfloat16(gzs[i]);
            else gz[row * p.d_in + i] = gzs[i];
        }
        __syncthreads();
    }
    // Per-CTA partials of the scalar gradients; summed on the host side (no contended global atomics).
    float s0 = 0.f, s1 = 0.f;                              // no gate: no beta / gamma, no reductions
    if constexpr (GT != GT_NONE) {
        s0 = block_sum(g_lbeta, red);
        s1 = block_sum(g_lgamma, red);
    }
    float s2 = block_sum(g_ltau, red);
    if (tid == 0) {
        gscal[static_cast<int64_t>(blockIdx.x) * 3 + 0] = s0;
        gscal[static_cast<int64_t>(blockIdx.x) * 3 + 1] = s1;
        gscal[static_cast<int64_t>(blockIdx.x) * 3 + 2] = s2;
    }
}

Params make_params(const torch::Tensor& z, const torch::Tensor& anc_a, const c10::optional<torch::Tensor>& anc_b,
                   const torch::Tensor& W, const c10::optional<torch::Tensor>& keep, double keep_scale,
                   const c10::optional<torch::Tensor>& log_beta, const c10::optional<torch::Tensor>& log_gamma,
                   const c10::optional<torch::Tensor>& log_tau, int nap, int rows_per_cta) {
    TORCH_CHECK(z.is_cuda() && (z.scalar_type() == torch::kFloat32 || z.scalar_type() == torch::kBFloat16) && z.is_contiguous()
                && z.dim() == 3, "z: contiguous fp32 or bf16 CUDA [B, G, d_in]");
    TORCH_CHECK((W.scalar_type() == torch::kFloat32 || W.scalar_type() == torch::kBFloat16) && W.is_contiguous() && W.dim() == 2,
                "W: contiguous fp32 or bf16 [rows, d_out]");
    TORCH_CHECK(anc_a.scalar_type() == torch::kInt16 && anc_a.is_contiguous() && anc_a.dim() == 3, "anchors: contiguous int16 [G, tph, nap]");
    TORCH_CHECK(nap >= 1 && nap <= MAX_NAP, "nap must be in [1, 16]");
    Params p{};
    const bool zbf16 = z.scalar_type() == torch::kBFloat16;
    p.z = zbf16 ? nullptr : z.data_ptr<float>();
    p.zb = zbf16 ? reinterpret_cast<const __nv_bfloat16*>(z.data_ptr()) : nullptr;
    p.anc_a = anc_a.data_ptr<int16_t>();
    p.anc_b = anc_b.has_value() ? anc_b->data_ptr<int16_t>() : nullptr;
    const bool bf16 = W.scalar_type() == torch::kBFloat16;
    p.W = bf16 ? nullptr : W.data_ptr<float>();
    p.Wb = bf16 ? reinterpret_cast<const __nv_bfloat16*>(W.data_ptr()) : nullptr;
    if (keep.has_value())
        TORCH_CHECK(keep->scalar_type() == torch::kBool && keep->is_contiguous() && keep->numel() == z.size(0) * z.size(1) * anc_a.size(1),
                    "keep: contiguous bool [B, G, tph]");
    p.keep = keep.has_value() ? reinterpret_cast<const uint8_t*>(keep->data_ptr()) : nullptr;
    // 0-dim float32 scalars; absent (None) when this build's score does not use them: beta / gamma without the gate, tau
    // at read_top_n = 1.
    TORCH_CHECK(CONF_GT == GT_NONE || (log_beta.has_value() && log_gamma.has_value()),
                "log_beta / log_gamma are required by a build with the sigmoid gate");
    for (const auto* sc : {&log_beta, &log_gamma, &log_tau})
        TORCH_CHECK(!sc->has_value() || (sc->value().scalar_type() == torch::kFloat32 && sc->value().numel() == 1),
                    "log_beta / log_gamma / log_tau: float32 scalars");
    p.log_beta = log_beta.has_value() ? log_beta->data_ptr<float>() : nullptr;
    p.log_gamma = log_gamma.has_value() ? log_gamma->data_ptr<float>() : nullptr;
    p.log_tau = log_tau.has_value() ? log_tau->data_ptr<float>() : nullptr;
    p.keep_scale = float(keep_scale);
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

#define DISPATCH_N_VEC(N, VEC, ...)                                                       \
    [&] {                                                                                 \
        if (N == 1 && VEC == 4) { constexpr int kN = 1, kV = 4; __VA_ARGS__(); }          \
        else if (N == 1 && VEC == 2) { constexpr int kN = 1, kV = 2; __VA_ARGS__(); }     \
        else if (N == 1 && VEC == 1) { constexpr int kN = 1, kV = 1; __VA_ARGS__(); }     \
        else if (N == 2 && VEC == 4) { constexpr int kN = 2, kV = 4; __VA_ARGS__(); }     \
        else if (N == 2 && VEC == 2) { constexpr int kN = 2, kV = 2; __VA_ARGS__(); }     \
        else if (N == 2 && VEC == 1) { constexpr int kN = 2, kV = 1; __VA_ARGS__(); }     \
        else if (N == 1 && VEC == 8) { constexpr int kN = 1, kV = 8; __VA_ARGS__(); }     \
        else if (N == 2 && VEC == 8) { constexpr int kN = 2, kV = 8; __VA_ARGS__(); }     \
        else TORCH_CHECK(false, "read_top_n must be 1 or 2");                             \
    }()

// Runs fn(T{}) with T = float for a float32 table, __nv_bfloat16 for a bfloat16 one.
template <typename Fn>
void dispatch_table(const torch::Tensor& W, Fn&& fn) {
    if (W.scalar_type() == torch::kBFloat16) fn(__nv_bfloat16{});
    else fn(float{});
}

}  // namespace

torch::Tensor confidence_fwd(torch::Tensor z, torch::Tensor anc_a, c10::optional<torch::Tensor> anc_b,
                             torch::Tensor W, c10::optional<torch::Tensor> keep, double keep_scale,
                             c10::optional<torch::Tensor> log_beta, c10::optional<torch::Tensor> log_gamma,
                             c10::optional<torch::Tensor> log_tau,
                             int64_t nap, int64_t read_top_n,
                             int64_t threads, int64_t rows_per_cta, int64_t vec, bool out_bf16) {
    const c10::cuda::CUDAGuard guard(z.device());
    TORCH_CHECK(read_top_n != 2 || log_tau.has_value(), "log_tau is required at read_top_n = 2");
    Params p = make_params(z, anc_a, anc_b, W, keep, keep_scale, log_beta, log_gamma, log_tau, nap, rows_per_cta);
    check_launch(threads, vec, p.d_out, W.scalar_type() == torch::kBFloat16);
    // float32 output for either table dtype, or bfloat16 when the caller asks (only for a bfloat16 input whose groups
    // map 1:1 onto output heads; a fan-in sums the groups first and keeps float32 so it rounds once).
    TORCH_CHECK(!out_bf16 || z.scalar_type() == torch::kBFloat16, "out_bf16 needs a bf16 input");
    auto out = torch::empty({p.B, p.G, p.d_out}, z.options().dtype(out_bf16 ? torch::kBFloat16 : torch::kFloat32));
    if (p.B == 0) return out;
    const int nstripe = threads / (p.d_out / vec);
    const Smem L(p.tph, p.nap, p.d_in, p.d_out, nstripe, false);
    const int grid = p.G * ((p.B + rows_per_cta - 1) / rows_per_cta);
    auto stream = at::cuda::getCurrentCUDAStream();
    dispatch_table(W, [&](auto tag) {
        using T = decltype(tag);
        DISPATCH_N_VEC(read_top_n, vec, [&] {
            if constexpr (kV == 8 && std::is_same_v<T, float>) {
                TORCH_CHECK(false, "vec 8 is bf16-only");
            } else {
                auto k = confidence_fwd_kernel<kN, kV, T, CONF_MF, CONF_NM, CONF_GT>;
                if (L.total > 48 * 1024) C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L.total));
                k<<<grid, threads, L.total, stream>>>(
                    p, out_bf16 ? nullptr : out.data_ptr<float>(),
                    out_bf16 ? reinterpret_cast<__nv_bfloat16*>(out.data_ptr()) : nullptr);
            }
        });
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> confidence_bwd(torch::Tensor go, torch::Tensor z, torch::Tensor anc_a,
                                          c10::optional<torch::Tensor> anc_b, torch::Tensor W,
                                          c10::optional<torch::Tensor> keep, double keep_scale,
                                          c10::optional<torch::Tensor> log_beta, c10::optional<torch::Tensor> log_gamma,
                             c10::optional<torch::Tensor> log_tau,
                                          int64_t nap, int64_t read_top_n,
                                          int64_t threads, int64_t rows_per_cta, int64_t vec, bool vec_atomics) {
    const c10::cuda::CUDAGuard guard(z.device());
    TORCH_CHECK(read_top_n != 2 || log_tau.has_value(), "log_tau is required at read_top_n = 2");
    Params p = make_params(z, anc_a, anc_b, W, keep, keep_scale, log_beta, log_gamma, log_tau, nap, rows_per_cta);
    check_launch(threads, vec, p.d_out, W.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(go.is_contiguous() && go.scalar_type() == torch::kFloat32 && go.size(0) == p.B && go.size(1) == p.G
                && go.size(2) == p.d_out, "go: contiguous fp32 [B, G, d_out]");
    // The weight-gradient accumulator is float32 for either table dtype (the caller casts it to the table dtype once).
    auto gW = torch::zeros(W.sizes(), W.options().dtype(torch::kFloat32));
    const bool zbf16 = z.scalar_type() == torch::kBFloat16;   // grad z in the input dtype (one rounding in-kernel)
    auto gz = torch::empty(z.sizes(), z.options().dtype(zbf16 ? torch::kBFloat16 : torch::kFloat32));
    const int grid = p.G * ((p.B + rows_per_cta - 1) / rows_per_cta);
    auto gscal = torch::zeros({std::max(grid, 1), 3}, z.options().dtype(torch::kFloat32));
    if (p.B == 0) return {gW, gz, gscal};
    const int nstripe = threads / (p.d_out / vec);
    const Smem L(p.tph, p.nap, p.d_in, p.d_out, nstripe, true);
    auto stream = at::cuda::getCurrentCUDAStream();
    dispatch_table(W, [&](auto tag) {
        using T = decltype(tag);
        DISPATCH_N_VEC(read_top_n, vec, [&] {
            if constexpr (kV == 8 && std::is_same_v<T, float>) {
                TORCH_CHECK(false, "vec 8 is bf16-only");
            } else {
                auto k = confidence_bwd_kernel<kN, kV, T, CONF_MF, CONF_NM, CONF_GT>;
                if (L.total > 48 * 1024) C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L.total));
                k<<<grid, threads, L.total, stream>>>(p, go.data_ptr<float>(), gW.data_ptr<float>(),
                                                      zbf16 ? nullptr : gz.data_ptr<float>(),
                                                      zbf16 ? reinterpret_cast<__nv_bfloat16*>(gz.data_ptr()) : nullptr,
                                                      gscal.data_ptr<float>(), vec_atomics);
            }
        });
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {gW, gz, gscal};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("margin_fn") = CONF_MF;       // the score options this build was compiled for (checked by the Python side)
    m.attr("margin_norm") = CONF_NM;
    m.attr("score_gate") = CONF_GT;
    m.def("confidence_fwd", &confidence_fwd, "ConfidenceLUT fused forward (CUDA)");
    m.def("confidence_bwd", &confidence_bwd, "ConfidenceLUT fused backward (CUDA)");
}
