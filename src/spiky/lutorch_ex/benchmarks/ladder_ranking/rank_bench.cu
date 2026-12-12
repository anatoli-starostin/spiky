// Per-thread ladder ranking microbenchmark: one thread = one (sample, table). Margins u [NAP][N] (coalesced).
// Every method produces NAP items (cell, w); items with w > 0 are the forward's reads.
// MODE 0: time (consume items into a hash), MODE 1: write items [N][NAP] (cell, w) for checking.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#define REPS 16

template <int N> struct Net;
#include "nets.cuh"

template <int NAP>
__device__ __forceinline__ void consume(int mode, int i, int N, const int (&c)[NAP], const float (&w)[NAP], unsigned& h,
                                        int* oc, float* ow) {
    if (mode == 1) {
#pragma unroll
        for (int j = 0; j < NAP; ++j) { oc[(size_t)i * NAP + j] = c[j]; ow[(size_t)i * NAP + j] = w[j]; }
        return;
    }
#pragma unroll
    for (int j = 0; j < NAP; ++j) h += (w[j] > 0.f) ? ((unsigned)c[j] ^ __float_as_uint(w[j])) : 0u;
}

// A: research table_items (all-pairs rank counting, then O(nap^2) cell / prev building). NM = template array size.
template <int NM>
__device__ __forceinline__ void method_A(const float* u, int nap, int (&cs)[NM], float (&ws)[NM]) {
    float m[NM]; int rk[NM];
#pragma unroll
    for (int j = 0; j < NM; ++j) m[j] = (j < nap) ? fmaxf(u[j], 0.f) : 0.f;
#pragma unroll
    for (int j = 0; j < NM; ++j) {
        int r = 0;
#pragma unroll
        for (int l = 0; l < NM; ++l) if (l < nap) r += int(m[l] < m[j]) | (int(m[l] == m[j]) & int(l < j));
        rk[j] = r;
    }
#pragma unroll
    for (int j = 0; j < NM; ++j) {
        float mprev = 0.f; int c = 0;
#pragma unroll
        for (int l = 0; l < NM; ++l) if (l < nap) {
            if (rk[l] < rk[j]) mprev = fmaxf(mprev, m[l]);
            else if (m[l] > 0.f) c |= 1 << (nap - 1 - l);
        }
        const float wt = m[j] - mprev;
        cs[j] = (j < nap && wt > 0.f) ? c : 0;
        ws[j] = (j < nap) ? wt : 0.f;
    }
}

// B: all-pairs, symmetric (45 compares for 10): one compare per unordered pair gives both below-masks and prevs.
template <int NAP>
__device__ __forceinline__ void method_B(const float* u, int (&cs)[NAP], float (&ws)[NAP]) {
    float m[NAP], prev[NAP]; unsigned below[NAP]; unsigned pos = 0;
#pragma unroll
    for (int j = 0; j < NAP; ++j) { m[j] = fmaxf(u[j], 0.f); prev[j] = 0.f; below[j] = 0u; pos |= (m[j] > 0.f ? 1u : 0u) << (NAP - 1 - j); }
#pragma unroll
    for (int j = 0; j < NAP; ++j)
#pragma unroll
        for (int l = 0; l < j; ++l) {
            const bool lb = m[l] <= m[j];                 // l ranks below j (ties: lower index below)
            below[j] |= lb ? 1u << (NAP - 1 - l) : 0u;
            below[l] |= lb ? 0u : 1u << (NAP - 1 - j);
            prev[j] = fmaxf(prev[j], lb ? m[l] : 0.f);
            prev[l] = fmaxf(prev[l], lb ? 0.f : m[j]);
        }
#pragma unroll
    for (int j = 0; j < NAP; ++j) { ws[j] = m[j] - prev[j]; cs[j] = (int)(pos & ~below[j]); }
}

// C: sorting network on (value, probe bit), then suffix ORs. STABLE: ties by probe index.
template <int NAP, bool STABLE>
__device__ __forceinline__ void method_C(const float* u, int (&cs)[NAP], float (&ws)[NAP]) {
    float v[NAP]; unsigned k[NAP];
#pragma unroll
    for (int j = 0; j < NAP; ++j) { v[j] = fmaxf(u[j], 0.f); k[j] = 1u << (NAP - 1 - j); }
    if (STABLE) Net<NAP>::sort_stable(v, k); else Net<NAP>::sort(v, k);
    unsigned c = 0;
#pragma unroll
    for (int i = NAP - 1; i >= 0; --i) {
        c |= k[i];
        cs[i] = (int)c;
        ws[i] = v[i] - (i ? v[i - 1] : 0.f);
    }
}

// D: successive minima over the positive probes (early exit).
template <int NAP>
__device__ __forceinline__ void method_D(const float* u, int (&cs)[NAP], float (&ws)[NAP]) {
    float m[NAP]; unsigned mask = 0;
#pragma unroll
    for (int j = 0; j < NAP; ++j) { m[j] = u[j]; mask |= (m[j] > 0.f ? 1u : 0u) << (NAP - 1 - j); cs[j] = 0; ws[j] = 0.f; }
    float prev = 0.f;
#pragma unroll
    for (int i = 0; i < NAP; ++i) {
        if (!mask) break;
        float mn = __int_as_float(0x7f800000); unsigned bit = 0;
#pragma unroll
        for (int j = NAP - 1; j >= 0; --j) {          // ties: the lowest probe index wins (visited last, <=)
            const unsigned bj = 1u << (NAP - 1 - j);
            const bool t = (mask & bj) && m[j] <= mn;
            mn = t ? m[j] : mn; bit = t ? bj : bit;
        }
        cs[i] = (int)mask; ws[i] = mn - prev;
        prev = mn; mask &= ~bit;
    }
}

// E: C (unstable network) + tau merge (b2) + power-of-two rounding: the full forward item build.
__device__ __forceinline__ float po2(float w, int lo, int hi) {
    if (!(w >= ldexpf(1.f, lo - 1))) return 0.f;
    int e; const float mm = frexpf(w, &e);
    int r = (mm >= 0.70710678118654752f) ? e : e - 1;
    r = min(max(r, lo), hi);
    return ldexpf(1.f, r);
}
template <int NAP>
__device__ __forceinline__ void method_E(const float* u, float tau, int (&cs)[NAP], float (&ws)[NAP]) {
    method_C<NAP, false>(u, cs, ws);
    float mk = 0.f; int last = -1; float vprev = 0.f;
    // weights telescope: kept step i gets v_i - v_(previous kept); the top kept step also gets the rest up to v_max
#pragma unroll
    for (int i = 0; i < NAP; ++i) {
        const float vi = vprev + ws[i];          // = v[i] (recomputed: v is not kept)
        vprev = vi;
        const bool kept = ws[i] > 0.f && ws[i] >= tau;
        ws[i] = kept ? vi - mk : 0.f;
        mk = kept ? vi : mk;
        last = kept ? i : last;
    }
#pragma unroll
    for (int i = 0; i < NAP; ++i) {
        float w = ws[i] + ((i == last) ? vprev - mk : 0.f);
        ws[i] = po2(w, -6, 1);
    }
}

template <int NAP, int METHOD>
__global__ void __launch_bounds__(256) rank_kernel(const float* __restrict__ u, int N, int mode, float tau,
                                                   unsigned* __restrict__ hout, int* oc, float* ow, int rt_nap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float x0[NAP];
#pragma unroll
    for (int j = 0; j < NAP; ++j) x0[j] = __ldg(u + (size_t)j * N + i);
    unsigned h = 0;
    const int reps = mode == 1 ? 1 : REPS;
    for (int r = 0; r < reps; ++r) {
    float x[NAP];
#pragma unroll
    for (int j = 0; j < NAP; ++j) x[j] = __int_as_float(__float_as_int(x0[j]) ^ (r << 2));
    int c[NAP]; float w[NAP];
    if (METHOD == 0) { int cc[16]; float ww[16]; float xx[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) xx[j] = j < rt_nap ? x[j < NAP ? j : 0] : 0.f;
        method_A<16>(xx, rt_nap, cc, ww);
#pragma unroll
        for (int j = 0; j < NAP; ++j) { c[j] = cc[j]; w[j] = ww[j]; } }
    else if (METHOD == 1) method_A<NAP>(x, NAP, c, w);
    else if (METHOD == 2) method_B<NAP>(x, c, w);
    else if (METHOD == 3) method_C<NAP, false>(x, c, w);
    else if (METHOD == 4) method_C<NAP, true>(x, c, w);
    else if (METHOD == 5) method_D<NAP>(x, c, w);
    else if (METHOD == 6) method_E<NAP>(x, tau, c, w);
    else {
#pragma unroll
        for (int j = 0; j < NAP; ++j) { c[j] = __float_as_int(x[j]); w[j] = x[j]; } }
    consume<NAP>(mode, i, N, c, w, h, oc, ow);
    }
    if (mode == 0) hout[i] = h;
}

void run(torch::Tensor u, int64_t nap, int64_t method, int64_t mode, double tau, torch::Tensor h, torch::Tensor oc, torch::Tensor ow) {
    const int N = u.size(1);
    const int grid = (N + 255) / 256;
    auto s = at::cuda::getCurrentCUDAStream();
#define K(NP, M) rank_kernel<NP, M><<<grid, 256, 0, s>>>(u.data_ptr<float>(), N, (int)mode, (float)tau, (unsigned*)h.data_ptr<int>(), oc.data_ptr<int>(), ow.data_ptr<float>(), (int)nap)
#define NAPS(M) { if (nap == 8) K(8, M); else if (nap == 10) K(10, M); else K(16, M); }
    switch (method) { case 0: NAPS(0) break; case 1: NAPS(1) break; case 2: NAPS(2) break; case 3: NAPS(3) break;
                      case 4: NAPS(4) break; case 5: NAPS(5) break; case 6: NAPS(6) break; default: NAPS(7) }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run", &run); }
