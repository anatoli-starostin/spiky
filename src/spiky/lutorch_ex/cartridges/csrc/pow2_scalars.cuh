// The per-table scalars of the power-of-two read -- THE single definition of the forward integers.
//
// Included by csrc/pow2_int8_read.cu and called, compiled with --fmad=false (no contraction anywhere), by its kernels:
// the fused forward (quant_fwd), the deployed int8 read (deploy_fwd) and p2_scalar_kernel, the forward of the
// lutorch_ex::p2_scalars test op. (The torch definition in _pow2.py computes the same quantities for the reference
// QuantisedConfidenceLUT and the deployed CPU read; there is no fallback from these kernels to it. It is not
// bit-identical to this code by construction -- torch.compile's float32 reduction order and libdevice differ -- so
// agreement between the two is checked by the tests rather than guaranteed.)
//
// For one table with margins d[0..nap-1] (note Sections 2-4):
//   a_p = |d_p|,  c1 = sum_p [d_p > 0] 2^(nap-1-p),  mj = first argmin_p a_p,  mv = a_mj,  c2 = c1 ^ 2^(nap-1-mj)
//   S = (sum_p m(d_p) (left fold)) / D,  ls = sum_p logsigmoid(beta a_p) (left fold, over the gate's probes),
//   logsigmoid(x) = min(0, x) - log1p(exp(-|x|))
//   q = clamp(floor(mv * 2 / (tau ln2) + 1/2), 0, 64)
//   c_q = log2(1 + 2^-q) for q < 8, else 0
//   k' = floor(log2 S + (g + gamma ls) / ln2 - c_q + 1/2);  skip = !(k' >= lo);  kc = clamp(k', lo, hi);  drop = q > Q
// The score options (compile-time template parameters MF / NM / GT; the extension is built once per option triple, with
// -DP2_MF / -DP2_NM / -DP2_GT): m is the margin function (abs, relu, relu2; the signed silu / gelu are not accepted: their
// score is negative below zero and a power of two has no sign), D = 1 / max(#{m > 0}, 1) / nap, and the gate: none (no
// logsigmoid term: the (g + gamma ls) / ln2 term is dropped), over all probes or only those with m > 0. The defaults
// (abs, none, all) are the code this file always had. An EMPTY score (S == 0: relu / relu2 with no positive probe) is a
// skipped table, decided explicitly: log2(0) is never taken, so no -inf or NaN reaches the integers or the backward.
//   sh1 = skip ? 15 : kc + 6;  sh2 = (skip || drop) ? 15 : kc + 6 - q
#pragma once

#include <cmath>
#include <cstdint>

#ifndef P2_MF
#define P2_MF 0      // MF_ABS
#endif
#ifndef P2_NM
#define P2_NM 0      // NM_NONE
#endif
#ifndef P2_GT
#define P2_GT 1      // GT_ALL
#endif

namespace p2 {

enum MarginFn { MF_ABS = 0, MF_RELU = 1, MF_RELU2 = 2 };
enum MarginNorm { NM_NONE = 0, NM_POPCOUNT = 1, NM_NAP = 2 };
enum ScoreGate { GT_NONE = 0, GT_ALL = 1, GT_POS = 2 };

constexpr uint8_t DISCARD = 15;
constexpr float LN2 = 0.6931471805599453f;

// The margin function m(d) (a = |d|).
template <int MF> __host__ __device__ inline float margin_fn(float d, float a) {
  if constexpr (MF == MF_ABS) return a;
  else if constexpr (MF == MF_RELU) return std::fmax(d, 0.f);
  else { const float r = std::fmax(d, 0.f); return r * r; }
}

// One table's scan over its margins: the address, the argmin, the margin sum S (normalised) and the gate's logsigmoid sum.
template <int MF, int NM, int GT>
struct Scan {
  int c1 = 0, mj = 0;
  float S = 0.f, ls = 0.f, mv = 0.f;
};

template <int MF, int NM, int GT>
__host__ __device__ inline Scan<MF, NM, GT> scan_table(const float* d, int nap, float beta) {
  Scan<MF, NM, GT> r;
  int k = 0;
  for (int p = 0; p < nap; ++p) {
    const float dp = d[p];
    if (dp > 0.f) r.c1 |= (1 << (nap - 1 - p));
    const float m = std::fabs(dp);
    const float mp = margin_fn<MF>(dp, m);
    r.S = r.S + mp;
    if constexpr (NM == NM_POPCOUNT) k += (mp > 0.f);
    if constexpr (GT == GT_ALL) {
      const float x = beta * m;
      r.ls = r.ls + (std::fmin(0.f, x) - std::log1p(std::exp(-std::fabs(x))));
    } else if constexpr (GT == GT_POS) {
      if (mp > 0.f) {
        const float x = beta * m;
        r.ls = r.ls + (std::fmin(0.f, x) - std::log1p(std::exp(-std::fabs(x))));
      }
    }
    if (p == 0 || m < r.mv) { r.mv = m; r.mj = p; }
  }
  if constexpr (NM == NM_POPCOUNT) r.S = r.S / (float)(k > 1 ? k : 1);
  else if constexpr (NM == NM_NAP) r.S = r.S / (float)nap;
  return r;
}

// floor(log2 S + (g + gamma ls) / ln2 - c_q + 1/2), or "below any window" for an empty score (S <= 0: skipped, log2 never taken).
template <int GT>
__host__ __device__ inline float k_raw(float S, float ls, float g, float gamma, float cq, bool with_cq, int lo) {
  if (!(S > 0.f)) return (float)lo - 1.f;
  float t = std::log2(S);
  if constexpr (GT != GT_NONE) t = t + (g + gamma * ls) / LN2;
  if (with_cq) t = t - cq;
  return std::floor(t + 0.5f);
}

struct TableScalars {
  uint8_t c1, c2, sh, mj;   // addresses, shift byte sh1 | sh2 << 4, argmin anchor pair
  int8_t kc, q;             // clamped k' and q (q <= 64): the STE ratios need them also for skipped / dropped cells
  bool skip, drop;
};

template <int MF = P2_MF, int NM = P2_NM, int GT = P2_GT>
__host__ __device__ inline TableScalars table_scalars(const float* d, int nap, float tau, float g, float beta, float gamma,
                                                      int lo, int hi, int Q) {
  const Scan<MF, NM, GT> sc = scan_table<MF, NM, GT>(d, nap, beta);
  const int c1 = sc.c1, mj = sc.mj;
  const float mv = sc.mv;
  const float inv = 2.0f / (tau * LN2);
  const float qf = std::fmin(std::fmax(std::floor(mv * inv + 0.5f), 0.f), 64.f);
  const int q = (int)qf;
  const float cq = (q < 8) ? std::log2(1.0f + std::ldexp(1.0f, -q)) : 0.f;
  const float kr = k_raw<GT>(sc.S, sc.ls, g, gamma, cq, true, lo);
  TableScalars r;
  r.skip = !(kr >= (float)lo);                                      // also true for NaN / -inf (S == 0)
  const int kc = r.skip ? lo : (kr > (float)hi ? hi : (int)kr);
  r.drop = q > Q;
  r.c1 = (uint8_t)c1;
  r.c2 = (uint8_t)(c1 ^ (1 << (nap - 1 - mj)));
  r.mj = (uint8_t)mj;
  r.kc = (int8_t)kc;
  r.q = (int8_t)q;
  const uint8_t sh1 = r.skip ? DISCARD : (uint8_t)(kc + 6);
  const uint8_t sh2 = (r.skip || r.drop) ? DISCARD : (uint8_t)(kc + 6 - q);
  r.sh = sh1 | (sh2 << 4);
  return r;
}

// The single-cell (read_top_n = 1) read's exponent, the n = 1 form of k' (no blend, so no c_q):
//   S, ls as above (left folds);  k' = floor(log2 S + (g + gamma ls) / ln2 + 1/2);  skip = !(k' >= lo);  kc = clamp(k', lo, hi)
// The torch definition with the same operation order is _pow2.single_exponent.
struct SingleScalars {
  int8_t kc;
  bool skip;
};

template <int MF = P2_MF, int NM = P2_NM, int GT = P2_GT>
__host__ __device__ inline SingleScalars single_scalars(const float* d, int nap, float g, float beta, float gamma, int lo,
                                                        int hi) {
  const Scan<MF, NM, GT> sc = scan_table<MF, NM, GT>(d, nap, beta);
  const float kr = k_raw<GT>(sc.S, sc.ls, g, gamma, 0.f, false, lo);
  SingleScalars r;
  r.skip = !(kr >= (float)lo);
  r.kc = (int8_t)(r.skip ? lo : (kr > (float)hi ? hi : (int)kr));
  return r;
}

}  // namespace p2
