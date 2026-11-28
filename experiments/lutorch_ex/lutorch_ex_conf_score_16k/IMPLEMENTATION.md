# Generalised confidence score -- implementation notes (branch experiment/conf-score-generalized)

Spec: "Generalized confidence score for ConfidenceLUT -- implementation spec" (DeepSpike Library, id
1-hw0h_TDzZTERrdu7xpVbuS88lwTJMhdT3hJeTpCaTk). Phase 1 (reference + fused float) and phase 2 (quantised, deployed, export)
are both implemented; the Manifesto classes are untouched.

## Where it lives
| piece | file |
|---|---|
| options, validation, attributes, repr, legacy alias | `src/spiky/lutorch_ex/cartridges/confidence_base.py` |
| reference score `_score`, `MARGIN_FNS` | `cartridges/confidence.py` |
| fused float kernels (template params MF / NM / GT) | `cartridges/csrc/fused_confidence.cu`, `_fused_confidence_cuda.py`, `fused_confidence.py` |
| quantised: log-domain score, empty score = skipped table | `cartridges/_pow2.py`, `quantised_confidence.py`, `csrc/pow2_scalars.cuh`, `csrc/pow2_int8_read.cu`, `_fused_quantised_cuda.py` |
| deployed class, export / load checks | `deployed_quantised_confidence.py`, `quantised_confidence.py` (`to_deployment`) |
| config keys | `experiments/lutorch_ex/conf_score_cfg.py`, `train_multi.py` (`lut_conf_margin_fn` / `_margin_norm` / `_score_gate` / `_gate_bits`) |
| tests | `tests/test_confidence_score_options.py`, `test_fused_score_options.py`, `test_quantised_score_options.py`, `test_conf_score_config.py`, `tests/data/*_ff08906.pt` (golden outputs of the commit before the options) |
| timings | `benchmarks/bench_confidence_options.py` |

## Decisions (ambiguities / contradictions in the spec, and what was chosen)
1. **Base branch.** `experiment/conf-sumabs-16k` forked from the lutorch_ex snapshot of 2026-10-06 and does not contain
   `fused_confidence.cu`, `bench_snapshot`, the quantised / deployed classes (those are on `main`). The work is based on
   `origin/main` (ff089063); `experiments/lutorch_ex/` (train_multi.py, the run folders, incl. the sumabs run) was brought over
   from `experiment/conf-sumabs-16k` unchanged except for the config plumbing.
2. **The `score_mode='sum_abs_margins'` flag is kept as a deprecated alias** (it only exists on the experiment branch, never on
   main): `"sum_abs_margins"` = `score_gate="none"` (margin_fn abs), `"learned_margin"` = `score_gate="sigmoid"`; combining it
   with a conflicting `score_gate` raises. A `score_mode` property returns the legacy name where one applies. A sumabs
   checkpoint (no beta / gamma) loads into `score_gate="none"`; `train_multi.py` still honours `lut_conf_score` in old configs.
   The new keys are the way forward (`conf_score_cfg.py`).
3. **`gate_bits` with `score_gate="none"`** is stored as `None` (not `"all"`); passing it raises, as the spec says. The deployed
   export writes `gate_bits: null` then.
4. **Option dispatch in the fused kernels.** Options are real template parameters (`MF`, `NM`, `GT`, enums) but one extension is
   JIT-built per option triple (`-DCONF_MF/-DCONF_NM/-DCONF_GT`, `-DP2_*`) and Python picks the module (`ext_for`), instead of
   one module instantiating all 45 x (n, vec, dtype) kernels (a ~45x longer first compile). The default triple is the extension
   that already existed, so the default instantiation is today's code; a non-default combination compiles once (~30-60 s, then
   cached). The tests build all combinations in parallel.
5. **Popcount.** `k = #{m(u_j) > 0}` is counted from the margins (as the reference does); `__popc(c)` is used for `relu`, where it
   is identical; for relu2 / silu / gelu / abs a count of `m > 0` is used (relu2 underflows to 0 for 0 < u < ~1e-19, abs counts
   nonzero margins, so the popcount of the address would not be exact).
6. **Blend uses |u|.** The two-cell blend weight `v = sigmoid(-2 u*/tau)` and its least-confident probe `j* = argmin |u_j|` use
   the absolute margin whatever `margin_fn` is (the spec's "the gate always uses |u_j|" extended to the blend, which is what
   keeps `A` continuous across the wall; with popcount `A` jumps at that wall, as the spec says).
7. **Fused scalars.** Without the gate the kernels get no beta / gamma pointers (None), skip the logsigmoid work and the beta /
   gamma reductions; `tau` is passed as None at n = 1 (it was a dummy before).
8. **Quantised, empty score.** `S == 0` (relu / relu2 with no positive probe) is decided explicitly as `skip` -- log2(0) is never
   taken in the reference or the kernels (`_k_raw` / `p2::k_raw`) -- and the straight-through ratio `b / max(s, 1e-30)` of an
   empty score is 0 (not a huge number that a large upstream gradient could overflow). For every non-empty score the numbers are
   those of before; defaults are bit-identical (golden test).
9. **Quantised options.** `margin_fn` in {abs, relu, relu2} (ValueError for silu / gelu at construction, and when loading an
   export). `margin_norm`: `S := (sum m) / D` before the log; no gate: the log term is dropped; positive: logsigmoid over the
   probes with `m > 0`. Export meta records `margin_fn`, `margin_norm`, `score_gate`, `gate_bits`; an export without them is the
   default score; `load_deployment` raises ValueError for unknown values, `gate_bits` with no gate, or a payload whose
   beta / gamma presence contradicts `score_gate`. Without the gate the export carries no `confidence_log_beta/gamma`.
10. **Tests with bfloat16.** The eager reference cannot run bfloat16 on CUDA (no `embedding_bag` backward in bf16); the oracle for
    the bf16 rows of the fused matrix is the float32 eager reference on the same values with each leaf rounded once (the module
    contract; the compiled bf16 reference is pinned to it by `test_reference_low_precision.py`). The compiled reference is checked
    against the eager one in float64 for 7 representative option combinations.
11. **float64 gradcheck** uses inputs on a lattice (+-0.06 jitter) so no probe, pairwise difference or tie of |u| is near 0.
12. **Defaults unchanged**: no existing default, state_dict key or kernel for the default options was changed. `beta_init`,
    `gamma_init`, `learnable_score` default to `None` internally (so they can be rejected with `score_gate="none"`); the effective
    defaults are still 2.0 / 1.0 / True.
