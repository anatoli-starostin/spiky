# The ladder cartridge (`LadderLUT`, `FusedLadderLUT`, `DeployedLadderLUT`)

**Contents:** [Maths](#maths) · [Options](#options) · [API](#api) · [Kernels](#kernels) · [Tests](#tests) ·
[Benchmark](#benchmark) · [Numbers](#numbers) · [Limits and what is left](#limits-and-what-is-left)

The ladder is a lookup-table cartridge with a *continuous* read: every table returns a piecewise-linear function of its
probe margins (a generalised ReLU), built from at most `nap` rows. It has no score, no temperature and no blend
neighbour. It follows the library's conventions (README): a reference class (PyTorch, CPU and CUDA), a fused class
(hand-written CUDA, CUDA only, same maths and `state_dict`, no fallback) and an inference-only quantised deployment
form.

## Maths

One table, `k = nap` probes with margins `u_j` (single probe `u = z[a]`, pair probe `u = z[a] - z[b]`; probe `j` is
bit `k-1-j` of the cell index, as in every cartridge).

1. Clamp: `m_j = max(u_j, 0)`; sort ascending, ties by probe index: `m_(1) <= ... <= m_(k)`.
2. Steps: weight `w_i = m_(i) - m_(i-1)` (`m_(0) = 0`), cell `C_i` = the bit pattern of the positive probes of rank
   `>= i`.
3. Read: `y_t = sum_i w_i W_t[C_i]`; a group sums its tables, as every cartridge.

It is the loop "read the cell of the positive probes times their smallest margin, subtract that margin, drop the
probes that reached zero, repeat" in closed form. A step with `w_i = 0` (a tie, a non-positive margin) reads nothing;
cell 0 never contributes; all margins negative gives 0.

Gradients: the cells are stop-grad. A row `W[C_i]` receives `w_i * go`; the margin of the probe at rank `r` receives
`[u > 0] (R_r - R_(r+1))` with `R_i = W[C_i] . go` and `R_(k+1) = 0` (autograd's gradient through the sort).

Options, each the identity when off (they compose; the order is affine, quantisation, threshold, shift):

| option | forward | backward |
| --- | --- | --- |
| `table_affine` | per-table, per-channel `a_t * read_t + b_t`, both zero at init (`a_t` folded into the rows: `W a`) | through `W a` |
| `table_quant` `"int8"` / `"int4"` | the effective table `v = W a` quantised: `q = clamp(rint(v * (qmax/amax)), +-qmax)`, value `q * amax/qmax`, `qmax = 127 / 7`, `amax` per (table, channel) over cells 1.. (`quant_gran="tablecol"`) or per (table, cell) row (`"row"`) | straight-through (identity w.r.t. `v`); scales not trained |
| `step_shift_levels = L` | `w -> 2**e`, `e = round(log2 w)` (mantissa compared with the float32 `2**-0.5`) clamped to `[exp_max-L+1, exp_max]`; `w < 2**(exp_max-L)` gives 0 | straight-through: rows get the rounded weight, margins the identity |
| `prune_tau = tau` | steps with `0 < w < tau` are not read; their weight goes to the nearest kept step of higher rank, or, above the highest kept step, to the highest kept step (variant "b2"); with the shift the merged weights are rounded afterwards | the gradient of the unpruned read (straight-through), unread rows included |
| `table_dropout_rate = p` | whole tables dropped, kept ones `x 1/(1-p)`, training only | through the kept tables |

Because the step weights are gaps of the sorted margins, the merged weight of a kept step telescopes to
`m_j - m_pk` (`m_pk` the margin of the previous kept step) and the highest kept step's to `m_max - m_pk`; the kernels
compute it that way, the reference sums the gaps (equal up to float rounding).

Cell total variation (`cell_tv()`, `cell_tv_penalty`): the squared differences of the Hamming-1 cell pairs of every
table except the pairs touching cell 0 (never read), divided by the number of all pairs, on the latent table.

## Options

All classes take a `LUTSpec` positionally and, besides `seed`, `weight_init_std`, `table_dropout_rate`, `index_dtype`:

| argument | default | meaning |
| --- | --- | --- |
| `probe_scope` | `"head"` | `"head"`: the probes of group `g` read its input head (the library's canonical anchors); `"global"`: any coordinate of the whole input `[h_in * d_in]` (`anchors.global_even_coverage`: one tiled `randperm` over all slots, no repeat inside a table). `anchor_a` / `anchor_b` then hold flat coordinates. Singles and pairs (`spec.anchor_mode`) both work in both scopes. |
| `table_affine` | `False` | per-table affine `aff_mult`, `aff_bias` `[G, tph, d_out]`, zero at init |
| `table_quant` | `None` | `"int8"` / `"int4"` fake quantisation (latent tables float32 or bfloat16) |
| `quant_gran` | `"tablecol"` | `"tablecol"` or `"row"` scales |
| `step_shift_levels` | `None` | `1..24` power-of-two levels of the step weights |
| `step_shift_exp_max` | `1` | the top of the exponent window (`calibrate_step_shift(x)` sets it to the least-squares best on a batch) |
| `prune_tau` | `0.0` | the step-weight threshold; a plain attribute, so a trainer may ramp it (e.g. linearly from 0) |
| `knobs` | `None` | `FusedLadderLUT` / `DeployedLadderLUT` only: `LadderKnobs` launch configuration (`LUTORCH_EX_LADDER_CUDA_*`) |

The `state_dict` keys are `weights`, `anchor_a` (`anchor_b` for pairs), `powers`, `in_head`, `out_head` and, with the
affine, `aff_mult`, `aff_bias`; identical for `LadderLUT` and `FusedLadderLUT`. The options are constructor arguments,
not state. The defaults are the plain ladder: with `probe_scope="global", table_affine=True` and the same seed the
anchors, the initial tables, the forward and every gradient are bitwise those of the research implementation the
cartridge was ported from (`test_matches_research_implementation`).

## API

```python
import torch
from spiky.lutorch_ex import LUTSpec, ProjectionMHL, FusedLadderLUT, cell_tv_penalty, export_deployment, load_deployment

spec = LUTSpec(h_in=8, h_out=8, tph=64, nap=10, d_in=48, d_out=48, anchor_mode="single")
cart = FusedLadderLUT(spec, seed=1000, probe_scope="global", table_affine=True, table_dropout_rate=0.2,
                      table_quant="int8", step_shift_levels=8, prune_tau=0.0)
ffn = ProjectionMHL(cart, d_model=384, decompress=False).cuda()         # compress Linear(384, 384), no decompress
y = ffn(torch.randn(4096, 384, device="cuda"))
loss = y.pow(2).mean() + 10.0 * cell_tv_penalty(ffn)
loss.backward()
cart.prune_tau = 0.33                                                 # e.g. at the end of a ramp
print(cart.read_stats(torch.randn(256, 8, 48, device="cuda")))       # rows read / active / positive per table
export_deployment(ffn, "ladder.lxq")                                  # int8 (or int4) tables + scales, no float table
```

`read_stats(x)` gives, per (sample, table), the rows the forward reads (`read`, after `tau` and the power-of-two
rounding), the rows of the unpruned ladder (`active`) and the positive probes (`positive`, the rows the backward
reads). `to_deployment()` quantises the effective table with the cartridge's `table_quant` (a float-trained cartridge
is quantised to int8, post-training); `load_deployment` rebuilds `DeployedLadderLUT`.

## Kernels

`cartridges/csrc/ladder.cu`, extension `lutorch_ex_ladder` (JIT-built for the visible GPU; nothing is
architecture-specific, `red.global.add.v4.f32` is used on sm_90+ and scalar atomics below).

* **Forward** (`fwd_kernel`, training and deployment; row-major). A CTA serves one group, `S` samples and the
  group's tables (a share of them, with a table split, for small batches); CTAs are ordered group-major, so the
  running CTAs' tables (one group's, 12.6 MB at the champion shape in float32) stay in L2. In rounds:
  * *items*: **one thread per (sample, table)** gathers its nap margins and ranks them in registers with a sorting
    network (4, 8, 10, 12 or 16 inputs: the smallest `>= nap`; padding probes have margin 0 and no cell bit). In rank
    order the steps are trivial: cell = suffix OR of the probe bits, weight = gap of the sorted margins. The threshold
    (b2 merge: one pass marks the kept steps, a second gives `m_j - m_prevkept`, the top one `m_max - m_prevkept`),
    the power-of-two rounding (bit operations), the dropout scale and (deployment, row scales) the dequantisation
    scale are applied there. The non-zero steps go to shared memory as `(row, weight)` items, compacted per sample by
    a segmented scan (deterministic order: tables, then ranks). Ties are not ordered by probe index here: tied probes
    only reorder zero-weight steps, which the forward does not read (the items are bit-identical to the stable
    ranking's; the backward ranks stably).
  * *rows*: the CTA's lanes form stripes of `d_out / 4` lanes (12 at d_out 48, all busy; `d_out % 4 != 0`: `d_out`
    lanes of one channel); a stripe reads an item's row with one 16-byte load per lane (8 bytes bfloat16, 4 / 2 for
    int8 / int4) and accumulates in registers; `SP` stripes share a sample and their partials are summed in shared
    memory at the end (fixed order). Pruned steps, steps rounded to 0 and dropped tables make no items.
  * the per-table affine multiplier is applied to the rows as they are read (`W a`, bit for bit the effective
    table), so no effective table is written without quantisation; with quantisation the forward reads the int8 copy
    of `Q(W a)` with its scales (4x fewer bytes; int4 values are read as int8 in training).
  * launch: 512 threads (one CTA per SM by registers, the largest L1 share) when the batch fills the GPU, else 256;
    `S` = as many samples as one round of item builders (64 tables x 8 samples at 512 threads) and the stripes allow;
    small batches first take fewer samples per CTA, then a table split (partials summed by a small kernel).
* **Backward** (table-major): a CTA serves one table and a chunk of samples (chunks chosen so that the tables in
  flight fit in a quarter of L2); a team of 16 lanes per (sample, table) ranks the margins with an all-pairs
  comparison (nap shuffles, ties by probe index); lane `l` owns the 4-channel chunks `l, l+16, ...`; per sample the
  positive steps' rows are read once (unrolled slots, all loads in flight before the 16-lane butterflies that give
  `R_i`; the affine multiplier folded in when the forward folded it), the margin gradients `R_i - R_succ` (the
  successor is the probe whose below-set is this probe's plus itself) go to the input gradient with global
  reductions, `w_i * go` to the table gradient with one `red.global.add.v4.f32` per lane. A finalize kernel applies
  the straight-through fold (`gW = gE a` in the latent dtype, `ga = sum_cells gE W`).
* **Effective table**: with quantisation, one prep kernel writes `Q(W a)` (read by the backward) and its int8 copy
  and scales (read by the forward) per call; inference without grad caches them between calls (and, affine only,
  the float effective table, which saves the forward the per-row multiply).
* **Deployment** (`ladder_deploy_fwd`): the same forward on the int8 / int4 table; row scales fold into the item's
  weight, (table, channel) scales multiply the row's 4 values (one cached 16-byte load); with power-of-two step
  weights the products `w q` are exact.

Choices measured on the way (H100, shared GPU): a shared-memory float `atomicAdd` compiles to a compare-and-swap loop
on sm_90 (`ATOMS.CAST.SPIN`), 2x slower than global vector reductions for the table gradient; a per-CTA counting sort
of the steps by cell (no float atomics) lost to its per-sub-chunk overhead (the gradient of one table, 196 KB, leaves
room for only 64 samples per sub-chunk); lanes owning whole rows (16-byte loads from 16 different rows) were bound
by L1 wavefronts (6x more than lanes sharing a row); half-warp shuffle masks made the compiler add a divergence
check (about 10 instructions) to every shuffle; a data-dependent `c ? a : b` between registers compiled into
divergent branches with register moves (bitwise selects fix it); searching the successor inside the rank loop cost
40 instructions per probe.

Forward choices measured on the RTX 5090 (kernel only, B = 16,384, champion shape):

* Ranking, per (sample, table), one thread per table, 16 tables per thread from registers (`benchmarks/ladder_ranking/rank_bench.py`;
  forward items checked equal to the research ranking on N(0, 1) and on heavily tied margins), ns per table over
  the GPU / static SASS instructions:

  | method | nap 8 | nap 10 | nap 16 |
  | --- | --- | --- | --- |
  | research all-pairs rank count, array sized 16, runtime nap | 0.026 / - | 0.038 / - | 0.067 / - |
  | the same, array sized nap | 0.0085 / ~1300 | 0.0133 / ~2000 | 0.034 / - |
  | all-pairs, one compare per unordered pair | 0.0047 / ~820 | 0.0074 / ~1280 | 0.018 / ~3200 |
  | successive minima of the positive probes (early exit) | 0.0054 | 0.0081 | 0.019 |
  | **sorting network on (margin, probe bit)** (19 / 29 / 63 compare-exchanges) | **0.0028 / ~160** | **0.0039 / ~220** | **0.0075 / ~460** |
  | sorting network, ties by probe index | 0.0037 / ~220 | 0.0070 / ~380 | 0.0128 / ~700 |
  | sorting network + tau merge + power-of-two | 0.0071 | 0.0095 | 0.017 |

  At the champion shape (8.4 M (sample, table) per step) the network costs ~0.03 ms against ~0.32 ms for the research
  ranking. A packed 32-bit (margin, index) key would replace compare + select by one integer min / max, but needs
  4 index bits out of the mantissa: the order of nearly equal margins would change, not bit-identical; a 64-bit key
  costs as much as the pair.
* Phase split (CUDA events on kernel variants without the row loads / without the item build, since Nsight Compute
  counters need admin rights on this worker): before (16-lane teams) 1.69 ms = 0.07 staging and output + 0.72 ranking
  and step walking + 0.89 row reads; research 1.24 ms = 0.18 + 0.43 + 0.63; now 1.11 ms (1.17 with the affine
  folded) = 0.07 + 0.22 items + ~0.82 rows. The rows are at the L2 ceiling: random 192-byte rows from a 12.6 MB
  L2-resident region stream at ~8 TB/s on this GPU (microbenchmark), the forward reads 8.1 GB of rows at ~9 TB/s
  (some L1 hits).
* 512 threads (1 CTA per SM, registers ~110) beat 256 by 2-8%, 128 and 384 lose; a register cap (64-96) for more
  CTAs per SM, a smaller shared-memory carve-out, fewer item builders per round, and persistent CTAs that prefetch
  the next round's margins during the row reads did not help (within +-3% or worse).
* Folding the affine multiplier into the reads costs ~0.07 ms of kernel time and saves the 0.12 ms effective-table
  pass and 96 MiB; reading the int8 copy makes the quantised forwards faster than the float ones.

## Tests

`tests/test_ladder_reference.py` (the closed form against the literal loop for every option, ties, all-negative,
all-positive, all-equal, tau pruning every step; gradcheck; the closed-form gradient; the straight-through gradients
of tau / shift / quantisation; cell-TV; anchors; state_dict; the research implementation, when
`LUTORCH_EX_LADDER_ORACLE` points to its `pareto16` package), `tests/test_ladder_fused.py` (fused against reference,
forward and every gradient, every option combination, edge cases, launch variants, B = 16,384 and 24,576 at the
champion shape, low precision, refusals, a missing extension, the cell-TV kernel, Lion and SGD+momentum on bfloat16
latent tables) and `tests/test_ladder_deploy.py` (deployment against the fake-quant training forward, the CUDA kernel
against the CPU definition, B = 1 / 64 / 4096, the integer shift path, export / load with and without decompress).

```bash
PYTHONPATH=src python -m pytest src/spiky/lutorch_ex/tests/test_ladder_reference.py \
    src/spiky/lutorch_ex/tests/test_ladder_fused.py src/spiky/lutorch_ex/tests/test_ladder_deploy.py -q
```

## Benchmark

`benchmarks/bench_ladder.py` times the champion layer (`LUTSpec(8, 8, 64, 10, 48, 48, single)`, global probes, 512
tables of 1024 x 48) on one GPU: training at B = 16,384 and 24,576 for each option combination (fwd / bwd / step ms,
peak MiB, rows read, and the forward's *logical* GB/s: the row bytes its loads request per second, mostly served by L2
and L1, not DRAM traffic), inference at B = 1, 64, 4,096
(the fused class and the deployed int8 / int4 / shift / tau forms), and, when given, the research fused ladder as the
baseline. It prints the GPU, warns when the GPU was busy before the run, and writes `<out>.json` / `<out>.csv`.

From a fresh clone (CUDA toolkit with `nvcc` matching torch's CUDA major version, e.g. 13.0; builds for the visible
GPU: sm_90 H100, sm_120 RTX 5090):

```bash
git clone https://github.com/anatoli-starostin/spiky.git && cd spiky && git checkout feature/lutorch_ex-ladder
python -m venv .venv && . .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.9.1 && pip install ninja setuptools numpy
export CUDA_HOME=/usr/local/cuda TORCH_EXTENSIONS_DIR=$PWD/.torch_ext
PYTHONPATH=src python -m spiky.lutorch_ex.benchmarks.bench_ladder --out ladder_bench \
    [--baseline-dir <directory holding the research pareto16 package>] [--quick] [--reference]
```

The first call builds the extension (about 1.5 minutes). The run takes a few minutes (`--quick`: under one).

## Numbers

### RTX 5090 (clean GPU), after the forward rewrite

`bench_ladder.py --baseline-dir ...` on an RTX 5090 (sm_120, 170 SMs, 96 MiB L2; torch 2.9.1+cu130), idle before the
run (nvidia-smi: 0%, no other process). "before" is the same benchmark at f6a61bcd (16-lane-team forward), "research"
the fused ladder kernel the cartridge was ported from. Champion layer, `x ~ N(0, 1)`. Training, ms (forward includes
everything the cartridge runs: dropout mask, effective-table prep, kernels):

| B | option | fwd before | fwd now | bwd before | bwd now | step now | peak MiB | rows read |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16,384 | research (affine, dropout 0.2) | 1.42 | 1.42 | 7.05 | 7.05 | 8.47 | 568 | |
| 16,384 | plain | 1.77 | **1.29** | 5.27 | 5.24 | 6.52 | 240 | 5.00 |
| 16,384 | affine, dropout 0.2 (champion) | 1.87 | **1.16** | 4.65 | 4.64 | 5.81 | 248 | 5.00 |
| 16,384 | + int8 | 1.96 | **1.08** | 4.65 | 4.60 | 5.68 | 344 | 5.00 |
| 16,384 | + int4 | 1.96 | **1.08** | 4.64 | 4.60 | 5.68 | 344 | 5.00 |
| 16,384 | + int4, row scales | 1.92 | **1.06** | 4.65 | 4.58 | 5.64 | 344 | 5.00 |
| 16,384 | + shift (8 levels) | 1.92 | **1.15** | 4.63 | 4.61 | 5.76 | 248 | 4.88 |
| 16,384 | + tau 0.33 | 1.36 | **0.59** | 4.65 | 4.60 | 5.19 | 248 | 1.67 |
| 16,384 | + int8 + shift + tau 0.33 | 1.53 | **0.83** | 4.60 | 4.52 | 5.36 | 344 | 1.67 |
| 16,384 | bfloat16 latent table + int8 | 1.90 | **1.02** | 4.51 | 4.49 | 5.51 | 296 | 5.00 |
| 16,384 | bfloat16 input | 1.88 | **1.16** | 4.54 | 4.56 | 5.72 | 260 | 5.00 |
| 24,576 | research (affine, dropout 0.2) | 2.07 | 2.07 | 10.20 | 10.20 | 12.27 | 756 | |
| 24,576 | plain | 2.65 | **1.93** | 8.04 | 7.84 | 9.77 | 264 | 4.99 |
| 24,576 | affine, dropout 0.2 (champion) | 2.71 | **1.77** | 6.92 | 6.85 | 8.63 | 276 | 4.99 |
| 24,576 | + int8 | 2.80 | **1.48** | 6.92 | 6.79 | 8.27 | 372 | 4.99 |
| 24,576 | + int4 | 2.80 | **1.47** | 6.92 | 6.78 | 8.25 | 372 | 4.99 |
| 24,576 | + int4, row scales | 2.77 | **1.45** | 6.94 | 6.72 | 8.17 | 372 | 4.99 |
| 24,576 | + shift (8 levels) | 2.79 | **1.76** | 6.89 | 6.78 | 8.54 | 276 | 4.86 |
| 24,576 | + tau 0.33 | 1.94 | **0.88** | 6.90 | 6.78 | 7.66 | 276 | 1.67 |
| 24,576 | + int8 + shift + tau 0.33 | 2.15 | **1.11** | 6.85 | 6.66 | 7.76 | 372 | 1.67 |
| 24,576 | bfloat16 latent table + int8 | 2.75 | **1.41** | 6.78 | 6.69 | 8.10 | 324 | 4.99 |
| 24,576 | bfloat16 input | 2.72 | **1.77** | 6.74 | 6.71 | 8.48 | 294 | 4.99 |

(The "plain" rows read every table: no dropout. Peak memory fell by 96 MiB where the affine multiplier is now folded
into the reads instead of writing an effective table.)

Inference (eval, no grad), ms per call, before -> now:

| B | research (float32) | fused (float32 table) | deployed int8 | deployed int4 | int8 + shift 8 | int8 + tau 0.33 | int4 + shift + tau 0.33 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.155 | 0.021 -> 0.020 | 0.020 -> 0.009 | 0.020 -> 0.009 | 0.021 -> 0.009 | 0.014 -> 0.009 | 0.015 -> 0.009 |
| 64 | 0.166 | 0.022 -> 0.017 | 0.022 -> 0.010 | 0.022 -> 0.009 | 0.023 -> 0.010 | 0.015 -> 0.008 | 0.017 -> 0.008 |
| 4,096 | 0.504 | 0.506 -> **0.346** | 0.536 -> **0.215** | 0.545 -> **0.210** | 0.593 -> **0.219** | 0.358 -> **0.129** | 0.403 -> **0.134** |

Forward kernel alone (CUDA events, B = 16,384, affine as a precomputed table, dropout 0.2): before 1.69 ms, research
1.24, now 1.11 (split in [Kernels](#kernels)). How `tau` scales now: a linear fit of the training forward over the
rows read gives `fwd ~ 0.30 ms + 0.17 ms x rows per table` (before: `~1.1 ms + 0.15 ms x rows`), so `tau = 0.33`
(1.67 of 5 rows) takes the forward from 1.16 to 0.59 ms (before: 1.87 to 1.36). The fixed part is the dropout mask,
the item build (0.22 ms) and the output; the per-row part is the L2 traffic (8.1 GB of rows per forward at 5 rows).

### H100 (shared GPU), before the forward rewrite

Measured with `bench_ladder.py` on an H100 80GB HBM3 (sm_90, torch 2.9.1+cu130) that another job kept 85-100% busy:
**shared GPU, indicative only**. The numbers of record will come from re-runs of the benchmark on clean H100 and
RTX 5090 machines. Champion layer (512 tables of 1024 x 48, nap 10, global single probes), `x ~ N(0, 1)`;
"research" is the fused ladder kernel the cartridge was ported from (same maths, `--baseline-dir`).

Training step (forward + backward of the cartridge), ms and peak MiB above the inputs:

| B | option | fwd | bwd | step | peak MiB | rows read / active per table |
| --- | --- | --- | --- | --- | --- | --- |
| 16,384 | research (affine, dropout 0.2) | 7.65 | 21.98 | 29.63 | 568 | |
| 16,384 | plain | 4.98 | 9.79 | 14.77 | 240 | 5.00 / 5.00 |
| 16,384 | affine, dropout 0.2 (the research config) | 4.85 | 10.36 | **15.21** | 344 | 5.00 / 5.00 |
| 16,384 | + int8 | 5.35 | 10.38 | 15.73 | 344 | 5.00 / 5.00 |
| 16,384 | + int4 | 5.23 | 10.44 | 15.67 | 344 | 5.00 / 5.00 |
| 16,384 | + int4, row scales | 5.15 | 10.61 | 15.77 | 344 | 5.00 / 5.00 |
| 16,384 | + shift (8 levels) | 5.67 | 10.63 | 16.30 | 344 | 4.87 / 5.00 |
| 16,384 | + tau 0.33 | 5.16 | 10.19 | 15.35 | 344 | 1.67 / 5.00 |
| 16,384 | + int8 + shift + tau 0.33 | 5.75 | 10.69 | 16.43 | 344 | 1.67 / 5.00 |
| 16,384 | bfloat16 latent table + int8 | 5.14 | 10.14 | 15.28 | 296 | 5.00 / 5.00 |
| 16,384 | bfloat16 input | 4.93 | 10.00 | 14.92 | 356 | 5.00 / 5.00 |
| 24,576 | research (affine, dropout 0.2) | 11.23 | 31.30 | 42.53 | 756 | |
| 24,576 | affine, dropout 0.2 | 7.38 | 15.76 | **23.14** | 372 | 5.00 / 5.00 |
| 24,576 | + int8 + shift + tau 0.33 | 8.54 | 16.06 | 24.60 | 372 | 1.67 / 5.00 |
| 4,096 | PyTorch reference (`LadderLUT`, eager) | 52.26 | 21.47 | 73.73 | 1500 | |
| 4,096 | fused | 1.61 | 3.13 | 4.75 | 302 | |

Inference (eval, no grad), ms per call:

| B | research (float32) | fused (float32 table) | deployed int8 | deployed int4 | int8 + tau 0.33 | int4 + shift + tau 0.33 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.300 | 0.029 | 0.027 | 0.027 | 0.020 | 0.022 |
| 64 | 0.480 | 0.034 | 0.031 | 0.031 | 0.024 | 0.026 |
| 4,096 | 2.341 | 1.416 | 1.62 | 1.68 | 1.41 | 1.66 |

Kernel time alone (ncu, B = 16,384, same GPU): forward 2.6 ms (research 3.7), backward 6.2 ms with 1 sample chunk and
about 25% less with the default L2-aware chunks (research 11.4 ms plus its per-probe gradient reduction); the
effective-table prep 0.13 ms and the finalize 0.23 ms per step with the affine or quantisation.

Reads with `tau`: the forward reads only the kept steps (`read_stats`): at `tau = 0.33` on `N(0, 1)` inputs 1.67 of
5.0 active rows per table (-67%). On a trained model the fraction depends on its margin distribution. The training
forward reads the kept rows but the backward reads all positive steps (straight-through), so `tau` mainly pays off in
deployment.

Bandwidth: the forward's row traffic corresponds to about 1.3 TB/s at the champion shape (40% of the H100's
3.35 TB/s DRAM peak, `fwd GB/s` in the benchmark); the rows come mostly from L2 (one group's tables, 12.6 MB, are
resident at a time; ncu: L2 hit rate 94%, DRAM throughput 7%).

### What limits further gains

* **Forward: L2 bandwidth.** After the rewrite the forward's row reads run at the L2 ceiling of random 192-byte rows
  (about 8-9 TB/s on the RTX 5090); only fewer bytes help (`tau`, int8 / int4 tables, a bfloat16 latent table) or
  more L1 hits. The item build (0.22 ms at B = 16,384) overlaps only partly with other CTAs' reads.
* **(H100 notes below are from before the forward rewrite.) Ranking, not bandwidth.** Every kernel was
  instruction-bound (ncu: SM throughput 70-78%, memory 30-60%). Per
  (sample, table) the team spends about 110-130 warp-instructions ranking the nap = 10 margins (an all-pairs loop:
  nap shuffles of ~11 instructions) against about 25 per row read (one 16-byte load and 4 FMAs per lane). That is
  why `tau` and int8 / int4 tables save memory traffic but barely time on this shape: they shrink the cheap part.
  The remaining levers are in the ranking: a 16-lane bitonic sort (~20% fewer instructions at nap 10, ~45% at
  nap <= 8), or three nap-10 tables per warp (30 of 32 lanes busy instead of 20).
* **Backward scatter.** The table gradient takes one 16-byte `red.global.add` per lane per positive step (6.4 GB of
  reductions per step at B = 16,384); shared-memory float atomics are a compare-and-swap loop on sm_90 and a
  per-CTA sort by cell does not amortise. The next step would be a tensor-core formulation of the per-table
  `A^T go` product (dense `A` tiles of one-hot steps: ~0.8 TFLOP per step in bfloat16, three-term split for float32
  accuracy).
* **Small batches** (B = 1, 64) are launch-bound (~20-30 us: one prep-free kernel per call); CUDA graphs would remove
  the Python and launch overhead.

## Limits and what is left

* Fused / deployed kernels: `nap <= 16`, `d_out <= 256` (deployment: a multiple of 4); float32 / bfloat16 / float16
  input, float32 / bfloat16 table.
  Anything else raises, naming the case.
* PyTorch's `embedding_bag` backward fails on the reference at 24,576 samples x 512 tables of 10 steps; the reference
  then has to run in chunks (the tests do).
