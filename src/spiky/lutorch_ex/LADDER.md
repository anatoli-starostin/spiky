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

* **Team of 16 lanes per (sample, table).** Lane `j < nap` loads probe `j`'s margin; an all-pairs comparison (nap
  shuffles, registers only) gives each lane its probe's rank mask, step weight, step cell (a bit reversal of
  "positive and not ranked below") and the probe of the next rank. The threshold and the power-of-two rounding are a
  few more instructions. Nothing per probe touches global memory.
* **Rows**: lane `l` owns the 4-channel chunks `l, l+16, ...`; a step's row is one coalesced 16-byte load per lane
  (8 bytes bfloat16, 4 / 2 bytes int8 / int4) and its contribution stays in the lane's registers. The two teams of a
  warp step through the union of their steps with full-warp shuffles (no divergence handling).
* **Forward** (row-major): a CTA serves one group and `NT / split` samples, whose input rows it stages in shared
  memory; CTAs are ordered group-major, so the running CTAs' tables (one group's, 12.6 MB at the champion shape in
  float32) stay in L2. Pruned steps, steps rounded to 0 and dropped tables are not read.
* **Backward** (table-major): a CTA serves one table and a chunk of samples; per sample the positive steps' rows are
  read once (unrolled slots so all loads are in flight), `R_i` by one 16-lane reduce-scatter, the margin gradients go
  to the input gradient with global reductions, `w_i * go` to the table gradient with one `red.global.add.v4.f32` per
  lane (the table-major order keeps the tables in flight in L2). A finalize kernel applies the straight-through fold
  (`gW = gE a` in the latent dtype, `ga = sum_cells gE W`).
* **Effective table**: with the affine or the quantisation, one prep kernel writes `Q(W a)` per call (scales computed
  inside); inference without grad caches it between calls.
* **Deployment** (`ladder_deploy_fwd`): the forward on the int8 / int4 table; with power-of-two step weights the
  per-table sum is an exact int32 sum of `q << (e - e_lo)` (the multiply is a shift), scaled once per table and
  channel; with row scales the scale folds into the step weight.

Choices measured on the way (H100, shared GPU): a shared-memory float `atomicAdd` compiles to a compare-and-swap loop
on sm_90 (`ATOMS.CAST.SPIN`), 2x slower than global vector reductions for the table gradient; a per-CTA counting sort
of the steps by cell (no float atomics) lost to its per-sub-chunk overhead (the gradient of one table, 196 KB, leaves
room for only 64 samples per sub-chunk); lanes owning whole rows (16-byte loads from 16 different rows) were bound
by L1 wavefronts (6x more than lanes sharing a row); half-warp shuffle masks made the compiler add a divergence
check (about 10 instructions) to every shuffle.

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
peak MiB, rows read, forward GB/s and its fraction of the device's peak DRAM bandwidth), inference at B = 1, 64, 4,096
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

Measured on an H100 80GB HBM3 that another job kept 85-100% busy (**shared GPU, indicative only**); the numbers of
record will come from re-runs of the benchmark on clean H100 / RTX 5090 machines.

*(filled in below)*

## Limits and what is left

* Fused / deployed kernels: `nap <= 16`, `d_out <= 256` (deployment: a multiple of 4), an input of at most the
  shared-memory size per sample (55k values on an H100); float32 / bfloat16 / float16 input, float32 / bfloat16 table.
  Anything else raises, naming the case.
* PyTorch's `embedding_bag` backward fails on the reference at 24,576 samples x 512 tables of 10 steps; the reference
  then has to run in chunks (the tests do).
