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
| `prune_frac` | `0.0` | the table-level read cut `p` (`< 1`; exclusive with `prune_tau`): in each (sample, table) the `floor(p * n + 0.5)` smallest of its `n` active steps (ties: lower rank first; float32, as the kernel) are not read, their weight merged by the b2 rule of `tau`; straight-through backward. A plain attribute (ramp it). See "Table-level cut" below. |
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

### Tables as matrices, external optimizers (Muon)

`cart.table_matrix_view()` returns a `TableMatrixView`: the trained table parameter `param` (`cart.weights`,
`[G, tph, K = 2**nap, d_out]`; the latent weights when `table_quant` is set, float32 or bfloat16, the plain table
otherwise), the per-table matrix shape `(G * tph, K, d_out)` (table `t` of group `g` is matrix `g * tph + t`, rows =
cells, columns = output channels), its element strides `(K * d_out, d_out, 1)` and `never_read_rows = (0,)`.
`matrices()` / `grad_matrices()` are `Tensor.view`s of the parameter / of its gradient (no copy; the gradient has the
parameter's shape and contiguous layout, so the same view applies; cell 0's gradient is zero up to rounding).

`spiky.lutorch_ex.TableMuon` is Muon per table on that view (Nesterov momentum 0.95, 5 bfloat16 Newton-Schulz steps
batched over the tables on the `d_out x d_out` side, `p -= lr * scale * O` with `scale = max(1, K / d_out) ** 0.5` or an
explicit one, cell-0 gradient zeroed, no weight decay). Zero momentum rows give exactly zero update rows.

```python
from spiky.lutorch_ex import TableMuon
tmuon = TableMuon.for_cartridges([cart], lr=7e-4)          # tables only; affine, projections etc. on another optimizer
others = torch.optim.AdamW([p for n, p in ffn.named_parameters() if not n.endswith("cartridge.weights")], lr=3e-4)
```

Row (visit) normalisation, `TableMuon(..., visitnorm=...)`: a row's gradient is a sum over the step's reads of that
cell, so hot cells dominate the orthogonalised update. Before the momentum each row is rescaled: `"count1"`
`G_c / max(n_c, 1)`, `"count05"` `G_c / sqrt(max(n_c, 1))`, or `"rowrms"` `G_c / sqrt(EMA_0.95(mean G_c^2) + eps)`
(bias-corrected, no counts); None (default) is the plain recipe, bit for bit. `n_c` comes from the cartridge's visit
counts: `cart.track_visits = True` (set by `for_cartridges` for the count variants) makes every training read add, per
cell, the (sample, step) terms whose row gets a non-zero gradient weight -- the fused class in its backward kernel (one
int32 atomic per gradient row term: +4% backward time at the champion shape, H100), the reference class with a
`bincount` of its forward cells -- accumulated over micro-batches until `take_visit_counts()` returns `[G, tph, K]` and
resets them. Unvisited rows are divided by 1 (a regulariser's gradient, e.g. the cell TV, stays unscaled).

Cached derived state: `FusedLadderLUT` keeps, for no-grad forwards with the affine or quantisation on, the effective
table (affine folded; quantised: its int8 copy and scales). The cache key holds the optimizer-step epoch
(`optimizer_steps()`, bumped by a global `torch.optim` step post-hook on EVERY optimizer step, fused / foreach AdamW,
Muon, any `torch.optim.Optimizer` subclass) and the module's generation (`invalidate_caches()`, also called by
`load_state_dict`); the tensors' `_version` is only an extra key (a fused kernel or a write through `.data` does not
bump it). After an in-place write outside an optimizer step, call `cart.invalidate_caches()` or
`invalidate_table_caches(model)`. `to_deployment()` is rebuilt on every call.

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
against the CPU definition, B = 1 / 64 / 4096, the integer shift path, export / load with and without decompress)
and `tests/test_ladder_muon.py` (the matrix view round trip and the gradient layout, reference and fused, float32 and
bfloat16, plain and int8; the inference cache after fused / foreach / for-loop AdamW, SGD, TableMuon, a custom
optimizer writing through `.data`, manual in-place writes and `load_state_dict`; the deployment export after an update;
TableMuon against a per-table Newton-Schulz loop, zero rows, orthogonality, a bfloat16 training run) and
`tests/test_ladder_muon_visitnorm.py` (visit counts, reference and fused, every option and launch variant, against a
naive count from the ladder steps, accumulation / reset; the row-normalised update against a hand-written reference for
each variant; zero rows; `visitnorm=None` bit-identical to the TableMuon of f4acf35e).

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
By default it also times the confidence cartridge at the same shape and prints a side-by-side summary
([Ladder vs confidence](#ladder-vs-confidence-rtx-5090)); `--no-confidence` skips that part.

From a fresh clone (CUDA toolkit with `nvcc` matching torch's CUDA major version, e.g. 13.0; builds for the visible
GPU: sm_90 H100, sm_120 RTX 5090):

```bash
git clone https://github.com/anatoli-starostin/spiky.git && cd spiky && git checkout feature/lutorch_ex-ladder-fwd      # feature/lutorch_ex-ladder once merged
python -m venv .venv && . .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.9.1 && pip install ninja setuptools numpy
export CUDA_HOME=/usr/local/cuda TORCH_EXTENSIONS_DIR=$PWD/.torch_ext
PYTHONPATH=src python -m spiky.lutorch_ex.benchmarks.bench_ladder --out ladder_bench \
    [--baseline-dir <directory holding the research pareto16 package>] [--quick] [--reference] [--no-confidence]
```

The first call builds the ladder extension (about 1.5 minutes) and, with the confidence part, the
`lutorch_ex_fused_confidence` and `lutorch_ex_pow2_int8_read` extensions (about 30-60 s each; the int8 read builds for
sm_90 and sm_120 only). The run takes about 5 minutes (`--quick`: about one).

## Numbers

### RTX 5090 (clean GPU), rerun at 4504cf19 (table-level cut)

`bench_ladder.py --baseline-dir ...` at 4504cf19 on the same RTX 5090 (sm_120, torch 2.9.1+cu130), idle before each
run (nvidia-smi 0%, 34 MiB, no process), two repeats. The repeats agree within 0.4% (median; at most 7% on the
launch-bound B = 1 / 64 rows), and every row reproduces the tables below (74e42b74 / cbc065d1) within 3%: the
`prune_frac` code path costs nothing when `p = 0`. Mean of the two repeats, ms:

| B | cartridge | fwd | bwd | step | peak MiB |
| --- | --- | --- | --- | --- | --- |
| 16,384 | research (affine, dropout 0.2) | 1.42 | 7.06 | 8.47 | 568 |
| 16,384 | ladder plain | 1.29 | 5.26 | 6.54 | 240 |
| 16,384 | ladder champion (affine, dropout 0.2) | 1.17 | 4.67 | **5.83** | 248 |
| 16,384 | ladder + int8 | 1.08 | 4.61 | 5.69 | 344 |
| 16,384 | ladder + int4 | 1.08 | 4.61 | 5.69 | 344 |
| 16,384 | ladder + tau 0.33 | 0.61 | 4.61 | 5.22 | 248 |
| 16,384 | ladder + int8 + shift + tau 0.33 | 0.85 | 4.53 | 5.38 | 344 |
| 16,384 | ladder bf16 latent + int8 | 1.02 | 4.50 | 5.52 | 296 |
| 16,384 | conf n=2 (single nap 10, global) | 0.85 | 2.49 | **3.33** | 504 |
| 16,384 | conf n=1 (single nap 10, global) | 0.67 | 1.74 | 2.41 | 504 |
| 16,384 | conf p2_int8 STE n=2 (pairs nap 8) | 0.72 | 2.63 | 3.35 | 464 |
| 24,576 | research (affine, dropout 0.2) | 2.08 | 10.22 | 12.30 | 756 |
| 24,576 | ladder plain | 1.93 | 7.87 | 9.80 | 264 |
| 24,576 | ladder champion (affine, dropout 0.2) | 1.78 | 6.87 | **8.65** | 276 |
| 24,576 | ladder + int8 | 1.48 | 6.80 | 8.28 | 372 |
| 24,576 | ladder + int4 | 1.48 | 6.81 | 8.29 | 372 |
| 24,576 | ladder + tau 0.33 | 0.91 | 6.79 | 7.71 | 276 |
| 24,576 | ladder + int8 + shift + tau 0.33 | 1.14 | 6.67 | 7.81 | 372 |
| 24,576 | ladder bf16 latent + int8 | 1.42 | 6.70 | 8.12 | 324 |
| 24,576 | conf n=2 (single nap 10, global) | 1.22 | 3.70 | **4.92** | 709 |
| 24,576 | conf n=1 (single nap 10, global) | 0.96 | 2.50 | 3.46 | 709 |
| 24,576 | conf p2_int8 STE n=2 (pairs nap 8) | 1.08 | 3.93 | 5.00 | 685 |

Inference (eval, no grad), ms per call:

| cartridge | B = 1 | B = 64 | B = 4,096 |
| --- | --- | --- | --- |
| research, float32 | 0.155 | 0.166 | 0.503 |
| ladder fused, float32 table (affine) | 0.020 | 0.018 | 0.347 |
| ladder deployed int8 | 0.010 | 0.010 | 0.216 |
| ladder deployed int4 | 0.009 | 0.010 | 0.210 |
| ladder deployed int8 + tau 0.33 | 0.010 | 0.008 | 0.133 |
| conf fused float32, n=2 (single nap 10) | 0.017 | 0.023 | 0.266 |
| conf deployed p2 int8, n=2 (pairs nap 8) | 0.014 | 0.022 | 0.124 |
| conf deployed p2 int8, n=1 (pairs nap 8) | 0.014 | 0.016 | 0.097 |

Ladder over research per step: 1.45x (16,384) and 1.42x (24,576); conf n=2 over the ladder champion: 1.75x / 1.76x.
The `prune_frac` rerun is in [Table-level cut](#table-level-cut-prune_frac-rtx-5090). Logs, JSON / CSV of both repeats,
the mean (`summary_5090.json`, `summary.py`), the tau sweep and the test log:
`benchmarks/results_ladder_2026-12-12_5090/`. Tests on sm_120 at 4504cf19, the whole `lutorch_ex` suite with the
research oracle set: 2258 passed (ladder files 569).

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

### Ladder vs confidence (RTX 5090)

`bench_ladder.py` (confidence part on by default) on the same idle RTX 5090 (nvidia-smi 0%, 34 MiB before the run;
benchmark code at cbc065d1 plus the confidence section), `x ~ N(0, 1)`, tables `~N(0, 0.02)`. Speed only: which
cartridge models better is not measured here.

Confidence setup: the champion's shape -- 8 groups x tph 64 = 512 tables, d_out 48, the same `[B, 8, 48]` input seen
as one 384-wide head (`LUTSpec(h_in=1, h_out=8, tph=64, d_in=384, d_out=48)`, a fan-out: every group's probes may read
any of the 384 coordinates, the conf family's form of global probes; its own anchor draw, not
`global_even_coverage`). `FusedConfidenceLUT` takes the champion's single anchors and nap 10.
`FusedQuantisedConfidenceLUT` and `DeployedQuantisedConfidenceLUT` (the pow2 int8 read) cover only pairs anchors and
nap <= 8, so their rows use the closest geometry they run, **pairs nap 8** (256-cell tables, 4x smaller), and a float32
`FusedConfidenceLUT` row at pairs nap 8 separates quantisation from geometry. Options are the classes' defaults:
`beta_init 2.0, gamma_init 1.0, read_tau_init 0.5` (n = 2), learnable `beta / gamma / tau`, no table dropout,
`quant_mode "p2_int8"` without overrides, default `CudaKnobs`; `read_top_n` has no default: 2 (the README's examples)
and 1. There is no int4 confidence form. The ladder rows are the same run's (they reproduce the table above).

Training, ms (fwd / bwd / step) and peak MiB:

| cartridge | B = 16,384 | peak | B = 24,576 | peak |
| --- | --- | --- | --- | --- |
| ladder plain (no dropout) | 1.29 / 5.16 / 6.45 | 240 | 1.95 / 7.91 / 9.86 | 264 |
| ladder champion (affine, dropout 0.2) | 1.16 / 4.61 / 5.78 | 248 | 1.77 / 6.86 / 8.63 | 276 |
| ladder + int8 (STE) | 1.08 / 4.60 / 5.68 | 344 | 1.48 / 6.79 / 8.27 | 372 |
| ladder + int4 (STE) | 1.08 / 4.60 / 5.67 | 344 | 1.48 / 6.78 / 8.26 | 372 |
| ladder + tau 0.33 | 0.59 / 4.57 / 5.15 | 248 | 0.89 / 6.81 / 7.69 | 276 |
| ladder bf16 latent + int8 | 1.02 / 4.50 / 5.52 | 296 | 1.41 / 6.79 / 8.20 | 324 |
| **conf n=2** (single nap 10, global) | 0.86 / 2.48 / **3.33** | 504 | 1.21 / 3.63 / **4.84** | 709 |
| conf n=1 (single nap 10, global) | 0.67 / 1.73 / 2.40 | 504 | 0.95 / 2.49 / 3.45 | 709 |
| conf n=2, bf16 latent | 0.57 / 2.43 / 3.01 | 552 | 0.85 / 3.57 / 4.42 | 757 |
| conf n=2, per-head probes (h_in = 8, d_in = 48) | 0.50 / 2.15 / 2.64 | 144 | 0.74 / 3.05 / 3.78 | 169 |
| conf n=2, float32 (pairs nap 8, global) | 0.67 / 2.25 / 2.91 | 432 | 1.01 / 3.33 / 4.34 | 637 |
| conf p2_int8 STE n=2 (pairs nap 8) | 0.72 / 2.62 / 3.35 | 464 | 1.08 / 3.92 / 5.00 | 685 |
| conf p2_int8 STE n=1 (pairs nap 8) | 0.51 / 1.62 / 2.13 | 464 | 0.76 / 2.41 / 3.17 | 685 |

Inference (eval, no grad), ms per call:

| cartridge | B = 1 | B = 64 | B = 4,096 |
| --- | --- | --- | --- |
| ladder fused, float32 table (affine) | 0.020 | 0.017 | 0.348 |
| ladder deployed int8 | **0.009** | 0.010 | 0.216 |
| ladder deployed int4 | 0.010 | **0.009** | 0.210 |
| ladder deployed int8 + tau 0.33 | 0.009 | 0.008 | 0.128 |
| conf fused float32, n=2 (single nap 10) | 0.017 | 0.024 | 0.265 |
| conf fused float32, n=1 (single nap 10) | 0.017 | 0.018 | 0.189 |
| conf fused float32, n=2 (pairs nap 8) | 0.018 | 0.023 | 0.164 |
| conf deployed p2 int8, n=2 (pairs nap 8) | 0.013 | 0.022 | 0.124 |
| conf deployed p2 int8, n=1 (pairs nap 8) | 0.014 | 0.016 | **0.096** |

Reads, sizes and the forward's logical GB/s (B = 16,384 training, B = 4,096 inference):

| cartridge | rows per (sample, table) | bytes per (sample, table) | parameters | table / payload | logical GB/s |
| --- | --- | --- | --- | --- | --- |
| ladder champion, float32 | 5.0 (positive steps; x 0.8 kept) | 960 | 25,214,976 | 96.0 MiB | 5,530 (train) / 5,790 (infer) |
| ladder int8 (training reads the int8 copy) | 5.0 | 240 | 25,214,976 | 24.1 MiB deployed | 1,490 / 2,330 |
| ladder int4 deployed | 5.0 | 120 | | 12.1 MiB deployed | 1,200 |
| ladder + tau 0.33 (float32 / int8) | 1.67 | 320 / 80 | 25,214,976 | 96.0 / 24.1 MiB | 3,640 / 1,310 |
| conf n=2, float32, nap 10 | 2 | 384 | 25,165,827 | 96.0 MiB | 3,760 / 3,030 |
| conf n=1, float32, nap 10 | 1 | 192 | 25,165,826 | 96.0 MiB | 2,410 / 2,130 |
| conf n=2, float32, pairs nap 8 | 2 | 384 | 6,291,459 | 24.0 MiB | 4,840 / 4,920 |
| conf p2_int8 STE n=2 (training reads the float32 master) | 2 | 384 | 6,291,459 | 24.0 MiB | 4,470 |
| conf p2 int8 deployed n=2 / n=1 | 2 / 1 | 96 / 48 | | 6.1 MiB deployed | 1,630 / 1,050 |

(Conf rows are nominal: n cells per table; the int8 read may skip a blend partner. Parameters: the ladder's include
the 2 x 512 x 48 affine; the conf's the beta / gamma / tau scalars.)

Where each wins, and why:

* **Training step: confidence, about 1.7x** at the same geometry (3.33 vs 5.78 ms at 16,384; 4.84 vs 8.63 at 24,576).
  The difference is the backward (2.5 vs 4.6 ms): conf scatters a gradient into n = 2 cells per table, the ladder
  into every positive step (~5 per table, straight-through, also with tau). The conf forward reads 2 rows instead of
  5 but ranks and scores 10 margins, so it is less bandwidth-bound (3.8 TB/s logical vs 5.5) and only 1.35x faster;
  the ladder with tau 0.33 has the fastest forward (0.59 ms, 1.67 rows) but keeps its backward, so its step is 5.15.
* **Peak memory: ladder** (248 vs 504 MiB at 16,384). It is the conf family's fan-out, not its kernel: the global
  probes are run as `x[:, in_head]`, an `[B, 8, 384]` copy of the input and its gradient (2 x 192 MiB at 16,384).
  With per-head probes (`h_in = 8, d_in = 48`, the ladder's "head" scope) conf needs 144 MiB and steps in 2.64 ms; a
  conf kernel that read one shared 384-wide head would remove the copy for global probes.
* **Quantised training: the ladder's STE is free, conf's is not.** Ladder int8 / int4 steps are no slower than
  float32 (the forward reads a 1-byte copy); conf p2_int8 STE costs +15% over float32 at the same pairs nap 8 geometry
  (3.35 vs 2.91 ms: the table-exponent pass, the per-table integers saved for the backward, the float32 master read).
  It is still 1.7x faster per step than ladder int8 (5.68), on a 4x smaller table (nap 8: the quantised conf kernels
  stop at nap 8, pairs anchors).
* **Batch inference (4,096): even between ladder int8 + tau and conf int8 n=2** (0.128 vs 0.124 ms: 80 vs 96 bytes per
  (sample, table)); **conf int8 n=1 is fastest** (0.096, 48 bytes); ladder int8 / int4 without tau read 5 rows
  (0.216 / 0.210), and float32 conf beats float32 ladder (0.265 vs 0.348) for the same reason. Time follows the bytes
  read per (sample, table) on both, so the ladder's lever is tau, conf's is n and the int8 read.
* **Small batches (1, 64): ladder deployed** (0.009-0.010 ms vs 0.013-0.022). Both are launch-bound; the ladder deploy
  path is one prep-free kernel per call, the conf path also gathers the fan-out input copy (and the deployed read
  takes float32 input only).
* **Size:** at the champion's nap 10 the tables are the same 25.2 M values (96 MiB float32). Deployed, ladder int4 is
  12.1 MiB and int8 24.1 MiB; conf has only int8 and only up to nap 8 (6.1 MiB at pairs nap 8), so a nap 10 conf
  deploys only in float32 (96 MiB).

### H100 (clean GPU), ladder vs research vs confidence, `prune_frac`

`bench_ladder.py --baseline-dir ... --out ladder_conf_bench_h100` (confidence part on) at 4504cf19 (forward rewrite +
`prune_frac`) on an H100 80GB HBM3 (sm_90, 132 SMs, 50 MiB L2, 3.35 TB/s DRAM; torch 2.9.1+cu130), idle before every
run (nvidia-smi: 0%, 0 MiB, no compute process; the benchmark printed no busy warning). Same setup as the RTX 5090
tables above. Two full runs: every training row agreed within 1.2%, inference at B = 4,096 within 0.3%; at B = 1 / 64
(10-40 us calls) single cells moved by up to 40% between runs, so the inference table gives the faster of the two.
Training, ms (fwd / bwd / step) and peak MiB:

| cartridge | B = 16,384 | peak | B = 24,576 | peak |
| --- | --- | --- | --- | --- |
| research (affine, dropout 0.2) | 3.49 / 10.06 / 13.55 | 568 | 5.18 / 14.76 / 19.94 | 756 |
| ladder plain (no dropout) | 1.41 / 5.00 / 6.41 | 240 | 2.08 / 7.30 / 9.38 | 264 |
| ladder champion (affine, dropout 0.2) | 1.41 / 4.92 / **6.34** | 248 | 2.09 / 7.28 / **9.36** | 276 |
| ladder + int8 (STE) | 1.62 / 4.91 / 6.53 | 344 | 2.28 / 7.19 / 9.47 | 372 |
| ladder + int4 (STE) | 1.61 / 4.92 / 6.53 | 344 | 2.28 / 7.18 / 9.46 | 372 |
| ladder + tau 0.33 | 0.85 / 4.93 / 5.78 | 248 | 1.26 / 7.26 / 8.52 | 276 |
| ladder + prune_frac 0.4 (3.00 rows) | 1.17 / 4.94 / 6.11 | | 1.73 / 7.17 / 8.91 | |
| ladder + tau 0.153 (same 3.00 rows) | 1.09 / 4.93 / 6.02 | | 1.62 / 7.17 / 8.79 | |
| ladder bf16 latent + int8 | 1.58 / 4.85 / 6.43 | 296 | 2.25 / 7.10 / 9.35 | 324 |
| **conf n=2** (single nap 10, global) | 1.20 / 2.64 / **3.83** | 504 | 1.79 / 3.77 / **5.56** | 709 |
| conf n=1 (single nap 10, global) | 0.81 / 1.85 / 2.66 | 504 | 1.19 / 2.63 / 3.83 | 709 |
| conf n=2, bf16 latent | 0.91 / 2.48 / 3.39 | 552 | 1.34 / 3.56 / 4.90 | 757 |
| conf n=2, per-head probes (h_in = 8, d_in = 48) | 0.92 / 2.37 / 3.29 | 144 | 1.39 / 3.38 / 4.77 | 169 |
| conf n=2, float32 (pairs nap 8, global) | 0.73 / 2.53 / 3.27 | 432 | 1.09 / 3.71 / 4.79 | 637 |
| conf p2_int8 STE n=2 (pairs nap 8) | 1.00 / 2.13 / 3.13 | 464 | 1.46 / 3.09 / 4.56 | 685 |
| conf p2_int8 STE n=1 (pairs nap 8) | 0.84 / 1.49 / 2.33 | 464 | 1.23 / 2.16 / 3.39 | 685 |

(The two `prune_frac` / matched-`tau` rows come from `frac_sweep.py`, below; same helpers, their own input draw.) The
other ladder options at B = 16,384 (24,576): int4 row scales 1.56 / 4.92 / 6.48 (9.38), shift 8 levels
1.42 / 5.10 / 6.52 (9.55), int8 + shift + tau 0.33 1.09 / 5.10 / 6.19 (8.93), bfloat16 input 1.39 / 4.86 / 6.26
(9.14). Peak memory is the same as on the RTX 5090 (same allocations).

Inference (eval, no grad), ms per call (faster of two runs):

| cartridge | B = 1 | B = 64 | B = 4,096 |
| --- | --- | --- | --- |
| research (float32) | 0.174 | 0.228 | 1.073 |
| ladder fused, float32 table (affine) | 0.042 | 0.036 | 0.388 |
| ladder deployed int8 | 0.019 | **0.014** | 0.384 |
| ladder deployed int4 | **0.018** | **0.014** | 0.391 |
| ladder deployed int8 + shift 8 | **0.018** | **0.014** | 0.387 |
| ladder deployed int8 + tau 0.33 | 0.019 | **0.014** | 0.219 |
| ladder deployed int4 + shift 8 + tau 0.33 | 0.019 | 0.015 | 0.223 |
| conf fused float32, n=2 (single nap 10) | 0.035 | 0.036 | 0.337 |
| conf fused float32, n=1 (single nap 10) | 0.033 | 0.036 | 0.222 |
| conf fused float32, n=2 (pairs nap 8) | 0.037 | 0.037 | 0.219 |
| conf deployed p2 int8, n=2 (pairs nap 8) | 0.027 | 0.032 | 0.191 |
| conf deployed p2 int8, n=1 (pairs nap 8) | 0.028 | 0.027 | **0.159** |

Against the previous clean-H100 run (74e42b74): the champion step went from 7.33 to **6.34 ms** (16,384) and 10.85
to 9.36 (24,576), all of it in the forward (2.36 -> 1.41 ms; the backward is unchanged at 4.9 ms). The affine-folded
forward instantiation (`FRead<float, 4, true>`, nap 10) now compiles to 64 registers (`cuobjdump
--dump-resource-usage`; 76 before), so the sm_90 register cliff described below is gone and the affine fold is free:
the champion forward costs what the plain one does. The shift-8 row gained the same 1.0 ms, bfloat16 input 0.97 ms,
tau 0.33 0.56 ms. Every other row (research, int8/int4, bf16 latent, conf, inference) is within 1-4% of the old run.
The ladder champion now steps 2.14x faster than the research kernel (was 1.85x); conf n=2 steps 1.66x faster than
the ladder champion (was 1.9x).

`tau` on the H100 (`tau_sweep.py`: `prune_tau` 0 ... 1.5 at the champion options, B = 16,384, same input; two runs,
fits equal to 0.002 ms): a linear fit over the rows read gives a training forward of `0.55 ms + 0.18 ms x rows` in
float32 (was `0.78 + 0.32 x rows`) and `0.77 + 0.17 x rows` reading the int8 copy (unchanged), and a deployed int8
forward at B = 4,096 of `0.121 + 0.054 ms x rows` (unchanged); `tau = 0.33` (1.67 rows) takes the float32 forward
from 1.41 to 0.85 ms and the step from 6.33 to 5.77 ms.

**`prune_frac` on the H100** (`frac_sweep.py`: champion options, `prune_frac` p = 0.2 / 0.3 / 0.4 against a
`prune_tau` bisected to the same rows read per (sample, table) on the benchmark input; training float32 and int8 STE at
B = 16,384 / 24,576, deployed int8 (affine, no dropout) at B = 1 / 64 / 4,096 / 16,384; two runs, training cells
within 0.3%, deploy cells at B >= 4,096 within 0.2%). Training, fwd / step ms at B = 16,384 (24,576 in brackets):

| cut | rows read | float32 fwd / step | int8 fwd / step | frac vs matched tau, fwd (fp32 / int8) |
| --- | --- | --- | --- | --- |
| none | 5.01 | 1.41 / 6.33 (2.09 / 9.26) | 1.61 / 6.52 (2.28 / 9.50) | |
| prune_frac 0.2 | 4.01 | 1.35 / 6.28 (2.00 / 9.18) | 1.57 / 6.48 (2.22 / 9.43) | +6.6% / +6.5% (+6.7% / +6.9%) |
| tau 0.067 | 4.01 | 1.26 / 6.19 (1.88 / 9.06) | 1.47 / 6.39 (2.08 / 9.29) | |
| prune_frac 0.3 | 3.38 | 1.24 / 6.17 (1.84 / 9.01) | 1.46 / 6.37 (2.05 / 9.28) | +7.4% / +6.7% (+7.2% / +7.1%) |
| tau 0.117 | 3.38 | 1.16 / 6.08 (1.72 / 8.89) | 1.37 / 6.28 (1.92 / 9.12) | |
| prune_frac 0.4 | 3.00 | 1.17 / 6.11 (1.73 / 8.91) | 1.39 / 6.30 (1.95 / 9.14) | +7.2% / +6.9% (+7.2% / +7.1%) |
| tau 0.153 | 3.00 | 1.09 / 6.02 (1.62 / 8.79) | 1.30 / 6.21 (1.82 / 9.06) | |

The backward does not change with the cut (4.91-4.94 ms at 16,384), so per step `prune_frac` costs 1-2% over the
matched `tau` (+0.08-0.09 ms at 16,384, +0.08-0.16 ms at 24,576), and at p = 0.2 it saves only 0.06 ms of forward
over no cut (the selection eats most of the 1-row saving). Deployed int8 forward, ms:

| cut | rows read | B = 1 | B = 64 | B = 4,096 | B = 16,384 | frac vs matched tau (4,096 / 16,384) |
| --- | --- | --- | --- | --- | --- | --- |
| none | 5.01 | 0.018 | 0.013 | 0.384 | 1.486 | |
| prune_frac 0.2 / tau 0.067 | 4.01 | 0.018 / 0.018 | 0.013 / 0.013 | 0.365 / 0.340 | 1.419 / 1.319 | +7.3% / +7.6% |
| prune_frac 0.3 / tau 0.117 | 3.38 | 0.018 / 0.018 | 0.013 / 0.014 | 0.332 / 0.308 | 1.287 / 1.191 | +7.8% / +8.0% |
| prune_frac 0.4 / tau 0.153 | 3.00 | 0.018 / 0.018 | 0.014 / 0.014 | 0.312 / 0.288 | 1.207 / 1.114 | +8.1% / +8.4% |

The selection costs 6.5-7.5% of the training forward and 7-8.5% of the deploy forward against a global threshold
with the same reads, slightly more than on the RTX 5090 (5-8%); at B = 1 / 64 both are latency bound and equal.
`bench_ladder_frac` (the 5090 table's setup: int8 + shift 8, p = 0.4 vs tau 0.153) on the H100: train fwd
plain / tau / frac 0.636 / 0.548 / 0.572 ms at 4,096, 1.756 / 1.406 / 1.500 at 16,384, 2.506 / 1.982 / 2.126 at
24,576 (frac vs tau +4.3 / +6.7 / +7.2%); deploy 0.388 / 0.299 / 0.323, 1.508 / 1.156 / 1.252, 2.260 / 1.734 / 1.879
(+8.1 / +8.2 / +8.4%); a repeat agreed within 0.2%.

Nsight Compute on the H100 **at 74e42b74** (before 4504cf19; not re-captured). B = 16,384, one champion training
step; ncu runs the kernels at base clocks, so durations are 10-15% above the benchmark's; per-kernel times at full
clocks from the PyTorch profiler: forward kernel 2.32 ms, backward 4.50, finalize 0.21, other 0.17 per step:

| kernel | time | issue slots busy | L2 throughput | DRAM throughput | L2 hit | occupancy (achieved / theoretical) | registers | top limiter |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| forward, champion (affine folded) | 2.67 ms | 33% | 27% | 3.8% | 93% | 24.8% / 25% | 76 | latency: 1 CTA of 512 threads per SM (registers), warps stalled on L1/L2 loads (long scoreboard, 5.9 cycles per issued instruction, the largest stall) |
| forward, plain | 1.59 ms | 45% | 55% | 6.3% | 95% | 49.1% / 50% | 64 | L2 latency / throughput (long scoreboard, 9.4 cycles per issued instruction) |
| backward, champion | 5.42 ms | 71% (IPC 2.9) | 56% | 14.5% | 88% | 48.4% / 50% | 58 | instruction issue (ranking + reductions), then L2 |
| backward, plain | 5.66 ms | 73% (IPC 3.0) | 64% | 13.6% | 90% | 48.7% / 50% | 58 | instruction issue, then L2 |
| deployed int8 forward, B = 4,096 | 0.47 ms | 62% | 23% | | | 48.8% / 50% | 64 | instruction issue: the int8 unpack and scale (1.66x the float32 read's instructions; ALU pipe 49%) |
| fused float32 forward, B = 4,096 | 0.43 ms | 41% | 50% | | | 49.0% / 50% | 64 | L2 |

Two H100-specific findings at 74e42b74, both in the forward:

* **The affine-folded forward crossed a register cliff on sm_90 (fixed at 4504cf19: 64 registers, see above).** The `FRead<float, 4, 1>` instantiation (the
  champion: the multiplier applied to each row as it is read) uses 76 registers, so a 512-thread CTA needs 38,912
  registers and only one fits per SM (25% occupancy); the plain instantiation uses 64 and runs two (50%). The
  champion forward kernel takes 2.32 ms against 1.41 for the plain one (on the RTX 5090 the fold costs 0.07 ms). The
  quantised and bfloat16-latent forwards (no fold) run at 1.6 ms. A register cap of 64 for that instantiation on
  sm_90 (`__launch_bounds__(512, 2)`), or the float effective table for training on sm_90, would likely recover about
  0.9 ms per step (not tried here: kernel code unchanged).
* **The int8 read does not pay at B = 4,096 on the H100.** The deployed int8 forward is instruction-bound (62% issue,
  23% L2), so the 4x fewer bytes buy nothing (0.399 vs 0.391 ms float32); on the RTX 5090 (more SMs at higher
  clocks) it was 1.6x faster. `tau` still helps (0.222 ms at 0.33).

Files: `benchmarks/results_ladder_2026-12-12_h100/` (this run, 4504cf19) holds `ladder_conf_bench_h100.json` / `.csv`
/ `.log` and the repeat's `.json` / `.log`, the tau sweep (`tau_sweep.py`, `tau_sweep_h100{,_repeat}.json` / `.log`),
the prune_frac sweep (`frac_sweep.py`, `frac_sweep_h100{,_repeat}.json` / `.log`), the `bench_ladder_frac` logs and
the test log; `benchmarks/results_ladder_2026-12-12/` holds the 74e42b74 run. The report
`doc/lutorch_ex/ladder_benchmark_report.pdf` is built from the 4504cf19 runs of both GPUs (tables and figures by
`doc/lutorch_ex/ladder_report_gen.py`), with a `prune_frac` section.

Tests on sm_90 at 4504cf19: the whole `pytest src/spiky/lutorch_ex/tests -q` with `LUTORCH_EX_LADDER_ORACLE` set, in
four chunks (the ladder files and the thread-index lint, the other files but `test_fused_vs_reference.py`, and that
file in two halves by node id): **2258 passed, 0 failed, 0 skipped** (570 + 973 + 358 + 357; 14 min in total; 12
warnings, all the CuBLAS determinism `UserWarning` of `test_index_dtype.py`).

### H100 (shared GPU), before the forward rewrite

Superseded by the clean-GPU section above; kept for the history of the kernels. Measured with `bench_ladder.py` on an H100 80GB HBM3 (sm_90, torch 2.9.1+cu130) that another job kept 85-100% busy:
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

### Table-level cut (`prune_frac`), RTX 5090

The threshold is local to each ladder: in the forward kernel, after the sorting network, each thread counts its
table's active steps `n`, sets `c = floor(p * n + 0.5)` (`__fmul_rn`, `__fadd_rn`) and, only when `c > 0`, gives each
step its place among the active steps by (weight, rank) with `NM * (NM - 1)` register compares; steps with place
`< c` are not kept (b2 merge, then the shift rounding) and make no items, so they are not read. The backward is
unchanged. Rounding at nap 10: `c(n) = 0,0,1,1,2,2,2,3,3,4,4` for `n = 0..10` (`p = 0.4`); on random champion-shape
inputs (n about 5) the cut is 40.1% of the active steps.

Forward cost at the champion shape (8 x 64 tables, nap 10, d_out 48, global singles, affine, int8, shift 8;
`python -m spiky.lutorch_ex.benchmarks.bench_ladder_frac`), `prune_frac = 0.4` against a `prune_tau` (0.153)
matched to the same 3.00 reads/table and the unpruned ladder (4.87 reads/table):

| B | train fwd plain / tau / frac (ms) | deploy fwd plain / tau / frac (ms) | frac vs matched tau |
| --- | --- | --- | --- |
| 4096 | 0.518 / 0.471 / 0.486 | 0.218 / 0.176 / 0.189 | +3.1% / +7.6% |
| 16384 | 1.158 / 0.977 / 1.040 | 0.883 / 0.696 / 0.749 | +6.4% / +7.5% |
| 24576 | 1.609 / 1.347 / 1.412 | 1.354 / 1.058 / 1.142 | +4.8% / +7.9% |

The selection costs 5-8% of the forward against a global threshold with the same reads, and the cut forward stays
10-15% faster than the unpruned one. At B = 1 / 64 (latency bound) the deploy read takes 9.8 / 9.7 us vs 9.1 / 9.0.

**Rerun with p = 0.2, 0.3, 0.4 and the full step** (4504cf19, idle RTX 5090, two repeats within 0.6%, mean;
`benchmarks/results_ladder_2026-12-12_5090/prune_frac_bench.py`). The `bench_ladder` setups: training = the
champion (affine, dropout 0.2, no shift) with float32 or int8 (STE) tables, fwd / step ms from `train_timings`;
deploy = the int8 payload (affine folded) of one cartridge, `eval_ms`. For each `p`, `prune_tau` is bisected on the
same cartridge to the same reads per (sample, table) (`read_stats` on 4,096 samples; unpruned 5.01 reads):

| table | B | p | reads | matched tau | fwd plain / tau / frac | step plain / tau / frac | fwd frac vs tau |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fp32 | 16,384 | 0.2 | 4.01 | 0.067 | 1.202 / 1.062 / 1.099 | 5.87 / 5.71 / 5.76 | +3.6% |
| fp32 | 16,384 | 0.3 | 3.38 | 0.117 | 1.202 / 0.943 / 0.981 | 5.87 / 5.59 / 5.64 | +4.0% |
| fp32 | 16,384 | 0.4 | 3.00 | 0.153 | 1.202 / 0.869 / 0.912 | 5.87 / 5.51 / 5.56 | +4.9% |
| fp32 | 24,576 | 0.2 | 4.01 | 0.067 | 1.859 / 1.588 / 1.642 | 8.66 / 8.39 / 8.44 | +3.4% |
| fp32 | 24,576 | 0.3 | 3.38 | 0.117 | 1.859 / 1.410 / 1.467 | 8.66 / 8.19 / 8.26 | +4.1% |
| fp32 | 24,576 | 0.4 | 3.00 | 0.153 | 1.859 / 1.301 / 1.361 | 8.66 / 8.08 / 8.16 | +4.7% |
| int8 | 16,384 | 0.2 | 4.01 | 0.067 | 1.089 / 1.039 / 1.097 | 5.74 / 5.70 / 5.76 | +5.6% |
| int8 | 16,384 | 0.3 | 3.38 | 0.117 | 1.089 / 0.980 / 1.038 | 5.74 / 5.64 / 5.70 | +5.9% |
| int8 | 16,384 | 0.4 | 3.00 | 0.153 | 1.089 / 0.946 / 1.003 | 5.74 / 5.60 / 5.67 | +6.0% |
| int8 | 24,576 | 0.2 | 4.01 | 0.067 | 1.527 / 1.424 / 1.510 | 8.35 / 8.24 / 8.34 | +6.0% |
| int8 | 24,576 | 0.3 | 3.38 | 0.117 | 1.527 / 1.338 / 1.423 | 8.35 / 8.15 / 8.25 | +6.3% |
| int8 | 24,576 | 0.4 | 3.00 | 0.153 | 1.527 / 1.286 / 1.370 | 8.35 / 8.09 / 8.19 | +6.5% |

Deploy (int8), ms (us at B = 1 / 64), matched tau / frac and frac vs tau:

| B | plain | p = 0.2 | p = 0.3 | p = 0.4 |
| --- | --- | --- | --- | --- |
| 1 | 8.9 us | 9.0 / 9.6 us (+6.8%) | 9.0 / 9.6 us (+6.7%) | 9.0 / 9.7 us (+7.3%) |
| 64 | 9.5 us | 9.2 / 10.0 us (+8.4%) | 9.1 / 9.9 us (+8.3%) | 8.7 / 9.5 us (+8.7%) |
| 4,096 | 0.218 | 0.206 / 0.219 (+6.3%) | 0.187 / 0.202 (+7.6%) | 0.176 / 0.190 (+7.8%) |
| 16,384 | 0.851 | 0.800 / 0.851 (+6.3%) | 0.726 / 0.782 (+7.7%) | 0.682 / 0.738 (+8.2%) |
| 24,576 | 1.362 | 1.217 / 1.301 (+6.9%) | 1.099 / 1.186 (+7.9%) | 1.031 / 1.117 (+8.3%) |

The selection costs 3.5-5% of the float32 training forward and 6-6.5% of the int8 one against the matched tau, and
6-8% of the deploy read; it is about the same at every `p` (the per-step place is computed whenever `c > 0`). With
the cheaper int8 reads, `p = 0.2` only pays for its selection: training forward and deploy read equal the unpruned
ones (int8 1.097 vs 1.089 ms, deploy 0.219 vs 0.218 at 4,096); `p = 0.4` saves 24% of the float32 training forward
(0.91 vs 1.20 ms at 16,384), 8% of the int8 one and 13-18% of the deploy read at B >= 4,096. In the full step the
cut is small either way (the backward is unchanged): -5% (float32, p = 0.4) and -1% (int8), and frac steps
0.05-0.1 ms slower than the matched tau.

## Limits and what is left

* Fused / deployed kernels: `nap <= 16`, `d_out <= 256` (deployment: a multiple of 4); float32 / bfloat16 / float16
  input, float32 / bfloat16 table.
  Anything else raises, naming the case.
* PyTorch's `embedding_bag` backward fails on the reference at 24,576 samples x 512 tables of 10 steps; the reference
  then has to run in chunks (the tests do).
