"""Convert a trained ConfidenceLUT (conf_n1, no projection, single probes) model into a FusedManifestoHardLUT model
("hard-manifesto cartridge") WITHOUT training, and evaluate it.

Confidence cartridge at read_top_n = 1 (eval, no table dropout):   y_g = sum_t s_t * W_t[c_t]
    s_t = A*G,  A = sum_j m(u_j) / D,  G = exp(gamma * sum_j logsigmoid(beta*|u_j|))       (cartridges/confidence.py::_score)
Manifesto hard (eval):                                             y_g = sum_t W'_t[c_t]
Conversion:  W'[g,t,c,:] = S[g,t,c] * W[g,t,c,:]   with  S[g,t,c] = E[s_t | c_t = c]  (per-cell mean confidence over a
calibration stream of TRAIN tokens); empty cells fall back to the table mean, then the layer mean.  Everything outside
the cartridge (embeddings, attention, norms, decompress, lm head) is copied unchanged.

usage (see run_convert.sh):  python convert_conf_to_manifesto.py --ckpt CKPT --out-dir DIR [--cal-batches 500] ...
"""
import os, sys, json, math, time, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                       # experiments/lutorch_ex: noproj_geometry, conf_score_cfg
sys.path.insert(0, os.environ.get("TOOLS_DIR", os.path.expanduser("~/work/lutorch16k/tools")))
sys.path.insert(0, os.environ.get("NANOCHAT_ROOT", os.path.expanduser("~/work/repos/karpathy/nanochat")))
import torch, torch.nn as nn
from nanochat.tokenizer import RustBPETokenizer, get_token_bytes
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
from nanochat.common import get_base_dir
from noproj_geometry import make_spec, make_proj
from model_build import build_model
from conf_score_cfg import conf_score_kwargs
from fixed_eval import evaluate_bpb_fixed, eval_config
from spiky.lutorch_ex import ConfidenceLUT, FusedManifestoHardLUT
from spiky.lutorch_ex.cartridges._fused_ops import _global_cells

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--config", default=os.path.join(HERE, "nap4_pm.json"))
ap.add_argument("--out-dir", required=True)
ap.add_argument("--cal-batches", type=int, default=500, help="calibration batches (training batch size, TRAIN stream)")
ap.add_argument("--cal-batches-2x", type=int, default=0, help="extra sensitivity run: this many batches in total (0 = 2x)")
ap.add_argument("--eval-steps", type=int, default=0, help="override the eval window (smoke only)")
ap.add_argument("--no-2x", action="store_true")
ap.add_argument("--wandb", action="store_true")
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

cfg = json.load(open(args.config))
DEVICE = "cuda"
torch.manual_seed(cfg["random_seed"])
SEQ, DEVICE_BS = cfg["seq_len"], cfg["device_batch_size"]
tok = RustBPETokenizer.from_directory(os.path.join(get_base_dir(), "tokenizer"))
VOCAB = tok.get_vocab_size()
token_bytes = get_token_bytes(device=DEVICE)
EVAL = eval_config(cfg)
if args.eval_steps:
    EVAL["eval_steps"] = args.eval_steps
G, TPH, K, DO = cfg["lut_n_heads"], cfg["lut_tables_per_head"], 1 << cfg["lut_n_anchor_pairs"], cfg["lut_inner_out_dim"]
log_lines = []


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); log_lines.append(s)


def build(kind):
    """The same model train_multi.py builds (no input projection, single probes), with ConfidenceLUT(n=1) or FusedManifestoHardLUT."""
    cb = dict(cfg); cb["lut_cell_smoothness"] = 0.0; cb["lut_head_dropout_rate"] = 0.0; cb["lut_quant_mode"] = None
    model = build_model(cb, VOCAB, device=DEVICE)
    drop = float(cfg["lut_head_dropout_rate"])
    for i, b in enumerate(model.blocks):
        spec = make_spec(cfg, True, "single")
        base = dict(seed=cfg["lut_base_seed"] + i, weight_init_std=cfg["lut_init_weights_noise"], table_dropout_rate=drop)
        cart = ConfidenceLUT(spec, read_top_n=1, **conf_score_kwargs(cfg), **base) if kind == "conf" else FusedManifestoHardLUT(spec, **base)

        class FFN(nn.Module):
            def __init__(s, cart):
                super().__init__(); s.cart = cart; s.proj = make_proj(cart, cfg["n_embd"], True).float()
            def forward(s, x):
                return s.proj(x.float())
        b.ffn = FFN(cart).to(DEVICE)
    return model


def carts(model):
    return [b.ffn.cart for b in model.blocks]


P(f"config={args.config} ckpt={args.ckpt}")
ck = torch.load(args.ckpt, map_location=DEVICE)
conf = build("conf")
conf.load_state_dict(ck["model"]); conf.eval()
P(f"loaded conf model, ckpt step={ck.get('step')} best={ck.get('best')}")
for c in carts(conf):
    assert c.read_top_n == 1 and c.margin_fn == "abs" and c.margin_norm == "none" and c.score_gate == "sigmoid" and c.gate_bits == "all", "unexpected score options"
    assert c.single and c.spec.h_in == 1 and c.spec.nap == cfg["lut_n_anchor_pairs"]
P("score params per layer (beta, gamma):", [(round(c.confidence_log_beta.exp().item(), 4), round(c.confidence_log_gamma.exp().item(), 4)) for c in carts(conf)])

# ------------------------------------------------------------------ calibration (per-cell sums of s, s^2, counts)
class Acc:
    def __init__(s):
        n = G * TPH * K
        s.sum = torch.zeros(n, dtype=torch.float64, device=DEVICE); s.sum2 = torch.zeros_like(s.sum); s.cnt = torch.zeros_like(s.sum)


def install_calibrators(model, accs):
    for cart, acc in zip(carts(model), accs):
        def fwd(x, cart=cart, acc=acc):
            z, u, c, j, ua, ca = cart._addresses(x)
            s = cart._score(u)                                           # [B, G, tph], eval: no table dropout
            flat = _global_cells(c, G, TPH, K).reshape(-1).long()
            sf = s.reshape(-1).double()
            acc.sum.index_add_(0, flat, sf); acc.sum2.index_add_(0, flat, sf * sf); acc.cnt.index_add_(0, flat, torch.ones_like(sf))
            return cart._route(cart._scored_read(c, ca, s, None), x)
        cart.forward = fwd


def remove_calibrators(model):
    for cart in carts(model):
        if "forward" in cart.__dict__:
            del cart.__dict__["forward"]


def snapshot(accs):
    return [(a.sum.clone(), a.sum2.clone(), a.cnt.clone()) for a in accs]


n1 = args.cal_batches
n2 = 0 if args.no_2x else (args.cal_batches_2x or 2 * n1)
accs = [Acc() for _ in carts(conf)]
install_calibrators(conf, accs)
loader = tokenizing_distributed_data_loader_bos_bestfit(tok, DEVICE_BS, SEQ, split="train", device=DEVICE)
t0 = time.time(); snaps = {}
with torch.no_grad():
    for i in range(1, max(n1, n2) + 1):
        x, y = next(loader); x, y = x.clone(), y.clone()
        conf(x, y)
        if i in (n1, n2):
            snaps[i] = snapshot(accs)
        if i % 100 == 0:
            P(f"  calibration batch {i} ({time.time()-t0:.0f}s)")
remove_calibrators(conf)
P(f"calibration: {n1} batches x {DEVICE_BS*SEQ} tokens = {n1*DEVICE_BS*SEQ:,} train tokens (TRAIN stream, from the start)" + (f"; 2x run: {n2} batches" if n2 else ""))


def scales_from(snap, mode):
    """S[layer] -> [G*tph*K] scale vector for mode in cell | table | layer | one. Returns (S list, stats dict)."""
    out, stats = [], []
    for sm, sm2, cn in snap:
        sm3 = sm.view(G * TPH, K); cn3 = cn.view(G * TPH, K)
        layer_mean = (sm.sum() / cn.sum()).item()
        tcnt = cn3.sum(1); tmean = torch.where(tcnt > 0, sm3.sum(1) / tcnt.clamp_min(1), torch.full_like(tcnt, layer_mean))
        if mode == "cell":
            cell = torch.where(cn3 > 0, sm3 / cn3.clamp_min(1), tmean[:, None].expand_as(sm3))
        elif mode == "table":
            cell = tmean[:, None].expand_as(sm3)
        elif mode == "layer":
            cell = torch.full_like(sm3, layer_mean)
        else:
            cell = torch.ones_like(sm3)
        out.append(cell.reshape(-1).float())
    return out


# ------------------------------------------------------------------ calibration statistics
def spearman(a, b):
    ra = a.argsort().argsort().double(); rb = b.argsort().argsort().double()
    return torch.corrcoef(torch.stack([ra, rb]))[0, 1].item()


stats = {"layers": []}
sn = snaps[n1]
for l, (sm, sm2, cn) in enumerate(sn):
    hit = cn > 0
    mean = sm[hit] / cn[hit]
    freq = cn.view(G * TPH, K) / cn.view(G * TPH, K).sum(1, keepdim=True)      # within-table cell frequency
    fr = freq.reshape(-1)[hit]
    var_within = (sm2[hit] / cn[hit] - mean ** 2).clamp_min(0)
    tot_mean = sm.sum() / cn.sum(); tot_var = sm2.sum() / cn.sum() - tot_mean ** 2
    cell_var_share = 1 - ((cn[hit] * var_within).sum() / cn.sum() / tot_var).item()          # share of Var(s) explained by (table,cell)
    tmeans = (sm.view(G * TPH, K).sum(1) / cn.view(G * TPH, K).sum(1).clamp_min(1))
    # share explained by the table alone
    tcnt = cn.view(G * TPH, K).sum(1)
    tvar_within = sm2.view(G * TPH, K).sum(1) / tcnt.clamp_min(1) - tmeans ** 2
    table_var_share = 1 - ((tcnt * tvar_within).sum() / cn.sum() / tot_var).item()
    st = dict(layer=l, empty_cells=int((~hit).sum().item()), n_cells=int(cn.numel()), empty_share=float((~hit).double().mean().item()),
              mean_s_min=mean.min().item(), mean_s_p05=mean.quantile(0.05).item() if mean.numel() < 16_000_000 else float("nan"),
              mean_s_median=mean.median().item(), mean_s_p95=mean.quantile(0.95).item() if mean.numel() < 16_000_000 else float("nan"),
              mean_s_max=mean.max().item(), global_mean_s=tot_mean.item(), global_std_s=tot_var.sqrt().item(),
              within_cell_cv=((cn[hit] * var_within).sum() / cn.sum()).sqrt().item() / tot_mean.item(),
              var_explained_by_cell=cell_var_share, var_explained_by_table=table_var_share,
              pearson_mean_vs_freq=torch.corrcoef(torch.stack([mean, fr.double()]))[0, 1].item(), spearman_mean_vs_freq=spearman(mean, fr.double()),
              mean_hits_per_cell=cn.mean().item(), min_hits_nonempty=cn[hit].min().item())
    stats["layers"].append(st)
    P(f"[calib L{l}] empty cells {st['empty_cells']}/{st['n_cells']} ({100*st['empty_share']:.4f}%) | mean_s min/med/max "
      f"{st['mean_s_min']:.4g}/{st['mean_s_median']:.4g}/{st['mean_s_max']:.4g} (global mean {st['global_mean_s']:.4g}, std {st['global_std_s']:.4g}) | "
      f"within-cell CV {st['within_cell_cv']:.3f} | Var(s) explained: cell {st['var_explained_by_cell']:.3f} table {st['var_explained_by_table']:.3f} | "
      f"corr(mean_s, freq) pearson {st['pearson_mean_vs_freq']:.3f} spearman {st['spearman_mean_vs_freq']:.3f}")

# ------------------------------------------------------------------ the manifesto-hard model
fmh = build("fmh")
miss, unexp = fmh.load_state_dict(ck["model"], strict=False)
P("fmh load: missing", list(miss), "| unexpected", list(unexp))
assert not miss and all(("confidence_log" in k) for k in unexp), "unexpected state-dict mismatch"
fmh.eval()
W0 = [c.weights.detach().clone() for c in carts(fmh)]       # the conf-trained W (identical to the conf model's)
for c, cc in zip(carts(fmh), carts(conf)):
    assert torch.equal(c.weights, cc.weights) and torch.equal(c.anchor_a, cc.anchor_a) and c.table_dropout_rate == cc.table_dropout_rate
    assert not c.training


def set_scales(S):
    for c, w0, s in zip(carts(fmh), W0, S):
        c.weights.data.copy_((w0.view(-1, DO) * (s[:, None] if s is not None else 1.0)).view_as(w0))


# sanity checks of fused manifesto hard: forward == sum_t W[c_t] exactly (no scaling, no neighbour mixing); eval has no dropout
with torch.no_grad():
    c0 = carts(fmh)[0]; set_scales([None] * len(W0))
    xs = torch.randn(512, 1, cfg["n_embd"], device=DEVICE)
    _, _, c, _, _, _ = c0._addresses(xs)
    ref = c0.weights.reshape(-1, DO)[_global_cells(c, G, TPH, K).long()].sum(2)           # [B, G, d_out]
    out1, out2 = c0(xs), c0(xs)
    d = (out1 - ref).abs().max().item() / ref.abs().max().item()
    P(f"check: fused manifesto-hard forward vs gather sum_t W[c_t]: max rel diff {d:.2e}; deterministic across calls: {torch.equal(out1, out2)}; training={c0.training}")
    assert d < 1e-5
    cf0 = carts(conf)[0]
    z, u, cc_, j, ua, ca = cf0._addresses(xs); s_ = cf0._score(u)
    ref2 = cf0._scored_read(cc_, ca, s_, None)
    d2 = ((s_[..., None] * c0.weights.reshape(-1, DO)[_global_cells(cc_, G, TPH, K).long()]).sum(2) - ref2).abs().max().item() / ref2.abs().max().item()
    P(f"check: conf eval output == sum_t s_t * W[c_t]: max rel diff {d2:.2e} (the formula being converted)")
    assert d2 < 1e-5


# ------------------------------------------------------------------ evaluation
results = {}


def ev(name, model):
    t = time.time(); b = evaluate_bpb_fixed(model, tok, token_bytes, SEQ, DEVICE, **EVAL); results[name] = b
    P(f"[EVAL] {name}: val_bpb = {b:.4f}  ({time.time()-t:.0f}s)")
    return b


ev("a_confidence_original", conf)
variants = [("b_manifesto_hard_cell_mean_s", "cell", n1), ("c_manifesto_hard_unscaled", "one", n1), ("d_layer_mean_s", "layer", n1), ("d_table_mean_s", "table", n1)]
if n2:
    variants.append((f"e_manifesto_hard_cell_mean_s_{n2}batches", "cell", n2))
S_by = {}
for name, mode, nb in variants:
    S = scales_from(snaps[nb], mode); S_by[name] = S
    set_scales(S if mode != "one" else [None] * len(S))
    ev(name, fmh)

# ------------------------------------------------------------------ where does the conversion lose information
set_scales(S_by["b_manifesto_hard_cell_mean_s"])
vloader = tokenizing_distributed_data_loader_bos_bestfit(tok, EVAL["eval_batch_size"], SEQ, split="val", device=DEVICE)
next(vloader)
xv, yv = next(vloader); xv, yv = xv.clone(), yv.clone()         # val rows [48, 96)
rec = {"A": {}, "B": {}}


def hook(tag, l):
    def h(mod, inp, outp):
        rec[tag][l] = (inp[0].detach().float(), outp.detach().float())
    return h


hs = [c.register_forward_hook(hook("A", l)) for l, c in enumerate(carts(conf))]
with torch.no_grad():
    lossA = conf(xv, yv)
for h in hs: h.remove()
hs = [c.register_forward_hook(hook("B", l)) for l, c in enumerate(carts(fmh))]
with torch.no_grad():
    lossB = fmh(xv, yv)
for h in hs: h.remove()


def cos_rel(a, b):
    a, b = a.reshape(a.shape[0], -1), b.reshape(b.shape[0], -1)
    cos = torch.nn.functional.cosine_similarity(a, b, dim=1).mean().item()
    rel = ((a - b).norm() / a.norm()).item()
    return cos, rel


err = []
for name in ["b_manifesto_hard_cell_mean_s", "c_manifesto_hard_unscaled", "d_layer_mean_s", "d_table_mean_s"]:
    S = S_by[name]; set_scales(S if name != "c_manifesto_hard_unscaled" else [None] * len(S))
    for l in range(len(W0)):
        xin, yA = rec["A"][l]
        with torch.no_grad():
            yiso = carts(fmh)[l](xin)                           # isolated: same input (the conf model's), cartridge only
            _, _, c, _, _, _ = carts(conf)[l]._addresses(xin)
            flat = _global_cells(c, G, TPH, K).reshape(-1).long()
            empty_reads = (snaps[n1][l][2][flat] == 0).double().mean().item()
        ci, ri = cos_rel(yA, yiso)
        e = dict(variant=name, layer=l, isolated_cos=ci, isolated_rel_err=ri, empty_read_share=empty_reads, norm_ratio=(yiso.norm() / yA.norm()).item())
        if name == "b_manifesto_hard_cell_mean_s":                 # in-model (compounding): needs the model B run with THIS variant
            pass
        err.append(e)
# in-model cumulative error for variant b (model B run above used variant b)
for l in range(len(W0)):
    cb_, rb_ = cos_rel(rec["A"][l][1], rec["B"][l][1])
    for e in err:
        if e["variant"] == "b_manifesto_hard_cell_mean_s" and e["layer"] == l:
            e["inmodel_cos"], e["inmodel_rel_err"] = cb_, rb_
for e in err:
    P("[ERR] " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in e.items()))
P(f"val-batch loss (nats/token) conf {lossA.item():.4f} vs variant b {lossB.item():.4f}")

# ------------------------------------------------------------------ speed (eval forward, bs 48 x 512, CUDA graphs off)
def speed(model, n=30):
    x = xv
    with torch.no_grad():
        for _ in range(5): model(x, yv)
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(n): model(x, yv)
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t) / n * 1e3
    return ms, x.numel() / ms * 1e3


def cart_speed(cart, n=50):
    x = rec["A"][0][0]
    with torch.no_grad():
        for _ in range(5): cart(x)
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(n): cart(x)
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1e3


spd = {}
for nm, m in (("conf", conf), ("fmh", fmh)):
    ms, tps = speed(m); cms = cart_speed(carts(m)[0])
    spd[nm] = dict(model_ms=ms, tokens_per_s=tps, cart_layer0_ms=cms)
    P(f"[SPEED] {nm}: whole model eval forward {ms:.1f} ms / {xv.numel()} tokens ({tps:,.0f} tok/s); one cartridge layer {cms:.2f} ms")

# ------------------------------------------------------------------ save converted checkpoint (variant b) and results
set_scales(S_by["b_manifesto_hard_cell_mean_s"])
ckdir = os.path.join(args.out_dir, "ckpt"); os.makedirs(ckdir, exist_ok=True)
torch.save({"step": ck.get("step"), "model": fmh.state_dict(),
            "meta": dict(source_ckpt=args.ckpt, conversion="W'=mean_s[cell]*W (per-cell mean confidence), calib train batches=%d x %d tokens" % (n1, DEVICE_BS * SEQ),
                         cart="FusedManifestoHardLUT", config=args.config, val_bpb=results["b_manifesto_hard_cell_mean_s"]),
            "scales": {f"layer{l}": S_by["b_manifesto_hard_cell_mean_s"][l].cpu() for l in range(len(W0))}}, os.path.join(ckdir, "ckpt.pt"))
res = dict(val_bpb=results, calib=dict(batches=n1, batches_2x=n2, tokens=n1 * DEVICE_BS * SEQ), calib_stats=stats["layers"], per_layer_error=err, speed=spd,
           eval_window=EVAL)
json.dump(res, open(os.path.join(args.out_dir, "results.json"), "w"), indent=1)
open(os.path.join(args.out_dir, "convert.log"), "w").write("\n".join(log_lines))
P("RESULTS", json.dumps(results))

if args.wandb:
    try:
        import wandb
        run = wandb.init(project="tally_transformer", entity="deepspike-inc", group="lutorch_ex", name="lutorch_ex_noproj_nap4_conf2manifesto_eval",
                         config=dict(source=args.ckpt, cal_batches=n1, **{"cfg_" + k: v for k, v in cfg.items() if k.startswith("lut_")}),
                         tags=["lutorch_ex", "conf2manifesto", "eval"], settings=wandb.Settings(init_timeout=90))
        run.summary.update({f"val_bpb/{k}": v for k, v in results.items()})
        for e in err:
            if e["variant"] == "b_manifesto_hard_cell_mean_s":
                run.summary.update({f"isolated_cos/L{e['layer']}": e["isolated_cos"], f"isolated_rel_err/L{e['layer']}": e["isolated_rel_err"]})
        run.finish()
        P("wandb: logged")
    except Exception as ex:
        P("wandb: skipped:", repr(ex)[:300])
