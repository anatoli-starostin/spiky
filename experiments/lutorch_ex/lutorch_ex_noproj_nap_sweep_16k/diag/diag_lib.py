"""Shared helpers of the conf-vs-manifesto diagnostics (no training): model building / loading, the fixed val window,
forward taps, evaluation with optional per-token losses.   See README of research/tally_transformer/results/series_nap_sweep/
conf_vs_manifesto_diagnostics (deepspike-ml) for the results.

Models (all: no input projection, single probes, 6 layers, d_out 48, decompress 384->384, 8 heads):
  C    confidence  ConfidenceLUT(conf_n1) nap4 tph1024, val 1.1591       (lutorch_ex_noproj_nap4_pm_16k)
  M    native FusedManifestoHardLUT nap4 tph1024, val 1.2002            (lutorch_ex_noproj_nap4_manifesto_hard_16k)
  X    C converted to manifesto hard with per-cell mean s, val 2.2155   (lutorch_ex_noproj_nap4_conf2manifesto)
  CTRL confidence nap8 tph64, val 1.1724                                 (lutorch_ex_conf_n1_single_noproj_16k)
"""
import os, sys, json, math, time

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(os.path.dirname(HERE))            # experiments/lutorch_ex
SWEEP = os.path.join(EXP, "lutorch_ex_noproj_nap_sweep_16k")
sys.path.insert(0, EXP)
sys.path.insert(0, os.environ.get("TOOLS_DIR", os.path.expanduser("~/work/lutorch16k/tools")))
sys.path.insert(0, os.environ.get("NANOCHAT_ROOT", os.path.expanduser("~/work/repos/karpathy/nanochat")))
import torch, torch.nn as nn
from nanochat.tokenizer import RustBPETokenizer, get_token_bytes
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
from nanochat.common import get_base_dir
from noproj_geometry import make_spec, make_proj
from model_build import build_model
from conf_score_cfg import conf_score_kwargs
from spiky.lutorch_ex import ConfidenceLUT, FusedManifestoHardLUT
from spiky.lutorch_ex.cartridges._fused_ops import _global_cells

DEVICE = "cuda"
W = os.path.expanduser("~/work")
OUT_NP = f"{W}/lutorch16k/noproj/out"
CKPTS = dict(
    C=f"{OUT_NP}/lutorch_ex_noproj_nap4_pm_16k/ckpt.pt",
    M=f"{OUT_NP}/lutorch_ex_noproj_nap4_manifesto_hard_16k/ckpt.pt",
    X=f"{W}/diag2/ckpt/X/ckpt.pt",
    CTRL=f"{W}/diag2/ckpt/CTRL/ckpt.pt",
)
KIND = dict(C="conf", M="fmh", X="fmh", CTRL="conf")
LABEL = dict(C="C (confidence)", M="M (manifesto-hard, native)", X="X (C converted)", CTRL="CTRL (conf, nap8)")
BASE_CFG = json.load(open(os.path.join(SWEEP, "nap4_pm.json")))
SEQ = BASE_CFG["seq_len"]


def cfg_of(name):
    cfg = dict(BASE_CFG)
    if name == "CTRL":
        cfg.update(lut_n_anchor_pairs=8, lut_tables_per_head=64)
    return cfg


_tok = {}


def tok_and_bytes():
    if not _tok:
        _tok["tok"] = RustBPETokenizer.from_directory(os.path.join(get_base_dir(), "tokenizer"))
        _tok["bytes"] = get_token_bytes(device=DEVICE)
    return _tok["tok"], _tok["bytes"]


def build(kind, cfg):
    tok, _ = tok_and_bytes()
    VOCAB = tok.get_vocab_size()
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


def load(name):
    cfg = cfg_of(name)
    model = build(KIND[name], cfg)
    ck = torch.load(CKPTS[name], map_location=DEVICE)
    miss, unexp = model.load_state_dict(ck["model"], strict=False)
    assert not miss and all("confidence_log" in k for k in unexp), (miss, unexp)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model._ck_extra = {k: v for k, v in ck.items() if k in ("scales", "best", "step")}
    del ck
    return model


def carts(model):
    return [b.ffn.cart for b in model.blocks]


def geom(model):
    c = carts(model)[0]
    G, tph, K, DO = c.weights.shape
    return G, tph, K, DO


# ---------------------------------------------------------------- data (the fixed val window: bs48 x 100, skip 12 rows)
_data = {}


def val_batches(nb=100, bs=48):
    if "val" not in _data:
        tok, _ = tok_and_bytes()
        it = iter(tokenizing_distributed_data_loader_bos_bestfit(tok, bs, SEQ, split="val", device=DEVICE))
        _data["val"] = [tuple(t.clone() for t in next(it)) for _ in range(100)]
    return _data["val"][:nb]


def train_batches(nb=16, bs=48):
    key = ("train", nb, bs)
    if key not in _data:
        tok, _ = tok_and_bytes()
        it = iter(tokenizing_distributed_data_loader_bos_bestfit(tok, bs, SEQ, split="train", device=DEVICE))
        _data[key] = [tuple(t.clone() for t in next(it)) for _ in range(nb)]
    return _data[key]


@torch.no_grad()
def eval_full(model, nb=100, mb=48, collect=False):
    """bpb over the fixed window (identical masking to fixed_eval.evaluate_bpb_fixed). collect -> per-token arrays."""
    _, token_bytes = tok_and_bytes()
    tot_nats = 0.0; tot_bytes = 0; L, M_, Bt, Y = [], [], [], []
    for step, (x, y) in enumerate(val_batches(nb)):
        ls = [model(x[i:i + mb], y[i:i + mb], loss_reduction="none").view(-1, SEQ) for i in range(0, x.shape[0], mb)]
        loss2d = torch.cat(ls)
        y_safe = torch.where(y >= 0, y, torch.zeros_like(y))
        num_bytes = torch.where(y >= 0, token_bytes[y_safe], torch.zeros_like(y, dtype=token_bytes.dtype))
        counts = num_bytes > 0
        row0 = step * 48
        if row0 < 12:
            counts[:min(48, 12 - row0), :] = False
        tot_nats += (loss2d * counts).sum().item()
        tot_bytes += torch.where(counts, num_bytes, torch.zeros_like(num_bytes)).sum().item()
        if collect:
            L.append(loss2d); M_.append(counts); Bt.append(num_bytes); Y.append(y)
    bpb = tot_nats / (math.log(2) * tot_bytes)
    if not collect:
        return bpb
    return dict(bpb=bpb, loss=torch.cat(L), counts=torch.cat(M_), nbytes=torch.cat(Bt), y=torch.cat(Y), tot_bytes=tot_bytes)


# ---------------------------------------------------------------- taps
class Tap:
    """Forward hooks on every block: ln2 input (xpre), ln2 output (h = cartridge input), decompress input (g, the 8x48
    group sums), ffn output (o = cartridge contribution after decompress), block output (xout).  Tensors are [B*T, 384]."""
    def __init__(self, model, want=("xpre", "h", "g", "o", "xout")):
        self.model, self.want, self.d, self.hs = model, want, {}, []
        for l, b in enumerate(model.blocks):
            if "xpre" in want:
                self.hs.append(b.ln2.register_forward_pre_hook(lambda m, i, l=l: self.d.__setitem__(("xpre", l), i[0].detach().reshape(-1, i[0].shape[-1]))))
            if "h" in want:
                self.hs.append(b.ln2.register_forward_hook(lambda m, i, o, l=l: self.d.__setitem__(("h", l), o.detach().reshape(-1, o.shape[-1]))))
            if "g" in want:
                self.hs.append(b.ffn.proj.decompress.register_forward_pre_hook(lambda m, i, l=l: self.d.__setitem__(("g", l), i[0].detach())))
            if "o" in want:
                self.hs.append(b.ffn.register_forward_hook(lambda m, i, o, l=l: self.d.__setitem__(("o", l), o.detach())))
            if "xout" in want:
                self.hs.append(b.register_forward_hook(lambda m, i, o, l=l: self.d.__setitem__(("xout", l), o.detach().reshape(-1, o.shape[-1]))))

    def close(self):
        for h in self.hs: h.remove()

    def __getitem__(self, k):
        return self.d[k]


class Patch:
    """Context manager of ffn forward hooks: fns = {layer: fn(layer, h_flat_input, out) -> new out}."""
    def __init__(self, model, fns):
        self.model, self.fns, self.hs = model, fns, []
    def __enter__(self):
        for l, fn in self.fns.items():
            self.hs.append(self.model.blocks[l].ffn.register_forward_hook(lambda m, i, o, l=l, fn=fn: fn(l, i[0], o)))
        return self
    def __exit__(self, *a):
        for h in self.hs: h.remove()


def addr(cart, h):
    """h [n,384] -> (u [n,G,tph,nap], c [n,G,tph], j_star, u_abs_star, c_alt)"""
    z, u, c, j, ua, ca = cart._addresses(h[:, None, :])
    return u, c, j, ua, ca


def cos_rel(a, b):
    a, b = a.reshape(a.shape[0], -1).float(), b.reshape(b.shape[0], -1).float()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=1).mean().item()
    return cos, ((a - b).norm() / a.norm()).item(), (b.norm() / a.norm()).item()


def jdump(obj, path):
    def conv(o):
        if isinstance(o, torch.Tensor): return o.tolist()
        if hasattr(o, "item"): return o.item()
        raise TypeError(type(o))
    json.dump(obj, open(path, "w"), indent=1, default=conv)


def P(*a):
    print(*a, flush=True)
