"""Item 5b: how much does C's quality depend on the token-wise variation of the confidence score s?  Evaluates C (full fixed val window) with the
score s replaced / transformed at eval time (no training).  Also: M with the two-cell soft blend read at eval (information the hard read ignores).
usage: ./run_diag.sh diag_score.py OUT_DIR [CAL_BATCHES]"""
from diag_lib import *
from diag_lib import _global_cells
from spiky.lutorch_ex.cartridges._fused_ops import fused_blend_read

OUT = sys.argv[1]; NCAL = int(sys.argv[2]) if len(sys.argv) > 2 else 8
os.makedirs(OUT, exist_ok=True)
NL = 6


def run():
    C = load("C"); G, tph, K, DO = geom(C); ncell = G * tph * K
    X = load("X"); Sx = [X._ck_extra["scales"][f"layer{l}"].to(DEVICE).float() for l in range(NL)]    # per-cell mean s (train calibration, 500 batches)
    del X
    # ---------------- calibration statistics of s on TRAIN batches (clean C)
    st = [dict(sum=0., n=0, samp=[], tabsum=torch.zeros(G * tph, dtype=torch.float64, device=DEVICE)) for _ in range(NL)]
    cal = train_batches(NCAL)
    def cal_fwd(l):
        cart = carts(C)[l]
        def fwd(x):
            u, c, j, ua, ca = (lambda t: (t[1], t[2], t[3], t[4], t[5]))(cart._addresses(x))
            s = cart._score(u)
            st[l]["sum"] += s.double().sum().item(); st[l]["n"] += s.numel()
            st[l]["tabsum"] += s.double().sum(0).reshape(-1) if False else s.double().sum(0).reshape(G * tph)
            st[l]["samp"].append(s.reshape(-1)[torch.randint(0, s.numel(), (50000,), device=DEVICE)])
            return cart._route(cart._scored_read(c, ca, s, None), x)
        return fwd
    for l in range(NL): carts(C)[l].forward = cal_fwd(l)
    with torch.no_grad():
        for x, y in cal:
            for i in range(0, 48, 12): C(x[i:i + 12])
    for l in range(NL): del carts(C)[l].__dict__["forward"]
    stats = []
    for l in range(NL):
        s = torch.cat(st[l]["samp"]); n_per_table = st[l]["n"] / (G * tph)
        stats.append(dict(gmean=st[l]["sum"] / st[l]["n"], med=s.median().item(), q99=s.quantile(0.99).item(), q90=s.quantile(0.9).item(),
                          tabmean=(st[l]["tabsum"] / n_per_table).float().view(G, tph)))
    P("cal done", [(round(x["gmean"], 4), round(x["med"], 4), round(x["q99"], 4)) for x in stats])

    # ---------------- transforms: fn(s, flat, st, l) -> s'
    def topk_mask(frac):
        def f(s, flat, sl, l):
            k = max(1, int(round(frac * s.shape[2])))
            thr = s.topk(k, dim=2).values[..., -1:]
            return s * (s >= thr)
        return f
    T = {
        "id": lambda s, f, sl, l: s,
        "one (s=1, unscaled W)": lambda s, f, sl, l: torch.ones_like(s),
        "const = mean s (layer)": lambda s, f, sl, l: torch.full_like(s, sl["gmean"]),
        "table mean (E[s|table])": lambda s, f, sl, l: sl["tabmean"][None].expand_as(s),
        "cell mean (E[s|cell]) = conversion": lambda s, f, sl, l: Sx[l][f],
        "token gain only (mean_t s of the token)": lambda s, f, sl, l: s.mean((1, 2), keepdim=True).expand_as(s),
        "token x head gain (mean over the head's tables)": lambda s, f, sl, l: s.mean(2, keepdim=True).expand_as(s),
        "table mean x token gain": lambda s, f, sl, l: sl["tabmean"][None] * s.mean((1, 2), keepdim=True) / sl["gmean"],
        "cell mean x token gain": lambda s, f, sl, l: Sx[l][f] * s.mean((1, 2), keepdim=True) / sl["gmean"],
        "cell mean x token-head gain": lambda s, f, sl, l: Sx[l][f] * s.mean(2, keepdim=True) / sl["gmean"],
        "s^0.5": lambda s, f, sl, l: s.sqrt(),
        "s^2": lambda s, f, sl, l: s * s,
        "clip at p99": lambda s, f, sl, l: s.clamp(max=sl["q99"]),
        "clip at p90": lambda s, f, sl, l: s.clamp(max=sl["q90"]),
        "binarise (s>=median)": lambda s, f, sl, l: (s >= sl["med"]).to(s.dtype),
        "top-50% tables of each token-head": topk_mask(0.5),
        "top-25% tables of each token-head": topk_mask(0.25),
        "top-10% tables of each token-head": topk_mask(0.10),
    }
    mean_pres = {"id", "const = mean s (layer)", "table mean (E[s|table])", "cell mean (E[s|cell]) = conversion", "token gain only (mean_t s of the token)",
                 "token x head gain (mean over the head's tables)", "table mean x token gain", "cell mean x token gain", "cell mean x token-head gain"}
    # gain factors: mean(s)/mean(T(s)) per layer on clean C
    fac = {k: [0.] * NL for k in T}; cnt = {k: [0] * NL for k in T}
    def cal2(l):
        cart = carts(C)[l]
        def fwd(x):
            _, u, c, j, ua, ca = cart._addresses(x); s = cart._score(u); f = _global_cells(c, G, tph, K).long()
            for k, fn in T.items():
                if k in mean_pres and k != "id": continue
                fac[k][l] += fn(s, f, stats[l], l).double().sum().item(); cnt[k][l] += s.numel()
            return cart._route(cart._scored_read(c, ca, s, None), x)
        return fwd
    for l in range(NL): carts(C)[l].forward = cal2(l)
    with torch.no_grad():
        for x, y in cal[:4]:
            for i in range(0, 48, 12): C(x[i:i + 12])
    for l in range(NL): del carts(C)[l].__dict__["forward"]
    gm = {k: [stats[l]["gmean"] / (fac[k][l] / cnt[k][l]) if cnt[k][l] else 1.0 for l in range(NL)] for k in T}

    def make(l, fn, factor):
        cart = carts(C)[l]
        def fwd(x):
            _, u, c, j, ua, ca = cart._addresses(x); s = cart._score(u); f = _global_cells(c, G, tph, K).long()
            s2 = fn(s, f, stats[l], l) * factor
            return cart._route(cart._scored_read(c, ca, s2, None), x)
        return fwd

    NBV = int(os.environ.get("DIAG_NB_VAR", 30))     # val batches (of the fixed 100) for the variant evals
    res = dict(nb=NBV, clean_full_window=eval_full(C), clean=eval_full(C, nb=NBV), variants={}, gain_factors={k: v for k, v in gm.items() if k not in mean_pres})
    P("clean", res["clean"])
    # all layers transformed together; plus single-layer variants for a few
    for k, fn in T.items():
        if k == "id": continue
        for mode in (["raw"] + ([] if k in mean_pres else ["gain-matched"])):
            t = time.time()
            for l in range(NL): carts(C)[l].forward = make(l, fn, 1.0 if mode == "raw" else gm[k][l])
            try:
                b = eval_full(C, nb=NBV, mb=24)
            finally:
                for l in range(NL): del carts(C)[l].__dict__["forward"]
            res["variants"][f"{k} [{mode}]"] = b; P(f"{k} [{mode}]: {b:.4f} ({time.time()-t:.0f}s)"); jdump(res, os.path.join(OUT, "score_variants.json"))
    jdump(res, os.path.join(OUT, "score_variants.json"))
    del C; torch.cuda.empty_cache()

    # ---------------- M: soft (two-cell blend) read at eval
    M = load("M"); out = dict(hard=eval_full(M))
    def blend(cart):
        def fwd(x):
            _, u, c, j, ua, ca = cart._addresses(x)
            U = 0.5 / (1 + ua)
            return cart._route(fused_blend_read(cart.weights, c, ca, U), x)
        return fwd
    for l in range(NL): carts(M)[l].forward = blend(carts(M)[l])
    out["soft_blend_all_layers"] = eval_full(M, mb=24)
    for l in range(NL): del carts(M)[l].__dict__["forward"]
    out["soft_blend_one_layer"] = []
    for l in range(NL):
        carts(M)[l].forward = blend(carts(M)[l]); out["soft_blend_one_layer"].append(eval_full(M, mb=24)); del carts(M)[l].__dict__["forward"]
    P("M soft", out)
    jdump(out, os.path.join(OUT, "m_soft_blend.json"))


run()
