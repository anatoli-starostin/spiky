"""Item 6 (CKA between the residual streams of C, M, X; isolated vs end-to-end cartridge error of X; layer swap evals) and
item 8 (closed-form repairs of X: per-layer scalar gain / per-channel affine / full ridge refit of the decompress input->output).
usage: ./run_diag.sh diag_cka_fit.py OUT_DIR cka|fit [...]"""
from diag_lib import *

OUT = sys.argv[1]; ITEMS = sys.argv[2:]
os.makedirs(OUT, exist_ok=True)
NL = 6; MB = 24


def save(name, obj):
    jdump(obj, os.path.join(OUT, name + ".json")); P("saved", name)


# ------------------------------------------------------------------------------------------------ item 6
def cka(nb=16):
    C, M, X = load("C"), load("M"), load("X")
    mods = dict(C=C, M=M, X=X)
    pairs = [("C", "M"), ("C", "X"), ("M", "X")]
    cross_pairs = [("C", "M"), ("C", "X")]
    D = 384
    mean = {n: [torch.zeros(D, dtype=torch.float64, device=DEVICE) for _ in range(7)] for n in mods}
    selfg = {n: [torch.zeros(D, D, dtype=torch.float64, device=DEVICE) for _ in range(7)] for n in mods}
    cross = {p: [[torch.zeros(D, D, dtype=torch.float64, device=DEVICE) for _ in range(7)] for _ in range(7)] for p in pairs}
    omean = {n: [torch.zeros(D, dtype=torch.float64, device=DEVICE) for _ in range(NL)] for n in mods}
    oself = {n: [torch.zeros(D, D, dtype=torch.float64, device=DEVICE) for _ in range(NL)] for n in mods}
    ocross = {p: [torch.zeros(D, D, dtype=torch.float64, device=DEVICE) for _ in range(NL)] for p in pairs}
    N = 0
    cos_stream = {p: [[] for _ in range(7)] for p in pairs}; rel_stream = {p: [[0., 0.] for _ in range(7)] for p in pairs}
    iso = [dict(cos=[], rel=[], ratio=[]) for _ in range(NL)]; e2e = [dict(cos=[], rel=[], ratio=[]) for _ in range(NL)]
    iso_mc = [dict(cos=[], rel=[], ratio=[]) for _ in range(NL)]
    for bi, (x, y) in enumerate(val_batches(nb)):
        for i in range(0, 48, MB):
            xs = x[i:i + MB]; F, O, H = {}, {}, {}
            for n, m in mods.items():
                tap = Tap(m, ("h", "o", "xout"))
                with torch.no_grad(): m(xs)
                tap.close()
                F[n] = [m.tok_emb(xs).reshape(-1, D).detach()] + [tap[("xout", l)] for l in range(NL)]
                O[n] = [tap[("o", l)] for l in range(NL)]; H[n] = [tap[("h", l)] for l in range(NL)]
            N += F["C"][0].shape[0]
            for n in mods:
                for i_ in range(7):
                    f = F[n][i_].double(); mean[n][i_] += f.sum(0); selfg[n][i_] += f.T @ f
                for l in range(NL):
                    o = O[n][l].double(); omean[n][l] += o.sum(0); oself[n][l] += o.T @ o
            for (a, b) in pairs:
                for l in range(NL):
                    ocross[(a, b)][l] += O[a][l].double().T @ O[b][l].double()
                for i_ in range(7):
                    cos_stream[(a, b)][i_].append(torch.nn.functional.cosine_similarity(F[a][i_], F[b][i_], dim=1).mean().item())
                    rel_stream[(a, b)][i_][0] += (F[a][i_] - F[b][i_]).pow(2).sum().item(); rel_stream[(a, b)][i_][1] += F[a][i_].pow(2).sum().item()
            for (a, b) in cross_pairs:
                for i_ in range(7):
                    fa = F[a][i_].double()
                    for j_ in range(7):
                        cross[(a, b)][i_][j_] += fa.T @ F[b][j_].double()
            for (a, b) in [("M", "X")]:
                for i_ in range(7):
                    cross[(a, b)][i_][i_] += F[a][i_].double().T @ F[b][i_].double()
            # isolated vs end-to-end cartridge error of X relative to C
            with torch.no_grad():
                for l in range(NL):
                    oiso = X.blocks[l].ffn(H["C"][l])
                    for acc, val in ((iso[l], oiso), (e2e[l], O["X"][l])):
                        c_, r_, n_ = cos_rel(O["C"][l], val); acc["cos"].append(c_); acc["rel"].append(r_); acc["ratio"].append(n_)
        P(f"cka batch {bi+1}/{nb}")
    def cka_of(sab, ma, mb_, saa, ma2, sbb, mb2):
        cab = sab / N - torch.outer(ma / N, mb_ / N); caa = saa / N - torch.outer(ma2 / N, ma2 / N); cbb = sbb / N - torch.outer(mb2 / N, mb2 / N)
        return (cab.norm() ** 2 / (caa.norm() * cbb.norm())).item()
    res = {"N_tokens": N, "stream_labels": ["emb"] + [f"L{l}" for l in range(NL)]}
    res["cka_same_layer"] = {f"{a}-{b}": [cka_of(cross[(a, b)][i][i], mean[a][i], mean[b][i], selfg[a][i], mean[a][i], selfg[b][i], mean[b][i]) for i in range(7)] for (a, b) in pairs}
    res["cka_matrix"] = {f"{a}-{b}": [[cka_of(cross[(a, b)][i][j], mean[a][i], mean[b][j], selfg[a][i], mean[a][i], selfg[b][j], mean[b][j]) for j in range(7)] for i in range(7)] for (a, b) in cross_pairs}
    res["cka_cart_output"] = {f"{a}-{b}": [cka_of(ocross[(a, b)][l], omean[a][l], omean[b][l], oself[a][l], omean[a][l], oself[b][l], omean[b][l]) for l in range(NL)] for (a, b) in pairs}
    res["stream_cos"] = {f"{a}-{b}": [sum(v) / len(v) for v in cos_stream[(a, b)]] for (a, b) in pairs}
    res["stream_rel_err"] = {f"{a}-{b}": [(v[0] / v[1]) ** 0.5 for v in rel_stream[(a, b)]] for (a, b) in pairs}
    res["X_vs_C_cart_output_isolated"] = [{k: sum(v) / len(v) for k, v in d.items()} for d in iso]
    res["X_vs_C_cart_output_end_to_end"] = [{k: sum(v) / len(v) for k, v in d.items()} for d in e2e]
    # swap evals (bpb)
    sw = {"C_val": eval_full(C), "X_val": eval_full(X)}
    def fn_from(other): return lambda l, h, o: other.blocks[l].ffn(h)
    sw["C_with_layer_l_from_X"] = [];  sw["C_cum_layers_0..l_from_X"] = []; sw["X_with_layer_l_from_C"] = []; sw["X_cum_layers_0..l_from_C"] = []
    sw["C_cum_layers_l..5_from_X"] = []
    for l in range(NL):
        with Patch(C, {l: fn_from(X)}): sw["C_with_layer_l_from_X"].append(eval_full(C))
        with Patch(C, {k: fn_from(X) for k in range(l + 1)}): sw["C_cum_layers_0..l_from_X"].append(eval_full(C))
        with Patch(C, {k: fn_from(X) for k in range(l, NL)}): sw["C_cum_layers_l..5_from_X"].append(eval_full(C))
        with Patch(X, {l: fn_from(C)}): sw["X_with_layer_l_from_C"].append(eval_full(X))
        with Patch(X, {k: fn_from(C) for k in range(l + 1)}): sw["X_cum_layers_0..l_from_C"].append(eval_full(X))
        P("swap", l, {k: v[-1] for k, v in sw.items() if isinstance(v, list)})
    res["swaps"] = sw
    save("cka_swap", res)


# ------------------------------------------------------------------------------------------------ item 8
def fit(nb_cal=8):
    C, X = load("C"), load("X")
    cal = train_batches(nb_cal)
    D = 384
    # ---- calibration data from C: targets o_C (cartridge contribution incl. decompress bias), C's residual out; and X-cart-on-C's-h group sums
    oC = [[] for _ in range(NL)]; xoutC = [[] for _ in range(NL)]; giso = [[] for _ in range(NL)]
    def collect_C(batches, store):
        for x, y in batches:
            for i in range(0, 48, MB):
                tap = Tap(C, ("h", "o", "xout"))
                with torch.no_grad(): C(x[i:i + MB])
                tap.close()
                for l in range(NL):
                    store["o"][l].append(tap[("o", l)]); store["x"][l].append(tap[("xout", l)])
                    with torch.no_grad():
                        h = tap[("h", l)]; cx = X.blocks[l].ffn.proj.cartridge
                        store["g"][l].append(torch.cat([cx(h[s:s + 4096, None, :]).reshape(-1, D) for s in range(0, h.shape[0], 4096)]))
    store = dict(o=oC, x=xoutC, g=giso)
    collect_C(cal, store)
    oC = [torch.cat(v) for v in oC]; xoutC = [torch.cat(v) for v in xoutC]; giso = [torch.cat(v) for v in giso]
    P("calibration tokens", oC[0].shape[0])
    vb = val_batches(4)
    vo, vx, vg = [[] for _ in range(NL)], [[] for _ in range(NL)], [[] for _ in range(NL)]
    collect_C(vb, dict(o=vo, x=vx, g=vg)); vo = [torch.cat(v) for v in vo]; vg = [torch.cat(v) for v in vg]
    dec = [X.blocks[l].ffn.proj.decompress for l in range(NL)]
    W0 = [d.weight.detach().clone() for d in dec]; b0 = [d.bias.detach().clone() for d in dec]
    def restore():
        for l in range(NL): dec[l].weight.data.copy_(W0[l]); dec[l].bias.data.copy_(b0[l])

    def solve(kind, g, t, l):
        """returns (weight [out,in], bias [out]) of the repaired decompress, fitted on cartridge group sums g -> targets t (both [N,384])"""
        W, b = W0[l], b0[l]
        o = g @ W.T + b
        if kind == "gain":
            a = ((t - b) * (o - b)).sum() / (o - b).pow(2).sum()
            return W * a, b
        if kind == "diag":
            om, tm = o.mean(0), t.mean(0)
            a = ((o - om) * (t - tm)).sum(0) / (o - om).pow(2).sum(0).clamp_min(1e-12)
            d = tm - a * om
            return W * a[:, None], a * b + d
        if kind == "full":
            Z = torch.cat([g.double(), torch.ones(g.shape[0], 1, device=g.device, dtype=torch.float64)], 1)
            ZtZ = Z.T @ Z; lam = 1e-4 * ZtZ.diagonal().mean()
            reg = lam * torch.eye(D + 1, device=g.device, dtype=torch.float64); reg[-1, -1] = 0
            beta = torch.linalg.solve(ZtZ + reg, Z.T @ t.double())
            return beta[:D].T.float().contiguous(), beta[D].float().contiguous()
    def apply(l, Wn, bn):
        dec[l].weight.data.copy_(Wn); dec[l].bias.data.copy_(bn)

    def quality(l, Wn, bn, g, t):
        o = g @ Wn.T + bn
        c_, r_, n_ = cos_rel(t, o)
        r2 = 1 - ((t - o).pow(2).sum() / (t - t.mean(0)).pow(2).sum()).item()
        return dict(cos=c_, rel_err=r_, norm_ratio=n_, r2=r2)

    res = dict(baseline=eval_full(X), cal_tokens=oC[0].shape[0])
    # isolated fit quality (X's cartridge on C's hidden state) before / after
    res["iso_quality_before"] = [quality(l, W0[l], b0[l], vg[l], vo[l]) for l in range(NL)]
    kinds = ["gain", "diag", "full"]
    # ---- (A) isolated fits: all layers fitted on C's own hidden states, applied together
    res["iso"] = {}
    for kd in kinds:
        restore(); qual = []
        for l in range(NL):
            Wn, bn = solve(kd, giso[l], oC[l], l); apply(l, Wn, bn)
            qual.append(dict(train=quality(l, Wn, bn, giso[l], oC[l]), val=quality(l, Wn, bn, vg[l], vo[l])))
        res["iso"][kd] = dict(bpb=eval_full(X), quality=qual); P("iso", kd, res["iso"][kd]["bpb"])
    # ---- (B) sequential fits in-model: layer l fitted on X's own (already repaired upstream) states; target = C's cartridge output for the same tokens
    #          ("seq_out") or the increment that would make X's residual stream equal C's after the block ("seq_stream", an optimistic upper bound)
    def X_states(batches):
        gs = [[] for _ in range(NL)]; xp = [[] for _ in range(NL)]
        for x, y in batches:
            for i in range(0, 48, MB):
                tap = Tap(X, ("g", "xpre"))
                with torch.no_grad(): X(x[i:i + MB])
                tap.close()
                for l in range(NL): gs[l].append(tap[("g", l)]); xp[l].append(tap[("xpre", l)])
        return [torch.cat(v) for v in gs], [torch.cat(v) for v in xp]
    # layer-by-layer: re-run X on the calibration tokens after fixing layer l-1 (cheap: fused forward)
    for mode in ("seq_out", "seq_stream"):
        res[mode] = {}
        for kd in kinds:
            restore(); prog = []; qual = []
            for l in range(NL):
                gs, xp = X_states(cal)
                tgt = oC[l] if mode == "seq_out" else (xoutC[l] - xp[l])
                Wn, bn = solve(kd, gs[l], tgt, l); apply(l, Wn, bn)
                q = quality(l, Wn, bn, gs[l], tgt)
                prog.append(eval_full(X)); qual.append(q)
                del gs, xp
            res[mode][kd] = dict(bpb_after_layer=prog, bpb=prog[-1], fit_quality=qual); P(mode, kd, prog)
    restore()
    # ---- (C) what the best possible per-layer output rescaling would do, as oracle bounds on the gain: scale of layer l alone (grid)
    res["gain_grid_single_layer"] = {}
    for l in range(NL):
        row = {}
        for a in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
            dec[l].weight.data.copy_(W0[l] * a); row[str(a)] = eval_full(X); dec[l].weight.data.copy_(W0[l])
        res["gain_grid_single_layer"][str(l)] = row
    # fitted iso gains for reference
    res["iso_gain_values"] = []
    for l in range(NL):
        o = giso[l] @ W0[l].T + b0[l]; res["iso_gain_values"].append((((oC[l] - b0[l]) * (o - b0[l])).sum() / (o - b0[l]).pow(2).sum()).item())
    save("fit", res)


if __name__ == "__main__":
    for it in ITEMS:
        t = time.time(); globals()[it](); P(f"[{it}] {time.time()-t:.0f}s")
