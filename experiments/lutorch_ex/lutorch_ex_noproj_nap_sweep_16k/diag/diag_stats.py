"""Diagnostics items 3 (cell usage), 4 (probe margins / uncertainty / neighbour cells), 5a (confidence-score statistics and variance
decomposition, concentration of the cartridge's contribution) from one streaming pass over fixed val batches.
usage: ./run_diag.sh diag_stats.py OUT_DIR MODEL [MODEL...]   (MODEL in C M X CTRL)"""
from diag_lib import *
from diag_lib import _global_cells
import numpy as np

OUT = sys.argv[1]; NAMES = sys.argv[2:]
NB = int(os.environ.get("DIAG_NB", 12))            # val batches (48 x 512 tokens each) for the streaming statistics
NB_NEIGH = int(os.environ.get("DIAG_NB_NEIGH", 3))  # of which the flipped-neighbour statistics (expensive gathers)
MB = 24                                             # rows per forward micro-batch
CH = 512                                            # tokens per statistics chunk
NS = 20000                                          # sampled probes / reads per chunk
NL = 6
os.makedirs(OUT, exist_ok=True)
PCT = [1, 10, 50, 90, 99]


def qs(t, ps=PCT):
    t = t.float().flatten()
    if t.numel() > 16_000_000: t = t[torch.randperm(t.numel(), device=t.device)[:16_000_000]]
    s = t.sort().values
    return {str(p): s[min(s.numel() - 1, int(p / 100 * s.numel()))].item() for p in ps}


def share_top(t, frac):
    """share of sum(t) carried by the top `frac` of the entries of t (sampled)"""
    t = t.float().flatten().clamp_min(0)
    s = t.sort(descending=True).values
    return (s[:max(1, int(frac * s.numel()))].sum() / s.sum()).item()


def run(name):
    m = load(name); G, tph, K, DO = geom(m); nap = int(math.log2(K)); conf = KIND[name] == "conf"
    ncell = G * tph * K
    # ---- pre-pass: per-coordinate mean / std of the cartridge input h (layer's input std)
    s1 = [torch.zeros(384, dtype=torch.float64, device=DEVICE) for _ in range(NL)]; s2 = [torch.zeros_like(s1[0]) for _ in range(NL)]; n0 = 0
    for x, y in val_batches(3):
        for i in range(0, 48, MB):
            tap = Tap(m, ("h",))
            with torch.no_grad(): m(x[i:i + MB])
            tap.close()
            for l in range(NL):
                h = tap[("h", l)].double(); s1[l] += h.sum(0); s2[l] += (h * h).sum(0)
            n0 += x[i:i + MB].numel()
    mu_k = [(s1[l] / n0).float() for l in range(NL)]; sd_k = [(s2[l] / n0 - (s1[l] / n0) ** 2).clamp_min(1e-12).sqrt().float() for l in range(NL)]
    sd_g = [torch.sqrt(((s2[l] / n0).sum() / 384 - ((s1[l] / n0).sum() / 384) ** 2)).item() for l in range(NL)]     # std of all elements

    class LA: pass
    A = []
    for l in range(NL):
        a = LA(); c = carts(m)[l]
        a.W2 = c.weights.detach().reshape(ncell, DO).float(); a.wn = a.W2.norm(dim=1)
        a.hits = torch.zeros(ncell, dtype=torch.float64, device=DEVICE); a.sh = torch.zeros_like(a.hits); a.s2 = torch.zeros_like(a.hits)
        a.mass_w = torch.zeros_like(a.hits)           # sum of s*||W[c]||  per cell
        a.pos_sum = torch.zeros(SEQ, dtype=torch.float64, device=DEVICE); a.pos_n = 0
        a.tokmean, a.tokid, a.onorm, a.tokmean_g = [], [], [], []
        a.samp = {k: [] for k in ("u", "urel_k", "urel_g", "s", "mass", "ua", "uarel_k")}
        a.cnt = dict(n=0, lt01_g=0, lt05_g=0, lt01_k=0, lt05_k=0, lt02_k=0)
        a.bit_ones = torch.zeros(G, tph, nap, dtype=torch.float64, device=DEVICE); a.n_tok = 0
        a.U = dict(n=0, sumU=0., gt025=0, gt01=0, gt04=0)
        a.neigh = dict(n=0, rel=0., rel_u025=0., n_u025=0, rel_med=[], soft_rel=0., soft_n=0, ratio_soft_vs_hard_norm=0., maxrel=0.)
        a.anch = c.anchor_a.long().to(DEVICE)         # [G,tph,nap]
        A.append(a)
    ntok = 0
    t0 = time.time()
    for bi, (x, y) in enumerate(val_batches(NB)):
        for i in range(0, 48, MB):
            tap = Tap(m, ("h", "o"))
            xs = x[i:i + MB]
            with torch.no_grad(): m(xs)
            tap.close()
            ids = xs.reshape(-1)
            for l in range(NL):
                a = A[l]; c = carts(m)[l]; h = tap[("h", l)]; o = tap[("o", l)]
                for s0 in range(0, h.shape[0], CH):
                    hc = h[s0:s0 + CH]; n = hc.shape[0]
                    with torch.no_grad():
                        u, cc, j, ua, ca = addr(c, hc)                              # u [n,G,tph,nap]
                        flat = _global_cells(cc, G, tph, K).long()                   # [n,G,tph]
                        a.hits.index_add_(0, flat.reshape(-1), torch.ones(flat.numel(), dtype=torch.float64, device=DEVICE))
                        # --- probes
                        absu = u.abs()
                        sdk = sd_k[l][a.anch]                                        # [G,tph,nap] std of the probed coordinate
                        rel_k = absu / sdk; rel_g = absu / sd_g[l]
                        a.cnt["n"] += absu.numel()
                        a.cnt["lt01_g"] += (rel_g < 0.1).sum().item(); a.cnt["lt05_g"] += (rel_g < 0.5).sum().item()
                        a.cnt["lt01_k"] += (rel_k < 0.1).sum().item(); a.cnt["lt02_k"] += (rel_k < 0.2).sum().item(); a.cnt["lt05_k"] += (rel_k < 0.5).sum().item()
                        a.bit_ones += (u > 0).double().sum(0); a.n_tok += n
                        idx = torch.randint(0, absu.numel(), (NS,), device=DEVICE)
                        a.samp["u"].append(absu.reshape(-1)[idx]); a.samp["urel_k"].append(rel_k.reshape(-1)[idx]); a.samp["urel_g"].append(rel_g.reshape(-1)[idx])
                        # deciding margin
                        a.samp["ua"].append(ua.reshape(-1)[:NS].clone()); a.samp["uarel_k"].append((ua / sdk.min(dim=-1).values).reshape(-1)[:NS].clone())
                        Uu = 0.5 / (1 + ua)
                        a.U["n"] += Uu.numel(); a.U["sumU"] += Uu.sum().item(); a.U["gt025"] += (Uu > 0.25).sum().item(); a.U["gt01"] += (Uu > 0.1).sum().item(); a.U["gt04"] += (Uu > 0.4).sum().item()
                        # --- score
                        wn_c = a.wn[flat]                                            # ||W[c]||
                        if conf:
                            s = c._score(u)                                          # [n,G,tph]
                            a.sh.index_add_(0, flat.reshape(-1), s.reshape(-1).double()); a.s2.index_add_(0, flat.reshape(-1), (s * s).reshape(-1).double())
                            a.mass_w.index_add_(0, flat.reshape(-1), (s * wn_c).reshape(-1).double())
                            tm = s.mean((1, 2)); a.tokmean.append(tm); a.tokmean_g.append(s.mean(2))   # [n], [n,G]
                            a.pos_sum += s.double().sum((1, 2)).view(-1, SEQ).sum(0) if n % SEQ == 0 else 0
                            mass = s * wn_c
                        else:
                            mass = wn_c
                            a.tokmean.append(torch.zeros(n, device=DEVICE))
                        if s0 == 0 or True:
                            a.tokid.append(ids[s0:s0 + CH]); a.onorm.append(o[s0:s0 + CH].norm(dim=1))
                        a.pos_n += n
                        idx2 = torch.randint(0, mass.numel(), (NS,), device=DEVICE)
                        a.samp["mass"].append(mass.reshape(-1)[idx2])
                        if conf: a.samp["s"].append(s.reshape(-1)[idx2])
                    # --- flipped neighbour (expensive): only the first NB_NEIGH batches, 256-token sub-chunks
                    if bi < NB_NEIGH:
                        with torch.no_grad():
                            for r0 in range(0, n, 256):
                                fl = flat[r0:r0 + 256]; fa = _global_cells(ca[r0:r0 + 256], G, tph, K).long()
                                Wc = a.W2[fl]; Wa = a.W2[fa]                         # [n,G,tph,48]
                                d = (Wa - Wc).norm(dim=-1) / Wc.norm(dim=-1).clamp_min(1e-12)
                                uu = 0.5 / (1 + ua[r0:r0 + 256])
                                a.neigh["n"] += d.numel(); a.neigh["rel"] += d.sum().item()
                                msk = uu > 0.25
                                a.neigh["rel_u025"] += d[msk].sum().item(); a.neigh["n_u025"] += msk.sum().item()
                                a.neigh["maxrel"] = max(a.neigh["maxrel"], d.max().item())
                                a.neigh["rel_med"].append(d.reshape(-1)[:20000].clone())
                                # soft (blended) read vs hard read, per (token, group): ||sum_t U (W[c'] - W[c])|| / ||sum_t W[c]||
                                if not conf:
                                    yh = Wc.sum(2); ys = (uu[..., None] * (Wa - Wc)).sum(2)
                                    a.neigh["soft_rel"] += (ys.norm(dim=-1) / yh.norm(dim=-1).clamp_min(1e-12)).sum().item(); a.neigh["soft_n"] += ys.shape[0] * ys.shape[1]
                                else:
                                    sc = c._score(u[r0:r0 + 256])
                                    yh = (sc[..., None] * Wc).sum(2); ys = (sc[..., None] * (Wa - Wc) * uu[..., None]).sum(2)
                                    a.neigh["soft_rel"] += (ys.norm(dim=-1) / yh.norm(dim=-1).clamp_min(1e-12)).sum().item(); a.neigh["soft_n"] += ys.shape[0] * ys.shape[1]
                                del Wc, Wa
            ntok += xs.numel()
        P(f"[{name}] batch {bi+1}/{NB} {time.time()-t0:.0f}s")
    # ------------------------------------------------------------------ finalise
    res = dict(name=name, ntok=ntok, nb=NB, layers=[])
    for l in range(NL):
        a = A[l]; r = dict(layer=l, input_std_global=sd_g[l])
        hits = a.hits; Nres = hits.sum().item()
        # ---------------- cell usage (item 3)
        p = (hits.view(G * tph, K) / hits.view(G * tph, K).sum(1, keepdim=True))      # within-table distribution
        pk = (p * K)
        Hn = -(p.clamp_min(1e-30) * p.clamp_min(1e-30).log()).sum(1) / math.log(K)    # normalised entropy per table
        srt = p.sort(dim=1, descending=True).values
        n90 = ((srt.cumsum(1) < 0.9).sum(1) + 1).double()
        pg = hits / hits.sum()
        gs = pg.sort(descending=True).values; ncell90 = int((gs.cumsum(0) < 0.9).sum().item() + 1)
        Hg = -(pg.clamp_min(1e-30) * pg.clamp_min(1e-30).log2()).sum().item()
        r["usage"] = dict(
            entropy_norm_mean=Hn.mean().item(), entropy_norm_median=Hn.median().item(), entropy_norm_p10=Hn.quantile(0.1).item() if Hn.numel() < 16e6 else None, entropy_norm_min=Hn.min().item(),
            entropy_global_bits=Hg, entropy_global_max_bits=math.log2(ncell),
            frac_cells_above_uniform=(pk > 1).double().mean().item(), frac_cells_below_half=(pk < 0.5).double().mean().item(), frac_cells_below_0p1=(pk < 0.1).double().mean().item(),
            frac_cells_below_0p01=(pk < 0.01).double().mean().item(), n_dead_cells=int((hits == 0).sum().item()),
            pk_pcts={str(q): pk.flatten().quantile(q / 100).item() for q in (1, 10, 50, 90, 99)} if pk.numel() < 16e6 else None, pk_max=pk.max().item(),
            cells_for_90pct_per_table_mean=n90.mean().item(), cells_for_90pct_per_table_median=n90.median().item(), K=K,
            cells_for_90pct_global=ncell90, cells_for_90pct_global_frac=ncell90 / ncell,
            tables_with_dead_bit_frac=None,
            pk_hist=torch.histc(pk.float().cpu(), bins=48, min=0, max=3).tolist(), pk_frac_over3=(pk > 3).double().mean().item(),
            pk_sorted_mean=(srt * K).mean(0).tolist() if K <= 64 else (srt * K).mean(0)[::max(1, K // 64)].tolist(),
        )
        if conf:     # mass-weighted usage: what the confidence read actually uses (sum of s*||W||)
            mw = a.mass_w; pm = (mw.view(G * tph, K) / mw.view(G * tph, K).sum(1, keepdim=True))
            Hm = -(pm.clamp_min(1e-30) * pm.clamp_min(1e-30).log()).sum(1) / math.log(K)
            r["usage"]["mass_entropy_norm_mean"] = Hm.mean().item()
            r["usage"]["mass_frac_above_uniform"] = (pm * K > 1).double().mean().item()
            r["usage"]["mass_cells_for_90pct_per_table_mean"] = ((pm.sort(dim=1, descending=True).values.cumsum(1) < 0.9).sum(1) + 1).double().mean().item()
        # ---------------- probes / margins (item 4)
        sa = {k: torch.cat(v) for k, v in a.samp.items() if v}
        cn = a.cnt
        be = (a.bit_ones / a.n_tok)                       # P(bit=1) per probe
        bc = be.clamp(1e-9, 1 - 1e-9)
        r["probes"] = dict(
            abs_u_pcts=qs(sa["u"]), abs_u_rel_coord_std_pcts=qs(sa["urel_k"]), abs_u_rel_global_std_pcts=qs(sa["urel_g"]),
            frac_lt_0p1_global=cn["lt01_g"] / cn["n"], frac_lt_0p5_global=cn["lt05_g"] / cn["n"],
            frac_lt_0p1_coord=cn["lt01_k"] / cn["n"], frac_lt_0p2_coord=cn["lt02_k"] / cn["n"], frac_lt_0p5_coord=cn["lt05_k"] / cn["n"],
            mean_abs_u=sa["u"].mean().item(),
            bit_p1_mean=be.mean().item(), frac_probes_bit_const_gt98=((be > 0.98) | (be < 0.02)).double().mean().item(), frac_probes_bit_balanced_30_70=((be > 0.3) & (be < 0.7)).double().mean().item(),
            bit_entropy_mean=(-(bc * bc.log2() + (1 - bc) * (1 - bc).log2())).mean().item(),
            coord_mean_over_std_abs_mean=(mu_k[l].abs() / sd_k[l]).mean().item(),
            abs_u_hist_rel_coord=torch.histc(sa["urel_k"].clamp(max=4).cpu(), bins=40, min=0, max=4).tolist(),
        )
        r["uncertainty"] = dict(
            deciding_margin_abs_pcts=qs(sa["ua"]), deciding_margin_rel_coord_pcts=qs(sa["uarel_k"]),
            U_mean=a.U["sumU"] / a.U["n"], share_U_gt_0p25=a.U["gt025"] / a.U["n"], share_U_gt_0p1=a.U["gt01"] / a.U["n"], share_U_gt_0p4=a.U["gt04"] / a.U["n"],
        )
        nb_ = a.neigh
        if nb_["n"]:
            rm = torch.cat(nb_["rel_med"])
            r["neighbour"] = dict(rel_diff_mean=nb_["rel"] / nb_["n"], rel_diff_median=rm.median().item(), rel_diff_mean_when_U_gt_0p25=nb_["rel_u025"] / max(1, nb_["n_u025"]),
                                  rel_diff_max=nb_["maxrel"], soft_minus_hard_over_hard_norm=nb_["soft_rel"] / max(1, nb_["soft_n"]), n_reads=nb_["n"])
        # ---------------- confidence score (item 5a)
        tokid = torch.cat(a.tokid); onorm = torch.cat(a.onorm)
        r["tokens"] = dict(out_norm_top10pct_share_by_own_norm=share_top(onorm, 0.1), out_sqnorm_top10pct_share_by_own_norm=share_top(onorm ** 2, 0.1))
        r["mass"] = dict(top1pct_reads_share=share_top(sa["mass"], 0.01), top10pct_reads_share=share_top(sa["mass"], 0.1), top50pct_reads_share=share_top(sa["mass"], 0.5))
        if conf:
            Ntot = Nres
            sh, s2 = a.sh, a.s2
            mean = sh.sum() / Ntot; var = s2.sum() / Ntot - mean ** 2
            hit = hits > 0
            def eta(sums, cnts):
                mk = cnts > 0
                return ((cnts[mk] * (sums[mk] / cnts[mk] - mean) ** 2).sum() / Ntot / var).item()
            eta_cell = eta(sh, hits)
            eta_table = eta(sh.view(G * tph, K).sum(1), hits.view(G * tph, K).sum(1))
            eta_head = eta(sh.view(G, tph * K).sum(1), hits.view(G, tph * K).sum(1))
            tm = torch.cat(a.tokmean).double()
            eta_tok = (tm.var(unbiased=False) / var).item()
            # input token identity
            V = int(tokid.max().item()) + 1
            sv = torch.zeros(V, dtype=torch.float64, device=DEVICE).index_add_(0, tokid, tm); cv = torch.zeros_like(sv).index_add_(0, tokid, torch.ones_like(tm))
            eta_vocab = ((cv[cv > 0] * (sv[cv > 0] / cv[cv > 0] - tm.mean()) ** 2).sum() / tm.numel() / var).item()
            # position in the 512-context (sum over rows)
            tmpos = tm.view(-1, SEQ)
            eta_pos = (tmpos.mean(0).var(unbiased=False) / var).item()
            sm = sa["s"]
            r["score"] = dict(
                mean=mean.item(), std=var.sqrt().item(), cv=(var.sqrt() / mean).item(), s_pcts=qs(sm, [1, 10, 50, 90, 99, 99.9]),
                frac_s_below_0p1_of_mean=(sm < 0.1 * mean.item()).float().mean().item(), frac_s_above_3x_mean=(sm > 3 * mean.item()).float().mean().item(),
                eta2_cell=eta_cell, eta2_table=eta_table, eta2_head=eta_head, eta2_token_instance=eta_tok, eta2_input_token_id=eta_vocab, eta2_position=eta_pos,
                eta2_table_plus_token_instance=eta_table + eta_tok, resid_after_cell=1 - eta_cell,
                token_mean_s_cv=(tm.std() / tm.mean()).item(), token_mean_s_pcts=qs(tm.float(), [1, 10, 50, 90, 99]),
                s_hist_over_mean=torch.histc((sm / mean.item()).clamp(max=6).cpu(), bins=48, min=0, max=6).tolist(),
                s_sample_cdf_pts=[torch.quantile(sm[:1_000_000], q).item() for q in torch.linspace(0.01, 0.99, 25, device=DEVICE)],
            )
            # concentration of the cartridge's contribution over tokens, ranked by the token's mean score
            order = tm.argsort(descending=True); k10 = int(0.1 * order.numel()); k1 = int(0.01 * order.numel())
            on = onorm.double()
            r["score"].update(
                out_norm_share_top10pct_tokens_by_s=(on[order[:k10]].sum() / on.sum()).item(), out_norm_share_top1pct_tokens_by_s=(on[order[:k1]].sum() / on.sum()).item(),
                out_sqnorm_share_top10pct_tokens_by_s=((on[order[:k10]] ** 2).sum() / (on ** 2).sum()).item(),
                corr_tokmean_s_vs_out_norm=torch.corrcoef(torch.stack([tm, on]))[0, 1].item(),
                share_of_s_mass_top10pct_tokens=(tm[order[:k10]].sum() / tm.sum()).item())
        res["layers"].append(r)
        u = r["usage"]
        P(f"[{name}] L{l} usage Hn={u['entropy_norm_mean']:.3f} above-uniform={u['frac_cells_above_uniform']:.3f} n90={u['cells_for_90pct_per_table_mean']:.2f}/{K} | "
          f"|u|rel p50={r['probes']['abs_u_rel_coord_std_pcts']['50']:.3f} lt0.5={r['probes']['frac_lt_0p5_coord']:.3f} | U>.25={r['uncertainty']['share_U_gt_0p25']:.3f}"
          + (f" | s cv={r['score']['cv']:.2f} eta2 cell={r['score']['eta2_cell']:.3f} tok={r['score']['eta2_token_instance']:.3f} top10tok={r['score']['out_norm_share_top10pct_tokens_by_s']:.3f}" if conf else ""))
    jdump(res, os.path.join(OUT, f"stats_{name}.json"))


for n in NAMES:
    run(n)
    torch.cuda.empty_cache()
