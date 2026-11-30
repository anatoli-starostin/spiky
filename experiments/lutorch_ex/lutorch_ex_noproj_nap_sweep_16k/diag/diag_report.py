"""Figures (PNG) + markdown tables from the JSON results of the diag_*.py scripts.
usage: python diag_report.py RESULTS_DIR OUT_DIR     (needs matplotlib; no GPU)"""
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
COL = dict(C="#1f77b4", M="#d55e00", X="#7f7f7f", CTRL="#009e73")
LAB = dict(C="C confidence (1.1591)", M="M manifesto-hard (1.2002)", X="X converted C (2.2155)", CTRL="CTRL conf nap8 (1.1724)")
NL = 6
L = list(range(NL))
def J(n):
    p = os.path.join(R, n + ".json")
    return json.load(open(p)) if os.path.exists(p) else None
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
SEC = {}
md = []


def sec(k):
    global md
    md = SEC.setdefault(k, [])


def f(x, d=3):
    return "—" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def table(title, header, rows):
    md.append(f"\n**{title}**\n")
    md.append("| " + " | ".join(header) + " |"); md.append("|" + "---|" * len(header))
    for r in rows: md.append("| " + " | ".join(str(c) for c in r) + " |")
    md.append("")


def per_layer(title, d, key, models=("C", "M", "X", "CTRL"), digits=3, sub=None, fmt=None):
    rows = []
    for l in L:
        row = [l]
        for n in models:
            if n not in d: row.append("—"); continue
            v = d[n]['layers'][l] if 'layers' in d[n] else d[n][l]
            for k in (key if isinstance(key, (list, tuple)) else [key]): v = v[k]
            row.append(f(v, digits) if fmt is None else fmt(v))
        rows.append(row)
    table(title, ["layer"] + list(models), rows)


# ======================================================================== 1 reliance
sec('1')
rel = J("reliance")
if rel:
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    w = 0.2
    for i, n in enumerate(("C", "M", "X", "CTRL")):
        ax[0].bar(np.arange(NL) + (i - 1.5) * w, [v - rel[n]["full"] for v in rel[n]["zero_one"]], w, color=COL[n], label=LAB[n])
    ax[0].set_yscale("symlog", linthresh=0.02); ax[0].set_xlabel("layer whose cartridge output is zeroed"); ax[0].set_ylabel("Δ val bpb vs the model itself")
    ax[0].set_title("Zero ONE layer's cartridge contribution"); ax[0].legend(fontsize=7)
    for i, n in enumerate(("C", "M", "X", "CTRL")):
        ax[1].plot(L, [v - rel[n]["full"] for v in rel[n]["zero_prefix"]] + [rel[n]["all_zero"] - rel[n]["full"]], "o-", color=COL[n], label=LAB[n])
    ax[1].axhline(0, color="k", lw=0.5); ax[1].set_xlabel("zero layers 0..l (l=5: all)"); ax[1].set_ylabel("Δ val bpb"); ax[1].set_title("Zero cartridges cumulatively")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig1_layer_reliance.png")); plt.close()
    rows = []
    for l in L:
        rows.append([l] + [f"{rel[n]['zero_one'][l]:.4f} ({rel[n]['zero_one'][l]-rel[n]['full']:+.4f})" for n in ("C", "M", "X", "CTRL")])
    rows.append(["all 6"] + [f"{rel[n]['all_zero']:.4f} ({rel[n]['all_zero']-rel[n]['full']:+.4f})" for n in ("C", "M", "X", "CTRL")])
    rows.append(["none (full)"] + [f"{rel[n]['full']:.4f}" for n in ("C", "M", "X", "CTRL")])
    table("1a. val bpb with the cartridge contribution (whole FFN branch output incl. decompress bias) of ONE layer zeroed (Δ vs unmodified)", ["zeroed layer", "C", "M", "X", "CTRL"], rows)
    rows = [[l] + [f"{rel[n]['only_one'][l]:.4f}" for n in ("C", "M", "X", "CTRL")] for l in L]
    table("1b. val bpb with ONLY layer l's cartridge kept (the other five zeroed)", ["kept layer", "C", "M", "X", "CTRL"], rows)
    rows = [[f"0..{l}"] + [f"{rel[n]['zero_prefix'][l]:.4f}" for n in ("C", "M", "X", "CTRL")] for l in range(NL - 1)]
    table("1c. val bpb with layers 0..l zeroed", ["zeroed", "C", "M", "X", "CTRL"], rows)


sec('1')
rm_ = J("reliance_mean")
if rm_:
    rows = [[l] + [f"{rm_[n]['mean_one'][l]:.4f} ({rm_[n]['mean_one'][l]-rm_[n]['full']:+.4f})" for n in ("C", "M", "X", "CTRL")] for l in L]
    rows.append(["all 6"] + [f"{rm_[n]['mean_all']:.4f} ({rm_[n]['mean_all']-rm_[n]['full']:+.4f})" for n in ("C", "M", "X", "CTRL")])
    table("1d. val bpb when layer l's cartridge contribution is replaced by its token-mean (a constant vector, mean over 8 val batches) instead of zero: how much of the layer's work is token-independent (bias-like)", ["constant layer", "C", "M", "X", "CTRL"], rows)

# ======================================================================== 2 sizes
sec('2')
sz = J("sizes")
if sz:
    per_layer("2a. mean cartridge output norm ||o_l|| (after decompress, incl. its bias) per token", sz, "out_norm_mean")
    per_layer("2b. mean residual-stream norm at the cartridge's input (before the FFN branch is added)", sz, "resid_norm_mean")
    per_layer("2c. ratio ||o_l|| / ||residual|| (mean over tokens of the token-wise ratio)", sz, "ratio_mean_tokenwise")
    per_layer("2d. ratio, token-wise median", sz, "ratio_median_tokenwise")
    rows = [[l] + [f"{sz[n]['layers'][l]['W_norm_mean']:.4f} / {sz[n]['layers'][l]['W_norm_median']:.4f} / {sz[n]['layers'][l]['W_norm_max']:.4f}" for n in ("C", "M", "X", "CTRL")] for l in L]
    table("2e. table-cell vector norm ||W[c]|| mean / median / max (X's W is the scaled one, S·W)", ["layer", "C", "M", "X", "CTRL"], rows)
    rows = [[l] + [f"{sz[n]['layers'][l]['W_norm_pcts']['p1']:.4f} / {sz[n]['layers'][l]['W_norm_pcts']['p99']:.4f} (CV {sz[n]['layers'][l]['W_norm_cv']:.2f})" for n in ("C", "M", "X", "CTRL")] for l in L]
    table("2f. ||W[c]|| p1 / p99 (coefficient of variation over cells)", ["layer", "C", "M", "X", "CTRL"], rows)
    rows = [[l] + [f"{sz[n]['layers'][l]['W_pr']:.1f} / {sz[n]['layers'][l]['dec_pr']:.0f} / {sz[n]['layers'][l]['dec_head_pr_mean']:.1f} / {sz[n]['layers'][l]['out_cov_pr']:.1f}" for n in ("C", "M", "X", "CTRL")] for l in L]
    table("2g. effective rank (participation ratio of squared singular values): table matrix W [cells, 48] (max 48) / decompress [384x384] (max 384) / mean per-head decompress block [384x48] (max 48) / covariance of the layer's output o_l over tokens (max 384)", ["layer", "C", "M", "X", "CTRL"], rows)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for n in ("C", "M", "X", "CTRL"):
        ax[0].plot(L, [sz[n]["layers"][l]["ratio_mean_tokenwise"] for l in L], "o-", color=COL[n], label=LAB[n])
        ax[1].plot(L, [sz[n]["layers"][l]["W_norm_mean"] for l in L], "o-", color=COL[n])
        ax[2].plot(L, [sz[n]["layers"][l]["out_cov_pr"] for l in L], "o-", color=COL[n])
    ax[0].set_yscale("log"); ax[0].set_title("||cartridge output|| / ||residual stream||"); ax[0].legend(fontsize=7)
    ax[1].set_yscale("log"); ax[1].set_title("mean ||W[c]|| (table cell vector)")
    ax[2].set_title("effective rank of the layer's output (PR of cov(o_l))")
    for a in ax: a.set_xlabel("layer")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig2_sizes.png")); plt.close()
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for n in ("C", "M", "X"):
        for l, ls in ((1, "-"), (5, "--")):
            h = np.array(sz[n]["layers"][l]["W_norm_hist"]); e = np.linspace(0, sz[n]["layers"][l]["W_norm_hist_max"], 61); c = 0.5 * (e[1:] + e[:-1])
            mean = sz[n]["layers"][l]["W_norm_mean"]
            ax[0].plot(c / mean, h / h.sum() * 60 / (e[-1] / mean), ls, color=COL[n], label=f"{n} layer {l}")
        ax[1].plot(sz[n]["layers"][1]["W_sv_normalized"], color=COL[n], label=f"{n} L1 table W")
        ax[1].plot(sz[n]["layers"][1]["dec_sv_normalized"][:48], ":", color=COL[n], label=f"{n} L1 decompress (first 48)")
    ax[0].set_xlabel("||W[c]|| / mean"); ax[0].set_ylabel("density"); ax[0].set_title("distribution of cell vector norms"); ax[0].legend(fontsize=7); ax[0].set_xlim(0, 4)
    ax[1].set_xlabel("index"); ax[1].set_title("normalised singular values (layer 1)"); ax[1].legend(fontsize=6)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig2b_table_norm_spectra.png")); plt.close()

# ======================================================================== stats (3,4,5a)
sec('3')
S = {n: J(f"stats_{n}") for n in ("C", "M", "X", "CTRL")}
S = {k: v for k, v in S.items() if v}
if S:
    def sl(n, l, *keys):
        v = S[n]["layers"][l]
        for k in keys: v = v[k]
        return v
    ms = [n for n in ("C", "M", "X", "CTRL") if n in S]
    # ---- 3 usage
    sec('3')
    rows = [[l] + [f"{sl(n,l,'usage','entropy_norm_mean'):.3f} / {sl(n,l,'usage','entropy_norm_min'):.3f}" for n in ms] for l in L]
    table("3a. per-table normalised entropy of the cell hit distribution (mean over tables / worst table; 1 = uniform)", ["layer"] + ms, rows)
    rows = [[l] + [f"{sl(n,l,'usage','frac_cells_above_uniform'):.3f} / {sl(n,l,'usage','frac_cells_below_half'):.3f} / {sl(n,l,'usage','frac_cells_below_0p1'):.4f}" for n in ms] for l in L]
    table("3b. fraction of cells above uniform (p>1/K) / below half uniform / below 0.1 uniform (within-table frequency; hits counted on %d val tokens)" % S[ms[0]]["ntok"], ["layer"] + ms, rows)
    rows = [[l] + [f"{sl(n,l,'usage','cells_for_90pct_per_table_mean'):.2f} of {sl(n,l,'usage','K')} ({sl(n,l,'usage','cells_for_90pct_global_frac'):.3f} of all cells globally)" for n in ms] for l in L]
    table("3c. cells needed to carry 90% of a table's hits: mean per table (of K) and the same as a fraction when pooling the whole layer's cells", ["layer"] + ms, rows)
    rows = [[l] + [f"{sl(n,l,'usage','pk_pcts')['1']:.2f} / {sl(n,l,'usage','pk_pcts')['50']:.2f} / {sl(n,l,'usage','pk_pcts')['99']:.2f} (max {sl(n,l,'usage','pk_max'):.1f})" for n in ms] for l in L]
    table("3d. cell frequency relative to uniform (p·K): p1 / median / p99 (max)", ["layer"] + ms, rows)
    if "C" in S:
        rows = [[l, f"{sl('C',l,'usage','mass_entropy_norm_mean'):.3f}", f"{sl('C',l,'usage','mass_frac_above_uniform'):.3f}", f"{sl('C',l,'usage','mass_cells_for_90pct_per_table_mean'):.2f}"] for l in L]
        table("3e. C only: usage weighted by the actual contribution s·||W[c]|| (normalised entropy / fraction above uniform / cells for 90% of the mass per table)", ["layer", "entropy", "frac above uniform", "cells for 90%"], rows)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for n in ms:
        ax[0].plot(L, [sl(n, l, "usage", "entropy_norm_mean") for l in L], "o-", color=COL[n], label=LAB[n])
        ax[1].plot(L, [sl(n, l, "usage", "cells_for_90pct_per_table_mean") / sl(n, l, "usage", "K") for l in L], "o-", color=COL[n])
    ax[0].set_title("normalised entropy of cell usage per table"); ax[0].set_ylim(0.75, 1.0); ax[0].legend(fontsize=7)
    ax[1].set_title("fraction of a table's cells that carry 90% of hits")
    for n in ("C", "M", "X"):
        h = np.array(sl(n, 2, "usage", "pk_hist")); e = np.linspace(0, 3, 49); ax[2].plot(0.5 * (e[1:] + e[:-1]), h / h.sum(), color=COL[n], label=f"{n} layer 2")
        h = np.array(sl(n, 5, "usage", "pk_hist")); ax[2].plot(0.5 * (e[1:] + e[:-1]), h / h.sum(), "--", color=COL[n], label=f"{n} layer 5")
    ax[2].set_title("cell frequency / uniform (K=16)"); ax[2].legend(fontsize=7); ax[2].set_xlabel("p·K")
    for a in ax[:2]: a.set_xlabel("layer")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig3_cell_usage.png")); plt.close()
    # ---- 4 probes
    sec('4')
    rows = [[l] + [" / ".join(f"{sl(n,l,'probes','abs_u_rel_coord_std_pcts')[p]:.2f}" for p in ("1", "10", "50", "90", "99")) for n in ms] for l in L]
    table("4a. |z| of the single-coordinate probes, in units of the probed coordinate's own std over val tokens (cartridge input after LN): p1 / p10 / p50 / p90 / p99", ["layer"] + ms, rows)
    rows = [[l] + [" / ".join(f"{sl(n,l,'probes','abs_u_pcts')[p]:.2f}" for p in ("1", "10", "50", "90", "99")) for n in ms] for l in L]
    table("4b. |z| absolute (LN output units): p1 / p10 / p50 / p90 / p99", ["layer"] + ms, rows)
    rows = [[l] + [f"{sl(n,l,'probes','frac_lt_0p1_coord'):.3f} / {sl(n,l,'probes','frac_lt_0p5_coord'):.3f} ({sl(n,l,'probes','frac_lt_0p1_global'):.3f} / {sl(n,l,'probes','frac_lt_0p5_global'):.3f})" for n in ms] for l in L]
    table("4c. fraction of (token, probe) with |z| < 0.1 / 0.5 coordinate-std  (in brackets: relative to the layer's global input std %s)" % "(std of all elements of the cartridge input)", ["layer"] + ms, rows)
    rows = [[l] + [f"{sl(n,l,'probes','frac_probes_bit_const_gt98'):.3f} / {sl(n,l,'probes','frac_probes_bit_balanced_30_70'):.3f} / {sl(n,l,'probes','bit_entropy_mean'):.3f}" for n in ms] for l in L]
    table("4d. probe bit statistics: fraction of probes whose bit is constant (>98% one value) / fraction roughly balanced (30-70%) / mean bit entropy (bits)", ["layer"] + ms, rows)
    rows = [[l] + [f"{sl(n,l,'uncertainty','U_mean'):.3f} / {sl(n,l,'uncertainty','share_U_gt_0p25'):.3f} / {sl(n,l,'uncertainty','share_U_gt_0p4'):.3f} / {sl(n,l,'uncertainty','deciding_margin_abs_pcts')['50']:.2f}" for n in ("M", "X", "C") if n in S] for l in L]
    table("4e. uncertainty U=0.5/(1+|u*|) of the least-confident probe of each table: mean U / share of (token, table) with U>0.25 / U>0.4 / median |u*| (abs units)", ["layer"] + [n for n in ("M", "X", "C") if n in S], rows)
    nm = [n for n in ("M", "X", "C") if n in S and "neighbour" in S[n]["layers"][0]]
    rows = [[l] + [f"{sl(n,l,'neighbour','rel_diff_mean'):.3f} / {sl(n,l,'neighbour','rel_diff_median'):.3f} / {sl(n,l,'neighbour','soft_minus_hard_over_hard_norm'):.3f}" for n in nm] for l in L]
    table("4f. flipped-neighbour cell (flip of the least-confident bit): mean / median of ||W[c']-W[c]||/||W[c]|| over reads, and ||Σ_t U_t (W[c'_t]-W[c_t])|| / ||Σ_t W[c_t]|| (for C with s weights) = relative size of what the soft two-cell blend would add to the hard read", ["layer"] + nm, rows)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for n in ms:
        ax[0].plot(L, [sl(n, l, "probes", "abs_u_rel_coord_std_pcts")["50"] for l in L], "o-", color=COL[n], label=LAB[n])
        ax[0].plot(L, [sl(n, l, "probes", "abs_u_rel_coord_std_pcts")["10"] for l in L], "s:", color=COL[n])
        ax[1].plot(L, [sl(n, l, "probes", "frac_lt_0p5_coord") for l in L], "o-", color=COL[n])
    ax[0].set_title("|z| / coordinate std: median (solid), p10 (dotted)"); ax[0].legend(fontsize=7)
    ax[1].set_title("fraction of probes with |z| < 0.5 std")
    for n in nm:
        ax[2].plot(L, [sl(n, l, "neighbour", "rel_diff_mean") for l in L], "o-", color=COL[n], label=f"{n}: ||W[c']-W[c]||/||W[c]||")
        ax[2].plot(L, [sl(n, l, "neighbour", "soft_minus_hard_over_hard_norm") for l in L], "s--", color=COL[n], label=f"{n}: soft-blend addition / hard output")
    ax[2].set_title("what the hard read ignores"); ax[2].legend(fontsize=6)
    for a in ax: a.set_xlabel("layer")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig4_margins.png")); plt.close()
    # ---- 5a score of C
    sec('5')
    for cn in [n for n in ("C", "CTRL") if n in S]:
        rows = [[l, f"{sl(cn,l,'score','mean'):.3f}", f"{sl(cn,l,'score','cv'):.2f}"] + [f"{sl(cn,l,'score','s_pcts')[p]/sl(cn,l,'score','mean'):.2f}" for p in ("1", "10", "50", "90", "99", "99.9")] for l in L]
        table(f"5a ({cn}). confidence score s: mean, CV, percentiles of s / mean(s)", ["layer", "mean s", "CV", "p1", "p10", "p50", "p90", "p99", "p99.9"], rows)
        rows = [[l] + [f"{sl(cn,l,'score',k):.3f}" for k in ("eta2_cell", "eta2_table", "eta2_head", "eta2_token_instance", "eta2_table_plus_token_instance", "eta2_input_token_id", "eta2_position")] for l in L]
        table(f"5b ({cn}). share of Var(s) explained by (η²): cell (incl. its table) / table / head / token instance (mean s over all tables of the token) / table+token additive / input token id / position in context", ["layer", "cell", "table", "head", "token", "table+token", "token id", "position"], rows)
        rows = [[l] + [f"{sl(cn,l,'score',k):.3f}" for k in ("out_norm_share_top10pct_tokens_by_s", "out_norm_share_top1pct_tokens_by_s", "out_sqnorm_share_top10pct_tokens_by_s", "corr_tokmean_s_vs_out_norm")] + [f"{sl(cn,l,'tokens','out_norm_top10pct_share_by_own_norm'):.3f}", f"{sl(cn,l,'mass','top10pct_reads_share'):.3f}"] for l in L]
        table(f"5c ({cn}). concentration: share of Σ||o|| carried by the top 10% / 1% tokens ranked by mean s; share of Σ||o||² in the top 10%; corr(token mean s, ||o||); top-10% tokens ranked by ||o|| itself; share of Σ s·||W[c]|| in the top 10% of (token, table) reads", ["layer", "top10% tok", "top1% tok", "top10% sq", "corr(s,||o||)", "top10% by own norm", "top10% reads"], rows)
    if "C" in S and "M" in S:
        rows = [[l, f"{sl('C',l,'tokens','out_norm_top10pct_share_by_own_norm'):.3f}", f"{sl('M',l,'tokens','out_norm_top10pct_share_by_own_norm'):.3f}", f"{sl('C',l,'mass','top10pct_reads_share'):.3f}", f"{sl('M',l,'mass','top10pct_reads_share'):.3f}"] for l in L]
        table("5d. C vs M concentration: share of Σ||o|| in the top 10% of tokens by ||o|| (C / M); share of the summed read mass (C: s·||W[c]||, M: ||W[c]||) in the top 10% of reads (C / M)", ["layer", "tok C", "tok M", "reads C", "reads M"], rows)
    if "C" in S:
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
        e = np.linspace(0, 6, 49); cc = 0.5 * (e[1:] + e[:-1])
        for l in L:
            h = np.array(sl("C", l, "score", "s_hist_over_mean")); ax[0].plot(cc, h / h.sum(), label=f"layer {l}")
        ax[0].set_xlabel("s / mean(s)"); ax[0].set_title("C: distribution of the confidence score"); ax[0].legend(fontsize=7)
        keys = ["eta2_cell", "eta2_table", "eta2_token_instance", "eta2_input_token_id", "eta2_position"]
        for i, k in enumerate(keys):
            ax[1].bar(np.arange(NL) + (i - 2) * 0.16, [sl("C", l, "score", k) for l in L], 0.16, label=k.replace("eta2_", ""))
        ax[1].set_title("C: share of Var(s) explained by factor"); ax[1].set_xlabel("layer"); ax[1].legend(fontsize=7); ax[1].set_yscale("log")
        ax[2].plot(L, [sl("C", l, "score", "out_norm_share_top10pct_tokens_by_s") for l in L], "o-", color=COL["C"], label="C: top-10% tokens by s")
        ax[2].plot(L, [sl("C", l, "tokens", "out_norm_top10pct_share_by_own_norm") for l in L], "s--", color=COL["C"], label="C: top-10% by own norm")
        ax[2].plot(L, [sl("M", l, "tokens", "out_norm_top10pct_share_by_own_norm") for l in L], "s--", color=COL["M"], label="M: top-10% by own norm")
        ax[2].axhline(0.1, color="k", lw=0.5); ax[2].set_title("share of Σ||output|| in top 10% of tokens"); ax[2].legend(fontsize=7); ax[2].set_xlabel("layer")
        plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig5a_score_stats.png")); plt.close()

sec('5')
sc = J("score_variants")
if sc:
    v = sc["variants"]
    order = sorted(v.items(), key=lambda kv: kv[1])
    table("5e. C evaluated with the confidence score replaced / transformed at eval (all 6 layers at once, same tables W; first %d of the 100 val batches, clean C on this subset = %.4f, on the full window 1.1591).  'raw' = as is, 'gain-matched' = multiplied by a per-layer constant so that the mean of the new score equals the mean of s (measured on clean C, train stream)" % (sc.get("nb", 100), sc["clean"]),
          ["score used", "val bpb", "Δ vs clean C"], [[k, f"{b:.4f}", f"{b-sc['clean']:+.4f}"] for k, b in order])
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ks = [k for k, _ in order][::-1]; ax.barh(range(len(ks)), [v[k] for k in ks], color=[COL["C"] if ("[raw]" not in k or "mean" in k) else "#999999" for k in ks])
    ax.barh([], [], color=COL["C"], label="mean of s preserved (gain-matched, or built from means)"); ax.barh([], [], color="#999999", label="raw (mean of s changes)"); ax.legend(fontsize=7, loc="lower right")
    ax.axvline(sc["clean"], color="k", lw=0.8); ax.set_yticks(range(len(ks))); ax.set_yticklabels(ks, fontsize=6.5); ax.set_xlabel("val bpb"); ax.set_xlim(1.1, min(3.2, max(v.values()) + 0.1))
    ax.set_title("C with modified confidence score (clean C = %.4f, vertical line)" % sc["clean"])
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig5b_score_variants.png")); plt.close()
sec('4')
ms_ = J("m_soft_blend")
if ms_:
    table("4g. M evaluated with the two-cell soft blend read (Σ_t (1-U)W[c]+U W[c'], no retraining) instead of the hard read", ["variant", "val bpb"],
          [["hard (as trained)", f"{ms_['hard']:.4f}"], ["soft blend, all layers", f"{ms_['soft_blend_all_layers']:.4f}"]] + [[f"soft blend, layer {l} only", f"{b:.4f}"] for l, b in enumerate(ms_["soft_blend_one_layer"])])

# ======================================================================== 6 CKA / swap
sec('6')
ck = J("cka_swap")
if ck:
    lab = ck["stream_labels"]
    rows = [[lab[i]] + [f"{ck['cka_same_layer'][p][i]:.3f}" for p in ("C-M", "C-X", "M-X")] + [f"{ck['stream_cos'][p][i]:.3f}" for p in ("C-M", "C-X", "M-X")] + [f"{ck['stream_rel_err']['C-X'][i]:.3f}"] for i in range(7)]
    table("6a. residual stream after each block, same val tokens (%d tokens): linear CKA and mean token-wise cosine, C–M / C–X / M–X; relative L2 error ||x_X-x_C||/||x_C||" % ck["N_tokens"], ["stream", "CKA C-M", "CKA C-X", "CKA M-X", "cos C-M", "cos C-X", "cos M-X", "rel err C-X"], rows)
    rows = [[l] + [f"{ck['cka_cart_output'][p][l]:.3f}" for p in ("C-M", "C-X", "M-X")] for l in L]
    table("6b. linear CKA between the cartridge OUTPUT o_l (contribution added to the stream) of the two models, same layer", ["layer", "C-M", "C-X", "M-X"], rows)
    iso, e2e = ck["X_vs_C_cart_output_isolated"], ck["X_vs_C_cart_output_end_to_end"]
    rows = [[l, f"{iso[l]['cos']:.3f}", f"{iso[l]['rel']:.3f}", f"{iso[l]['ratio']:.2f}", f"{e2e[l]['cos']:.3f}", f"{e2e[l]['rel']:.3f}", f"{e2e[l]['ratio']:.2f}"] for l in L]
    table("6c. X's cartridge output vs C's cartridge output o_l: ISOLATED (C's hidden state fed to X's layer l) vs END-TO-END (X run on its own stream): cos / rel. error / norm ratio X/C", ["layer", "iso cos", "iso rel", "iso norm ratio", "e2e cos", "e2e rel", "e2e norm ratio"], rows)
    sw = ck["swaps"]
    rows = [[l, f"{sw['C_with_layer_l_from_X'][l]:.4f}", f"{sw['C_cum_layers_0..l_from_X'][l]:.4f}", f"{sw['C_cum_layers_l..5_from_X'][l]:.4f}", f"{sw['X_with_layer_l_from_C'][l]:.4f}", f"{sw['X_cum_layers_0..l_from_C'][l]:.4f}"] for l in L]
    table(f"6d. layer swap (val bpb; C = {sw['C_val']:.4f}, X = {sw['X_val']:.4f}): C with ONLY layer l replaced by X's converted cartridge (fed C's own hidden state) / C with layers 0..l / layers l..5 replaced; X with ONLY layer l restored to C's confidence cartridge / X with layers 0..l restored", ["layer", "C: only l → X", "C: 0..l → X", "C: l..5 → X", "X: only l → C", "X: 0..l → C"], rows)
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    for p, c_ in (("C-M", COL["M"]), ("C-X", COL["X"]), ("M-X", "#cc79a7")):
        ax[0].plot(range(7), ck["cka_same_layer"][p], "o-", color=c_, label=p)
    ax[0].set_xticks(range(7)); ax[0].set_xticklabels(lab); ax[0].set_title("linear CKA of the residual stream, same layer"); ax[0].legend()
    for i, p in enumerate(("C-M", "C-X")):
        im = ax[1 + i].imshow(np.array(ck["cka_matrix"][p]), vmin=0, vmax=1, cmap="viridis"); ax[1 + i].set_title(f"CKA {p[0]} (rows) vs {p[2]} (cols)")
        ax[1 + i].set_xticks(range(7)); ax[1 + i].set_xticklabels(lab, fontsize=6); ax[1 + i].set_yticks(range(7)); ax[1 + i].set_yticklabels(lab, fontsize=6); ax[1 + i].grid(False)
        plt.colorbar(im, ax=ax[1 + i], fraction=0.046)
    ax[3].plot(L, [d["cos"] for d in iso], "o-", color=COL["X"], label="isolated cos (C's h into X's cart)")
    ax[3].plot(L, [d["cos"] for d in e2e], "s--", color=COL["X"], label="end-to-end cos")
    ax[3].plot(L, [ck["stream_cos"]["C-X"][l + 1] for l in L], "^:", color="k", label="stream cos after block")
    ax[3].set_xlabel("layer"); ax[3].set_title("X vs C cartridge output / stream"); ax[3].legend(fontsize=6)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig6_cka_similarity.png")); plt.close()

# ======================================================================== 7 token gaps
sec('7')
tg = J("tokgap")
if tg:
    for key in ("M-C", "X-C", "X-M", "CTRL-C"):
        if key not in tg: continue
        r = tg[key]; a, b = key.split("-")[1], key.split("-")[0]
        rows = [[x["bucket"], f"{x['share_of_tokens']:.3f}", f"{x['mean_loss_a']:.2f}", f"{x['mean_loss_b']:.2f}", f"{x['mean_gap_nats']:+.3f}", f"{x['bpb_contribution']:+.4f}", f"{x['share_of_gap']:.3f}", f"{x['frac_b_worse']:.2f}"] for x in r["by_frequency"] + r["by_position"]]
        table(f"7a ({key}). per-token loss gap {b} − {a} (nats/token), split by target-token train frequency rank and by position; bpb contributions sum to the total gap {r['bpb_gap']:+.4f}", ["bucket", "share of tokens", f"mean loss {a}", f"mean loss {b}", "mean gap", "bpb contribution", "share of gap", f"frac {b} worse"], rows)
        dk = [k for k in r if k.startswith("by_loss_decile")][0]
        rows = [[x["decile"], f"{x['loss_a_lo']:.2f}–{x['loss_a_hi']:.2f}", f"{x['mean_gap']:+.3f}", f"{x['bpb_contribution']:+.4f}"] for x in r[dk]]
        table(f"7b ({key}). gap by decile of {a}'s own per-token loss (0 = tokens {a} predicts best)", ["decile", f"{a} loss range", "mean gap", "bpb contribution"], rows)
        t = r["tokens"]
        md.append(f"\n{key}: per-token gap mean {t['mean']:+.3f}, std {t['std']:.3f}; {b} worse on {100*t['frac_b_worse']:.1f}% of tokens, better on {100*t['frac_b_better']:.1f}%; percentiles p1/p10/p50/p90/p99 = " + " / ".join(f"{t['pcts'][p]:+.2f}" for p in ("1", "10", "50", "90", "99")) + f"; token types worse: {100*r['types']['frac_types_b_worse']:.0f}% of {r['types']['n_types']} types; top 1% / 10% / 100 types carry {100*r['types']['top1pct_share']:.0f}% / {100*r['types']['top10pct_share']:.0f}% / {100*r['types']['top100_share']:.0f}% of the cumulative gap; rows (512-token windows) with {b} worse: {100*r['rows']['frac_b_worse']:.0f}%.\n")
        rows = [[i + 1, x["token"], x["n"], x["train_rank"], f"{x['mean_loss_a']:.2f}", f"{x['mean_gap']:+.3f}", f"{x['cum_gap_nats']:.0f}", f"{100*x['share_of_gap']:.2f}%"] for i, x in enumerate(r["top20_types"])]
        table(f"7c ({key}). top-20 token types by cumulative loss gap", ["#", "token", "count", "train freq rank", f"mean loss {a}", "mean gap", "cum. gap (nats)", "share of total gap"], rows)
    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    for j, key in enumerate(("M-C", "X-C")):
        r = tg[key]
        xs = [x["bucket"] for x in r["by_frequency"]] + [x["bucket"] for x in r["by_position"]]
        ax[0, j].bar(range(len(xs)), [x["mean_gap_nats"] for x in r["by_frequency"] + r["by_position"]], color=[COL["M" if key[0] == "M" else "X"]] * 4 + ["#999999"] * 3)
        ax[0, j].set_xticks(range(len(xs))); ax[0, j].set_xticklabels(xs, rotation=30, ha="right", fontsize=7); ax[0, j].set_title(f"mean per-token loss gap {key[0]} − C (nats)")
        dk = [k for k in r if k.startswith("by_loss_decile")][0]
        ax[1, j].bar(range(10), [x["mean_gap"] for x in r[dk]], color=COL[key[0]]); ax[1, j].set_xlabel("decile of C's own loss (0 = easiest)"); ax[1, j].set_title(f"mean gap by C-difficulty decile ({key})")
        ax[1, j].axhline(0, color="k", lw=0.5)
    for key in ("M-C", "CTRL-C"):
        if key not in tg: continue
        h = tg[key]["gap_hist"]; e = np.array(h["edges"]); c = 0.5 * (e[1:] + e[:-1]); cnt = np.array(h["counts"])
        ax[0, 2].plot(c, cnt / cnt.sum() / (e[1] - e[0]), color=COL["M" if key[0] == "M" else "CTRL"], label=key)
    ax[0, 2].set_xlabel("per-token gap (nats)"); ax[0, 2].set_title("distribution of per-token loss gap"); ax[0, 2].legend(); ax[0, 2].set_yscale("log")
    r = tg["M-C"]
    ax[1, 2].bar(range(len(r["top20_types"])), [x["cum_gap_nats"] for x in r["top20_types"]], color=COL["M"]); ax[1, 2].set_xticks(range(20)); ax[1, 2].set_xticklabels([x["token"] for x in r["top20_types"]], rotation=90, fontsize=6)
    ax[1, 2].set_title("M−C: top-20 token types by cumulative gap (nats)")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig7_token_gap.png")); plt.close()

# ======================================================================== 8 fits
sec('8')
ft = J("fit")
if ft:
    rows = [["X as converted", f"{ft['baseline']:.4f}", "", ""]]
    names = dict(gain="(i) per-layer scalar gain on the cartridge output", diag="(ii-a) per-layer per-channel affine (384 gains + 384 biases)", full="(ii-b) per-layer full affine ridge refit of decompress (384→384 + bias)")
    for kd in ("gain", "diag", "full"):
        rows.append([names[kd], f"{ft['iso'][kd]['bpb']:.4f}", f"{ft['seq_out'][kd]['bpb']:.4f}", f"{ft['seq_stream'][kd]['bpb']:.4f}"])
    table("8a. val bpb of X after closed-form repairs (target = C's cartridge output o_l on %d calibration train tokens; ridge λ=1e-4·mean diag). 'isolated' = fitted on C's hidden states and applied to all layers at once; 'sequential' = layer l fitted on X's own states after layers <l were repaired; 'stream-matching' = sequential fit whose target is the increment that makes X's stream equal C's after the block (optimistic)" % ft["cal_tokens"], ["repair", "isolated fit", "sequential, target o_C", "sequential, stream-matching"], rows)
    rows = [[f"after layer {l}"] + [f"{ft[m][kd]['bpb_after_layer'][l]:.4f}" for m in ("seq_out", "seq_stream") for kd in ("gain", "diag", "full")] for l in L]
    table("8b. sequential repair: val bpb after repairing layers 0..l", ["", "seq_out gain", "seq_out diag", "seq_out full", "stream gain", "stream diag", "stream full"], rows)
    rows = [[l, f"{ft['iso_gain_values'][l]:.2f}", f"{ft['iso_quality_before'][l]['cos']:.3f}", f"{ft['iso_quality_before'][l]['norm_ratio']:.2f}", f"{ft['iso_quality_before'][l]['r2']:.3f}"] + [f"{ft['iso'][kd]['quality'][l]['val']['cos']:.3f} / {ft['iso'][kd]['quality'][l]['val']['r2']:.3f}" for kd in ("gain", "diag", "full")] for l in L]
    table("8c. isolated fit quality on held-out val tokens (X's cartridge fed C's hidden state vs C's o_l): fitted scalar gain, before the repair: cos / norm ratio / R²; after: cos / R² for gain, diag, full", ["layer", "fitted gain", "cos before", "norm ratio before", "R² before", "gain", "diag", "full"], rows)
    gg = ft["gain_grid_single_layer"]
    rows = [[l] + [f"{gg[str(l)][a]:.4f}" for a in ("0.5", "1.0", "1.5", "2.0", "2.5", "3.0")] for l in L]
    table("8d. X val bpb when ONLY layer l's cartridge contribution (decompress weights) is multiplied by a (others unchanged)", ["layer", "a=0.5", "1.0", "1.5", "2.0", "2.5", "3.0"], rows)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for kd, c_ in (("gain", "#0072b2"), ("diag", "#e69f00"), ("full", "#009e73")):
        ax[0].plot(L, ft["seq_out"][kd]["bpb_after_layer"], "o-", color=c_, label=f"seq, {kd}")
        ax[0].plot(L, ft["seq_stream"][kd]["bpb_after_layer"], "s--", color=c_, label=f"stream-match, {kd}")
    ax[0].axhline(ft["baseline"], color=COL["X"], label="X as converted"); ax[0].axhline(1.1591, color=COL["C"], label="C"); ax[0].axhline(1.2002, color=COL["M"], label="M")
    ax[0].set_xlabel("layers 0..l repaired"); ax[0].set_ylabel("val bpb"); ax[0].set_yscale("log"); ax[0].legend(fontsize=6); ax[0].set_title("X: sequential closed-form repair")
    for l in L: ax[1].plot([0.5, 1, 1.5, 2, 2.5, 3], [gg[str(l)][a] for a in ("0.5", "1.0", "1.5", "2.0", "2.5", "3.0")], "o-", label=f"layer {l}")
    ax[1].set_xlabel("gain on one layer"); ax[1].set_ylabel("X val bpb"); ax[1].legend(fontsize=7); ax[1].set_title("X: scaling a single layer's cartridge output")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig8_x_repair.png")); plt.close()

# ======================================================================== 9 duplicates
sec('9')
dp = J("dup")
if dp:
    rows = [[l] + [f"{dp[n][l]['nn_cos_mean']:.3f} / {dp[n][l]['frac_gt_0p9']:.4f} / {dp[n][l]['mean_cos_hamming1']:.3f} / {dp[n][l]['mean_cos_hamming_ge2']:.3f} / {dp[n][l]['rel_l2_nn_median']:.2f}" for n in ("C", "M", "X", "CTRL") if n in dp] for l in L]
    table("9. redundancy of cell vectors within a table: mean cosine to the nearest other cell / fraction of cells with a cell of cos>0.9 in the same table / mean cosine of Hamming-1 neighbours / of cells at Hamming distance ≥2 / median relative L2 distance to nearest cell (||W[c]-W[c*]||/||W[c]||)", ["layer"] + [n for n in ("C", "M", "X", "CTRL") if n in dp], rows)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for n in ("C", "M", "X", "CTRL"):
        if n not in dp: continue
        ax[0].plot(L, [dp[n][l]["nn_cos_mean"] for l in L], "o-", color=COL[n], label=LAB[n]); ax[1].plot(L, [dp[n][l]["mean_cos_hamming1"] for l in L], "o-", color=COL[n])
    ax[0].set_title("mean cosine to nearest other cell of the same table"); ax[1].set_title("mean cosine between Hamming-1 neighbour cells"); ax[0].legend(fontsize=7)
    for a in ax: a.set_xlabel("layer")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig9_redundancy.png")); plt.close()

for k, v in SEC.items():
    open(os.path.join(OUT, f"tables_{k}.md"), "w").write("\n".join(v))
open(os.path.join(OUT, "tables.md"), "w").write("\n".join(sum((SEC[k] for k in sorted(SEC)), [])))
print("wrote", os.path.join(OUT, "tables.md"), "and figures:", sorted(x for x in os.listdir(OUT) if x.endswith(".png")))
