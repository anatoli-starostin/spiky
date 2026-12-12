"""Tables and figures of ladder_benchmark_report.tex from the benchmark results of both GPUs.

    python doc/lutorch_ex/ladder_report_gen.py --h100 DIR --rtx5090 DIR      (needs matplotlib)

Each DIR holds bench_ladder outputs ``ladder_conf_bench_*.json`` (all of them are averaged: the run and its repeats),
``prune_frac_*.json`` (results_ladder_2026-12-12_5090/prune_frac_bench.py, averaged likewise) and
``tau_sweep_*.json`` (tau_sweep.py). Writes doc/lutorch_ex/gen_*.tex (table rows, \\input by the report) and
fig_ladder_{step,infer,tau,frac}.pdf. A missing prune_frac file leaves that GPU's columns empty ("--").
"""
import argparse, glob, json, os, statistics

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
GPUS = ("h100", "rtx5090")
LABEL = dict(h100="H100", rtx5090="RTX 5090")
COLOR = dict(h100="#2a78d6", rtx5090="#eb6834")          # categorical slots 1, 2
COLOR_LIGHT = dict(h100="#9ec5f4", rtx5090="#f6b8a0")
INK, MUTED, GRID = "#222222", "#666666", "#dddddd"


def files(d, pat):
    return sorted(f for f in glob.glob(os.path.join(d, pat)))


def averaged(paths, key):
    """Rows of several runs of the same benchmark, timing fields averaged."""
    runs = [json.load(open(p))["rows"] for p in paths]
    out = []
    for rows in zip(*runs):
        assert all(tuple(r[k] for k in key) == tuple(rows[0][k] for k in key) for r in rows)
        m = dict(rows[0])
        for k in ("fwd_ms", "bwd_ms", "step_ms"):
            if rows[0].get(k) is not None:
                m[k] = statistics.mean(r[k] for r in rows)
        out.append(m)
    return out


def frac_rows(path):
    """prune_frac rows in this script's form: prune_frac_bench.py output, or the H100 frac_sweep.py list."""
    d = json.load(open(path))
    if isinstance(d, dict):
        return d["rows"]
    rows = []
    for r in d:
        for k, v in r.items():
            if k.startswith("B") and k[1:].isdigit():
                rows.append(dict(section=r["section"], quant=r["quant"],
                                 setting="plain" if r["case"] == "none" else r["case"],
                                 tau=r["prune_tau"], frac=r["prune_frac"], reads=r["reads"], B=int(k[1:]), **v))
    return rows


def averaged_rows(runs, key):
    out = []
    for rows in zip(*runs):
        assert all(tuple(r[k] for k in key) == tuple(rows[0][k] for k in key) for r in rows)
        m = dict(rows[0])
        for k in ("fwd_ms", "bwd_ms", "step_ms", "infer4096_ms"):
            if rows[0].get(k) is not None:
                m[k] = statistics.mean(r[k] for r in rows)
        out.append(m)
    return out


def load(d):
    b = files(d, "ladder_conf_bench_*.json")
    p = files(d, "prune_frac_*.json") + files(d, "frac_sweep_*.json")
    t = files(d, "tau_sweep_*.json")
    return dict(bench=averaged(b, ("section", "impl", "option", "B")), n_bench=len(b),
                frac=averaged_rows([frac_rows(x) for x in p], ("section", "quant", "setting", "B")) if p else None,
                n_frac=len(p), tau=averaged_rows([json.load(open(x)) for x in t], ("tau", "quant")) if t else None,
                n_tau=len(t), commit=json.load(open(b[0]))["header"].get("commit"))


def get(rows, **kw):
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    return None


TRAIN = [  # (label, impl, option)
    ("research kernel", "research", "champion (affine, drop 0.2)"),
    ("ladder plain (no affine, no dropout)", "fused", "plain"),
    ("ladder reference configuration", "fused", "champion (affine, drop 0.2)"),
    ("ladder + int8 (STE)", "fused", "champion + int8"),
    ("ladder + int4 (STE)", "fused", "champion + int4"),
    ("ladder + $\\tau = 0.33$", "fused", "champion + tau 0.33"),
    ("ladder + int8 + shift + $\\tau = 0.33$", "fused", "champion + int8 + shift + tau"),
    ("ladder bf16 latent + int8", "fused", "champion, bf16 latent + int8"),
    ("conf $n=2$ (single, $k=10$)", "conf", "conf n=2 (single nap10 global)"),
    ("conf $n=1$ (single, $k=10$)", "conf", "conf n=1 (single nap10 global)"),
    ("conf $n=2$, bf16 latent", "conf", "conf n=2, bf16 latent"),
    ("conf $n=2$, per-head probes", "conf", "conf n=2, head probes"),
    ("conf $n=2$ float32 (pairs, $k=8$)", "conf", "conf n=2 (pairs nap8 global)"),
    ("conf p2\\_int8 STE $n=2$ (pairs, $k=8$)", "conf-quant", "conf p2_int8 STE n=2 (pairs nap8)"),
    ("conf p2\\_int8 STE $n=1$ (pairs, $k=8$)", "conf-quant", "conf p2_int8 STE n=1 (pairs nap8)"),
]
BOLD_STEP = {"ladder reference configuration", "conf $n=2$ (single, $k=10$)"}
INFER = [
    ("research kernel (float32)", "research", "fp32 table (affine)"),
    ("ladder fused, float32 table", "fused", "fp32 table (affine)"),
    ("ladder deployed int8", "deployed", "int8"),
    ("ladder deployed int4", "deployed", "int4"),
    ("ladder deployed int8 + shift 8", "deployed", "int8 + shift 8"),
    ("ladder deployed int8 + $\\tau = 0.33$", "deployed", "int8 + tau 0.33"),
    ("ladder deployed int4 + shift + $\\tau$", "deployed", "int4 + shift 8 + tau 0.33"),
    ("conf float32 $n=2$ (single, $k=10$)", "conf", "conf fp32 n=2 (single nap10)"),
    ("conf float32 $n=1$ (single, $k=10$)", "conf", "conf fp32 n=1 (single nap10)"),
    ("conf float32 $n=2$ (pairs, $k=8$)", "conf", "conf fp32 n=2 (pairs nap8)"),
    ("conf deployed p2 int8 $n=2$ (pairs, $k=8$)", "conf-depl", "conf p2 int8 n=2 (pairs nap8)"),
    ("conf deployed p2 int8 $n=1$ (pairs, $k=8$)", "conf-depl", "conf p2 int8 n=1 (pairs nap8)"),
]
FRACS = (0.2, 0.3, 0.4)
D = lambda v, p=2: "--" if v is None else f"{v:.{p}f}"


def train_table(data, B):
    lines = []
    for lab, impl, opt in TRAIN:
        cells, steps = [], {}
        for g in GPUS:
            r = get(data[g]["bench"], section="train", impl=impl, option=opt, B=B)
            if r is None:
                cells += ["--", "--"]
                continue
            st = D(r["step_ms"])
            if lab in BOLD_STEP:
                st = f"\\best{{{st}}}"
            cells += [f"{D(r['fwd_ms'])} / {D(r['bwd_ms'])} / {st}", f"{r['peak_mib']:.0f}"]
            steps[g] = r["step_ms"]
        ratio = D(steps["h100"] / steps["rtx5090"]) if len(steps) == 2 else "--"
        lines.append(" & ".join([lab] + cells + [ratio]) + " \\\\")
    return "\n".join(lines) + "\n"


def infer_table(data):
    vals = {}
    for lab, impl, opt in INFER:
        for g in GPUS:
            for B in (1, 64, 4096):
                r = get(data[g]["bench"], section="infer", impl=impl, option=opt, B=B)
                vals[lab, g, B] = None if r is None else r["fwd_ms"]
    best = {(g, B): min(v for (l, gg, bb), v in vals.items() if gg == g and bb == B and v is not None)
            for g in GPUS for B in (1, 64, 4096)}
    lines = []
    for lab, _, _ in INFER:
        cells = []
        for g in GPUS:
            for B in (1, 64, 4096):
                v = vals[lab, g, B]
                s = D(v, 3)
                cells.append(f"\\best{{{s}}}" if v is not None and round(v, 3) == round(best[g, B], 3) else s)
        a, b = vals[lab, "h100", 4096], vals[lab, "rtx5090", 4096]
        lines.append(" & ".join([lab] + cells + [D(a / b) if a and b else "--"]) + " \\\\")
    return "\n".join(lines) + "\n"


def frac_train_table(data):
    """Rows (GPU, table, B, p): reads, matched tau, fwd plain / tau / frac, step plain / tau / frac, frac vs tau."""
    lines = []
    for g in GPUS:
        fr = data[g]["frac"]
        if fr is None:
            continue
        if lines:
            lines.append("\\midrule")
        for q in ("fp32", "int8"):
            for B in (16384, 24576):
                pl = get(fr, section="train", quant=q, setting="plain", B=B)
                for p in FRACS:
                    ta = get(fr, section="train", quant=q, setting=f"tau-matched {p}", B=B)
                    fc = get(fr, section="train", quant=q, setting=f"frac {p}", B=B)
                    first = (q, B, p) == ("fp32", 16384, FRACS[0])
                    head = [LABEL[g] if first else "", q if (B, p) == (16384, FRACS[0]) else "",
                            f"{B:,}".replace(",", "{,}") if p == FRACS[0] else "", f"{p}", f"{fc['reads']:.2f}",
                            f"{ta['tau']:.3f}"]
                    cells = [f"{pl['fwd_ms']:.3f} / {ta['fwd_ms']:.3f} / {fc['fwd_ms']:.3f}",
                             f"{pl['step_ms']:.2f} / {ta['step_ms']:.2f} / {fc['step_ms']:.2f}",
                             f"{100 * (fc['fwd_ms'] / ta['fwd_ms'] - 1):+.1f}\\%"]
                    lines.append(" & ".join(head + cells) + " \\\\")
    return "\n".join(lines) + "\n"


def frac_deploy_table(data):
    """Rows (GPU, B): plain, then matched tau / frac per p (ms; us at B <= 64)."""
    lines = []
    for g in GPUS:
        fr = data[g]["frac"]
        if fr is None:
            continue
        if lines:
            lines.append("\\midrule")
        for B in (1, 64, 4096, 16384, 24576):
            if get(fr, section="deploy", setting="plain", B=B) is None:
                continue
            v = lambda s: get(fr, section="deploy", setting=s, B=B)["fwd_ms"]
            f = (lambda x: f"{x * 1000:.1f}") if B <= 64 else (lambda x: f"{x:.3f}")
            cells = [f(v("plain"))] + [
                f"{f(v(f'tau-matched {p}'))} / {f(v(f'frac {p}'))} ({100 * (v(f'frac {p}') / v(f'tau-matched {p}') - 1):+.0f}\\%)"
                for p in FRACS]
            bl = f"{B:,}".replace(",", "{,}") + (" ($\\mu$s)" if B <= 64 else "")
            lines.append(" & ".join([LABEL[g] if B == 1 else "", bl] + cells) + " \\\\")
    return "\n".join(lines) + "\n"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_step(data, B=16384):
    rows = [(l, i, o) for l, i, o in TRAIN if not l.startswith("conf $n=2$, bf16")]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.38
    for k, g in enumerate(GPUS):
        for j, (lab, impl, opt) in enumerate(rows):
            r = get(data[g]["bench"], section="train", impl=impl, option=opt, B=B)
            if r is None:
                continue
            x = j + (k - 0.5) * (w + 0.02)
            ax.bar(x, r["fwd_ms"], w, color=COLOR[g], label=f"{LABEL[g]} forward" if j == 0 else None)
            ax.bar(x, r["bwd_ms"], w, bottom=r["fwd_ms"], color=COLOR_LIGHT[g], edgecolor="white", lw=1,
                   label=f"{LABEL[g]} backward" if j == 0 else None)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([l.replace("\\_", "_").replace("$", "").replace("\\tau", "τ") for l, _, _ in rows],
                       rotation=35, ha="right", fontsize=7)
    ax.set_ylabel(f"ms per step (B = {B:,})", fontsize=8, color=INK)
    style(ax)
    ax.legend(fontsize=7, frameon=False, ncol=4, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_ladder_step.pdf"))


def fig_infer(data):
    sel = [("ladder fused, float32", "fused", "fp32 table (affine)", "o"),
           ("ladder deployed int8", "deployed", "int8", "s"),
           ("ladder deployed int8 + τ 0.33", "deployed", "int8 + tau 0.33", "^"),
           ("conf float32 n=2", "conf", "conf fp32 n=2 (single nap10)", "D"),
           ("conf deployed int8 n=1", "conf-depl", "conf p2 int8 n=1 (pairs nap8)", "v")]
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    pal = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"]
    for ax, g in zip(axs, GPUS):
        for c, (lab, impl, opt, mk) in zip(pal, sel):
            pts = [(B, get(data[g]["bench"], section="infer", impl=impl, option=opt, B=B)) for B in (1, 64, 4096)]
            pts = [(B, r["fwd_ms"]) for B, r in pts if r]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, ms=5, lw=2, color=c, label=lab)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(LABEL[g], fontsize=9, color=INK)
        ax.set_xlabel("batch size", fontsize=8, color=INK)
        style(ax)
    axs[0].set_ylabel("ms per call", fontsize=8, color=INK)
    axs[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_ladder_infer.pdf"))


def linfit(xs, ys):
    mx, my = statistics.mean(xs), statistics.mean(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b


def fig_tau(data):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    fits = {}
    for g in GPUS:
        t = data[g]["tau"]
        if not t:
            continue
        for q, ls, mk in (("fp32", "-", "o"), ("int8", "--", "s")):
            pts = sorted((r["reads"], r["fwd_ms"]) for r in t if r["quant"] == q)
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            a, b = linfit(xs, ys)
            fits[g, q] = (a, b)
            ax.plot(xs, ys, mk, ms=5, color=COLOR[g], mfc="white" if q == "int8" else COLOR[g])
            ax.plot([0, max(xs)], [a, a + b * max(xs)], ls, lw=1.5, color=COLOR[g],
                    label=f"{LABEL[g]} {'float32' if q == 'fp32' else 'int8 copy'}: {a:.2f} + {b:.2f} ms/row")
    ax.set_xlabel("rows read per (sample, table)", fontsize=8, color=INK)
    ax.set_ylabel("training forward, ms (B = 16,384)", fontsize=8, color=INK)
    style(ax)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_ladder_tau.pdf"))
    return fits


def fig_frac(data):
    """Deploy int8 read at B = 16,384 and fp32 training forward at 16,384 against reads: plain, tau-matched, frac."""
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, (sec, q, title) in zip(axs, (("train", "fp32", "training forward, float32 table"),
                                          ("deploy", "int8", "deployed int8 read"))):
        for g in GPUS:
            fr = data[g]["frac"]
            if fr is None:
                continue
            pl = get(fr, section=sec, quant=q, setting="plain", B=16384)
            for kind, mk, ls in (("tau-matched", "o", "-"), ("frac", "s", "--")):
                pts = [(pl["reads"], pl["fwd_ms"])] + [
                    (r["reads"], r["fwd_ms"]) for p in FRACS
                    for r in [get(fr, section=sec, quant=q, setting=f"{kind} {p}", B=16384)]]
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, ls=ls, lw=2, ms=5, color=COLOR[g],
                        mfc="white" if kind == "frac" else COLOR[g],
                        label=f"{LABEL[g]}, {'matched tau' if kind == 'tau-matched' else 'prune_frac'}")
        ax.set_title(title + " (B = 16,384)", fontsize=9, color=INK)
        ax.set_xlabel("rows read per (sample, table)", fontsize=8, color=INK)
        style(ax)
    axs[0].set_ylabel("ms", fontsize=8, color=INK)
    axs[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_ladder_frac.pdf"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h100", required=True)
    ap.add_argument("--rtx5090", required=True)
    a = ap.parse_args()
    data = dict(h100=load(a.h100), rtx5090=load(a.rtx5090))
    w = lambda n, s: open(os.path.join(HERE, n), "w").write(s)
    w("gen_train_16384.tex", train_table(data, 16384))
    w("gen_train_24576.tex", train_table(data, 24576))
    w("gen_infer.tex", infer_table(data))
    w("gen_frac_train.tex", frac_train_table(data))
    w("gen_frac_deploy.tex", frac_deploy_table(data))
    fig_step(data); fig_infer(data); fits = fig_tau(data); fig_frac(data)
    for g in GPUS:
        print(g, "commit", data[g]["commit"], "bench runs", data[g]["n_bench"], "prune_frac runs", data[g]["n_frac"],
              "tau runs", data[g]["n_tau"])
    for k, v in fits.items():
        print("tau fit", k, "%.3f + %.3f ms/row" % v)


if __name__ == "__main__":
    main()
