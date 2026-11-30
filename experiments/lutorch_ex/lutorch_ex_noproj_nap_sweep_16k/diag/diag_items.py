"""Diagnostics items 1, 2, 9 (reliance, sizes/ranks, redundancy) and 7 (per-token loss gaps).
usage: ./run_diag.sh diag_items.py OUT_DIR item [item ...]   with item in  reliance sizes dup tokgap"""
from diag_lib import *

OUT = sys.argv[1]; ITEMS = sys.argv[2:]
os.makedirs(OUT, exist_ok=True)
NL = 6


def save(name, obj):
    jdump(obj, os.path.join(OUT, name + ".json")); P("saved", name)


# ------------------------------------------------------------------------------------------------ 1. reliance
def reliance(names=("C", "M", "X", "CTRL")):
    res = {}
    for n in names:
        m = load(n); r = {"full": eval_full(m)}
        zero = lambda l, h, o: torch.zeros_like(o)
        with Patch(m, {l: zero for l in range(NL)}):
            r["all_zero"] = eval_full(m)
        r["zero_one"], r["only_one"] = [], []
        for l in range(NL):
            with Patch(m, {l: zero}):
                r["zero_one"].append(eval_full(m))
            with Patch(m, {k: zero for k in range(NL) if k != l}):
                r["only_one"].append(eval_full(m))
        # cumulative: zero layers l.. (keep early layers) and zero layers ..l (keep late layers)
        r["zero_prefix"] = []
        for l in range(NL - 1):
            with Patch(m, {k: zero for k in range(l + 1)}):
                r["zero_prefix"].append(eval_full(m))
        res[n] = r; P(n, r); del m; torch.cuda.empty_cache()
    save("reliance", res)



def reliance_mean(names=("C", "M", "X", "CTRL")):
    """Replace one layer's cartridge contribution by its token-mean (a constant vector): how much of each layer's work is token-independent?"""
    res = {}
    for n in names:
        m = load(n); acc = [torch.zeros(384, dtype=torch.float64, device=DEVICE) for _ in range(NL)]; cnt = 0
        for x, y in val_batches(8):
            for i in range(0, 48, 24):
                tap = Tap(m, ("o",))
                with torch.no_grad(): m(x[i:i + 24])
                tap.close(); cnt += x[i:i + 24].numel()
                for l in range(NL): acc[l] += tap[("o", l)].double().sum(0)
        means = [(a / cnt).float() for a in acc]
        r = dict(full=eval_full(m), mean_one=[], mean_all=None)
        for l in range(NL):
            with Patch(m, {l: (lambda l_, h, o, mu=means[l]: mu.expand_as(o).contiguous())}):
                r["mean_one"].append(eval_full(m))
        with Patch(m, {l: (lambda l_, h, o, mu=means[l]: mu.expand_as(o).contiguous()) for l in range(NL)}):
            r["mean_all"] = eval_full(m)
        res[n] = r; P(n, r); del m; torch.cuda.empty_cache()
    save("reliance_mean", res)

# ------------------------------------------------------------------------------------------------ 2. sizes / ranks
def pr(sv2):
    """participation ratio of squared singular values / eigenvalues"""
    sv2 = sv2.double()
    return (sv2.sum() ** 2 / (sv2 ** 2).sum()).item()


def sizes(names=("C", "M", "X", "CTRL")):
    res = {}
    for n in names:
        m = load(n); G, tph, K, DO = geom(m); r = {"layers": []}
        nb = 12
        norms = {l: dict(o=[], x=[], xo=[], oc=[]) for l in range(NL)}
        cov = {l: torch.zeros(384, 384, dtype=torch.float64, device=DEVICE) for l in range(NL)}
        mu = {l: torch.zeros(384, dtype=torch.float64, device=DEVICE) for l in range(NL)}; cnt = 0
        for x, y in val_batches(nb):
            tap = Tap(m, ("xpre", "o"));
            with torch.no_grad():
                m(x, y)
            tap.close()
            cnt += x.numel()
            for l in range(NL):
                o, xp = tap[("o", l)], tap[("xpre", l)]
                norms[l]["o"].append(o.norm(dim=1)); norms[l]["x"].append(xp.norm(dim=1)); norms[l]["xo"].append((xp + o).norm(dim=1))
                oc = (o - m.blocks[l].ffn.proj.decompress.bias)       # cartridge part only (without decompress bias)
                norms[l]["oc"].append(oc.norm(dim=1))
                cov[l] += (o.double().T @ o.double()); mu[l] += o.double().sum(0)
        for l in range(NL):
            c = carts(m)[l]; Wt = c.weights.detach().reshape(-1, DO).float()
            wn = Wt.norm(dim=1)
            on = torch.cat(norms[l]["o"]); xn = torch.cat(norms[l]["x"]); xo = torch.cat(norms[l]["xo"]); ocn = torch.cat(norms[l]["oc"])
            sv = torch.linalg.svdvals(Wt.double())                         # [48]
            sv2 = sv ** 2
            Wc = Wt - Wt.mean(0, keepdim=True)
            svc = torch.linalg.svdvals(Wc.double()) ** 2
            D = m.blocks[l].ffn.proj.decompress.weight.detach().float()    # [384, 384]; columns = (head, 48)
            sD = torch.linalg.svdvals(D.double())
            heads_pr = []
            for g in range(G):
                heads_pr.append(pr(torch.linalg.svdvals(D[:, g * DO:(g + 1) * DO].double()) ** 2))
            # per-head W norm
            wn_h = wn.view(G, -1).mean(1)
            cm = cov[l] / cnt; mean = mu[l] / cnt; cc = cm - torch.outer(mean, mean)
            ev = torch.linalg.eigvalsh(cc).clamp_min(0)
            q = torch.quantile(wn[torch.randperm(wn.numel(), device=wn.device)[:1_000_000]], torch.tensor([.01, .1, .5, .9, .99], device=wn.device))
            r["layers"].append(dict(
                layer=l,
                out_norm_mean=on.mean().item(), out_norm_median=on.median().item(),
                cart_only_norm_mean=ocn.mean().item(), dec_bias_norm=m.blocks[l].ffn.proj.decompress.bias.norm().item(),
                resid_norm_mean=xn.mean().item(), resid_norm_median=xn.median().item(),
                ratio_mean_of_means=(on.mean() / xn.mean()).item(), ratio_median_tokenwise=(on / xn).median().item(), ratio_mean_tokenwise=(on / xn).mean().item(),
                ratio_cart_only_tokenwise_mean=(ocn / xn).mean().item(),
                resid_after_norm_mean=xo.mean().item(),
                W_norm_mean=wn.mean().item(), W_norm_median=wn.median().item(), W_norm_max=wn.max().item(), W_norm_min=wn.min().item(),
                W_norm_pcts=dict(zip(["p1", "p10", "p50", "p90", "p99"], q.tolist())), W_norm_cv=(wn.std() / wn.mean()).item(),
                W_norm_per_head=wn_h.tolist(),
                W_pr=pr(sv2), W_pr_centered=pr(svc), W_sv_normalized=(sv / sv[0]).tolist(),
                dec_pr=pr(sD ** 2), dec_sv_normalized=(sD / sD[0]).tolist(), dec_head_pr_mean=sum(heads_pr) / G, dec_head_pr=heads_pr,
                dec_fro=D.norm().item(), dec_head_fro=[D[:, g * DO:(g + 1) * DO].norm().item() for g in range(G)],
                out_cov_pr=pr(ev), out_cov_top10_share=(ev.flip(0)[:10].sum() / ev.sum()).item(),
                out_cov_eig_normalized=(ev.flip(0) / ev.sum())[:100].tolist(),
                W_norm_hist=torch.histc(wn.cpu(), bins=60, min=0, max=float(wn.max())).tolist(), W_norm_hist_max=float(wn.max()),
            ))
            P(n, l, {k: v for k, v in r["layers"][-1].items() if not isinstance(v, (list, dict))})
        res[n] = r; del m; torch.cuda.empty_cache()
    # X: also the table norms of the *unscaled* W (scales are in the ckpt) are not needed; X.W = S*W already
    save("sizes", res)


# ------------------------------------------------------------------------------------------------ 9. redundancy within tables
def dup(names=("C", "M", "X", "CTRL")):
    res = {}
    for n in names:
        m = load(n); G, tph, K, DO = geom(m); nap = int(math.log2(K)); r = []
        bits = torch.arange(K, device=DEVICE)
        # Hamming-1 neighbour pairs (c, c ^ (1<<b))
        for l in range(NL):
            Wt = carts(m)[l].weights.detach().float().reshape(G * tph, K, DO)
            Wn = torch.nn.functional.normalize(Wt, dim=2)
            nn_cos, nn_h1, rnd_cos = [], [], []
            cnt90, cnt95, cnt99 = 0, 0, 0; tot = 0
            h1_cos_sum = 0.; h1_n = 0; far_cos_sum = 0.; far_n = 0
            rel_nn = []
            for s in range(0, G * tph, 1024):
                w = Wn[s:s + 1024]; cs = torch.bmm(w, w.transpose(1, 2))      # [t,K,K]
                eye = torch.eye(K, device=DEVICE, dtype=torch.bool)
                cm = cs.masked_fill(eye, -2)
                mx, am = cm.max(2)                                              # nearest neighbour cosine per cell
                nn_cos.append(mx.flatten())
                cnt90 += (mx > 0.9).sum().item(); cnt95 += (mx > 0.95).sum().item(); cnt99 += (mx > 0.99).sum().item(); tot += mx.numel()
                ham = torch.zeros(K, K, device=DEVICE)
                x = bits[:, None] ^ bits[None, :]
                pop = torch.zeros_like(x)
                for b in range(nap): pop += (x >> b) & 1
                h1 = (pop == 1); far = (pop >= 2)
                h1_cos_sum += (cs * h1).sum().item(); h1_n += h1.sum().item() * cs.shape[0]
                far_cos_sum += (cs * far).sum().item(); far_n += far.sum().item() * cs.shape[0]
                # nearest neighbour by L2 relative distance
                Wr = Wt[s:s + 1024]; d = torch.cdist(Wr, Wr); d = d.masked_fill(eye, float("inf"))
                rel_nn.append((d.min(2).values / Wr.norm(dim=2).clamp_min(1e-9)).flatten())
            nn_cos = torch.cat(nn_cos); rel_nn = torch.cat(rel_nn)
            r.append(dict(layer=l, nn_cos_mean=nn_cos.mean().item(), nn_cos_median=nn_cos.median().item(),
                          frac_gt_0p9=cnt90 / tot, frac_gt_0p95=cnt95 / tot, frac_gt_0p99=cnt99 / tot,
                          mean_cos_hamming1=h1_cos_sum / h1_n, mean_cos_hamming_ge2=far_cos_sum / far_n,
                          rel_l2_nn_median=rel_nn.median().item(), rel_l2_nn_mean=rel_nn.mean().item(),
                          nn_cos_hist=torch.histc(nn_cos.cpu(), bins=40, min=-1, max=1).tolist()))
            P(n, l, {k: v for k, v in r[-1].items() if k != "nn_cos_hist"})
        res[n] = r; del m; torch.cuda.empty_cache()
    save("dup", res)


# ------------------------------------------------------------------------------------------------ 7. per-token loss differences
def tokgap(names=("C", "M", "X", "CTRL")):
    tok, _ = tok_and_bytes()
    # token frequency ranks from the TRAIN stream (100 batches bs48 x 512)
    it = iter(tokenizing_distributed_data_loader_bos_bestfit(tok, 48, SEQ, split="train", device=DEVICE))
    cnt = torch.zeros(tok.get_vocab_size(), dtype=torch.float64, device=DEVICE)
    for _ in range(100):
        x, y = next(it); cnt += torch.bincount(y[y >= 0].flatten(), minlength=cnt.numel()).double()
    order = cnt.argsort(descending=True); rank = torch.empty_like(order); rank[order] = torch.arange(order.numel(), device=DEVICE)
    res = {}; R = {}
    for n in names:
        m = load(n); R[n] = eval_full(m, collect=True); P(n, R[n]["bpb"]); del m; torch.cuda.empty_cache()
    ref = R["C"]; counts = ref["counts"]; y = ref["y"]; nb_ = ref["nbytes"].double(); totB = ref["tot_bytes"]
    rk = rank[y.clamp_min(0)]
    pos = torch.arange(SEQ, device=DEVICE).expand_as(y)
    freq_b = [("rank<100", rk < 100), ("100-1k", (rk >= 100) & (rk < 1000)), ("1k-5k", (rk >= 1000) & (rk < 5000)), ("5k-32k (rare)", rk >= 5000)]
    pos_b = [("pos 0-31", pos < 32), ("pos 32-127", (pos >= 32) & (pos < 128)), ("pos 128-511", pos >= 128)]
    res["train_token_counts"] = dict(top10=[(tok.decode([int(i)]), int(cnt[i].item())) for i in order[:10].tolist()])
    for a, b_ in (("C", "M"), ("C", "X"), ("M", "X"), ("C", "CTRL")):
        if a not in R or b_ not in R: continue
        gap = (R[b_]["loss"] - R[a]["loss"]) * counts                   # nats per counted token (b - a)
        tot_gap = gap.sum().item()
        key = f"{b_}-{a}"; r = {"bpb_gap": R[b_]["bpb"] - R[a]["bpb"], "total_nats_gap": tot_gap, "n_tokens": int(counts.sum().item())}
        conv = 1.0 / (math.log(2) * totB)        # nats -> bpb contribution
        def bucket(bl):
            out = []
            for nm, mask in bl:
                mk = mask & counts
                g = gap[mk]
                out.append(dict(bucket=nm, n_tokens=int(mk.sum().item()), share_of_tokens=mk.sum().item() / counts.sum().item(),
                                mean_gap_nats=g.mean().item(), bpb_contribution=g.sum().item() * conv, share_of_gap=g.sum().item() / tot_gap,
                                mean_loss_a=R[a]["loss"][mk].mean().item(), mean_loss_b=R[b_]["loss"][mk].mean().item(),
                                frac_b_worse=(g > 0).double().mean().item()))
            return out
        r["by_frequency"] = bucket(freq_b); r["by_position"] = bucket(pos_b)
        # by difficulty = decile of a's loss
        la = R[a]["loss"][counts]; ga = gap[counts]
        qs = torch.quantile(la[torch.randperm(la.numel(), device=DEVICE)[:2_000_000]], torch.linspace(0, 1, 11, device=DEVICE))
        dec = []
        for i in range(10):
            mk = (la >= qs[i]) & (la <= qs[i + 1]) if i == 9 else (la >= qs[i]) & (la < qs[i + 1])
            dec.append(dict(decile=i, loss_a_lo=qs[i].item(), loss_a_hi=qs[i + 1].item(), mean_gap=ga[mk].mean().item(), share_of_gap=ga[mk].sum().item() / tot_gap, bpb_contribution=ga[mk].sum().item() * conv))
        r["by_loss_decile_of_" + a] = dec
        # per token type
        yy = y[counts]; per_sum = torch.zeros(cnt.numel(), dtype=torch.float64, device=DEVICE).index_add_(0, yy, ga.double())
        per_n = torch.bincount(yy, minlength=cnt.numel()).double()
        per_la = torch.zeros_like(per_sum).index_add_(0, yy, la.double());
        top = per_sum.argsort(descending=True)[:20]
        r["top20_types"] = [dict(token=repr(tok.decode([int(t)])), id=int(t), n=int(per_n[t].item()), cum_gap_nats=per_sum[t].item(), share_of_gap=per_sum[t].item() / tot_gap,
                                 mean_gap=(per_sum[t] / per_n[t]).item(), mean_loss_a=(per_la[t] / per_n[t]).item(), train_rank=int(rank[t].item())) for t in top.tolist()]
        # concentration over token types and over tokens
        ps = per_sum[per_n > 0].sort(descending=True).values
        ntypes = ps.numel()
        cs = ps.cumsum(0) / tot_gap
        r["types"] = dict(n_types=ntypes, top1pct_share=cs[max(0, ntypes // 100 - 1)].item(), top10pct_share=cs[max(0, ntypes // 10 - 1)].item(),
                          top100_share=cs[99].item(), frac_types_b_worse=(ps > 0).double().mean().item())
        gs = ga.sort(descending=True).values; N = gs.numel(); cg = gs.cumsum(0) / tot_gap
        r["tokens"] = dict(top1pct_share=cg[N // 100].item(), top10pct_share=cg[N // 10].item(), top50pct_share=cg[N // 2].item(),
                           frac_b_worse=(ga > 0).double().mean().item(), frac_b_better=(ga < 0).double().mean().item(),
                           pcts={str(p): torch.quantile(ga[torch.randperm(N, device=DEVICE)[:2_000_000]], torch.tensor(p / 100, device=DEVICE)).item() for p in (1, 10, 25, 50, 75, 90, 99)},
                           mean=ga.mean().item(), std=ga.std().item())
        # per-row (document-ish) gap: rows are packed bestfit sequences
        row_gap = gap.sum(1) / counts.sum(1).clamp_min(1)
        r["rows"] = dict(pcts={str(p): torch.quantile(row_gap, torch.tensor(p / 100, device=DEVICE)).item() for p in (5, 25, 50, 75, 95)}, frac_b_worse=(row_gap > 0).double().mean().item())
        r["gap_hist"] = dict(edges=torch.linspace(-4, 8, 61).tolist(), counts=torch.histc(ga.float().cpu(), bins=60, min=-4, max=8).tolist())
        res[key] = r
        P(key, "bpb gap", r["bpb_gap"], "tokens top10% share", r["tokens"]["top10pct_share"], "types top10%", r["types"]["top10pct_share"])
    save("tokgap", res)


if __name__ == "__main__":
    for it in ITEMS:
        t = time.time(); globals()[it](); P(f"[{it}] {time.time()-t:.0f}s")
