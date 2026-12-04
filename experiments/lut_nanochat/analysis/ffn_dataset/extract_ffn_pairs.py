"""Extract (x, h_pre, h, y) FFN input/output pairs from one block of a trained nanochat GPT.

x     = exact input of block.mlp (after the pre-MLP rms-norm), dim n_embd
h_pre = c_fc(x), h = relu(h_pre)^2 (= input of c_proj), y = c_proj(h) (before the residual add)

Sequences are the ClimbMix val rows produced by the same bos-bestfit loader as base_eval's val bpb
(B rows x T=2048, deterministic). Per sequence PER_SEQ distinct random positions (>=1) are taken with
np.random.default_rng(seed). First N_TRAIN sequences -> train set, the next N_HELD sequences -> held-out set.

Precision: set NANOCHAT_DTYPE=float32 (TF32 off) for the reference extraction; NANOCHAT_DTYPE=bfloat16 reproduces
the eval-time numerics (used for the bf16-vs-fp32 comparison). Only blocks 0..LAYER are executed.

  NANOCHAT_BASE_DIR=... NANOCHAT_DTYPE=float32 python extract_ffn_pairs.py gen --out DIR [--n-seq-train 12500 ...]
  python extract_ffn_pairs.py compare --a DIR_fp32 --b DIR_bf16
"""
import argparse, json, os, sys, time
import numpy as np
import torch


class Stop(Exception):
    pass


def gen(a):
    from nanochat.common import compute_init, COMPUTE_DTYPE
    from nanochat.checkpoint_manager import load_model
    from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
    ddp, r, lr_, ws, device = compute_init("cuda")
    # compute_init sets matmul precision "high" (TF32): switch it off AFTER, fp32 extraction must be true fp32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model, tok, meta = load_model("base", device, phase="eval", model_tag=a.model_tag, step=a.step)
    T = meta["model_config"]["sequence_len"]; D = meta["model_config"]["n_embd"]
    L = a.layer
    block = model.transformer.h[L]
    bos = tok.get_bos_token_id()
    n_tr, n_he, K = a.n_seq_train, a.n_seq_heldout, a.per_seq
    n_seq = n_tr + n_he
    rng = np.random.default_rng(a.seed)
    positions = np.stack([np.sort(rng.choice(T - 1, K, replace=False) + 1) for _ in range(n_seq)])  # (n_seq, K), in [1, T-1]
    pos_t = torch.from_numpy(positions).to(device)

    cap = {}
    def pre_block(m, args): cap["blk_in"] = args[0]
    def post_attn(m, args, out): cap["resid_mid"] = cap["blk_in"] + out  # stream the pre-MLP norm is applied to
    def pre_mlp(m, args): cap["x"] = args[0]
    def post_fc(m, args, out): cap["h_pre"] = out
    def pre_proj(m, args): cap["h"] = args[0]
    def post_mlp(m, args, out):
        cap["y"] = out
        raise Stop
    hs = [block.register_forward_pre_hook(pre_block), block.attn.register_forward_hook(post_attn),
          block.mlp.register_forward_pre_hook(pre_mlp), block.mlp.c_fc.register_forward_hook(post_fc),
          block.mlp.c_proj.register_forward_pre_hook(pre_proj), block.mlp.register_forward_hook(post_mlp)]

    N = n_seq * K
    X = torch.empty(N, D, dtype=torch.float32); Y = torch.empty(N, D, dtype=torch.float32)
    H = torch.empty(N, 4 * D, dtype=torch.bfloat16); HP = torch.empty(N, 4 * D, dtype=torch.bfloat16)
    tok_in = torch.empty(N, dtype=torch.int32); tok_tgt = torch.empty(N, dtype=torch.int32)
    resid_norm = torch.empty(N); pos_in_doc = torch.empty(N, dtype=torch.int32)
    seqs = torch.empty(n_seq, T, dtype=torch.int32)

    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(tok, a.batch, T, "val", device=device)
    row = 0; t0 = time.time()
    with torch.inference_mode():
        while row < n_seq:
            inp, tgt, st = next(loader)
            assert st["epoch"] == 1, "val shard wrapped around: reduce sequence counts"
            nb = min(a.batch, n_seq - row)
            inp, tgt = inp[:nb], tgt[:nb]
            try:
                model(inp)
            except Stop:
                pass
            p = pos_t[row:row + nb]                                  # (nb, K)
            g = lambda t: t[torch.arange(nb, device=device)[:, None], p]   # (nb, K, ...)
            sl = slice(row * K, (row + nb) * K)
            X[sl] = g(cap["x"]).float().reshape(-1, D).cpu()
            Y[sl] = g(cap["y"]).float().reshape(-1, D).cpu()
            H[sl] = g(cap["h"]).to(torch.bfloat16).reshape(-1, 4 * D).cpu()
            HP[sl] = g(cap["h_pre"]).to(torch.bfloat16).reshape(-1, 4 * D).cpu()
            resid_norm[sl] = g(cap["resid_mid"]).float().norm(dim=-1).reshape(-1).cpu()
            tok_in[sl] = g(inp).int().reshape(-1).cpu(); tok_tgt[sl] = g(tgt).int().reshape(-1).cpu()
            # position inside its document = distance to the last BOS at or before the position
            ar = torch.arange(T, device=device)
            last_bos = torch.where(inp == bos, ar, torch.full_like(inp, -1)).cummax(dim=1).values
            pos_in_doc[sl] = g(ar[None] - last_bos).int().reshape(-1).cpu()
            seqs[row:row + nb] = inp.int().cpu()
            row += nb
            if (row // a.batch) % 50 == 0:
                print(f"{row}/{n_seq} seqs {time.time()-t0:.0f}s", flush=True)
    for h in hs: h.remove()

    seq_idx = torch.arange(n_seq).repeat_interleave(K).int(); pos = pos_t.cpu().reshape(-1).int()
    # ---- stats / sanity
    ntr = n_tr * K
    S = {}
    def vstats(name, t):
        S[name] = {"mean": t.mean().item(), "std": t.std().item(),
                   "norm_mean": t.norm(dim=1).mean().item(), "norm_std": t.norm(dim=1).std().item(),
                   "per_dim_var_sum": t.var(dim=0).sum().item()}
    vstats("x", X[:ntr]); vstats("y", Y[:ntr])
    S["h"] = {"frac_zero": (H[:ntr] == 0).float().mean().item(), "mean": H[:ntr].float().mean().item(),
              "norm_mean": H[:ntr].float().norm(dim=1).mean().item()}
    S["h_pre"] = {"frac_neg": (HP[:ntr].float() <= 0).float().mean().item(), "mean": HP[:ntr].float().mean().item(),
                  "std": HP[:ntr].float().std().item()}
    S["resid_norm_mean"] = resid_norm[:ntr].mean().item()
    S["y_over_resid_norm_mean"] = (Y[:ntr].norm(dim=1) / resid_norm[:ntr]).mean().item()
    S["y_over_x_norm_mean"] = (Y[:ntr].norm(dim=1) / X[:ntr].norm(dim=1)).mean().item()
    S["var_y_over_var_x"] = S["y"]["per_dim_var_sum"] / S["x"]["per_dim_var_sum"]
    S["cos_xy_mean"] = torch.nn.functional.cosine_similarity(X[:ntr], Y[:ntr], dim=1).mean().item()
    # recompute y (and h) from x with the layer's own weights for 1000 train pairs
    g_ = torch.Generator().manual_seed(1); idx = torch.randperm(ntr, generator=g_)[:1000]
    Wfc = block.mlp.c_fc.weight.detach().double().cpu(); Wpr = block.mlp.c_proj.weight.detach().double().cpu()
    xs = X[idx].double()
    hp2 = xs @ Wfc.T; h2 = hp2.clamp(min=0).square(); y2 = h2 @ Wpr.T
    def err(a_, b_):
        ab = (a_ - b_).abs()
        return {"max_abs": ab.max().item(), "max_rel_to_max|ref|": (ab.max() / b_.abs().max()).item(),
                "mean_rel_l2": ((a_ - b_).norm(dim=1) / b_.norm(dim=1)).mean().item(),
                "max_rel_l2": ((a_ - b_).norm(dim=1) / b_.norm(dim=1)).max().item()}
    S["recompute_check_1000"] = {"y_stored_vs_fp64_from_x": err(Y[idx].double(), y2),
                                 "h_stored_bf16_vs_fp64_from_x": err(H[idx].double(), h2),
                                 "h_pre_stored_bf16_vs_fp64_from_x": err(HP[idx].double(), hp2),
                                 "y_from_stored_bf16_h_vs_stored_y": err(H[idx].double() @ Wpr.T, Y[idx].double())}
    # ---- save
    out = a.out; os.makedirs(out, exist_ok=True)
    def sv(name, sel):
        torch.save(X[sel].clone(), f"{out}/{name}_x.pt"); torch.save(H[sel].clone(), f"{out}/{name}_h.pt")
        torch.save(Y[sel].clone(), f"{out}/{name}_y.pt"); torch.save(HP[sel].clone(), f"{out}/{name}_h_pre.pt")
    tr, he = slice(0, ntr), slice(ntr, N)
    sv("train", tr); sv("heldout", he)
    def ix(sel):
        return {"token_id": tok_in[sel], "target_id": tok_tgt[sel], "seq_idx": seq_idx[sel], "pos": pos[sel],
                "pos_in_doc": pos_in_doc[sel], "resid_norm": resid_norm[sel]}
    torch.save({"train": ix(tr), "heldout": ix(he)}, f"{out}/indices.pt")
    torch.save(seqs, f"{out}/val_sequences_int32.pt")
    S["heldout"] = {"x_norm_mean": X[he].norm(dim=1).mean().item(), "y_norm_mean": Y[he].norm(dim=1).mean().item(),
                    "h_frac_zero": (H[he] == 0).float().mean().item()}
    readme = {"model": a.model_desc, "checkpoint": a.ckpt_desc, "step": meta["step"], "layer": L, "n_layer": meta["model_config"]["n_layer"],
              "extraction_compute_dtype": str(COMPUTE_DTYPE), "tf32": False,
              "seed": a.seed, "val_bpb_recorded_in_meta": meta.get("val_bpb"), "val_bpb_reeval": a.bpb_note,
              "n_train": ntr, "n_heldout": N - ntr, "per_seq": K, "seq_len": T,
              "n_train_sequences": n_tr, "n_heldout_sequences": n_he, "data": "ClimbMix val shard (shard_06542), bos-bestfit loader, split=val, B=%d" % a.batch,
              "shapes": {"x": [ntr, D], "h": [ntr, 4 * D], "y": [ntr, D], "h_pre": [ntr, 4 * D]},
              "dtypes": {"x": "float32", "y": "float32", "h": "bfloat16", "h_pre": "bfloat16"},
              "definitions": {"x": "input of block.mlp = rms_norm(residual stream), exact", "h_pre": "c_fc(x)",
                              "h": "relu(h_pre)^2 = input of c_proj", "y": "c_proj(h), before residual add",
                              "indices.pt": "dict train/heldout -> token_id (input token at pos), target_id (next token), seq_idx (row of val_sequences_int32.pt), pos (>=1), pos_in_doc (0 = BOS), resid_norm (||residual stream before pre-MLP norm||)",
                              "val_sequences_int32.pt": "(n_seq, 2048) input token ids of all used sequences; row = seq_idx"},
              "stats_train": S, "script": "experiments/lut_nanochat/analysis/ffn_dataset/extract_ffn_pairs.py"}
    json.dump(readme, open(f"{out}/README.json", "w"), indent=1)
    print(json.dumps(readme, indent=1))


def compare(a):
    ix = json.load(open(f"{a.a}/README.json"))
    for n in ["x", "h", "y", "h_pre"]:
        A = torch.load(f"{a.a}/train_{n}.pt").float(); B = torch.load(f"{a.b}/train_{n}.pt").float()
        m = B.shape[0]; A = A[:m]
        d = (A - B).norm(dim=1) / A.norm(dim=1)
        print(f"{n}: n={m} mean rel-L2 {d.mean():.4e} max {d.max():.4e}; cos {torch.nn.functional.cosine_similarity(A, B, dim=1).mean():.6f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("gen"); g.add_argument("--out", required=True); g.add_argument("--layer", type=int, default=12)
    g.add_argument("--model-tag", default="d24"); g.add_argument("--step", type=int, default=5568)
    g.add_argument("--n-seq-train", type=int, default=12500); g.add_argument("--n-seq-heldout", type=int, default=1250)
    g.add_argument("--per-seq", type=int, default=8); g.add_argument("--seed", type=int, default=0); g.add_argument("--batch", type=int, default=16)
    g.add_argument("--model-desc", default="d24-dense-adamw-lr3e-4-1xh100-s0-5568-from2k")
    g.add_argument("--ckpt-desc", default="s3://deepspike-data/anatoly/lut_nanochat/d24-dense-adamw-lr3e-4-1xh100-s0-5568-from2k/ckpt/final/model_005568.pt")
    g.add_argument("--bpb-note", default=None)
    c = sp.add_parser("compare"); c.add_argument("--a", required=True); c.add_argument("--b", required=True)
    a = ap.parse_args(); (gen if a.cmd == "gen" else compare)(a)
