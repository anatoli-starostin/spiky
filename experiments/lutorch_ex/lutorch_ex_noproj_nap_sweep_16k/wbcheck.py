import os, sys, time, wandb
name = sys.argv[1]; delete = len(sys.argv) > 2 and sys.argv[2] == "delete"
api = wandb.Api(overrides=dict(base_url=os.environ["WANDB_BASE_URL"], entity="deepspike-inc"), timeout=60)
for i in range(8):
    try:
        r = api.run(f"deepspike-inc/tally_transformer/{name}")
        h = r.history(samples=500, pandas=False)
        print("state", r.state, "group", r.group, "tags", r.tags, "rows", len(h)); 
        if h: print({k: v for k, v in h[-1].items() if k.startswith(("val", "train/loss", "_step", "lut"))})
        keys = set(k for x in h for k in x); print("has val/bpb", "val/bpb" in keys, "val_bpb", "val_bpb" in keys)
        if len(h) and ("val/bpb" in keys): break
    except Exception as e: print("api", type(e).__name__, str(e)[:100])
    time.sleep(60)
if delete: r.delete(); print("deleted", name)
