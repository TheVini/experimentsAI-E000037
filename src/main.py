"""E000037 training entry point (structured heads trained on 1k, 2k and 5k CIFAR-10 images).

python -m src.main --stage tune  [--size N] [--arm A]   # 12 independent trials per (size, arm), tuning seed 1000, top 3 re-run with seeds 1001, 1002
python -m src.main --stage final [--size N] [--arm A]   # 10 seeds per (size, arm) with the best tuned config, each on its own subsample, test set 10k
python -m src.main --stage smoke
"""
import argparse, json, math, time, zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from . import data, runlog
from .model import ARMS, Net

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SPACE = yaml.safe_load(open(ROOT / "configs" / "search_space.yaml"))
DEV = "cuda"


def sample_trials(size, arm):
    """INDEPENDENT draws: every (size, arm) cell has its own random stream."""
    rng = np.random.default_rng([SPACE["sampler_seed"], zlib.crc32(f"{size}_{arm}".encode())])
    trials = []
    for _ in range(SPACE["n_trials"]):
        t = {}
        for k in ("lr", "weight_decay", "head_init_mult"):
            lo, hi = SPACE[k]["low"], SPACE[k]["high"]
            t[k] = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
        trials.append(t)
    return trials


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    correct = 0
    for k in range(0, len(x), 1000):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x[k:k + 1000])
        correct += (out.argmax(1) == y[k:k + 1000]).sum().item()
    return 100.0 * correct / len(x)


def subsample(d, size, seed):
    perm = torch.randperm(50000, generator=torch.Generator().manual_seed(SPACE["pool_seed"])).to(DEV)
    val_idx, pool = perm[:5000], perm[5000:]
    sub = pool[torch.randperm(len(pool), generator=torch.Generator().manual_seed(seed * 1009 + size))[:size].to(DEV)]
    xtr, ytr = d["train"]
    return (xtr[sub], ytr[sub]), (xtr[val_idx], ytr[val_idx])


def train_one(arm, cfg, seed, size, d, eval_on):
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator(device=DEV); gen.manual_seed(seed)
    (xtr, ytr), (xva, yva) = subsample(d, size, seed)
    if eval_on == "test":
        xva, yva = d["test"]
    model = Net(arm, cfg["head_init_mult"]).to(DEV).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    bs, steps = SPACE["batch_size"], SPACE["steps"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.15)
    t0 = time.monotonic()
    diverged = False
    done = 0
    while done < steps and not diverged:
        model.train()
        perm = torch.randperm(len(xtr), device=DEV, generator=gen)
        for k in range(len(xtr) // bs):
            if done >= steps:
                break
            idx = perm[k * bs:(k + 1) * bs]
            xb = data.augment(xtr[idx], gen).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(xb), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step(); done += 1
        if not math.isfinite(loss.item()):
            diverged = True
    torch.cuda.synchronize()
    train_s = time.monotonic() - t0
    acc = 10.0 if diverged else evaluate(model, xva, yva)
    return {"acc": acc, "train_seconds": train_s, "diverged": diverged, "final_loss": float(loss.item())}


def run_logged(name, fn):
    info = runlog.start_info()
    t0 = time.monotonic()
    status, result = 0, {}
    try:
        result = fn()
    except Exception as exc:
        status, result = 1, {"error": repr(exc)}
        raise
    finally:
        runlog.write({"name": name, **info, "duration_s": round(time.monotonic() - t0, 3), "status": status,
                      **{k: v for k, v in result.items() if k in ("acc", "diverged", "error")}})
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "final", "smoke"], required=True)
    ap.add_argument("--arm", choices=list(ARMS))
    ap.add_argument("--size", type=int, choices=SPACE["sizes"])
    args = ap.parse_args()
    arms = [args.arm] if args.arm else list(ARMS)
    sizes = [args.size] if args.size else SPACE["sizes"]
    d = data.load(DEV)
    (RES / "tune").mkdir(parents=True, exist_ok=True)
    (RES / "final").mkdir(parents=True, exist_ok=True)

    if args.stage == "smoke":
        cfg = {"lr": 3e-3, "weight_decay": 1e-4, "head_init_mult": 1.0}
        for arm in arms:
            r = run_logged(f"smoke-{arm}", lambda: train_one(arm, cfg, 0, sizes[0], d, "val"))
            print(arm, sizes[0], r, flush=True)
        return
    for size in sizes:
        for arm in arms:
            cell = f"{size}_{arm}"
            if args.stage == "tune":
                for i, cfg in enumerate(sample_trials(size, arm)):
                    out = RES / "tune" / f"{cell}_trial{i:02d}.json"
                    if out.exists():
                        continue
                    r = run_logged(f"tune-{cell}-t{i}", lambda: train_one(arm, cfg, SPACE["tune_seeds"][0], size, d, "val"))
                    out.write_text(json.dumps({"size": size, "arm": arm, "trial": i, "cfg": cfg, **r}, indent=1), encoding="utf-8")
                    print(cell, i, r, flush=True)
                stage1 = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RES / "tune").glob(f"{cell}_trial*.json"))]
                for t in sorted(stage1, key=lambda t: -t["acc"])[:SPACE["confirm_top"]]:
                    for sd in SPACE["tune_seeds"][1:]:
                        out = RES / "tune" / f"{cell}_confirm{t['trial']:02d}_s{sd}.json"
                        if out.exists():
                            continue
                        r = run_logged(f"confirm-{cell}-t{t['trial']}-s{sd}", lambda: train_one(arm, t["cfg"], sd, size, d, "val"))
                        out.write_text(json.dumps({"size": size, "arm": arm, "trial": t["trial"], "seed": sd, "cfg": t["cfg"], **r}, indent=1), encoding="utf-8")
                        print(cell, "confirm", t["trial"], sd, r["acc"], flush=True)
            else:
                trials = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RES / "tune").glob(f"{cell}_trial*.json"))]
                for t in trials:
                    cs = [json.loads(p.read_text(encoding="utf-8"))["acc"] for p in sorted((RES / "tune").glob(f"{cell}_confirm{t['trial']:02d}_s*.json"))]
                    t["score"] = float(np.mean([t["acc"]] + cs)) if len(cs) == len(SPACE["tune_seeds"]) - 1 else None
                best = max((t for t in trials if t["score"] is not None), key=lambda t: t["score"])
                cfg = best["cfg"]
                (ROOT / "configs" / f"best_{cell}.yaml").write_text(yaml.safe_dump({"size": size, "arm": arm, "val_acc_mean3": best["score"], "val_acc_seed1000": best["acc"], **cfg}), encoding="utf-8")
                for seed in SPACE["final_seeds"]:
                    out = RES / "final" / f"{cell}_seed{seed}.json"
                    if out.exists():
                        continue
                    r = run_logged(f"final-{cell}-s{seed}", lambda: train_one(arm, cfg, seed, size, d, "test"))
                    out.write_text(json.dumps({"size": size, "arm": arm, "seed": seed, "cfg": cfg, **r}, indent=1), encoding="utf-8")
                    print(cell, seed, r, flush=True)


if __name__ == "__main__":
    main()
