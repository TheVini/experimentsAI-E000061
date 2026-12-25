"""E000061 training entry point.

python -m src.main --stage tune|final|smoke [--arm A]
Arm name: <fp|tern>_<adamw|muon>_d<width>[L<layers>] (layers default 4).
"""
import argparse, json, math, re, time, zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from . import data, runlog
from .model import GPT
from .optim import make

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SPACE = yaml.safe_load(open(ROOT / "configs" / "search_space.yaml", encoding="utf-8"))
def arm_name(fam, opt, w, L):
    return f"{fam}_{opt}_d{w}" + (f"L{L}" if L != 4 else "")


def parse_arm(arm):
    m = re.fullmatch(r"(fp|tern)_(adamw|muon)_d(\d+)(?:L(\d+))?", arm)
    return m.group(1), m.group(2), int(m.group(3)), int(m.group(4) or 4)


# cells in the order: bigger models first inside each group is decided by the run script; here simply all arms
ARMS = [arm_name(f, o, w, L) for (w, L) in SPACE["cells"] for f in ("fp", "tern") for o in ("adamw", "muon")]
DEV = "cuda"


def sample_trials(arm):
    # independent draws per arm: the generator is seeded by (sampler_seed, crc32(arm))
    opt = parse_arm(arm)[1]
    rng = np.random.default_rng([SPACE["sampler_seed"], zlib.crc32(arm.encode())])
    u = rng.uniform(size=(SPACE["n_trials"], 3))
    names = list(SPACE["space"][opt])
    out = []
    for row in u:
        cfg = {}
        for k, q in zip(names, row):
            lo, hi = SPACE["space"][opt][k]
            cfg[k] = float(math.exp(math.log(lo) + q * (math.log(hi) - math.log(lo)))) if k != "beta2" else float(lo + q * (hi - lo))
        out.append(cfg)
    return out


@torch.no_grad()
def evaluate(model, ids, ctx):
    model.eval()
    n = (len(ids) - 1) // ctx
    x = ids[: n * ctx].view(n, ctx)
    y = ids[1: n * ctx + 1].view(n, ctx)
    tot = 0.0
    for k in range(0, n, 128):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x[k:k + 128])
        tot += F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y[k:k + 128].reshape(-1), reduction="sum").item()
    return tot / (n * ctx)


def train_one(arm, cfg, seed, steps, d, eval_on):
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator(device=DEV); gen.manual_seed(seed)
    ctx, bs = SPACE["context"], SPACE["batch_size"]
    fam, opt, width, layers = parse_arm(arm)
    model = GPT(d["vocab"], d=width, layers=layers, ctx=ctx, ternary=(fam == "tern")).to(DEV)
    opts = make(opt, model, cfg)
    base = [[g["lr"] for g in o.param_groups] for o in opts]
    tr = d["train"]
    t0 = time.monotonic()
    warm = max(1, int(SPACE["warmup_frac"] * steps))
    diverged = False
    for step in range(steps):
        f = (step + 1) / warm if step < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
        for o, bl in zip(opts, base):
            for g, b in zip(o.param_groups, bl):
                g["lr"] = b * f
        model.train()
        ix = torch.randint(0, len(tr) - ctx - 1, (bs,), device=DEV, generator=gen)
        x = torch.stack([tr[i:i + ctx] for i in ix.tolist()]); y = torch.stack([tr[i + 1:i + ctx + 1] for i in ix.tolist()])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(model(x).float().reshape(-1, d["vocab"]), y.reshape(-1))
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        for o in opts:
            o.step()
        if step % 50 == 0 and not math.isfinite(loss.item()):
            diverged = True
            break
    torch.cuda.synchronize()
    secs = time.monotonic() - t0
    split = "val" if eval_on == "val" else "test"
    nll = evaluate(model, d[split], ctx)
    if diverged or not math.isfinite(nll):
        nll, diverged = 10.0, True
    return {"loss": nll, "train_seconds": secs, "diverged": diverged}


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
                      **{k: v for k, v in result.items() if k in ("loss", "diverged", "error")}})
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "final", "smoke"], required=True)
    ap.add_argument("--arm", choices=ARMS)
    args = ap.parse_args()
    arms = [args.arm] if args.arm else ARMS
    d = data.load(DEV)
    (RES / "tune").mkdir(parents=True, exist_ok=True); (RES / "confirm").mkdir(parents=True, exist_ok=True); (RES / "final").mkdir(parents=True, exist_ok=True)
    if args.stage == "smoke":
        for arm in arms:
            cfg = sample_trials(arm)[0]
            print(arm, cfg, run_logged(f"smoke-{arm}", lambda: train_one(arm, cfg, 0, 100, d, "val")), flush=True)
    elif args.stage == "tune":
        (RES / "confirm").mkdir(parents=True, exist_ok=True)
        for arm in arms:
            for i, cfg in enumerate(sample_trials(arm)):
                out = RES / "tune" / f"{arm}_trial{i:02d}.json"
                if out.exists():
                    continue
                r = run_logged(f"tune-{arm}-t{i}", lambda: train_one(arm, cfg, SPACE["tune_seed"], SPACE["steps_tune"], d, "val"))
                out.write_text(json.dumps({"arm": arm, "trial": i, "cfg": cfg, **r}, indent=1), encoding="utf-8")
                print(arm, i, cfg, r, flush=True)
            trials = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RES / "tune").glob(f"{arm}_trial*.json"))]
            for t in sorted(trials, key=lambda t: t["loss"])[: SPACE["confirm_top"]]:
                for sd in SPACE["confirm_seeds"]:
                    out = RES / "confirm" / f"{arm}_trial{t['trial']:02d}_seed{sd}.json"
                    if out.exists():
                        continue
                    r = run_logged(f"confirm-{arm}-t{t['trial']}-s{sd}", lambda: train_one(arm, t["cfg"], sd, SPACE["steps_tune"], d, "val"))
                    out.write_text(json.dumps({"arm": arm, "trial": t["trial"], "seed": sd, "cfg": t["cfg"], **r}, indent=1), encoding="utf-8")
                    print(arm, "confirm", t["trial"], sd, r, flush=True)
    else:
        for arm in arms:
            trials = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RES / "tune").glob(f"{arm}_trial*.json"))]
            top = sorted(trials, key=lambda t: t["loss"])[: SPACE["confirm_top"]]
            def mean_val(t):
                ls = [t["loss"]] + [json.loads((RES / "confirm" / f"{arm}_trial{t['trial']:02d}_seed{sd}.json").read_text(encoding="utf-8"))["loss"] for sd in SPACE["confirm_seeds"]]
                return float(np.mean(ls))
            best = min(top, key=mean_val)
            best = {**best, "loss": mean_val(best)}
            cfg = best["cfg"]
            (ROOT / "configs" / f"best_{arm}.yaml").write_text(yaml.safe_dump({"arm": arm, "val_loss_mean_of_3_tuning_seeds": best["loss"], "trial": best["trial"], **cfg}), encoding="utf-8")
            for seed in SPACE["final_seeds"]:
                out = RES / "final" / f"{arm}_seed{seed}.json"
                if out.exists():
                    continue
                r = run_logged(f"final-{arm}-s{seed}", lambda: train_one(arm, cfg, seed, SPACE["steps_final"], d, "test"))
                out.write_text(json.dumps({"arm": arm, "seed": seed, "cfg": cfg, **r}, indent=1), encoding="utf-8")
                print(arm, seed, r, flush=True)


if __name__ == "__main__":
    main()
