"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}, results/penalty.png.
Penalty(opt, cell) = mean test loss of the ternary arm minus that of the full-precision arm, same optimizer, same width and depth (nats/char).
Primary (H1): S_muon - S_adamw < 0, where S_opt is the least-squares slope of the penalty on log2(width) over d in {128, 192, 256, 384} at 4 layers;
  95% percentile bootstrap CI (10 000 resamples of the 10 seeds inside each cell).
Secondary (Holm over 2): depth effect D_opt = penalty(8 layers) - penalty(2 layers) at d = 128, two-sided bootstrap p, per optimizer.
Exploratory: penalties of every cell, Muon - AdamW per cell, protocol check against the borrowed E000029 cells (d = 128 and 256, 4 layers), seconds per run, divergence."""
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SP = yaml.safe_load(open(ROOT / "configs" / "search_space.yaml", encoding="utf-8"))
OPT = ["adamw", "muon"]; NB = 10000
WID = SP["width_sweep"]; X = np.log2(WID)
rng = np.random.default_rng(61)


def nm(f, o, w, L):
    return f"{f}_{o}_d{w}" + (f"L{L}" if L != 4 else "")


def load(arm, key="loss", folder="final"):
    return np.array([json.loads(p.read_text(encoding="utf-8"))[key] for p in sorted((RES / folder).glob(f"{arm}_seed*.json"))])


def slope(pen):
    return np.polyfit(X, pen, 1)[0]


def main():
    cells = [tuple(c) for c in SP["cells"]]
    cell = {(f, o, w, L): load(nm(f, o, w, L)) for (w, L) in cells for f in ("fp", "tern") for o in OPT}
    secs = {k: load(nm(*k), "train_seconds").mean() for k in cell}
    boots = {k: rng.choice(v, size=(NB, len(v)), replace=True).mean(axis=1) for k, v in cell.items()}
    out = {"penalty": {}, "slope": {}, "depth": {}}
    pen_b = {}
    lines = ["# E000061 results", "", "| Width | Layers | Optimizer | fp loss | ternary loss | penalty (95% CI) | penalty / fp loss | seconds fp / tern |", "|---|---|---|---|---|---|---|---|"]
    for (w, L) in cells:
        for o in OPT:
            pb = boots[("tern", o, w, L)] - boots[("fp", o, w, L)]
            pen_b[(o, w, L)] = pb
            fpm, tm = cell[("fp", o, w, L)].mean(), cell[("tern", o, w, L)].mean()
            p = tm - fpm
            lo, hi = np.percentile(pb, [2.5, 97.5])
            out["penalty"][f"{o}_d{w}L{L}"] = {"fp": float(fpm), "tern": float(tm), "penalty": float(p), "ci95": [float(lo), float(hi)], "rel": float(p / fpm),
                                               "fp_std": float(cell[("fp", o, w, L)].std(ddof=1)), "tern_std": float(cell[("tern", o, w, L)].std(ddof=1))}
            lines.append(f"| {w} | {L} | {o} | {fpm:.4f} | {tm:.4f} | {p:+.4f} [{lo:+.4f}, {hi:+.4f}] | {100 * p / fpm:+.1f}% | {secs[('fp', o, w, L)]:.0f} / {secs[('tern', o, w, L)]:.0f} |")
    sl = {}
    for o in OPT:
        sb = np.array([np.polyfit(X, [pen_b[(o, w, 4)][i] for w in WID], 1)[0] for i in range(NB)])
        s = slope([out["penalty"][f"{o}_d{w}L4"]["penalty"] for w in WID])
        sl[o] = (s, sb)
        lo, hi = np.percentile(sb, [2.5, 97.5])
        out["slope"][o] = {"slope": float(s), "ci95": [float(lo), float(hi)]}
    db = sl["muon"][1] - sl["adamw"][1]; d0 = sl["muon"][0] - sl["adamw"][0]
    lo, hi = np.percentile(db, [2.5, 97.5])
    out["primary"] = {"diff_slope": float(d0), "ci95": [float(lo), float(hi)], "h1_supported": bool(hi < 0)}
    # depth effect
    ps = []
    for o in OPT:
        D = pen_b[(o, 128, 8)] - pen_b[(o, 128, 2)]
        d = out["penalty"][f"{o}_d128L8"]["penalty"] - out["penalty"][f"{o}_d128L2"]["penalty"]
        a, b = np.percentile(D, [2.5, 97.5])
        p = float(min(1.0, 2 * min((D >= 0).mean(), (D <= 0).mean())))
        out["depth"][o] = {"diff": float(d), "ci95": [float(a), float(b)], "p_boot_two_sided": p}
        ps.append(p)
    order = np.argsort(ps); adj = np.empty(2); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (2 - r) * ps[i]); adj[i] = min(1.0, run)
    for o, a in zip(OPT, adj):
        out["depth"][o]["p_holm"] = float(a); out["depth"][o]["differs"] = bool(a < 0.05)
    lines += ["", "## Primary: S_muon − S_adamw (slope of the ternary penalty per doubling of width, d = 128 to 384, 4 layers)", "",
              f"S_adamw = {out['slope']['adamw']['slope']:+.4f} [{out['slope']['adamw']['ci95'][0]:+.4f}, {out['slope']['adamw']['ci95'][1]:+.4f}], S_muon = {out['slope']['muon']['slope']:+.4f} [{out['slope']['muon']['ci95'][0]:+.4f}, {out['slope']['muon']['ci95'][1]:+.4f}] nats/char per doubling; "
              f"difference {d0:+.4f} (95% bootstrap CI [{lo:+.4f}, {hi:+.4f}]); H1 (difference < 0, CI upper limit below 0): **{'supported' if out['primary']['h1_supported'] else 'not supported'}**.",
              "", "## Secondary (Holm over 2): depth effect on the ternary penalty at d = 128, penalty(8 layers) − penalty(2 layers)", "",
              "| Optimizer | difference (95% CI) | two-sided bootstrap p | p (Holm) | differs |", "|---|---|---|---|---|"]
    for o in OPT:
        s = out["depth"][o]
        lines.append(f"| {o} | {s['diff']:+.4f} [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}] | {s['p_boot_two_sided']:.4f} | {s['p_holm']:.4f} | {'yes' if s['differs'] else 'no'} |")
    lines += ["", "## Exploratory: penalty under Muon minus penalty under AdamW, per cell", "", "| Width | Layers | difference (95% bootstrap CI) |", "|---|---|---|"]
    out["muon_minus_adamw"] = {}
    for (w, L) in cells:
        dd = pen_b[("muon", w, L)] - pen_b[("adamw", w, L)]
        m = out["penalty"][f"muon_d{w}L{L}"]["penalty"] - out["penalty"][f"adamw_d{w}L{L}"]["penalty"]
        a, b = np.percentile(dd, [2.5, 97.5])
        out["muon_minus_adamw"][f"d{w}L{L}"] = {"diff": float(m), "ci95": [float(a), float(b)]}
        lines.append(f"| {w} | {L} | {m:+.4f} [{a:+.4f}, {b:+.4f}] |")
    # protocol check against borrowed E000029 cells
    lines += ["", "## Exploratory: protocol check, mean test loss of this experiment minus E000029 (same cell, other tuning protocol; 95% bootstrap CI)", "", "| Cell | this | E000029 | difference (CI) |", "|---|---|---|---|"]
    out["protocol_check"] = {}
    for w in (128, 256):
        for o in OPT:
            for f in ("fp", "tern"):
                old = np.array([json.loads(p.read_text(encoding="utf-8"))["loss"] for p in sorted((RES / "borrowed").glob(f"{f}_{o}_d{w}_seed*.json"))])
                new = cell[(f, o, w, 4)]
                bo = rng.choice(old, size=(NB, len(old)), replace=True).mean(axis=1); bn = boots[(f, o, w, 4)]
                a, b = np.percentile(bn - bo, [2.5, 97.5])
                out["protocol_check"][f"{f}_{o}_d{w}"] = {"new": float(new.mean()), "old": float(old.mean()), "diff": float(new.mean() - old.mean()), "ci95": [float(a), float(b)]}
                lines.append(f"| {f}_{o}_d{w} | {new.mean():.4f} | {old.mean():.4f} | {new.mean() - old.mean():+.4f} [{a:+.4f}, {b:+.4f}] |")
    dv = sum(int(load(nm(*k), "diverged").sum()) for k in cell)
    dvt = sum(json.loads(p.read_text(encoding="utf-8")).get("diverged", False) for p in (RES / "tune").glob("*.json"))
    out["diverged_final"] = dv; out["diverged_tuning_trials"] = int(dvt)
    lines += ["", f"Diverged final runs: {dv}. Diverged tuning trials (seed 1000): {dvt}."]
    (RES / "summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    for o in OPT:
        ax[0].plot(WID, [out["penalty"][f"{o}_d{w}L4"]["penalty"] for w in WID], marker="o", label=o)
        ax[1].plot(SP["depth_sweep"], [out["penalty"][f"{o}_d128L{L}"]["penalty"] for L in SP["depth_sweep"]], marker="o", label=o)
    ax[0].set_xscale("log", base=2); ax[0].set_xlabel("d_model (4 layers)"); ax[0].set_ylabel("ternary penalty (nats/char)"); ax[0].legend()
    ax[1].set_xlabel("layers (d = 128)"); ax[1].set_xticks(SP["depth_sweep"])
    fig.tight_layout(); fig.savefig(RES / "penalty.png", dpi=150)


if __name__ == "__main__":
    main()
