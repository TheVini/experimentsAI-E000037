"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}, results/accuracy_vs_size.png.
Seeds pair across arms inside a size (same seed = same training subsample). d_f(n) = per-seed test accuracy of structured head f minus dense, in pp.
Confirmatory (Holm over 2, two-sided Welch, TOST margin +-1.0 pp): I_f = mean d_f(1000) - mean d_f(5000) for f in {wht, quat}; I_f > 0 means the structured head
loses less (or gains more) relative to dense when data are few. Rule: Holm-significant and |I_f| >= 1.0 pp -> difference; TOST -> equivalent; else inconclusive.
Exploratory: d_f(n) per size and family (Welch, uncorrected), all five arms, I_f for logmix and maxplus, 2000 images, tuning summary."""
import json
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
S = yaml.safe_load(open(ROOT / "configs" / "search_space.yaml"))
SIZES, ARMS = S["sizes"], S["arms"]
MARGIN, ALPHA = 1.0, 0.05
CONF = ["wht", "quat"]


def load(size, arm, key="acc"):
    fs = sorted((RES / "final").glob(f"{size}_{arm}_seed*.json"), key=lambda p: int(p.stem.split("seed")[1]))
    return np.array([json.loads(p.read_text(encoding="utf-8"))[key] for p in fs])


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def welch(a, b):
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1), b.var(ddof=1)
    diff = a.mean() - b.mean()
    se = np.sqrt(va / na + vb / nb)
    df = se**4 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    tc = stats.t.ppf(1 - ALPHA / 2, df)
    sp = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    return {"diff_pp": float(diff), "ci95": [float(diff - tc * se), float(diff + tc * se)], "df": float(df), "p_raw": float(2 * stats.t.sf(abs(diff / se), df)),
            "cohens_d": float(diff / sp), "p_tost": float(max(stats.t.sf((diff + MARGIN) / se, df), stats.t.cdf((diff - MARGIN) / se, df)))}


def main():
    out = {"cells": {}, "d": {}, "interaction": {}, "tuning": {}}
    lines = ["# E000037 results", "", "Test accuracy (%) on the CIFAR-10 test set, mean ± std over 10 seeds (each seed an independent training subsample).", "",
             "| Arm | " + " | ".join(f"{n} images" for n in SIZES) + " |", "|---|" + "---|" * len(SIZES)]
    for a in ARMS:
        row = []
        for n in SIZES:
            x = load(n, a); dv = int(load(n, a, "diverged").sum())
            out["cells"][f"{n}_{a}"] = {"mean": float(x.mean()), "std": float(x.std(ddof=1)), "n": len(x), "diverged": dv}
            row.append(f"{x.mean():.2f} ± {x.std(ddof=1):.2f}" + (f" ({dv} div.)" if dv else ""))
        lines.append(f"| {a} | " + " | ".join(row) + " |")
        for n in SIZES:
            t = [json.loads(p.read_text(encoding="utf-8")) for p in (RES / "tune").glob(f"{n}_{a}_trial*.json")]
            out["tuning"][f"{n}_{a}"] = {"trials": len(t), "best_val": max(x["acc"] for x in t), "median_val": float(np.median([x["acc"] for x in t])), "diverged": int(sum(x["diverged"] for x in t))}
    lines += ["", "Structured head minus dense head, per-seed difference d (pp), mean [95% CI] (Welch, uncorrected; exploratory per size)", "",
              "| Family | " + " | ".join(f"{n}" for n in SIZES) + " |", "|---|" + "---|" * len(SIZES)]
    dd = {}
    for f in ARMS[1:]:
        row = []
        for n in SIZES:
            d = load(n, f) - load(n, "dense"); dd[(f, n)] = d
            r = welch(load(n, f), load(n, "dense")); out["d"][f"{f}_{n}"] = r
            row.append(f"{r['diff_pp']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]")
        lines.append(f"| {f} | " + " | ".join(row) + " |")
    small, large = SIZES[0], SIZES[-1]
    res = {f: welch(dd[(f, small)], dd[(f, large)]) for f in ARMS[1:]}
    adj = holm(np.array([res[f]["p_raw"] for f in CONF]))
    lines += ["", f"Interaction I = d({small}) − d({large}) (pp; > 0: structured head loses less with few data). Confirmatory: wht, quat (Holm over 2, TOST ±{MARGIN} pp).", "",
              "| Family | I (pp) | 95% CI | p (raw) | p (Holm) | p (TOST) | verdict |", "|---|---|---|---|---|---|---|"]
    for f in ARMS[1:]:
        r = res[f]
        if f in CONF:
            r["p_holm"] = float(adj[CONF.index(f)])
            r["verdict"] = "difference" if (r["p_holm"] < ALPHA and abs(r["diff_pp"]) >= MARGIN) else ("equivalent" if r["p_tost"] < ALPHA else "inconclusive")
        out["interaction"][f] = r
        lines.append(f"| {f}{'' if f in CONF else ' (exploratory)'} | {r['diff_pp']:+.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | {r['p_raw']:.4f} | "
                     + (f"{r['p_holm']:.4f} | " if f in CONF else "- | ") + f"{r['p_tost']:.4f} | " + (r["verdict"] if f in CONF else "-") + " |")
    lines += ["", "Tuning: best validation accuracy / median over 12 trials (diverged trials)", "", "| Arm | " + " | ".join(f"{n}" for n in SIZES) + " |", "|---|" + "---|" * len(SIZES)]
    for a in ARMS:
        lines.append(f"| {a} | " + " | ".join(f"{out['tuning'][f'{n}_{a}']['best_val']:.1f} / {out['tuning'][f'{n}_{a}']['median_val']:.1f} ({out['tuning'][f'{n}_{a}']['diverged']})" for n in SIZES) + " |")
    (RES / "summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    for a in ARMS:
        ax.errorbar(SIZES, [out["cells"][f"{n}_{a}"]["mean"] for n in SIZES], [out["cells"][f"{n}_{a}"]["std"] for n in SIZES], marker="o", label=a, capsize=2)
    ax.set_xscale("log"); ax.set_xlabel("training images"); ax.set_ylabel("test accuracy (%)"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(RES / "accuracy_vs_size.png", dpi=150)


if __name__ == "__main__":
    main()
