"""Robustness to generator shifts (CV-only study, results/robustness/summary.json): one row per scenario, at the 1% and
0.1% targets. Proposed figure for REVISION-PROPOSALS section R (not in the paper). Skips quietly without results.
usage: python scripts/fig_robustness.py [--summary results/robustness/summary.json] [--out figures/fig_robustness.png]"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LABELS = {"base": "Benchmark (as trained)", "mismatch2x": "2x discrepancy rates", "concentrated": "Few large suppliers",
          "late_filers": "20% late filers", "inv_noise": "Noisier invoice numbers", "seasonal": "Seasonal spike (2.5x)",
          "combined": "All shifts combined"}
COL = dict(frozen="#b42318", recert="#2f5d8a", retrain="#1a7f37")
MK = dict(frozen="o", recert="s", retrain="^")
TARGETS = [("0.01", "1%", 0.2), ("0.001", "0.1%", -0.2)]  # (key, label, vertical offset); filled = 0.1%, open = 1%


def _pt(ax, x, y, arm, al):
    ax.plot(x, y, MK[arm], color=COL[arm], ms=5.5, mfc=COL[arm] if al == "0.001" else "white", mew=1.3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/robustness/summary.json")
    ap.add_argument("--out", default="figures/fig_robustness.png")
    a = ap.parse_args()
    if not Path(a.summary).exists():
        print(f"fig_robustness: {a.summary} not found, skipped"); return
    S = json.loads(Path(a.summary).read_text())
    scen = [k for k in LABELS if k in S][::-1]
    plt.rcParams.update({"font.family": "serif", "font.size": 9.5})
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 4.4), sharey=True)
    for i, k in enumerate(scen):
        for al, _, dy in TARGETS:
            t = float(al)
            # (a) false-clearance rate as a multiple of its target; frozen: pooled over 1,000 months with exact 95% CI
            f = S[k]["frozen"][al]; lo, hi = f["fcr_ci95"]
            ax[0].plot([lo / t, hi / t], [i + dy, i + dy], color=COL["frozen"], lw=1.4)
            _pt(ax[0], f["fcr_pooled"] / t, i + dy, "frozen", al)
            for arm in ("recert", "retrain"):
                if al in S[k][arm] and S[k][arm][al]["certified"] > 0:
                    _pt(ax[0], S[k][arm][al]["fcr"] / t, i + dy, arm, al)
                # (b) validity: share of CV splits whose measured rate exceeds the target
                if al in S[k][arm]:
                    _pt(ax[1], S[k][arm][al]["over"] * 100, i + dy + (0.07 if arm == "recert" else -0.07), arm, al)
            # (c) coverage
            for arm in ("frozen", "recert", "retrain"):
                if al in S[k][arm]:
                    _pt(ax[2], S[k][arm][al]["automation"] * 100, i + dy, arm, al)
    ax[0].axvline(1, color="#444", ls="--", lw=1)
    ax[0].set_xlabel("False-clearance rate ÷ target")
    ax[0].set_title("(a) Error rate against its target", fontsize=10)
    ax[1].axvline(10, color="#444", ls="--", lw=1); ax[1].axvspan(10, 15, color="#eee", zorder=0)
    ax[1].set_xlim(-1, 30)
    ax[1].set_xlabel("CV splits over target (%); δ = 10%, criterion 15%")
    ax[1].set_title("(b) Is re-certification still valid?", fontsize=10)
    ax[2].set_xlabel("Entries cleared automatically (%)")
    ax[2].set_title("(c) Coverage", fontsize=10)
    ax[0].set_yticks(range(len(scen))); ax[0].set_yticklabels([LABELS[k] for k in scen])
    for x in ax:
        x.grid(axis="x", color="#ddd", lw=0.6); x.set_axisbelow(True)
        for i in range(len(scen) - 1):
            x.axhline(i + 0.5, color="#f0f0f0", lw=0.8, zorder=0)
    h = [plt.Line2D([], [], color=COL["frozen"], marker="o", lw=1.4, label="shipped thresholds, frozen (95% CI)"),
         plt.Line2D([], [], color=COL["recert"], marker="s", ls="", label="shipped model, re-certified on shifted months"),
         plt.Line2D([], [], color=COL["retrain"], marker="^", ls="", label="pipeline retrained on shifted months"),
         plt.Line2D([], [], color="#555", marker="o", ls="", label="target 0.1% (filled)"),
         plt.Line2D([], [], color="#555", marker="o", mfc="white", ls="", label="target 1% (open)")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=220)
    print("ok", a.out)


if __name__ == "__main__":
    main()
