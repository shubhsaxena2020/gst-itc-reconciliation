"""Report for the BenchRec side study: table (markdown) + risk-coverage figure with the rule baseline as a point.

Usage: python scripts/benchrec_report.py --summary results/benchrec/benchrec_summary.json --out results/benchrec
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def mean_sd(v):
    v = np.array(v, dtype=float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def report(S: dict) -> str:
    seeds = list(S["seeds"].values()); rule = S["rule_unique_exact_amount"]
    alphas = [k for k in seeds[0] if k.replace(".", "", 1).isdigit()]
    lines = ["# BenchRec side study (real anonymised bank cash reconciliation, CC BY 4.0)", "",
             "Data: *BenchRec: A real-world cash reconciliation dataset* by benchmarkteam, Kaggle "
             "(https://www.kaggle.com/datasets/benchmarkteam/benchrec-real-world-cash-reconciliation-dataset), licensed "
             "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Not redistributed here; the numbers below are "
             "derived from it by `scripts/benchrec_study.py` (fields mapped to the pipeline, time split).", "",
             f"Entries: train {S['entries']['train']:,}, calibration {S['entries']['calibration']:,}, test "
             f"{S['entries']['test']:,} (time split; test = 2023). Test candidate recall {S['test_candidate_recall'] * 100:.1f}%. "
             f"{len(seeds)} seeds.", "",
             "| Policy | Runs certified | Automation (%) | FCR (%) |", "|---|---|---|---|",
             f"| Rule: unique exact amount | - | {rule['automation'] * 100:.1f} | {rule['fcr'] * 100:.3f} |"]
    for a in alphas:
        au = mean_sd([s[a]["automation"] for s in seeds]); fc = mean_sd([s[a]["fcr"] for s in seeds])
        cert = sum(s[a]["certified"] for s in seeds); viol = sum(s[a]["fcr"] > float(a) for s in seeds)
        lines.append(f"| Ours, certified α = {float(a) * 100:g}% | {cert}/{len(seeds)} | {au[0] * 100:.1f} ± {au[1] * 100:.1f} | "
                     f"{fc[0] * 100:.3f} (over target in {viol}) |")
    if "automation_at_rule_fcr" in seeds[0]:
        m = mean_sd([s["automation_at_rule_fcr"] for s in seeds])
        lines.append(f"| Ours at the rule's own FCR (descriptive; threshold read off test) | - | {m[0] * 100:.1f} ± {m[1] * 100:.1f} | "
                     f"≤ {rule['fcr'] * 100:.3f} |")
        verdict = ("**At matched error the simple rule clears more than our method on this dataset.**" if m[0] < rule["automation"]
                   else "**At matched error our method clears more than the simple rule on this dataset.**")
        lines += ["", verdict]
    if "hybrid" in seeds[0]:
        lines += ["", "**Hybrid: rule first, then the model on the residual (certificate on the combined policy)**", "",
                  "| Policy | Runs certified | Automation (%) | FCR (%) |", "|---|---|---|---|"]
        for a in alphas:
            h = [s["hybrid"][a] for s in seeds]
            au = mean_sd([x["automation"] for x in h]); fc = mean_sd([x["fcr"] for x in h])
            viol = sum(x["fcr"] > float(a) for x in h if x["certified"])
            lines.append(f"| Hybrid, certified α = {float(a) * 100:g}% | {sum(x['certified'] for x in h)}/{len(h)} | "
                         f"{au[0] * 100:.1f} ± {au[1] * 100:.1f} | {fc[0] * 100:.3f} (over target in {viol}) |")
        m2 = mean_sd([s["hybrid"]["automation_at_rule_fcr"] for s in seeds])
        lines.append(f"| Hybrid at the rule's own FCR (descriptive) | - | {m2[0] * 100:.1f} ± {m2[1] * 100:.1f} | ≤ {rule['fcr'] * 100:.3f} |")
        added = mean_sd([s["hybrid"]["added_at_rule_fcr"] for s in seeds])[0]
        gain_pp = (m2[0] - rule["automation"]) * 100
        lines += ["", (f"**At matched error the hybrid adds {gain_pp:.2f} percentage points ({added:.0f} entries) beyond the rule "
                       "alone.**" if gain_pp >= 0.1 else
                       f"**At matched error the hybrid adds essentially nothing beyond the rule alone ({added:.0f} entries, "
                       f"{gain_pp:.2f} percentage points).**")]
    lines += ["", "Reading: the certified thresholds are chosen on the calibration quarter and evaluated once on 2023; "
              "'over target' counts seeds whose test FCR exceeded α. Runs that could not be certified clear nothing."]
    return "\n".join(lines) + "\n"


def figure(S: dict, path: Path):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for k, s in S["seeds"].items():
        if "curve" in s:
            c = s["curve"]
            ax.plot(np.array(c["coverage"]) * 100, np.maximum(np.array(c["fcr"]) * 100, 0.003), color="#4c72b0", alpha=0.7,
                    label="Ours (risk-coverage on test)" if k in ("0", 0) else None)
    rule = S["rule_unique_exact_amount"]
    ax.scatter([rule["automation"] * 100], [max(rule["fcr"] * 100, 0.003)], color="#c44e52", zorder=3, label="Rule: unique exact amount")
    ax.set_yscale("log"); ax.set_xlabel("Automation: entries cleared (%)"); ax.set_ylabel("False-clearance rate (%, log)")
    ax.legend(fontsize=8); ax.set_title("BenchRec (real, anonymised), test 2023", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/benchrec/benchrec_summary.json")
    ap.add_argument("--out", default="results/benchrec")
    a = ap.parse_args()
    S = json.loads(Path(a.summary).read_text())
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "REPORT.md").write_text(report(S), encoding="utf-8")
    figure(S, out / "fig_benchrec_risk_coverage.png")
    print((out / "REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
