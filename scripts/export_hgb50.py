"""Export the re-tuned HGB adopted after the pre-registered HGB-50 study (Shubh's decision, 28 Nov 2026).

The HGB-50 study (results/hgb50; NOTES "HGB-50 RESULT") found that HGB tuned per dataset on 50 training months beats the
fixed HGB_CURRENT configuration on the pre-registered metric (p = 0.0015 < 0.05/11). The tool therefore uses that
procedure on its own data: 50 training months from the tool's base seed (950_000; the study's arms all used 50 months),
Optuna TPE with 12 trials of grouped 3-fold CV log-loss, then exactly the e2e export (calibration chosen by CV, grid from
unlabelled months, certification on 20 calibration months, verification set, version pins) and a model card.
Runs on Kaggle (kernel gst-itc-recon-export-hgb50): python scripts/export_hgb50.py --out /kaggle/working/export
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import e2e  # noqa: E402

N_TR_TOOL = 50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds-dir", default="results/e2e_rescore/seeds")
    ap.add_argument("--study", default="results/hgb50/hgb50_summary.json")
    ap.add_argument("--out", default="results/export_hgb50")
    ap.add_argument("--smoke", action="store_true", help="small months, few trials: checks the code path only")
    a = ap.parse_args()
    runs = [json.loads(f.read_text()) for f in sorted(Path(a.seeds_dir).glob("seed_*.json"))]
    fams = list(runs[0]["families"])
    H = json.loads(Path(a.study).read_text())
    if H["decision"]["chosen"] != "hgb_tuned":
        sys.exit("the HGB-50 study did not adopt the re-tuned HGB; nothing to export")
    t = H["decision"]["per_arm"]["hgb_tuned"]
    base = e2e.decide_automation(runs, fams)  # the 10-seed decision, as recorded in results/e2e_rescore
    base["logloss_diagnostic"] = e2e.decide(runs, fams)
    decision = dict(base, promote=True, winner="hgb", chosen="hgb",
                    adopted_by=f"pre-registered HGB-50 study ({H['seeds']} seeds, re-tuned HGB, one-sided p = "
                               f"{t['p_value']:.2g} < {H['decision']['alpha']:.5f}); results/hgb50")
    cfg = dict(e2e.SMOKE if a.smoke else e2e.CFG, full=not a.smoke)
    summary = e2e.summarise(runs, fams)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    exp = e2e.export(decision, runs, cfg, fams, out, n_tr_tool=N_TR_TOOL)
    e2e.model_card(decision, summary, exp, out)
    card = out / "models" / "model_card.md"
    tc = t["table"]
    card.write_text(card.read_text(encoding="utf-8")
                    .replace("→ promoted.", "→ not promoted by this 10-seed comparison; the re-tuned HGB was adopted after the "
                                            "pre-registered HGB-50 study (last section).")
                    .replace("Exported model:\n30 training months", f"Exported model:\n{N_TR_TOOL} training months") + f"""
## How this configuration was chosen (HGB-50 study, adopted 28 Nov 2026)
The 10-seed comparison above kept the fixed HGB configuration. A pre-registered study ({H['seeds']} seeds, 50 training
months, Bonferroni over all 11 comparisons so far, level {H['decision']['alpha']:.5f}) then found that HGB re-tuned per
dataset (Optuna, 12 trials, grouped 3-fold CV log-loss on the training months) clears more on the pre-registered metric:
CV certified automation at alpha = 0.1% {tc['hgb_tuned']['auto_mean'] * 100:.2f}% vs {tc['current']['auto_mean'] * 100:.2f}%,
p = {t['p_value']:.2g}. On that study's held-out months: {H['test']['0.001']['hgb_tuned']['automation'] * 100:.2f}% vs
{H['test']['0.001']['current']['automation'] * 100:.2f}% at alpha = 0.1% (not significant). This model applies the same
procedure to the tool's own months ({N_TR_TOOL} training months, as in the study). See results/hgb50 and NOTES.md.
""", encoding="utf-8")
    (out / "export_summary.json").write_text(json.dumps(dict(decision=decision, export={k: v for k, v in exp.items() if k != "tuning"},
                                                             export_tuning=exp["tuning"]), indent=1, default=float))
    print("EXPORT DONE", json.dumps(dict(family=exp["family"], params=exp["params"], thresholds=exp["thresholds"],
                                         verify=exp["verify"]), default=float), flush=True)


if __name__ == "__main__":
    main()
