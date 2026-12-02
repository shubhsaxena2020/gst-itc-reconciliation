"""Validate the SHIPPED model, frozen, on a firm's anonymised months. Validation, not a look: nothing is trained, tuned or
chosen on these data, no synthetic month is generated (so no sealed test month is touched), and models/ is never
written.

  .venv-model/Scripts/python.exe scripts/validate_real.py --data validation_upload --out validation_report

--data is the folder scripts/anonymise_for_validation.py wrote (one sub-folder per month, YYYY-MM). Two analyses, both
fixed before any data are seen (paper/VALIDATION-RUNBOOK.md):

1. Frozen: the shipped scorer, calibrator and thresholds (certified on synthetic months) on every month, at each
   certified target alpha (1%, 0.5%, 0.1%), with the exact-key and rule baselines on the same rows.
2. Time split (the pre-registered protocol): re-certify the threshold on the EARLIER months' labelled rows exactly as
   `python -m gstrecon.reconcile certify` does (same scorer, same Learn-then-Test step, delta 0.1), then evaluate once on
   the LATER months. Default split: the first ceil(n/2) months calibrate, the rest evaluate.

For every result: entries, cleared, automation (count and ITC value), false clearances among labelled cleared rows,
the false-clearance rate with an exact (Clopper-Pearson) 95% interval and one-sided 95% upper bound, and the minimum
sizes: ceil(ln(delta)/ln(1-alpha)) error-free clearances to certify (230 / 460 / 2,302) and ceil(ln(0.05)/ln(1-alpha))
cleared labelled entries for a zero-error result to show the rate is below alpha at 95% (299 / 598 / 2,995).

A clearance is correct when the tool cleared the register row against the 2B row the firm matched it to. Two register
rows that are the same document booked twice (same GSTIN, invoice number and amounts; a date missing or retyped in one
copy does not matter) count as one document, as in the paper: clearing either copy against its 2B row is correct, and
the one-to-one step refers the other.
Rows the firm did not label ('unknown') count in automation but not in error rates.

Outputs (aggregate only, except disagreements.csv): REPORT.md, report.json, and disagreements.csv (row numbers of the
anonymised files where the tool and the firm disagree, for the firm's own review: not for publication).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gstrecon.experiment import DELTA  # noqa: E402
from gstrecon.features import build  # noqa: E402
from gstrecon.generate import Case  # noqa: E402  (a container only; no month is generated)
from gstrecon.matchers import exact_key, one_to_one, rule_based  # noqa: E402
from gstrecon.normalize import norm_invno  # noqa: E402
from gstrecon.reconcile import MASK_WARNING, MODEL, has_gstin, load_model, read_ledger  # noqa: E402
from gstrecon.xlsx_report import model_sha  # noqa: E402

LEVEL = 0.05  # 95% intervals


def need_certify(alpha: float, delta: float = DELTA) -> int:
    """Error-free reviewed clearances needed before alpha can be certified at all (230 / 460 / 2,302 at delta 0.1)."""
    return math.ceil(math.log(delta) / math.log(1 - alpha))


def need_test(alpha: float, level: float = LEVEL) -> int:
    """Cleared labelled entries for zero errors to put the one-sided 95% upper bound below alpha (299 / 598 / 2,995)."""
    return math.ceil(math.log(level) / math.log(1 - alpha))


def clopper_pearson(k: int, n: int, level: float = LEVEL) -> tuple[float, float, float]:
    """(two-sided lower, two-sided upper, one-sided upper) exact binomial bounds; NaN for n = 0."""
    if n == 0:
        return (math.nan, math.nan, math.nan)
    lo = 0.0 if k == 0 else float(beta.ppf(level / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - level / 2, k + 1, n - k))
    up = 1.0 if k == n else float(beta.ppf(1 - level, k + 1, n - k))
    return lo, hi, up


# ------------------------------------------------------------------ data
def months(data: Path) -> list[Path]:
    out = sorted(d for d in data.iterdir() if d.is_dir() and (d / "anon_meta.json").exists())
    if not out:
        raise SystemExit(f"{data}: no month folders written by anonymise_for_validation.py (YYYY-MM/anon_meta.json)")
    return out


def effective_labels(pr: pd.DataFrame, lab: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(label, known): label = the firm's 2B row for 'matched' rows, else -1; copies of a matched document (same GSTIN,
    invoice number and amounts) get its 2B row too, as in the paper's ground truth."""
    known = (lab["status"] != "unknown").to_numpy()
    L = np.where(lab["status"].to_numpy() == "matched", lab["gstr2b_row"].to_numpy(), -1).astype(int)
    key = list(zip(pr.supplier_gstin.astype(str), [norm_invno(str(x)) for x in pr.inv_no],
                   pr.taxable.round(2), pr.itc.round(2)))
    first = {}
    for i, k in enumerate(key):
        if L[i] >= 0:
            first.setdefault(k, L[i])
    eff = L.copy()
    for i, k in enumerate(key):
        if eff[i] < 0 and known[i] and k in first:
            eff[i] = first[k]
    return eff, known


def load_month(d: Path, scorer) -> dict:
    pr, b2b = read_ledger(str(d / "anon_pr.csv")), read_ledger(str(d / "anon_b2b.csv"))
    lab = pd.read_csv(d / "outcomes.csv")
    if len(lab) != len(pr) or not (lab.pr_row.to_numpy() == np.arange(len(pr))).all():
        raise SystemExit(f"{d}: outcomes.csv does not line up with anon_pr.csv ({len(lab)} vs {len(pr)} rows)")
    if (lab.gstr2b_row >= len(b2b)).any():
        raise SystemExit(f"{d}: outcomes.csv refers to GSTR-2B rows beyond anon_b2b.csv")
    eff, known = effective_labels(pr, lab)
    pr = pr.assign(true_2b=eff, kind=np.where(eff >= 0, "match", "none"), noise="", counterpart=-1)
    P, B, F = build(Case(d.name, "NA", (0, 0), pr, b2b), with_labels=False)
    if len(F):
        a, raw = one_to_one(F, scorer.predict(F), len(P), len(B))
        ex = exact_key(F, len(P), len(B))[0]; rb = rule_based(F, len(P), len(B))[0]
    else:
        a = ex = rb = np.full(len(P), -1); raw = np.zeros(len(P))
    meta = json.loads((d / "anon_meta.json").read_text())
    return dict(month=d.name, P=P.assign(case=d.name), a=a, raw=raw, ex=ex, rb=rb, eff=eff, known=known, ok=has_gstin(pr),
                status=lab["status"].to_numpy(), meta=meta)


def concat(ms, key):
    return np.concatenate([m[key] for m in ms]) if ms else np.zeros(0)


# ------------------------------------------------------------------ metrics
def metrics(ms, clear: np.ndarray, assigned: np.ndarray) -> dict:
    eff, known = concat(ms, "eff").astype(int), concat(ms, "known").astype(bool)
    itc = np.concatenate([m["P"]["itc"].abs().to_numpy() for m in ms]) if ms else np.zeros(0)
    correct = clear & (assigned == eff) & (eff >= 0)
    lab_clear = clear & known
    k, n = int((lab_clear & ~correct).sum()), int(lab_clear.sum())
    lo, hi, up = clopper_pearson(k, n)
    matched = known & (eff >= 0)
    return dict(entries=int(len(clear)), cleared=int(clear.sum()),
                automation=float(clear.mean()) if len(clear) else math.nan,
                itc_automation=float(itc[clear].sum() / itc.sum()) if itc.sum() else math.nan,
                labelled_cleared=n, false_clearances=k, fcr=k / n if n else math.nan,
                fcr_ci95=[lo, hi], fcr_upper95=up, cleared_unlabelled=int((clear & ~known).sum()),
                firm_matched=int(matched.sum()),
                firm_matched_cleared=int((correct & matched).sum()),
                firm_matched_referred=int((matched & ~clear).sum()))


def verdict(r: dict, alpha: float) -> str:
    if not r["labelled_cleared"]:
        return "no labelled clearances"
    if r["fcr_ci95"][0] > alpha:
        return "ABOVE target (95% interval lies above alpha)"
    if r["fcr_upper95"] <= alpha:
        return "below target (95% upper bound <= alpha)"
    return f"inconclusive at this size (needs >= {need_test(alpha):,} cleared labelled entries with no error)"


def frozen_decisions(M, ms, alpha) -> np.ndarray:
    layer = copy.deepcopy(M["layer"]); layer.lam = M["thresholds"][alpha]
    return decide(layer, ms)


def decide(layer, ms) -> np.ndarray:
    """The tool's decision rule (`reconcile run`): certified confidence, and never a row without a supplier GSTIN."""
    return np.concatenate([layer.decide(m["P"], m["a"], m["raw"]) & m["ok"] for m in ms]) if ms else np.zeros(0, bool)


def recertify(M, cal, alpha):
    """Exactly `reconcile certify` on the calibration months' labelled rows; returns (threshold, layer)."""
    layer = copy.deepcopy(M["layer"])
    P = pd.concat([m["P"] for m in cal], ignore_index=True)
    rows = np.flatnonzero(concat(cal, "known").astype(bool))
    lam = layer.certify(P.iloc[rows].reset_index(drop=True), concat(cal, "a").astype(int)[rows], concat(cal, "raw")[rows], alpha)
    return float(lam), layer


def paper_numbers(path: Path) -> dict:
    """The paper's synthetic results for the same targets (results/summary.json), for the comparison table."""
    if not path.exists():
        return {}
    S = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for a in ("0.01", "0.005", "0.001"):
        g = S.get("guarantee", {}).get(a, {})
        out[a] = {nz: dict(automation=v["automation_mean"], fcr=v["fcr_mean"]) for nz, v in g.items()}
    for b in ("exact_key", "rule_based"):
        out[b] = {nz: dict(automation=v["automation"]["mean"], fcr=v["fcr"]["mean"]) for nz, v in S.get("main", {}).get(b, {}).items()}
    return out


# ------------------------------------------------------------------ main
def validate(data: str, out: str, cal_months: int | None = None, model_path: Path = MODEL,
             summary: Path = ROOT / "results" / "summary.json") -> dict:
    model_path = Path(model_path)
    sha0 = model_sha(model_path)
    M = load_model(model_path)
    alphas = sorted(M["thresholds"], reverse=True)
    dirs = months(Path(data))
    ms = [load_month(d, M["scorer"]) for d in dirs]
    fps = {m["meta"].get("key_fingerprint") for m in ms}
    masked = {bool(m["meta"].get("invoice_numbers_masked")) for m in ms}
    notes = []
    if len(fps) > 1:
        notes.append("months were anonymised with DIFFERENT keys: suppliers are not linked across months")
    if len(masked) > 1:
        notes.append("some months have masked invoice numbers and some do not")
    if True in masked:
        notes.append(MASK_WARNING + " (frozen results are indicative; the time-split results are re-certified on the "
                     "masked data itself)")
    n_cal = math.ceil(len(ms) / 2) if cal_months is None else int(cal_months)
    if cal_months is not None and n_cal != math.ceil(len(ms) / 2):
        notes.append(f"calibration months set to {n_cal} by hand; the pre-registered split is the first ceil(n/2)")
    if not 1 <= n_cal < len(ms):
        notes.append("time split skipped: needs at least one calibration and one evaluation month")
    cal, ev = ms[:n_cal], ms[n_cal:]

    R = dict(model=dict(path=model_path.as_posix(), sha256_16=sha0, certified_on=M.get("certified_on"),
                        thresholds={str(a): M["thresholds"][a] for a in alphas}, delta=DELTA),
             data=dict(months=[m["month"] for m in ms], entries=int(sum(len(m["P"]) for m in ms)),
                       labelled=int(sum(m["known"].sum() for m in ms)),
                       status_counts=pd.Series(concat(ms, "status")).value_counts().to_dict(),
                       per_month=[dict(month=m["month"], entries=int(len(m["P"])), labelled=int(m["known"].sum()),
                                       resolved_by=m["meta"].get("outcome_resolved_by", {}),
                                       dropped_rows=m["meta"].get("pr_rows_dropped_as_not_entries", 0)) for m in ms],
                       invoice_numbers_masked=sorted(masked), same_key=len(fps) == 1),
             notes=notes, frozen={}, baselines={}, time_split={}, sizes={}, paper=paper_numbers(Path(summary)))
    A_all = concat(ms, "a").astype(int)
    for alpha in alphas:
        clear = frozen_decisions(M, ms, alpha)
        r = metrics(ms, clear, A_all); r["verdict"] = verdict(r, alpha)
        r["per_month"] = [dict(month=m["month"], **{k: v for k, v in metrics([m], frozen_decisions(M, [m], alpha),
                                                                            m["a"]).items() if k != "fcr_ci95"})
                          for m in ms]
        R["frozen"][str(alpha)] = r
        R["sizes"][str(alpha)] = dict(certify_needs=need_certify(alpha), start_rule_needs_proposals=math.ceil(1.5 * need_certify(alpha)),
                                      test_needs=need_test(alpha))
    for name, key in (("exact_key", "ex"), ("rule_based", "rb")):
        A = concat(ms, key).astype(int)
        R["baselines"][name] = metrics(ms, A >= 0, A)
    if cal and ev:
        A_ev = concat(ev, "a").astype(int)
        R["time_split"] = dict(calibration_months=[m["month"] for m in cal], evaluation_months=[m["month"] for m in ev],
                               calibration_labelled=int(sum(m["known"].sum() for m in cal)),
                               calibration_proposals=int(sum(((m["a"] >= 0) & m["known"]).sum() for m in cal)), alphas={})
        for alpha in alphas:
            lam, layer = recertify(M, cal, alpha)
            clear = (decide(layer, ev) if np.isfinite(lam)
                     else np.zeros(len(A_ev), bool))
            r = metrics(ev, clear, A_ev); r["verdict"] = verdict(r, alpha) if np.isfinite(lam) else "not certifiable on the calibration months"
            r["threshold"] = lam if np.isfinite(lam) else None
            r["certified"] = bool(np.isfinite(lam))
            fr = metrics(ev, frozen_decisions(M, ev, alpha), A_ev)
            r["frozen_on_same_months"] = dict(automation=fr["automation"], fcr=fr["fcr"], fcr_ci95=fr["fcr_ci95"])
            R["time_split"]["alphas"][str(alpha)] = r
    if model_sha(model_path) != sha0:
        raise SystemExit("the model file changed during validation: this must never happen")

    o = Path(out); o.mkdir(parents=True, exist_ok=True)
    (o / "report.json").write_text(json.dumps(R, indent=1, default=float), encoding="utf-8")
    (o / "REPORT.md").write_text(render(R), encoding="utf-8")
    disagreements(M, ms, alphas).to_csv(o / "disagreements.csv", index=False)
    return R


def disagreements(M, ms, alphas) -> pd.DataFrame:
    rows = []
    dec = {a: frozen_decisions(M, ms, a) for a in alphas}
    off = 0
    for m in ms:
        p = M["layer"].prob(m["raw"])
        for i in range(len(m["P"])):
            g = off + i
            ok = {a: (dec[a][g] and m["a"][i] == m["eff"][i] and m["eff"][i] >= 0) for a in alphas}
            wrong = [a for a in alphas if dec[a][g] and m["known"][i] and not ok[a]]
            missed = m["known"][i] and m["eff"][i] >= 0 and not any(dec[a][g] for a in alphas)
            if wrong or missed:
                kind = ("tool cleared, firm disagrees" if wrong else "firm matched, tool referred"
                        + (" (same pair proposed)" if m["a"][i] == m["eff"][i] else " (other or no pair proposed)"))
                rows.append(dict(month=m["month"], pr_row=i, firm_status=m["status"][i], firm_2b_row=int(m["eff"][i]),
                                 tool_2b_row=int(m["a"][i]), confidence=round(float(p[i]) if m["a"][i] >= 0 else 0.0, 5),
                                 kind=kind, **{f"clear_at_{a:g}": bool(dec[a][g]) for a in alphas}))
        off += len(m["P"])
    return pd.DataFrame(rows)


def _pc(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{d}f}%"


def _fcr(r):
    return (f"{r['false_clearances']} / {r['labelled_cleared']:,} = {_pc(r['fcr'], 2)} "
            f"[{_pc(r['fcr_ci95'][0], 2)}, {_pc(r['fcr_ci95'][1], 2)}]")


def render(R) -> str:
    D = R["data"]
    L = ["# Real-data validation report", "",
         f"Shipped model `{R['model']['path']}` (sha256 {R['model']['sha256_16']}), frozen; thresholds certified on "
         f"{R['model']['certified_on']}. Nothing was trained or tuned on these data.", "",
         f"**Data:** {len(D['months'])} months ({', '.join(D['months'])}), {D['entries']:,} purchase-register entries, "
         f"{D['labelled']:,} with the firm's outcome ({', '.join(f'{k} {v:,}' for k, v in D['status_counts'].items())}). "
         f"Invoice numbers masked: {'yes' if True in D['invoice_numbers_masked'] else 'no'}; one key for all months: "
         f"{'yes' if D['same_key'] else 'NO'}.", ""]
    for n in R["notes"]:
        L += [f"> **Note:** {n}", ""]
    L += ["## 1. Frozen shipped model, all months", "",
          "False-clearance rate (FCR) = wrongly cleared / labelled cleared, with the exact 95% interval.", "",
          "| Target | Cleared | Automation | ITC automation | FCR [95% CI] | One-sided 95% upper | Verdict |",
          "|---|---|---|---|---|---|---|"]
    for a, r in R["frozen"].items():
        L.append(f"| {_pc(float(a))} | {r['cleared']:,} / {r['entries']:,} | {_pc(r['automation'])} | "
                 f"{_pc(r['itc_automation'])} | {_fcr(r)} | {_pc(r['fcr_upper95'], 2)} | {r['verdict']} |")
    L += ["", "Per month (automation, FCR):", "", "| Month | " + " | ".join(_pc(float(a)) for a in R["frozen"]) + " |",
          "|---|" + "---|" * len(R["frozen"])]
    for k, mo in enumerate(D["months"]):
        cells = [f"{_pc(r['per_month'][k]['automation'])}, {r['per_month'][k]['false_clearances']}/"
                 f"{r['per_month'][k]['labelled_cleared']}" for r in R["frozen"].values()]
        L.append(f"| {mo} | " + " | ".join(cells) + " |")
    L += ["", "Baselines on the same rows (they clear whatever they match; no target):", "",
          "| Method | Automation | FCR [95% CI] |", "|---|---|---|"]
    for name, r in R["baselines"].items():
        L.append(f"| {name.replace('_', ' ')} | {_pc(r['automation'])} | {_fcr(r)} |")
    T = R["time_split"]
    L += ["", "## 2. Pre-registered time split: re-certify on the earlier months, evaluate on the later ones", ""]
    if T:
        L += [f"Calibration: {', '.join(T['calibration_months'])} ({T['calibration_labelled']:,} labelled rows, "
              f"{T['calibration_proposals']:,} with a proposed match). Evaluation: {', '.join(T['evaluation_months'])}.", "",
              "| Target | Certified? | Threshold | Automation | FCR [95% CI] | Verdict | Frozen threshold, same months |",
              "|---|---|---|---|---|---|---|"]
        for a, r in T["alphas"].items():
            fr = r["frozen_on_same_months"]
            th = "-" if r["threshold"] is None else f"{r['threshold']:.4f}"
            L.append(f"| {_pc(float(a))} | {'yes' if r['certified'] else 'no'} | {th} | "
                     f"{_pc(r['automation'])} | {_fcr(r)} | {r['verdict']} | {_pc(fr['automation'])}, FCR {_pc(fr['fcr'], 2)} |")
    else:
        L.append("Skipped (needs at least two months).")
    L += ["", "## 3. Is the sample big enough?", "",
          "| Target | To certify: error-free clearances (start rule: proposals) | To test: cleared labelled entries | "
          "Calibration proposals here | Evaluation labelled clearances here |", "|---|---|---|---|---|"]
    for a, s in R["sizes"].items():
        ev = T["alphas"][a]["labelled_cleared"] if T else 0
        L.append(f"| {_pc(float(a))} | {s['certify_needs']:,} ({s['start_rule_needs_proposals']:,}) | {s['test_needs']:,} | "
                 f"{T.get('calibration_proposals', 0):,} | {ev:,} |")
    P = R["paper"]
    if P:
        L += ["", "## 4. The paper's synthetic numbers for comparison", "",
              "Means over the paper's synthetic runs (low / medium / high noise). Real data differ in kind, so this is a "
              "sense check, not a test.", "", "| | Paper automation | Paper FCR | Here (frozen) automation | Here FCR |",
              "|---|---|---|---|---|"]
        for a in R["frozen"]:
            p = P.get(a, {})
            if p:
                L.append(f"| ours at {_pc(float(a))} | {' / '.join(_pc(v['automation']) for v in p.values())} | "
                         f"{' / '.join(_pc(v['fcr'], 2) for v in p.values())} | {_pc(R['frozen'][a]['automation'])} | "
                         f"{_pc(R['frozen'][a]['fcr'], 2)} |")
        for b in ("exact_key", "rule_based"):
            if P.get(b):
                L.append(f"| {b.replace('_', ' ')} | {' / '.join(_pc(v['automation']) for v in P[b].values())} | "
                         f"{' / '.join(_pc(v['fcr'], 2) for v in P[b].values())} | {_pc(R['baselines'][b]['automation'])} | "
                         f"{_pc(R['baselines'][b]['fcr'], 2)} |")
    L += ["", "## How to read this", "",
          "- The guarantee is P(FCR <= target) >= 90% for months like the calibration months. Section 2 is the test of it "
          "on this firm's data; section 1 shows how the synthetic certificate transfers without re-certifying.",
          "- 'Inconclusive' is not a failure: zero errors in n clearances only bounds the FCR near 3/n.",
          "- Report every target, whatever the result. disagreements.csv lists the rows to look at with the firm; it is "
          "row-level and must not be published.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder written by anonymise_for_validation.py")
    ap.add_argument("--out", default="validation_report")
    ap.add_argument("--cal-months", type=int, default=None, help="override the pre-registered split (first ceil(n/2))")
    ap.add_argument("--model", default=str(MODEL))
    a = ap.parse_args()
    R = validate(a.data, a.out, a.cal_months, Path(a.model))
    for al, r in R["frozen"].items():
        print(f"frozen, target {float(al):.1%}: automation {r['automation']:.1%}, FCR {_fcr(r)} - {r['verdict']}")
    for al, r in R.get("time_split", {}).get("alphas", {}).items():
        print(f"time split, target {float(al):.1%}: certified {r['certified']}, automation {r['automation']:.1%}, "
              f"FCR {_fcr(r)} - {r['verdict']}")
    print("wrote", Path(a.out) / "REPORT.md")


if __name__ == "__main__":
    main()
