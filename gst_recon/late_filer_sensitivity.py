"""Late-filer sensitivity (pre-registered in NOTES.md, 1 Dec 2026). Frozen pipeline, monthly reconciliation batches,
generator option LATE_FILER_SHARE in {0, 0.10, 0.35}, test seeds 1-10. No retraining, no re-thresholding.

    python -m gst_recon.late_filer_sensitivity  -> results/gst_recon/late_filer_sensitivity.json
"""
from __future__ import annotations

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

from . import classify as CL, clean, config as C, evaluate as E, features, gen, model as M, risk as R  # noqa: E402
from . import run_experiments as RX  # noqa: E402

SHARES = [0.0, 0.10, 0.35]
ALPHA = "0.01"


def month_eval(d, m, models, cals, thr) -> dict:
    """One month: books of period m vs GSTR-2B of period m, with truth restricted to the month."""
    bk, gb = d["books"], d["gstr2b"]
    bi = np.flatnonzero(bk["period"].to_numpy() == m); gi = np.flatnonzero(gb["period"].to_numpy() == m)
    if not len(bi):
        return {}
    B, G = clean.prepare(bk.iloc[bi].reset_index(drop=True), gb.iloc[gi].reset_index(drop=True))
    f = features.build(B, G)
    gpos = {r: k for k, r in enumerate(gb["row_id"].to_numpy()[gi])}
    tb_all = d["truth_books"].set_index("row_id")
    truth, tb, became = {}, [], 0
    for k, rid in enumerate(bk["row_id"].to_numpy()[bi]):
        t = tb_all.at[rid, "true_2b_id"]; st = tb_all.at[rid, "true_status"]
        js = [x for x in str(t).split(";") if x and x == x]
        inm = [gpos[x] for x in js if x in gpos]
        if js and len(inm) < len(js):  # the true line(s) reach GSTR-2B in a later month: missing this month
            if st != "duplicate":
                became += 1
            st = "missing_in_2b"; inm = []
        if inm:
            truth[k] = set(inm)
        tb.append(st)
    tb = np.array(tb, dtype=object); is_exc = tb != "ok"
    T = {(i, j) for i, js in truth.items() for j in js}
    out = {}
    for name, clf in models.items():
        raw = clf.predict_proba(f[features.FEATURES].to_numpy(float))[:, 1] if len(f) else np.zeros(0)
        p = cals[name](raw) if len(raw) else raw
        L = M.link(B, G, f, p, 0.5) if len(f) else M.hungarian(np.zeros(0, int), np.zeros(0, int), np.zeros(0), np.zeros(0)).assign(grouped=0)
        pm = dict(zip(zip(f["i"], f["j"]), p)) if len(f) else {}
        L["p_cal"] = [pm.get((i, j), np.nan) for i, j in zip(L["i"], L["j"])]
        sb, _ = CL.classify(B, G, L)
        conf = R.row_confidence(len(B), f["i"].to_numpy() if len(f) else np.zeros(0, int), p, L)
        auto = conf >= thr[name]["thresholds"][ALPHA]["threshold"]
        linked = {}
        for i, j in zip(L["i"], L["j"]):
            linked.setdefault(int(i), set()).add(int(j))
        wrong = np.array([linked.get(i, set()) != truth.get(i, set()) for i in range(len(B))])
        ao = auto & (sb == "ok")
        lk = E.link_metrics(L, T)
        out[name] = dict(n=len(B), auto=int(auto.sum()), auto_ok=int(ao.sum()), fc=int((ao & is_exc).sum()),
                         strict=int((ao & (is_exc | wrong)).sum()), tp=lk["correct"], pred=lk["predicted"], true=lk["true"])
    out["_became_exception"] = became
    return out


def main():
    models, cals, st4 = RX.setup_eval()
    res = dict(shares=SHARES, seeds=C.SEEDS["test"], alpha=ALPHA, by_share={})
    for share in SHARES:
        cfg = dict(LATE_FILER_SHARE=share)
        per_seed = []
        for seed in C.SEEDS["test"]:
            d = gen.generate(seed, cfg); gen.self_test(d, cfg)
            acc = {k: dict(n=0, auto=0, auto_ok=0, fc=0, strict=0, tp=0, pred=0, true=0) for k in models}
            became = 0
            for m in sorted(d["books"]["period"].unique()):
                r = month_eval(d, m, models, cals, st4)
                became += r.pop("_became_exception", 0)
                for k, v in r.items():
                    for x in acc[k]:
                        acc[k][x] += v[x]
            row = dict(seed=seed, became_exception=became)
            for k, a in acc.items():
                prec = a["tp"] / a["pred"] if a["pred"] else 0.0; rec = a["tp"] / a["true"] if a["true"] else 0.0
                row[k] = dict(risk=a["fc"] / a["auto_ok"] if a["auto_ok"] else 0.0,
                              strict=a["strict"] / a["auto_ok"] if a["auto_ok"] else 0.0,
                              coverage=a["auto"] / a["n"], false_clear=a["fc"],
                              link_f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0)
            per_seed.append(row)
            print(share, seed, {k: round(row[k]["risk"] * 100, 3) for k in models}, row["became_exception"], flush=True)
        summ = {}
        for k in models:
            r = np.array([x[k]["risk"] for x in per_seed])
            summ[k] = dict(mean_risk=float(r.mean()), max_risk=float(r.max()), seeds_over=int((r > float(ALPHA)).sum()),
                           mean_strict=float(np.mean([x[k]["strict"] for x in per_seed])),
                           mean_coverage=float(np.mean([x[k]["coverage"] for x in per_seed])),
                           mean_false_clear=float(np.mean([x[k]["false_clear"] for x in per_seed])),
                           mean_link_f1=float(np.mean([x[k]["link_f1"] for x in per_seed])))
        res["by_share"][str(share)] = dict(summary=summ, per_seed=per_seed,
                                           mean_became_exception=float(np.mean([x["became_exception"] for x in per_seed])))
    (RX.OUT / "late_filer_sensitivity.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({s: v["summary"] for s, v in res["by_share"].items()}, indent=1, default=float))


if __name__ == "__main__":
    main()
