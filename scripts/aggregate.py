"""Aggregate experiment runs into summary.json, Markdown tables and figures.

python scripts/aggregate.py --runs results/runs --out results
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

NOISES = ["low", "medium", "high"]
MAIN = [("exact_key", "Exact-key match"), ("rule_based", "Rule-based (normalised key, ₹1 tolerance)"),
        ("fuzzy", "Fuzzy matching"), ("fellegi_sunter", "Fellegi–Sunter (EM)"),
        ("ml_argmax", "Learned scorer, p ≥ 0.5"), ("ours_a0.01", "Proposed, α = 1%"),
        ("ours_a0.001", "Proposed, α = 0.1%"), ("ours_value_a0.001", "Proposed, value-aware, α = 0.1%")]
ABL = [("ours_a0.01", "Full pipeline (α = 1%)"), ("abl_no_assignment", "Without one-to-one assignment"),
       ("abl_no_norm_features", "Without normalisation features"),
       ("abl_no_context_features", "Without neighbourhood features"),
       ("ours_value_a0.01", "Value-aware, calibrated"), ("abl_value_no_calibration", "Value-aware, uncalibrated")]
ALPHAS = [0.001, 0.0025, 0.005, 0.01, 0.02, 0.05]


def ms(xs, pct=True, d=2):
    xs = np.array(xs, dtype=float)
    k = 100.0 if pct else 1.0
    return f"{xs.mean() * k:.{d}f} ± {xs.std(ddof=1) * k if len(xs) > 1 else 0:.{d}f}"


def load(runs: Path):
    main, shift = defaultdict(list), []
    for f in sorted(runs.glob("*.json")):
        r = json.loads(f.read_text())
        if f.name.startswith("shift"):
            shift.append(r)
        else:
            main[r["noise"]].append(r)
    return main, shift


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out); (out / "tables").mkdir(parents=True, exist_ok=True)
    fig_dir = Path("figures"); fig_dir.mkdir(exist_ok=True)
    main_runs, shift = load(Path(a.runs))
    S = dict(n_runs={nz: len(main_runs[nz]) for nz in NOISES}, n_shift=len(shift), main={}, guarantee={},
             stages={}, ablation={}, shift={}, calibration={}, dataset={})

    # ---- dataset size per test set
    for nz in NOISES:
        rs = main_runs[nz]
        if not rs:
            continue
        S["dataset"][nz] = dict(test_rows=float(np.mean([r["methods"]["exact_key"]["n"] for r in rs])),
                                genuine=float(np.mean([r["methods"]["exact_key"]["n_genuine"] for r in rs])),
                                train_pairs=float(np.mean([r["n_train_pairs"] for r in rs])))

    # ---- table 1: main comparison
    lines = ["| Method | Noise | Automation (%) | False-clearance rate (%) | Recall of genuine matches (%) | Rupee-weighted FCR (%) |",
             "|---|---|---|---|---|---|"]
    for key, label in MAIN:
        for nz in NOISES:
            rs = [r for r in main_runs[nz] if key in r["methods"]]
            if not rs:
                continue
            g = lambda m: [r["methods"][key][m] for r in rs]  # noqa: E731
            S["main"].setdefault(key, {})[nz] = {m: dict(mean=float(np.mean(g(m))), sd=float(np.std(g(m), ddof=1)) if len(rs) > 1 else 0.0)
                                                 for m in ["automation", "fcr", "recall", "value_fcr", "value_automation", "false_clear", "cleared"]}
            au = np.array(g("automation"))
            S["main"][key][nz]["uncertified_runs"] = int((au == 0).sum())  # runs where nothing could be certified
            S["main"][key][nz]["automation_certified_mean"] = float(au[au > 0].mean()) if (au > 0).any() else 0.0
            lines.append(f"| {label} | {nz} | {ms(g('automation'))} | {ms(g('fcr'), d=3)} | {ms(g('recall'))} | {ms(g('value_fcr'), d=3)} |")
    (out / "tables" / "table_main.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- table 2: guarantee check across seeds
    lines = ["| Target α | Noise | Runs with test FCR > α | Mean test FCR (%) | Mean automation (%) |", "|---|---|---|---|---|"]
    for alpha in ALPHAS:
        for nz in NOISES:
            rs = [r for r in main_runs[nz] if f"ours_a{alpha}" in r["methods"]]
            if not rs:
                continue
            f = np.array([r["methods"][f"ours_a{alpha}"]["fcr"] for r in rs])
            au = np.array([r["methods"][f"ours_a{alpha}"]["automation"] for r in rs])
            S["guarantee"].setdefault(str(alpha), {})[nz] = dict(violations=int((f > alpha).sum()), runs=len(rs),
                                                                 fcr_mean=float(f.mean()), automation_mean=float(au.mean()))
            lines.append(f"| {alpha * 100:g}% | {nz} | {(f > alpha).sum()} / {len(rs)} | {f.mean() * 100:.3f} | {au.mean() * 100:.2f} |")
    (out / "tables" / "table_guarantee.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- table 3: stage contribution
    tiers = ["exact_key", "rule_based", "fuzzy", "learned_only", "unresolved"]
    lines = ["| Noise | Exact key | Rules | Fuzzy | Learned scorer only | Not resolved |", "|---|---|---|---|---|---|"]
    for nz in NOISES:
        rs = main_runs[nz]
        if not rs:
            continue
        shares = {t: [r["stage_contribution"][t] / max(sum(r["stage_contribution"].values()), 1) for r in rs] for t in tiers}
        S["stages"][nz] = {t: float(np.mean(v)) for t, v in shares.items()}
        lines.append(f"| {nz} | " + " | ".join(f"{np.mean(shares[t]) * 100:.1f}" for t in tiers) + " |")
    (out / "tables" / "table_stages.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- table 4: ablations
    lines = ["| Variant | Noise | Automation (%) | FCR (%) | Rupee-weighted FCR (%) |", "|---|---|---|---|---|"]
    for key, label in ABL:
        for nz in ["medium", "high"]:
            rs = [r for r in main_runs[nz] if key in r["methods"]]
            if not rs:
                continue
            g = lambda m: [r["methods"][key][m] for r in rs]  # noqa: E731
            S["ablation"].setdefault(key, {})[nz] = {m: float(np.mean(g(m))) for m in ["automation", "fcr", "value_fcr"]}
            lines.append(f"| {label} | {nz} | {ms(g('automation'))} | {ms(g('fcr'), d=3)} | {ms(g('value_fcr'), d=3)} |")
    (out / "tables" / "table_ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- table 5: shift
    if shift:
        lines = ["| Policy (deployed on high-noise data) | Target α | Runs with FCR > α | Mean FCR (%) | Mean automation (%) |", "|---|---|---|---|---|"]
        for alpha in [0.001, 0.0025, 0.01]:
            for tag, label in [("stale", "Certified on old low-noise data"), ("recert", "Re-certified on recent data")]:
                k = f"{tag}_a{alpha}"
                f = np.array([r["methods"][k]["fcr"] for r in shift]); au = np.array([r["methods"][k]["automation"] for r in shift])
                S["shift"][k] = dict(violations=int((f > alpha).sum()), runs=len(shift), fcr_mean=float(f.mean()), automation_mean=float(au.mean()))
                lines.append(f"| {label} | {alpha * 100:g}% | {(f > alpha).sum()} / {len(shift)} | {f.mean() * 100:.3f} | {au.mean() * 100:.2f} |")
        (out / "tables" / "table_shift.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- calibration quality
    for nz in NOISES:
        rs = [r for r in main_runs[nz] if "calibration" in r]
        if rs:
            S["calibration"][nz] = {k: float(np.mean([r["calibration"][k] for r in rs])) for k in rs[0]["calibration"]}

    # ---- figure: risk-coverage (median curve + 10-90% band of the learned scorer; baselines as points)
    FLOOR = 0.005  # percent; zero error rates are drawn at this floor on the log axis
    grid = np.linspace(20, 90, 141)
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    pct = FuncFormatter(lambda v, _: f"{v:g}%")  # 0.1% rather than 10^-1: read at once by a commerce audience

    def pct_log(axis):
        axis.set_major_locator(LogLocator(base=10, numticks=10)); axis.set_major_formatter(pct)
        axis.set_minor_formatter(NullFormatter())

    def panel(ax, nz, legend=False):
        rs = [r for r in main_runs[nz] if "risk_coverage" in r]
        curves = []
        for r in rs:
            cov = np.array(r["risk_coverage"]["coverage"]) * 100; f = np.array(r["risk_coverage"]["fcr"]) * 100
            curves.append(np.interp(grid, cov, f, left=np.nan, right=np.nan))
        if curves:
            C = np.maximum(np.array(curves), FLOOR)
            ok = ~np.all(np.isnan(C), axis=0)
            med = np.nanmedian(C[:, ok], axis=0)
            lo, hi = np.nanpercentile(C[:, ok], 10, axis=0), np.nanpercentile(C[:, ok], 90, axis=0)
            ax.fill_between(grid[ok], lo, hi, color="#1f77b4", alpha=0.2, lw=0)
            ax.plot(grid[ok], med, color="#1f77b4", lw=2, label="Learned scorer (median, 10–90%)")
        for key, mk, lab in [("exact_key", "s", "Exact key"), ("rule_based", "^", "Rules"), ("fuzzy", "D", "Fuzzy"),
                             ("fellegi_sunter", "v", "Fellegi–Sunter"), ("ours_a0.001", "*", "Proposed, α = 0.1%")]:
            if key in S["main"] and nz in S["main"][key]:
                d = S["main"][key][nz]
                ax.scatter(d["automation"]["mean"] * 100, max(d["fcr"]["mean"] * 100, FLOOR), marker=mk,
                           s=110 if mk == "*" else 50, label=lab, zorder=3, edgecolors="black", linewidths=0.5)
        ax.axhline(1.0, color="grey", ls="--", lw=0.8); ax.axhline(0.1, color="grey", ls=":", lw=0.8)
        ax.set_yscale("log"); ax.set_ylim(FLOOR * 0.8, 15); ax.set_xlim(0, 100); pct_log(ax.yaxis)
        ax.set_title(f"{nz.capitalize()} noise"); ax.set_xlabel("Automation: rows cleared (%)")
        if legend:
            ax.legend(fontsize=9, loc="center left", framealpha=0.9)

    # drawn at 9.5 in and placed at 6.3 in: 10-11 pt text prints at about 6.5-7 pt
    with plt.rc_context({"font.size": 10.5, "axes.titlesize": 11.5, "axes.labelsize": 10.5}):
        fig, axes = plt.subplots(1, 3, figsize=(9.5, 4.0), sharey=True)
        for ax, nz in zip(axes, NOISES):
            panel(ax, nz)
        axes[0].set_ylabel("False-clearance rate (log scale)")
        h, lab = axes[0].get_legend_handles_labels()  # below the panels, so it hides no marker
        fig.legend(h, lab, loc="lower center", ncol=3, fontsize=9.5, frameon=False)
        fig.tight_layout(rect=(0, 0.14, 1, 1)); fig.savefig(fig_dir / "fig_risk_coverage.png", dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.4, 4.6)); panel(ax, "high", legend=True)
    ax.set_ylabel("False-clearance rate (%, log scale)")
    fig.tight_layout(); fig.savefig(fig_dir / "fig_risk_coverage_high.png", dpi=200); plt.close(fig)

    # ---- threshold sensitivity: measured FCR (mean and worst run) and automation against the target alpha
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.1))
    xs = np.array(ALPHAS) * 100
    for nz, c in zip(NOISES, ["#4c72b0", "#dd8452", "#c44e52"]):
        f = np.array([[r["methods"][f"ours_a{a}"]["fcr"] * 100 for r in main_runs[nz]] for a in ALPHAS])
        au = np.array([[r["methods"][f"ours_a{a}"]["automation"] * 100 for r in main_runs[nz]] for a in ALPHAS])
        a1.plot(xs, np.maximum(f.mean(1), 0.003), "o-", color=c, label=f"{nz.capitalize()} (mean)")
        a1.plot(xs, np.maximum(f.max(1), 0.003), "v:", color=c, label=f"{nz.capitalize()} (worst run)")
        a2.plot(xs, au.mean(1), "o-", color=c, label=nz.capitalize())
    a1.plot(xs, xs, "k--", lw=1, label="Target α")
    a1.set_xscale("log"); a1.set_yscale("log"); a1.set_xlabel("Target α"); a1.set_ylabel("Measured FCR on test")
    pct_log(a1.xaxis); pct_log(a1.yaxis)
    a1.legend(fontsize=7.5, ncol=2, loc="upper left")
    a2.set_xscale("log"); a2.set_xlabel("Target α"); a2.set_ylabel("Automation (%)"); a2.set_ylim(70, 90); pct_log(a2.xaxis)
    a2.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "fig_alpha.png", dpi=200); plt.close(fig)

    # ---- figure 2: stage contribution
    if S["stages"]:
        fig, ax = plt.subplots(figsize=(6, 3.4))
        bottom = np.zeros(len(NOISES)); colors = ["#4c72b0", "#55a868", "#c44e52", "#8172b2", "#999999"]
        names = ["Exact key", "Rules", "Fuzzy", "Learned scorer only", "Not resolved"]
        for t, c, n in zip(tiers, colors, names):
            v = np.array([S["stages"].get(nz, {}).get(t, 0) * 100 for nz in NOISES])
            ax.bar([z.capitalize() for z in NOISES], v, bottom=bottom, color=c, label=n); bottom += v
        ax.set_ylabel("Share of genuine matches (%)"); ax.legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
        fig.tight_layout(); fig.savefig(fig_dir / "fig_stages.png", dpi=200); plt.close(fig)

    # ---- figure: external benchmark
    ext = Path("results/external.json")
    if ext.exists():
        E = json.loads(ext.read_text(encoding="utf-8"))["summary"]
        items = [("exact_key", "Exact key"), ("rule_based", "Rules"), ("fuzzy", "Fuzzy"), ("fellegi_sunter", "Fellegi–Sunter"),
                 ("zero_shot_a0.01", "Ours (zero-shot)"), ("in_domain_a0.01", "Ours (retrained)")]
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        vals = [E[k]["automation"] * 100 for k, _ in items]
        cols = ["#9aa5b1"] * 4 + ["#1f77b4", "#0b4f8a"]
        bars = ax.bar([lab for _, lab in items], vals, color=cols)
        for b, (k, _) in zip(bars, items):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{E[k]['fcr'] * 100:.2f}% wrong", ha="center", fontsize=7)
        ax.set_ylabel("Entries auto-cleared (%)"); ax.set_ylim(0, 100); ax.tick_params(axis="x", labelsize=8, rotation=15)
        ax.set_title("Independent benchmark: automation (bars) and false clearance (labels)", fontsize=9)
        fig.tight_layout(); fig.savefig(fig_dir / "fig_external.png", dpi=200); plt.close(fig)

    # ---- tool demo on the external benchmark, checked against its ground truth
    rep, E = Path("results/demo_report_external.csv"), Path("data/external/fuzzy-invoice-reconciliation")
    if rep.exists() and E.exists():
        import pandas as pd
        pr = pd.read_csv(E / "purchase_register.csv"); g = pd.read_csv(E / "gstr2b_filed.csv"); gt = pd.read_csv(E / "ground_truth_matches.csv")
        r = pd.read_csv(rep)
        # exact check by row: the report's pr_row / gstr2b_row point into the input files
        r["pr_id"] = pr.pr_id.to_numpy()[r.pr_row.to_numpy()]
        r["pred_id"] = np.where(r.gstr2b_row >= 0, g.gstr2b_id.to_numpy()[r.gstr2b_row.clip(lower=0).to_numpy()], None)
        mm = r.merge(gt[["pr_id", "gstr2b_id", "match_type"]], on="pr_id", how="left")
        c = mm[mm.decision == "CLEAR"]
        ok = (c.pred_id.astype(str) == c.gstr2b_id.astype(str)) & (c.match_type != "credit_note_agg_n_to_1")
        S["demo"] = dict(n=int(len(r)), matched_rows=int(len(mm)), cleared=int(len(c)), false=int((~ok).sum()),
                         referred_by_type=mm[mm.decision == "REFER"].match_type.value_counts().to_dict())

    # ---- candidate search (blocking): recall of genuine partners and comparisons per entry, 10 fresh cases per level
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gstrecon.features import build
    from gstrecon.generate import make_cases
    # ---- calibration-size sensitivity and within-case dependence (scripts/sensitivity.py)
    sens = [json.loads(f.read_text()) for f in sorted(Path("results/sensitivity").glob("high_s*.json"))]
    if sens:
        S["sensitivity"] = dict(runs=len(sens), sizes={})
        for m in sens[0]["sizes"]:
            S["sensitivity"]["sizes"][m] = {}
            for al in sens[0]["sizes"][m]:
                v = [r["sizes"][m][al] for r in sens]
                S["sensitivity"]["sizes"][m][al] = dict(
                    automation=float(np.mean([x["automation"] for x in v])), fcr=float(np.mean([x["fcr"] for x in v])),
                    certified=int(sum(x["certified"] for x in v)), violations=int(sum(x["fcr"] > float(al) for x in v)),
                    cal_entries=float(np.mean([x["cal_entries"] for x in v])))
        for which in ("dispersion_test", "dispersion_cal"):
            rr = [r[which]["ratio"] for r in sens if r.get(which, {}).get("ratio") is not None]
            S["sensitivity"][which] = dict(mean=float(np.mean(rr)) if rr else None, min=float(min(rr)) if rr else None,
                                           max=float(max(rr)) if rr else None, runs=len(rr))

    # ---- scorer comparison (scripts/scorer_compare.py): does the certificate depend on the scorer?
    scs = [json.loads(f.read_text()) for f in sorted(Path("results/scorer_compare").glob("high_s*.json"))]
    if scs:
        S["scorers"] = dict(runs=len(scs), by={})
        for name in scs[0]["scorers"]:
            S["scorers"]["by"][name] = {}
            for k in scs[0]["scorers"][name]:
                v = [r["scorers"][name][k] for r in scs]
                d = dict(automation=float(np.mean([x["automation"] for x in v])), fcr=float(np.mean([x["fcr"] for x in v])),
                         recall=float(np.mean([x["recall"] for x in v])))
                if k != "argmax_0.5":
                    d.update(certified=int(sum(x["certified"] for x in v)), violations=int(sum(x["fcr"] > float(k) for x in v)))
                S["scorers"]["by"][name][k] = d

    # ---- messier books (scripts/messier.py): genuine-discrepancy rates x1, x2, x3
    mess = [json.loads(f.read_text()) for f in sorted(Path("results/messier").glob("high_s*.json"))]
    if mess:
        S["messier"] = dict(runs=len(mess), scales={})
        for sc in mess[0]["scales"]:
            d = {"discrepancy_share": float(np.mean([r["scales"][sc]["discrepancy_share"] for r in mess]))}
            for k in [k for k in mess[0]["scales"][sc] if k != "discrepancy_share"]:
                v = [r["scales"][sc][k] for r in mess]
                d[k] = dict(automation=float(np.mean([x["automation"] for x in v])), fcr=float(np.mean([x["fcr"] for x in v])))
                if k.startswith("ours_"):
                    d[k].update(certified=int(sum(x["certified"] for x in v)),
                                violations=int(sum(x["fcr"] > float(k.split("_")[1]) for x in v)))
            S["messier"]["scales"][sc] = d

    # ---- hyper-parameter tuning (scripts/tune.py): grouped CV on training cases; test used once
    tun = [json.loads(f.read_text()) for f in sorted(Path("results/tuning").glob("high_s*.json"))]
    if tun:
        from collections import Counter
        T = dict(runs=len(tun), chosen={}, cv={}, test={}, grid_size={f: len(tun[0]["cv"][f]) for f in tun[0]["cv"]})
        for fam in tun[0]["chosen"]:
            T["chosen"][fam] = Counter(json.dumps(r["chosen"][fam], sort_keys=True) for r in tun).most_common()
            dflt = {"hgb": dict(learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0), "lr": dict(C=1.0)}[fam]
            d_ll = [next(c["logloss"] for c in r["cv"][fam] if c["params"] == dflt) for r in tun]
            b_ll = [min(c["logloss"] for c in r["cv"][fam]) for r in tun]
            T["cv"][fam] = dict(default=float(np.mean(d_ll)), default_sd=float(np.std(d_ll, ddof=1)),
                                best=float(np.mean(b_ll)), best_sd=float(np.std(b_ll, ddof=1)))
        for var in tun[0]["test"]:
            T["test"][var] = {}
            for key in tun[0]["test"][var]:
                v = [r["test"][var][key] for r in tun]; alpha = float(key.split("_a")[1])
                au = [x["automation"] for x in v]
                T["test"][var][key] = dict(automation=float(np.mean(au)), automation_sd=float(np.std(au, ddof=1)),
                                           fcr=float(np.mean([x["fcr"] for x in v])),
                                           certified=int(sum(x["certified"] for x in v)),
                                           violations=int(sum(x["fcr"] > alpha for x in v)))
        S["tuning"] = T

    # ---- feature-group ablation (scripts/group_ablation.py)
    gab = [json.loads(f.read_text()) for f in sorted(Path("results/group_ablation").glob("high_s*.json"))]
    if gab:
        S["group_ablation"] = dict(runs=len(gab), variants={})
        for var in gab[0]["variants"]:
            S["group_ablation"]["variants"][var] = {}
            for al in gab[0]["variants"][var]:
                v = [r["variants"][var][al] for r in gab]; au = [x["automation"] for x in v]
                S["group_ablation"]["variants"][var][al] = dict(
                    automation=float(np.mean(au)), automation_sd=float(np.std(au, ddof=1)),
                    fcr=float(np.mean([x["fcr"] for x in v])), certified=int(sum(x["certified"] for x in v)),
                    violations=int(sum(x["fcr"] > float(al) for x in v)))

    # ---- end-to-end candidate comparison (scripts/e2e.py on Kaggle; pulled by scripts/kaggle_e2e.py)
    # only a decision made by the rule fixed in advance (rescore) may reach the paper, slides and summary; the kernel's
    # own log-loss decision (results/e2e) is a provisional record and is ignored here
    e2e = Path("results/e2e_rescore/e2e_summary.json")
    if e2e.exists():
        doc = json.loads(e2e.read_text())
        if doc.get("decision", {}).get("rule") == "cv_certified_automation":
            S["e2e"] = doc
    cf = Path("results/confirm/confirm_summary.json")
    if cf.exists():
        C = json.loads(cf.read_text())
        if not C.get("smoke"):
            d = C["decision"]
            S["confirm"] = dict(seeds=C["seeds"], level=d["level"], p_value=d["p_value"], promote=d["promote"],
                                cv_current=d["table"]["current"]["auto_mean"], cv_lgbm=d["table"]["lgbm"]["auto_mean"],
                                test_current=C["test"]["0.001"]["current"]["automation"],
                                test_lgbm=C["test"]["0.001"]["lgbm"]["automation"], test_p=C["test"]["0.001"]["p_two_sided"])
    # HGB-50 study (pre-registered); 'adopted' when the shipped model is the re-tuned HGB (params differ from HGB_CURRENT)
    hf = Path("results/hgb50/hgb50_summary.json")
    if hf.exists():
        H = json.loads(hf.read_text()); t = H["decision"]["per_arm"]["hgb_tuned"]
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from gstrecon.models import HGB_CURRENT
        th = Path("models/thresholds.json"); thp = json.loads(th.read_text()) if th.exists() else {}
        S["hgb50"] = dict(seeds=H["seeds"], p_value=t["p_value"], level=H["decision"]["alpha"], passed=t["promote"],
                          cv_tuned=t["table"]["hgb_tuned"]["auto_mean"], cv_current=t["table"]["current"]["auto_mean"],
                          test_tuned=H["test"]["0.001"]["hgb_tuned"]["automation"],
                          test_current=H["test"]["0.001"]["current"]["automation"],
                          adopted=bool(thp.get("family", "hgb") == "hgb" and thp.get("params") not in (None, HGB_CURRENT)))
    gh = [json.loads(f.read_text()) for f in sorted(Path("results/gst_hybrid").glob("high_s*.json"))]
    if gh:
        S["gst_hybrid"] = dict(runs=len(gh), rule_fcr=float(np.mean([r["rule"]["fcr"] for r in gh])),
                               rule_automation=float(np.mean([r["rule"]["automation"] for r in gh])),
                               rule_over_0001=int(sum(r["rule"]["fcr"] > 0.001 for r in gh)),
                               hybrid_cert_0001=int(sum(r["hybrid"]["0.001"]["certified"] for r in gh)),
                               model_cert_0001=int(sum(r["model"]["0.001"]["certified"] for r in gh)))
    # fresh held-out test months (item 8 kernel): the kept model on generator seeds never used before
    fe = Path("results/feature_ext/feature_ext_summary.json")
    if fe.exists():
        F = json.loads(fe.read_text())
        if not F.get("smoke") and not F["decision"]["promote"]:  # 'current' arm = the released configuration
            S["fresh_test"] = {t: dict(runs=F["seeds"], certified=F["tests"][t]["0.001"]["current"]["certified"],
                                       automation=F["tests"][t]["0.001"]["automation"]["current"],
                                       fcr=F["tests"][t]["0.001"]["fcr"]["current"]) for t in ("old_test", "fresh_test")}
            S["fresh_test"]["seed_base"] = F["fresh_test_base"]
    # BenchRec: the 30-seed run (28 Nov 2026, Shubh's decision) replaces the 3-seed one when present; same script and split
    br = next((p for p in (Path("results/benchrec30/benchrec_summary.json"), Path("results/benchrec/benchrec_summary.json"))
               if p.exists()), Path("results/benchrec/benchrec_summary.json"))
    if br.exists():
        S["benchrec"] = json.loads(br.read_text())
    em = Path("results/e2e_rescore_messier/e2e_summary.json")
    if em.exists():
        S["e2e_messier"] = json.loads(em.read_text())

    # ---- error analysis: false clearances by discrepancy kind, high noise, summed over runs
    S["false_by_kind"] = {}
    for key in ["exact_key", "rule_based", "fuzzy", "fellegi_sunter", "ours_a0.01", "ours_a0.001"]:
        tot = defaultdict(int); cleared = 0
        for r in main_runs["high"]:
            m = r["methods"][key]; cleared += m["cleared"]
            for k, v in m["false_by_kind"].items():
                tot[k] += v
        S["false_by_kind"][key] = dict(tot, cleared=cleared)

    S["blocking"] = {}
    for k, nz in enumerate(NOISES):
        rows = pairs = b2b = gen = kept = 0
        for c in make_cases("bk", 10, 555_000 + 1000 * k, nz):
            pr, b, f = build(c)
            rows += len(pr); pairs += len(f); b2b += len(b)
            hit = set(zip(f.loc[f.y == 1, "i"], f.loc[f.y == 1, "j"]))
            t = pr["true_2b"].to_numpy()
            gen += int((t >= 0).sum()); kept += sum((i, t[i]) in hit for i in np.where(t >= 0)[0])
        S["blocking"][nz] = dict(cand_per_entry=pairs / rows, b2b_per_case=b2b / 10, genuine=gen, kept=kept)

    (out / "summary.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
    print("runs:", S["n_runs"], "shift:", S["n_shift"])
    for t in ["table_main", "table_guarantee", "table_stages"]:
        print(f"\n## {t}\n" + (out / "tables" / f"{t}.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
