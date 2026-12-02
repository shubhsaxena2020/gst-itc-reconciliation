"""How big a register the tool handles: time each stage of `reconcile run` with the shipped model on one synthetic
buyer-month of about 1k, 10k, 50k and 200k purchase-register rows (each with its GSTR-2B), plus peak memory and the
number of candidate pairs. Each size runs in a fresh process so peak memory is per size.

Stages: ingest (read both CSVs), candidates (normalise + blocking), features, scoring, assignment, decision,
report (CSV with reasons) and Excel report.
python scripts/scale_bench.py --sizes 1000 10000 50000 200000 --out results/scale/scale.json   (Kaggle kernel gst-itc-recon-scale)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ROWS_PER_SUPPLIER = 6.5  # generator average (checked: 60 suppliers -> 425 rows, 300 -> 1,912)


def peak_mb() -> float | None:
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(r / 1024 if sys.platform != "darwin" else r / 1024 / 1024, 1)  # Linux reports KB
    except ImportError:  # Windows: optional psutil (current, not peak)
        try:
            import psutil
            return round(psutil.Process().memory_info().peak_wset / 2**20, 1)
        except Exception:
            return None


def one(n: int, seed: int = 11, xlsx: bool = True) -> dict:
    import gstrecon.reconcile as rc
    from gstrecon.features import candidates, pair_features
    from gstrecon.generate import make_case
    from gstrecon.matchers import one_to_one
    from gstrecon.normalize import prepare
    T = {}
    t0 = time.perf_counter()
    case = make_case("sc", seed + n, "high", n_suppliers=max(10, int(round(n / ROWS_PER_SUPPLIER))))
    cols = ["supplier_gstin", "inv_no", "inv_date", "doc_type", "rate", "taxable", "igst", "cgst", "sgst"]
    tmp = Path(tempfile.mkdtemp())
    case.pr[cols].to_csv(tmp / "pr.csv", index=False); case.b2b[cols].to_csv(tmp / "b2b.csv", index=False)
    T["generate_and_write_inputs"] = time.perf_counter() - t0
    M = rc.load_model(rc.MODEL)
    t = time.perf_counter(); pr = rc.read_ledger(str(tmp / "pr.csv")); b2b = rc.read_ledger(str(tmp / "b2b.csv"))
    T["ingest"] = time.perf_counter() - t
    pr["true_2b"] = -1; pr["kind"] = "unknown"; pr["noise"] = ""; pr["counterpart"] = -1
    t = time.perf_counter(); P, B = prepare(pr), prepare(b2b); cand = candidates(P, B); T["candidates"] = time.perf_counter() - t
    t = time.perf_counter(); F = pair_features(P, B, cand); T["features"] = time.perf_counter() - t
    t = time.perf_counter(); sc = M["scorer"].predict(F); T["scoring"] = time.perf_counter() - t
    t = time.perf_counter(); a, raw = one_to_one(F, sc, len(P), len(B)); T["assignment"] = time.perf_counter() - t
    t = time.perf_counter(); layer = M["layer"]; p = np.where(a >= 0, layer.prob(raw), 0.0); clear = layer.decide(P, a, raw)
    T["decision"] = time.perf_counter() - t
    t = time.perf_counter()
    rep = pr[["supplier_gstin", "inv_no", "inv_date", "taxable", "itc"]].copy()
    rep["decision"] = np.where(clear, "CLEAR", "REFER")
    rep["reason"] = rc._reasons(P, B, F, a, p, clear, sc, float(layer.lam))
    rep.to_csv(tmp / "report.csv", index=False)
    T["report_csv"] = time.perf_counter() - t
    if xlsx:
        from gstrecon.xlsx_report import write_report
        t = time.perf_counter()
        top = F[["i", "j"]].assign(s=sc).sort_values("s", ascending=False).drop_duplicates("i")
        best = dict(zip(top["i"].astype(int), top["j"].astype(int)))
        write_report(tmp / "report.xlsx", pr, b2b, a, p, clear, best, float(layer.lam), dict(alpha=M["alpha"]))
        T["report_xlsx"] = time.perf_counter() - t
    stages = [k for k in T if k != "generate_and_write_inputs"]
    return dict(target=n, pr_rows=int(len(P)), b2b_rows=int(len(B)), candidate_pairs=int(len(cand)),
                pairs_per_row=round(len(cand) / max(len(P), 1), 2), cleared=int(clear.sum()),
                seconds={k: round(v, 3) for k, v in T.items()}, total_seconds=round(sum(T[k] for k in stages), 2),
                peak_mb=peak_mb())


def growth(results: list[dict]) -> dict:
    """Slope of log(seconds) on log(rows) per stage (1 = linear, ~1.1 = n log n over this range, 2 = quadratic)."""
    out = {}
    rows = np.array([r["pr_rows"] for r in results], float)
    for k in results[0]["seconds"]:
        if k == "generate_and_write_inputs":
            continue
        s = np.array([max(r["seconds"][k], 1e-4) for r in results])
        if len(rows) >= 2:
            out[k] = round(float(np.polyfit(np.log(rows), np.log(s), 1)[0]), 2)
    pairs = np.array([r["candidate_pairs"] for r in results], float)
    out["candidate_pairs"] = round(float(np.polyfit(np.log(rows), np.log(pairs), 1)[0]), 2)
    mem = [r["peak_mb"] for r in results]
    if all(m is not None for m in mem):
        out["peak_mb"] = round(float(np.polyfit(np.log(rows), np.log(np.array(mem, float)), 1)[0]), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000, 50000, 200000])
    ap.add_argument("--out", default="results/scale/scale.json")
    ap.add_argument("--one", type=int, default=None, help="(internal) run one size and print its JSON")
    ap.add_argument("--no-xlsx", action="store_true")
    a = ap.parse_args()
    if a.one:
        print("RESULT " + json.dumps(one(a.one, xlsx=not a.no_xlsx)), flush=True)
        return
    results = []
    for n in a.sizes:
        cmd = [sys.executable, __file__, "--one", str(n)] + (["--no-xlsx"] if a.no_xlsx else [])
        t = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        line = next((x for x in r.stdout.splitlines() if x.startswith("RESULT ")), None)
        if line is None:
            print(f"size {n} failed (exit {r.returncode}, {time.time() - t:.0f}s): {r.stderr[-2000:]}", flush=True)
            results.append(dict(target=n, failed=True, exit=r.returncode, stderr=r.stderr[-2000:]))
            continue
        res = json.loads(line[7:]); results.append(res)
        print(f"size {n}: {res['pr_rows']} rows, {res['candidate_pairs']} pairs, {res['total_seconds']} s, peak {res['peak_mb']} MB "
              f"| {res['seconds']}", flush=True)
    ok = [r for r in results if not r.get("failed")]
    out = dict(results=results, growth_exponent=growth(ok) if len(ok) >= 2 else {},
               python=sys.version.split()[0], cpu_count=os.cpu_count())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("growth exponents:", out["growth_exponent"], flush=True)


if __name__ == "__main__":
    main()
