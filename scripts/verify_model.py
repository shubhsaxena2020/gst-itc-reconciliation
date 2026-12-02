"""Check that the exported model loads here and reproduces the e2e kernel's verification metrics.

Regenerates the kernel's verification months (deterministic generator), scores them with models/recon_model.joblib
and compares with models/verify.json. Small: three months, one process.
Usage: python scripts/verify_model.py [--model models/recon_model.joblib] [--tol 1e-6]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gstrecon.experiment as ex  # noqa: E402
from gstrecon.evaluate import metrics  # noqa: E402
from gstrecon.generate import make_cases  # noqa: E402


def verify(model_path: Path, verify_path: Path, tol: float = 1e-6, cross_platform: bool = False) -> dict:
    M = joblib.load(model_path); V = json.loads(verify_path.read_text())
    c = V["cases"]
    te = ex._featurize(make_cases("te", c["n"], c["base"], c["noise"]))
    te_pr = ex._concat_pr(te); te_a, te_raw = ex._assign(te, M["scorer"])
    clr = M["layer"].decide(te_pr, te_a, te_raw); m = metrics(te_pr, te_a, clr)
    got = dict(raw_sum=float(np.round(te_raw, 6).sum()), cleared=int(clr.sum()), automation=m["automation"], fcr=m["fcr"],
               decisions_sha256=hashlib.sha256(clr.astype(np.uint8).tobytes()).hexdigest())
    checks = dict(raw_sum=abs(got["raw_sum"] - V["raw_sum"]) <= tol * max(1.0, abs(V["raw_sum"])),
                  cleared=got["cleared"] == V["cleared"], automation=abs(got["automation"] - V["automation"]) <= 1e-12,
                  fcr=abs(got["fcr"] - V["fcr"]) <= 1e-12, decisions=got["decisions_sha256"] == V["decisions_sha256"])
    checks = {k: bool(v) for k, v in checks.items()}  # numpy bools are not JSON-serialisable
    exact = all(checks.values())
    # The kernel runs on Linux. On Windows, libm differences in the features can move a score across a tree split, so a
    # handful of decisions may flip (checked: on Linux with the same pins the match is exact). Allow <= 0.2% of entries.
    n = len(te_pr)
    close = bool(abs(got["cleared"] - V["cleared"]) <= max(1, int(0.002 * n)) and abs(got["fcr"] - V["fcr"]) <= 0.0005)
    ok = bool(exact or (cross_platform and close))
    return dict(ok=ok, exact=exact, cross_platform_tolerance=(cross_platform and not exact and close), checks=checks,
                got=got, expected={k: V[k] for k in got}, family=M.get("family"), entries=n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/recon_model.joblib")
    ap.add_argument("--verify", default="models/verify.json")
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--cross-platform", action="store_true",
                    help="accept <= 0.2%% flipped decisions (kernel on Linux, check on another OS); exact match still reported")
    a = ap.parse_args()
    r = verify(Path(a.model), Path(a.verify), a.tol, a.cross_platform)
    print(json.dumps(r, indent=1))
    sys.exit(0 if r["ok"] else 1)


if __name__ == "__main__":
    main()
