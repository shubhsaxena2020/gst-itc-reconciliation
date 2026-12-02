#!/usr/bin/env bash
# One-command reproduction check (REPRODUCE.md): the tests, the shipped model, the demo month and the seed registry.
# Exits non-zero on the first failure.
#   bash scripts/reproduce.sh
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe; else PY=.venv/bin/python; fi
if [ -x .venv-model/Scripts/python.exe ]; then PM=.venv-model/Scripts/python.exe; else PM=.venv-model/bin/python; fi
export PYTHONIOENCODING=utf-8
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
step() { echo; echo "== $*"; }

step "1/4 tests (without the slow sweep tests)"
$PY -m pytest tests -q -m "not slow" -p no:cacheprovider
$PM -m pytest tests/test_validation.py tests/test_messy_exports.py -q -p no:cacheprovider  # needs the shipped model, pickled in .venv-model

step "2/4 shipped model reproduces its Kaggle verification set"
$PM scripts/verify_model.py --cross-platform > "$TMP/verify.json"
$PY -c "import json,sys; r=json.load(open(sys.argv[1])); print('verification:', 'exact' if r['exact'] else 'within cross-platform tolerance', r['got']['cleared'], 'cleared'); sys.exit(0 if r['ok'] else 1)" "$TMP/verify.json"

step "3/4 demo month against its answer key"
$PM -m gstrecon.reconcile run --pr demo/purchase_register.csv --b2b demo/gstr2b_B2B.csv --out "$TMP/report.csv" > /dev/null
$PY - "$TMP/report.csv" <<'EOF'
import sys, pandas as pd
r = pd.read_csv(sys.argv[1], encoding="utf-8-sig"); k = pd.read_csv("demo/answer_key.csv").set_index("pr_row")
c = r[r.decision == "CLEAR"]; t = k.gstr2b_row.reindex(c.pr_row).to_numpy()
wrong = int(((c.gstr2b_row.to_numpy() != t) | (t < 0)).sum())
print(f"demo: {len(c)} of {len(r)} cleared, {wrong} wrong")
sys.exit(0 if wrong == 0 and len(c) == 433 else 1)
EOF

step "4/4 no held-out seed range overlaps another study"
$PY scripts/seed_registry.py | tail -1
$PY -c "import sys; sys.path.insert(0, 'scripts'); import seed_registry as R; sys.exit(1 if R.overlaps() else 0)"

echo; echo "REPRODUCTION CHECK PASSED"
