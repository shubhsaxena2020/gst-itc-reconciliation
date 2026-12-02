"""Score demo/report.csv against the answer key (for the live demo)."""
from pathlib import Path

import pandas as pd

d = Path(__file__).resolve().parent
r = pd.read_csv(d / "report.csv"); k = pd.read_csv(d / "answer_key.csv").set_index("pr_row")
c = r[r.decision == "CLEAR"]
truth = k.gstr2b_row.reindex(c.pr_row).to_numpy()
wrong = int(((c.gstr2b_row.to_numpy() != truth) | (truth < 0)).sum())
genuine = int((k.gstr2b_row >= 0).sum())
print(f"\nCleared automatically: {len(c)} of {len(r)} entries ({len(c) / len(r):.0%}); wrongly cleared: {wrong}")
disc = k.index[k.gstr2b_row < 0]
held = int(r.set_index("pr_row").loc[disc, "decision"].eq("REFER").sum())
print(f"Entries with a genuine GSTR-2B match: {genuine}; genuine discrepancies: {len(disc)}, of which sent for review: {held}")
print()
print("Top of the review queue (largest credit at stake first):")
q = r[r.decision == "REFER"].head(5)[["inv_no", "itc", "reason"]].copy()
q["reason"] = q.reason.str.slice(0, 95)
print(q.to_string(index=False))
