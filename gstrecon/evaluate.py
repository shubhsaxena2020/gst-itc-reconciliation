"""Metrics for clearance decisions."""
from __future__ import annotations

import numpy as np
import pandas as pd


def metrics(pr: pd.DataFrame, assigned: np.ndarray, clear: np.ndarray) -> dict:
    """pr: concatenated PR rows (needs true_2b, kind, itc); assigned: 2B index per row;
    clear: bool per row. A cleared row is correct iff assigned == true_2b."""
    true = pr["true_2b"].to_numpy()
    itc = pr["itc"].abs().to_numpy()
    kinds = pr["kind"].to_numpy()
    clearable = true >= 0                      # may be cleared against true_2b
    genuine = clearable & (kinds != "duplicate")  # recall counts each duplicate group once
    correct = clear & (assigned == true) & clearable
    false = clear & ~correct
    n, n_clear = len(pr), int(clear.sum())
    out = dict(
        n=n, n_genuine=int(genuine.sum()), cleared=n_clear, false_clear=int(false.sum()),
        automation=n_clear / n if n else 0.0,
        fcr=false.sum() / n_clear if n_clear else 0.0,
        recall=correct.sum() / genuine.sum() if genuine.sum() else 0.0,
        itc_total=float(itc.sum()), itc_cleared=float(itc[clear].sum()), itc_false=float(itc[false].sum()),
    )
    # recall over distinct genuine 2B counterparts (a duplicate pair counts once)
    case = pr["case"].to_numpy() if "case" in pr else np.zeros(len(pr))
    got = {(c, t) for c, t in zip(case[correct], true[correct])}
    want = {(c, t) for c, t in zip(case[genuine], true[genuine])}
    out["recall"] = len(got & want) / max(len(want), 1)
    out["value_automation"] = out["itc_cleared"] / out["itc_total"] if out["itc_total"] else 0.0
    out["value_fcr"] = out["itc_false"] / out["itc_cleared"] if out["itc_cleared"] else 0.0
    out["false_by_kind"] = {k: int((false & (kinds == k)).sum()) for k in np.unique(kinds)}
    # a false clearance of a clearable row = cleared against the wrong 2B row
    out["false_wrong_partner"] = int((false & clearable).sum())
    return out
