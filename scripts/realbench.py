"""Real public matching benchmarks through the paper's pipeline (30 Nov 2026; protocol in NOTES.md "Real-data
benchmarks, FIXED BEFORE THE RESULTS").

The GST tool's features need GSTINs, invoice numbers and tax heads, which no public real data set carries. This script
runs the SAME pipeline on other real record-matching data, with role-generic features in place of the GST ones:
  candidate search (TF-IDF character n-grams, top K per left record)
  -> pair scorer (HGB, tuned per seed by Optuna on the TRAINING split only, grouped CV log-loss, models.suggest("hgb"))
  -> assignment (one-to-one where the data's true mapping is one-to-one, else the best candidate per left record)
  -> Platt calibration on out-of-fold training scores
  -> Learn-then-Test certification (delta 0.1, fixed sequence, start at the zero-error minimum, floor 5%) on the calibration split, with
     the threshold grid from an unlabelled grid split
  -> evaluation once on the test split.
Every left record (the "register entry") gets one decision: CLEAR its proposed partner, or REFER. Splits by left
record per seed: train 40%, grid 10%, calibration 25%, test 25%. Arms:
  per-dataset: one model per data set;
  pooled ("one model"): one model trained on the union of every data set's training split (role-generic features plus
  a domain flag), certified separately on each data set's own calibration split.
Baseline: exact key (normalised title equal and unique on both sides).

Data are downloaded from their sources (not redistributed); licences in LICENCES below and BENCHMARKS.md.

Usage: python scripts/realbench.py --raw <dir with the unzipped data> --out results/realbench [--seeds 0-9] [--dev]
  --dev: development run on seed 99; prints training-CV and calibration-split numbers only, never test numbers.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # multi-threaded HGB under a CPU cap was ~100x slower (30 Nov)
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gstrecon.matchers import one_to_one  # noqa: E402
from gstrecon.models import make_clf, suggest  # noqa: E402
from gstrecon.risk import coverage_grid, ltt_threshold, make_calibrator  # noqa: E402

DELTA = 0.1
ALPHAS = [0.05, 0.02, 0.01, 0.005, 0.001]
K = 10
SPLIT = dict(train=0.40, grid=0.10, cal=0.25, test=0.25)
TRIALS, TUNE_FOLDS, OOF_FOLDS = 12, 3, 5
# First tested threshold (label-free, from the calibration sample size): 1.1x the clearances needed with zero errors (1.0x sits on the boundary: rounding made the first test fail),
# at least 5% coverage. The GST tool's 1.5x / 30% start was tuned on thousands of rows a month; on these small real
# sets it made strict targets untestable by construction (dev seed 99, calibration split only; NOTES, 30 Nov).
START_FACTOR, START_FLOOR = 1.1, 0.05

LICENCES = {
    "abt_buy": ("Leipzig DB group (Koepcke, Thor, Rahm, VLDB 2010)", "CC BY 4.0",
                "https://dbs.uni-leipzig.de/files/datasets/Abt-Buy.zip"),
    "amazon_google": ("Leipzig DB group (Koepcke, Thor, Rahm, VLDB 2010)", "CC BY 4.0",
                      "https://dbs.uni-leipzig.de/files/datasets/Amazon-GoogleProducts.zip"),
    "dblp_acm": ("Leipzig DB group (Koepcke, Thor, Rahm, VLDB 2010)", "CC BY 4.0",
                 "https://dbs.uni-leipzig.de/files/datasets/DBLP-ACM.zip"),
    "dblp_scholar": ("Leipzig DB group (Koepcke, Thor, Rahm, VLDB 2010)", "CC BY 4.0",
                     "https://dbs.uni-leipzig.de/files/datasets/DBLP-Scholar.zip"),
}
LICENCES["musicbrainz"] = ("Leipzig DB group, MusicBrainz 20K (Saeedi et al., ADBIS 2017)", "CC BY 4.0",
                           "https://dbs.uni-leipzig.de/files/datasets/saeedi/musicbrainz-20-A01.csv.dapo")
for _v in ("camera", "monitor", "notebook"):
    LICENCES[f"alaska_{_v}"] = ("Alaska benchmark (Crescenzi et al., 2021), github.com/merialdo/research.alaska", "MIT",
                                f"https://github.com/merialdo/research.alaska/raw/main/{_v}.tar.gz")
LICENCES["febrl4"] = ("FEBRL 4 via the recordlinkage package (de Bruin)", "BSD-3-Clause",
                      "https://github.com/J535D165/recordlinkage")
LICENCES["bpi2019"] = ("van Dongen, BPI Challenge 2019, 4TU.ResearchData, doi:10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1",
                       "CC BY 4.0", "https://data.4tu.nl/articles/_/12715853/1")
LICENCES["opensanctions"] = ("OpenSanctions matcher training pairs (pairs-20251209)", "CC BY-NC 4.0 (non-commercial)",
                             "https://www.opensanctions.org/docs/opensource/pairs/")
OS_MAX_PAIRS = 150_000  # deterministic component sample above this size (label-free)
ROLES_TEXT = ["title", "desc", "cat"]


# ---------------------------------------------------------------- adapters: every data set -> (left, right, truth)
def _read(p):
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(p, encoding=enc, dtype=str, keep_default_na=False)
        except UnicodeDecodeError:
            continue
    raise ValueError(p)


def _price(s):
    v = pd.to_numeric(s.astype(str).str.replace(r"[^0-9.]", "", regex=True).replace("", np.nan), errors="coerce")
    return v.where(v > 0)


def _std(df, idc, title, desc, cat, amount=None, year=None):
    out = pd.DataFrame(dict(id=df[idc].astype(str).str.strip(), title=df[title], desc=df[desc] if desc else "",
                            cat=df[cat] if cat else ""))
    out["amount"] = _price(df[amount]) if amount else np.nan
    out["year"] = pd.to_numeric(df[year], errors="coerce") if year else np.nan
    for c in ROLES_TEXT:
        out[c] = out[c].fillna("").astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    return out.drop_duplicates("id").reset_index(drop=True)


def load(name: str, raw: Path):
    if name == "abt_buy":
        d = raw / "Abt-Buy"
        L = _std(_read(d / "Abt.csv"), "id", "name", "description", None, "price")
        R = _std(_read(d / "Buy.csv"), "id", "name", "description", "manufacturer", "price")
        M = _read(d / "abt_buy_perfectMapping.csv").rename(columns={"idAbt": "l", "idBuy": "r"})
        dom = "product"
    elif name == "amazon_google":
        d = raw / "Amazon-GoogleProducts"
        L = _std(_read(d / "Amazon.csv"), "id", "title", "description", "manufacturer", "price")
        R = _std(_read(d / "GoogleProducts.csv"), "id", "name", "description", "manufacturer", "price")
        M = _read(d / "Amzon_GoogleProducts_perfectMapping.csv").rename(columns={"idAmazon": "l", "idGoogleBase": "r"})
        dom = "product"
    elif name == "dblp_acm":
        d = raw / "DBLP-ACM"
        L = _std(_read(d / "DBLP2.csv"), "id", "title", "authors", "venue", year="year")
        R = _std(_read(d / "ACM.csv"), "id", "title", "authors", "venue", year="year")
        M = _read(d / "DBLP-ACM_perfectMapping.csv").rename(columns={"idDBLP": "l", "idACM": "r"})
        dom = "biblio"
    elif name == "dblp_scholar":
        d = raw / "DBLP-Scholar"
        L = _std(_read(d / "DBLP1.csv"), "id", "title", "authors", "venue", year="year")
        R = _std(_read(d / "Scholar.csv"), "id", "title", "authors", "venue", year="year")
        M = _read(d / "DBLP-Scholar_perfectMapping.csv").rename(columns={"idDBLP": "l", "idScholar": "r"})
        dom = "biblio"
    elif name == "musicbrainz":  # Leipzig MusicBrainz 20K: source 1 vs source 2, same cluster id = match
        T = pd.read_csv(raw / "MusicBrainz" / "musicbrainz-20-A01.csv.dapo", dtype=str, keep_default_na=False)
        T = T.assign(len_s=T["length"].map(_mb_seconds), yr=T["year"].map(_mb_year), desc=T["artist"] + " " + T["album"])
        A, Bq = T[T.SourceID == "1"], T[T.SourceID == "2"]
        L = _std(A, "TID", "title", "desc", "language", "len_s", "yr")
        R = _std(Bq, "TID", "title", "desc", "language", "len_s", "yr")
        m = A[["TID", "CID"]].merge(Bq[["TID", "CID"]], on="CID", suffixes=("_l", "_r"))
        M = pd.DataFrame(dict(l=m.TID_l, r=m.TID_r)); dom = "music"
    elif name.startswith("alaska_"):  # Alaska vertical: the largest labelled source vs the other labelled sources
        v = name.split("_", 1)[1]; d = raw / "Alaska" / v
        gt = pd.read_csv(d / f"{v}_ground_truths" / f"{v}_entity_resolution_gt.csv", dtype=str)
        rows = []
        for sid in gt.spec_id.unique():
            src, num = sid.split("//", 1)
            f = d / f"{v}_specs" / src / f"{num}.json"
            if not f.exists():
                continue
            j = json.loads(f.read_text(encoding="utf-8", errors="ignore"))
            title = str(j.get("<page title>", ""))
            other = " ".join(str(x) for k, x in sorted(j.items()) if k != "<page title>")[:600]
            brand = str(j.get("brand", j.get("manufacturer", "")))
            price = str(j.get("price", ""))
            rows.append(dict(id=sid, src=src, title=title, desc=other, cat=brand, price=price))
        Sp = pd.DataFrame(rows)
        big = Sp.src.value_counts().index[0]
        L = _std(Sp[Sp.src == big], "id", "title", "desc", "cat", "price")
        R = _std(Sp[Sp.src != big], "id", "title", "desc", "cat", "price")
        e = gt.assign(src=gt.spec_id.str.split("//").str[0])
        m = e[e.src == big].merge(e[e.src != big], on="entity_id", suffixes=("_l", "_r"))
        M = pd.DataFrame(dict(l=m.spec_id_l, r=m.spec_id_r)); dom = "product"
    elif name == "febrl4":  # FEBRL 4 (synthetic people), shipped with the recordlinkage package (BSD-3)
        from recordlinkage.datasets import load_febrl4
        a, b, links = load_febrl4(return_links=True)
        def prep(df):
            df = df.reset_index().fillna("")
            return df.assign(name=df.given_name + " " + df.surname,
                             addr=(df.street_number + " " + df.address_1 + " " + df.address_2 + " " + df.suburb + " "
                                   + df.postcode + " " + df.soc_sec_id), yr=df.date_of_birth.str[:4])
        a, b = prep(a), prep(b)
        L = _std(a, "rec_id", "name", "addr", "state", year="yr"); R = _std(b, "rec_id", "name", "addr", "state", year="yr")
        M = pd.DataFrame([(x, y) for x, y in links], columns=["l", "r"]); dom = "person"
    else:
        raise KeyError(name)
    M = M.assign(l=M.l.astype(str).str.strip(), r=M.r.astype(str).str.strip()).drop_duplicates()
    M = M[M.l.isin(set(L.id)) & M.r.isin(set(R.id))]
    li = {v: k for k, v in enumerate(L.id)}; ri = {v: k for k, v in enumerate(R.id)}
    truth = {}
    for l, r in zip(M.l, M.r):
        truth.setdefault(li[l], set()).add(ri[r])
    one2one = M.l.is_unique and M.r.is_unique
    return dict(name=name, L=L, R=R, truth=truth, one2one=bool(one2one), domain=dom)


def _mb_seconds(x: str) -> str:
    """MusicBrainz track length in seconds from '219', '3:39', '1m 58sec', '04:12' or milliseconds."""
    x = str(x).strip().lower()
    m = re.match(r"^(\d+)m\s*(\d+)", x)
    if m:
        return str(int(m.group(1)) * 60 + int(m.group(2)))
    m = re.match(r"^(\d+):(\d+)", x)
    if m:
        return str(int(m.group(1)) * 60 + int(m.group(2)))
    m = re.match(r"^(\d+)", x)
    if m:
        v = int(m.group(1))
        return str(v // 1000 if v > 10000 else v)
    return ""


def _mb_year(x: str) -> str:
    m = re.match(r"^(\d{2,4})", str(x).strip())
    if not m:
        return ""
    v = int(m.group(1))
    return str(v if v >= 1000 else (1900 + v if v >= 30 else 2000 + v))


# ---------------------------------------------------------------- candidates and features (label-free)
_CODE = re.compile(r"\b(?=[a-z0-9-]*\d)(?=[a-z0-9-]*[a-z])[a-z0-9-]{3,}\b|\b\d{4,}\b")


def _codes(s: str) -> set:
    return {c.replace("-", "") for c in _CODE.findall(s)}


def candidates(D, k=K):
    """Top-k right records per left record by TF-IDF character n-gram cosine on title + cat (labels unused)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    lt = (D["L"].title + " " + D["L"].cat).str.strip(); rt = (D["R"].title + " " + D["R"].cat).str.strip()
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True).fit(pd.concat([lt, rt]))
    A, B = vec.transform(lt), vec.transform(rt)
    rows = []
    for s in range(0, A.shape[0], 500):
        S = (A[s:s + 500] @ B.T).toarray()
        top = np.argsort(-S, axis=1)[:, :k]
        for ii in range(S.shape[0]):
            for rank, j in enumerate(top[ii]):
                rows.append((s + ii, int(j), float(S[ii, j]), rank))
    C = pd.DataFrame(rows, columns=["li", "rj", "sim", "rank"])
    best = C.groupby("li").sim.transform("max")
    second = C.groupby("li").sim.transform(lambda x: np.sort(x.to_numpy())[-2] if len(x) > 1 else 0.0)
    C["gap"] = np.where(C.sim == best, C.sim - second, C.sim - best)
    C["n_close"] = C.groupby("li").sim.transform(lambda x: (x >= x.max() - 0.05).sum())
    C["rrank"] = C.groupby("rj").sim.rank(ascending=False, method="first") - 1  # rank of l among lefts proposing r
    C["r_deg"] = C.groupby("rj").li.transform("size")
    return C


def features(D, C) -> pd.DataFrame:
    from rapidfuzz import fuzz
    L, R = D["L"], D["R"]
    F = pd.DataFrame(index=C.index)
    for c in ["sim", "rank", "gap", "n_close", "rrank", "r_deg"]:
        F[c] = C[c].to_numpy()
    lv = {c: L[c].to_numpy()[C.li.to_numpy()] for c in ROLES_TEXT}; rv = {c: R[c].to_numpy()[C.rj.to_numpy()] for c in ROLES_TEXT}
    for c in ROLES_TEXT:
        a, b = lv[c], rv[c]
        both = np.array([bool(x) and bool(y) for x, y in zip(a, b)])
        F[f"{c}_both"] = both.astype(float)
        F[f"{c}_ratio"] = np.where(both, [fuzz.ratio(x, y) / 100 for x, y in zip(a, b)], np.nan)
        F[f"{c}_tset"] = np.where(both, [fuzz.token_set_ratio(x, y) / 100 for x, y in zip(a, b)], np.nan)
        F[f"{c}_partial"] = np.where(both, [fuzz.partial_ratio(x, y) / 100 if len(x) < 400 and len(y) < 400 else np.nan
                                            for x, y in zip(a, b)], np.nan)
        F[f"{c}_jacc"] = np.where(both, [len(set(x.split()) & set(y.split())) / max(len(set(x.split()) | set(y.split())), 1)
                                         for x, y in zip(a, b)], np.nan)
        F[f"{c}_eq"] = np.where(both, (a == b).astype(float), np.nan)
    lc = [_codes(t + " " + d) for t, d in zip(lv["title"], lv["desc"])]
    rc = [_codes(t + " " + d) for t, d in zip(rv["title"], rv["desc"])]
    F["code_shared"] = [len(x & y) for x, y in zip(lc, rc)]
    F["code_jacc"] = [len(x & y) / len(x | y) if x | y else np.nan for x, y in zip(lc, rc)]
    lt = [_codes(t) for t in lv["title"]]; rt = [_codes(t) for t in rv["title"]]
    F["title_code_eq"] = [float(bool(x & y)) if x and y else np.nan for x, y in zip(lt, rt)]
    la, ra = L.amount.to_numpy()[C.li.to_numpy()], R.amount.to_numpy()[C.rj.to_numpy()]
    F["amt_reldiff"] = np.abs(la - ra) / np.maximum(np.maximum(la, ra), 1e-9)
    F["amt_logdiff"] = np.log1p(np.abs(la - ra))
    ly, ry = L.year.to_numpy()[C.li.to_numpy()], R.year.to_numpy()[C.rj.to_numpy()]
    F["year_diff"] = np.abs(ly - ry)
    F["len_ratio"] = [min(len(x), len(y)) / max(len(x), len(y), 1) for x, y in zip(lv["title"], rv["title"])]
    F["domain_product"] = float(D["domain"] == "product")
    for c in F.columns:  # a field this data set does not have (price, year): constant, not all-missing (HGB binning)
        if F[c].isna().all():
            F[c] = -1.0
    return F


# ---------------------------------------------------------------- pipeline
def split(n, seed):
    p = np.random.default_rng(seed).permutation(n); cut = np.cumsum([int(round(n * SPLIT[k])) for k in SPLIT])
    return dict(zip(SPLIT, np.split(p, cut[:-1])))


def _y(D, C):
    return np.array([j in D["truth"].get(i, ()) for i, j in zip(C.li, C.rj)], dtype=int)


def assign(D, C, score, rows):
    """Proposed partner per left record in `rows` (-1 if none) and its score."""
    pos = {r: k for k, r in enumerate(rows)}
    m = C.li.isin(pos).to_numpy()
    sub = C[m]
    if D["one2one"]:
        f = pd.DataFrame(dict(i=sub.li.map(pos).to_numpy(), j=sub.rj.to_numpy()))
        a, s = one_to_one(f, score[m], len(rows), len(D["R"]))
    else:
        a = np.full(len(rows), -1); s = np.zeros(len(rows))
        g = pd.DataFrame(dict(i=sub.li.map(pos).to_numpy(), j=sub.rj.to_numpy(), s=score[m]))
        g = g.sort_values("s", ascending=False).drop_duplicates("i")
        a[g.i.to_numpy()] = g.j.to_numpy(); s[g.i.to_numpy()] = g.s.to_numpy()
    return a, s


def correct(D, rows, a):
    return np.array([j >= 0 and j in D["truth"].get(i, ()) for i, j in zip(rows, a)])


def tune(X, y, groups, seed):
    import optuna
    from sklearn.metrics import log_loss
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    ug = np.unique(groups); rng = np.random.default_rng(seed); rng.shuffle(ug)
    folds = np.array_split(ug, TUNE_FOLDS)

    def obj(t):
        p = suggest("hgb", t); ll = []
        for fo in folds:
            te = np.isin(groups, fo)
            clf = make_clf("hgb", p, seed).fit(X[~te], y[~te])
            ll.append(log_loss(y[te], np.clip(clf.predict_proba(X[te])[:, 1], 1e-7, 1 - 1e-7), labels=[0, 1]))
        return float(np.mean(ll))
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    st.optimize(obj, n_trials=TRIALS)
    return suggest("hgb", optuna.trial.FixedTrial(st.best_params)), float(st.best_value)


def certify(conf_cal, wrong_cal, conf_grid, alpha):
    keep = np.isfinite(conf_cal)
    need = np.log(DELTA) / np.log(1 - alpha)
    start = float(min(max(START_FLOOR, START_FACTOR * need / max(int(keep.sum()), 1)), 1.0))
    grid = coverage_grid(conf_grid, start=start)
    return ltt_threshold(conf_cal[keep], wrong_cal[keep].astype(int), alpha, DELTA, grid)


def split_groups(groups, seed):
    """Like split(), but whole groups go to one split (shares by row count)."""
    ug, inv = np.unique(groups, return_inverse=True)
    order = np.random.default_rng(seed).permutation(len(ug)); size = np.bincount(inv)[order]
    cum = np.cumsum(size) / size.sum(); edges = np.cumsum([SPLIT[k] for k in SPLIT])
    which = np.searchsorted(edges, cum - 1e-12)  # group's split by where its rows fall
    gsplit = np.empty(len(ug), int); gsplit[order] = np.minimum(which, len(SPLIT) - 1)
    return {k: np.flatnonzero(gsplit[inv] == t) for t, k in enumerate(SPLIT)}


def split_clusters(lcl, rcl, seed):
    """Each cluster to one split with the SPLIT probabilities; a pair belongs to a split only if both its clusters do."""
    u, inv = np.unique(np.concatenate([lcl, rcl]), return_inverse=True)
    rng = np.random.default_rng(seed); w = np.array(list(SPLIT.values()))
    cs = rng.choice(len(SPLIT), size=len(u), p=w / w.sum())
    a, b = cs[inv[:len(lcl)]], cs[inv[len(lcl):]]
    return {k: np.flatnonzero((a == t) & (b == t)) for t, k in enumerate(SPLIT)}


def prepare(D, seed):
    C = D["C"]
    if "clusters" in D:
        S = split_clusters(*D["clusters"], seed)
    else:
        S = split_groups(D["groups"], seed) if "groups" in D else split(len(D["L"]), seed)
    part = {k: C.li.isin(set(v)).to_numpy() for k, v in S.items()}
    return S, part


def oof_scores(X, y, groups, params, seed):
    out = np.zeros(len(y)); ug = np.unique(groups)
    rng = np.random.default_rng(seed + 1); rng.shuffle(ug)
    for fo in np.array_split(ug, OOF_FOLDS):
        te = np.isin(groups, fo)
        out[te] = make_clf("hgb", params, seed).fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    return out


def evaluate(D, S, part, score_all, oof_tr, dev=False) -> dict:
    """score_all: full-model score for every candidate pair (train part ignored); oof_tr: OOF score for train pairs."""
    C = D["C"]
    sc = score_all.copy(); sc[part["train"]] = oof_tr
    res = {}
    A = {k: assign(D, C, sc, S[k]) for k in S}
    ok_tr = A["train"][0] >= 0
    cal = make_calibrator("platt").fit(A["train"][1][ok_tr], correct(D, S["train"], A["train"][0])[ok_tr])
    conf = {k: np.where(A[k][0] >= 0, cal(A[k][1]), -np.inf) for k in S}
    wrong_cal = ~correct(D, S["cal"], A["cal"][0])
    for al in ALPHAS:
        lam = certify(conf["cal"], wrong_cal, conf["grid"], al)
        r = dict(certified=bool(np.isfinite(lam)), threshold=float(lam))
        keys = ["cal"] if dev else ["cal", "test"]
        for k in keys:
            rows = S[k]; clear = conf[k] >= lam; ok = correct(D, rows, A[k][0])
            has = np.array([i in D["truth"] for i in rows])
            r[k] = dict(n=len(rows), cleared=int(clear.sum()), automation=float(clear.mean()),
                        false_clear=int((clear & ~ok).sum()),
                        fcr=float((clear & ~ok).sum() / clear.sum()) if clear.sum() else 0.0,
                        recall=float((clear & ok).sum() / max(has.sum(), 1)))
        res[str(al)] = r
    if not dev:
        rows = S["test"]; ok = correct(D, rows, A["test"][0]); has = np.array([i in D["truth"] for i in rows])
        inblock = np.array([bool(D["truth"].get(i, set()) & D["cand_sets"].get(i, set())) for i in rows])
        res["ceiling"] = dict(matchable=int(has.sum()), blocking_recall=float(inblock[has].mean()) if has.any() else None,
                              top1_on_matchable=float(ok[has].mean()) if has.any() else None,
                              unmatched_share=float(1 - has.mean()))
        ea = D["exact"][rows]; clear = ea >= 0
        wrong = clear & ~correct(D, rows, ea)
        res["exact_key"] = dict(automation=float(clear.mean()), false_clear=int(wrong.sum()),
                                fcr=float(wrong.sum() / clear.sum()) if clear.sum() else 0.0)
    return res


def exact_title(D):
    """Exact-key baseline: normalised title equal and unique on both sides -> that right record, else -1."""
    lt, rt = D["L"].title, D["R"].title
    rcount = rt.value_counts(); lcount = lt.value_counts(); ridx = {t: j for j, t in enumerate(rt)}
    return np.array([ridx[t] if t and rcount.get(t, 0) == 1 and lcount.get(t, 0) == 1 else -1 for t in lt])


# ---------------------------------------------------------------- BPI Challenge 2019: invoice receipt -> PO line
BPI_WINDOW = ("2018-04-01", "2018-10-01")  # invoices recorded in this window
BPI_LINES_FROM = "2018-02-01"  # PO lines created from this date to the window end (older lines: invoice unmatched)


def load_bpi(raw: Path):
    """Left: 'Record Invoice Receipt' events (vendor, company, amount, time, vendor's invoice date) of vendors whose id
    hash falls in a fixed 10% sample (label-free selection). Right: those vendors' PO lines created before the window
    ends. The true PO line of an invoice is its case; an invoice whose line was created outside the right table has
    no counterpart (as in a real monthly reconciliation). The invoice side carries no PO-line attribute."""
    import zlib
    d = raw / "BPI2019"
    it = pd.read_csv(d / "bpi_items.csv", dtype=str); iv = pd.read_csv(d / "bpi_invoices.csv", dtype=str)
    keepv = {v for v in it.vendor.dropna().unique() if zlib.crc32(v.encode()) % 10 == 0}
    it = it[it.vendor.isin(keepv)].copy(); iv = iv[iv.vendor.isin(keepv)].copy()
    for df, c in ((it, "created"), (iv, "time"), (iv, "vendor_invoice_time")):
        df[c] = pd.to_datetime(df[c], errors="coerce", utc=True)
    it["amount"] = pd.to_numeric(it.amount, errors="coerce"); iv["amount"] = pd.to_numeric(iv.amount, errors="coerce")
    ep = pd.Timestamp("1970-01-01", tz="UTC")
    it["created_s"] = (it.created - ep).dt.total_seconds(); iv["t_s"] = (iv.time - ep).dt.total_seconds()
    iv["vit_s"] = (iv.vendor_invoice_time - ep).dt.total_seconds()
    lo, hi = (pd.Timestamp(x, tz="UTC") for x in BPI_WINDOW)
    R = it[(it.created >= pd.Timestamp(BPI_LINES_FROM, tz="UTC")) & (it.created < hi)].reset_index(drop=True)
    L = iv[(iv.time >= lo) & (iv.time < hi)].reset_index(drop=True)
    ri = {c: j for j, c in enumerate(R.case)}
    truth = {i: {ri[c]} for i, c in enumerate(L.case) if c in ri}
    D = dict(name="bpi2019", L=L.drop(columns=["case"]), R=R.drop(columns=["n_events"]), truth=truth, one2one=False,
             domain="p2p")
    D["C"] = bpi_candidates(D); D["X"] = bpi_features(D, D["C"])
    # exact key: same vendor, equal amount (cents), unique on both sides within the vendor, line created before
    la = (L.amount * 100).round(); ra = (R.amount * 100).round()
    lk = L.vendor + "|" + la.astype(str); rk = R.vendor + "|" + ra.astype(str)
    rc, lc = rk.value_counts(), lk.value_counts(); rmap = {k: j for j, k in enumerate(rk)}
    D["exact"] = np.array([rmap[k] if rc.get(k, 0) == 1 and lc.get(k, 0) == 1 and R.created_s.iloc[rmap[k]] <= L.t_s.iloc[i]
                           else -1 for i, k in enumerate(lk)])
    return D


def bpi_candidates(D, k=K):
    """Per invoice: the vendor's PO lines created no later than the invoice, top k by |log amount ratio| (ties: most
    recent first). Labels unused."""
    L, R = D["L"], D["R"]; rows = []
    rt = R.created_s.to_numpy(float); lt = L.t_s.to_numpy(float)
    ra = np.log(np.clip(R.amount.fillna(0).to_numpy(), 0.01, None)); la = np.log(np.clip(L.amount.fillna(0).to_numpy(), 0.01, None))
    rby = R.groupby("vendor").indices
    for v, li in L.groupby("vendor").indices.items():
        rj = rby.get(v)
        if rj is None:
            continue
        for s0 in range(0, len(li), 2000):
            lb = li[s0:s0 + 2000]
            key = np.abs(la[lb][:, None] - ra[rj][None, :]) + 1e-9 * (lt[lb][:, None] - rt[rj][None, :])
            key[rt[rj][None, :] > lt[lb][:, None] + 86400] = np.inf
            kk = min(k, len(rj))
            top = np.argpartition(key, kk - 1, axis=1)[:, :kk]
            for a, i in enumerate(lb):
                t = top[a][np.argsort(key[a, top[a]])]
                for rank, j in enumerate(t):
                    if np.isfinite(key[a, j]):
                        rows.append((int(i), int(rj[j]), float(-key[a, j]), rank))
    C = pd.DataFrame(rows, columns=["li", "rj", "sim", "rank"])
    best = C.groupby("li").sim.transform("max")
    second = C.groupby("li").sim.transform(lambda x: np.sort(x.to_numpy())[-2] if len(x) > 1 else -50.0)
    C["gap"] = np.where(C.sim == best, C.sim - second, C.sim - best)
    C["n_close"] = C.groupby("li").sim.transform(lambda x: (x >= x.max() - 0.01).sum())
    C["rrank"] = C.groupby("rj").sim.rank(ascending=False, method="first") - 1
    C["r_deg"] = C.groupby("rj").li.transform("size")
    return C


def bpi_features(D, C) -> pd.DataFrame:
    L, R = D["L"], D["R"]; li, rj = C.li.to_numpy(), C.rj.to_numpy()
    F = pd.DataFrame(index=C.index)
    for c in ["sim", "rank", "gap", "n_close", "rrank", "r_deg"]:
        F[c] = C[c].to_numpy()
    la, ra = L.amount.to_numpy()[li], R.amount.to_numpy()[rj]
    ratio = ra / np.where(np.abs(la) > 0.005, la, np.nan)
    F["amt_eq"] = (np.abs(la - ra) < 0.01).astype(float)
    F["amt_reldiff"] = np.abs(la - ra) / np.maximum(np.maximum(np.abs(la), np.abs(ra)), 1e-9)
    F["amt_logdiff"] = np.log1p(np.abs(la - ra))
    F["line_over_invoice"] = ratio
    F["ratio_near_int"] = np.abs(ratio - np.round(ratio))
    F["log_inv_amount"] = np.log1p(np.abs(la))
    F["days_since_line"] = (L.t_s.to_numpy(float)[li] - R.created_s.to_numpy(float)[rj]) / 86400
    F["vendor_inv_days_since_line"] = (L.vit_s.to_numpy(float)[li] - R.created_s.to_numpy(float)[rj]) / 86400
    F["company_eq"] = (L.company.to_numpy()[li] == R.company.to_numpy()[rj]).astype(float)
    cents = (R.amount * 100).round()
    same = R.assign(c=cents).groupby(["vendor", "c"]).case.transform("size").to_numpy()
    F["line_amount_dupes"] = same[rj]
    F["vendor_lines"] = np.log1p(R.groupby("vendor").case.transform("size").to_numpy()[rj])
    F["vendor_invoices"] = np.log1p(L.groupby("vendor").time.transform("size").to_numpy()[li])
    for c in ["goods_receipt", "gr_based_iv"]:
        F[c] = (R[c].astype(str).str.lower() == "true").to_numpy()[rj].astype(float)
    for c in ["item_category", "doc_type", "item_type"]:
        F[c] = pd.Categorical(R[c]).codes[rj].astype(float)
    for c in F.columns:
        if F[c].isna().all():
            F[c] = -1.0
    return F


# ---------------------------------------------------------------- OpenSanctions: judged organisation pairs
def _alnum(v):
    return re.sub(r"[^0-9a-z]", "", v.lower())


def load_os(raw: Path):
    """Each judged pair (both sides organisations) is one decision: CLEAR = 'same organisation'. Clusters are built from
    POSITIVE judgements only (the whole pair graph is one giant component, linked by negatives). Splits follow
    OpenSanctions' advice: each cluster goes wholly to one split, and a pair is used only when both its clusters fall
    in the same split (pairs that straddle two splits are dropped for that seed)."""
    import zlib
    from rapidfuzz import fuzz
    P = pd.read_csv(raw / "OpenSanctions" / "os_pairs.csv", dtype=str, keep_default_na=False)
    parent = {}
    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a, b, j in zip(P.l_id, P.r_id, P.judgement):
        find(a); find(b)
        if j == "positive":
            ra, rb_ = find(a), find(b)
            if ra != rb_:
                parent[ra] = rb_
    lcl = np.array([find(a) for a in P.l_id]); rcl = np.array([find(b) for b in P.r_id])
    if len(P) > OS_MAX_PAIRS:  # keep pairs whose LEFT cluster hashes into the sample (label-free)
        h = np.array([zlib.crc32(c.encode()) % 1000 for c in lcl]); keep = h < int(1000 * OS_MAX_PAIRS / len(P))
        P, lcl, rcl = P[keep].reset_index(drop=True), lcl[keep], rcl[keep]
    n = len(P)
    L = P[[c for c in P.columns if c.startswith("l_")]].rename(columns=lambda c: c[2:])
    R = P[[c for c in P.columns if c.startswith("r_")]].rename(columns=lambda c: c[2:])
    truth = {i: {i} for i in np.flatnonzero(P.judgement.to_numpy() == "positive")}
    C = pd.DataFrame(dict(li=np.arange(n), rj=np.arange(n), rank=0, gap=0.0, n_close=1, rrank=0, r_deg=1))
    F = pd.DataFrame(index=C.index)
    names = lambda df: [[x.lower() for x in (a + "|" + b).split("|") if x][:8] for a, b in zip(df.name, df.alias)]  # noqa: E731
    ln, rn = names(L), names(R)
    best = lambda f: [max((f(x, y) for x in a for y in b), default=np.nan) / 100 for a, b in zip(ln, rn)]  # noqa: E731
    F["name_tset"] = best(fuzz.token_set_ratio); F["name_ratio"] = best(fuzz.ratio)
    F["name_exact"] = [float(bool(set(a) & set(b))) for a, b in zip(ln, rn)]
    C["sim"] = F["name_tset"].fillna(0).to_numpy()
    for c in ["sim", "rank", "gap", "n_close", "rrank", "r_deg"]:
        F[c] = C[c].to_numpy(float)
    sp = lambda v: [x for x in v.split("|") if x]  # noqa: E731
    li, ri = [set(sp(v)) for v in L.ids], [set(sp(v)) for v in R.ids]
    lv = [{_alnum(x.split(":", 1)[1]) for x in a} - {""} for a in li]; rv = [{_alnum(x.split(":", 1)[1]) for x in b} - {""} for b in ri]
    lt = [{x.split(":", 1)[0] for x in a} for a in li]; rt = [{x.split(":", 1)[0] for x in b} for b in ri]
    F["id_shared"] = [len(a & b) for a, b in zip(lv, rv)]
    F["id_both"] = [float(bool(a) and bool(b)) for a, b in zip(lv, rv)]
    F["id_conflict"] = [float(bool(t1 & t2) and not (a & b)) for a, b, t1, t2 in zip(lv, rv, lt, rt)]  # same id type, no shared value
    lc, rc = [set(sp(v)) for v in L.country], [set(sp(v)) for v in R.country]
    F["country_shared"] = [float(bool(a & b)) if a and b else np.nan for a, b in zip(lc, rc)]
    F["country_conflict"] = [float(bool(a) and bool(b) and not (a & b)) for a, b in zip(lc, rc)]
    ld, rd = [set(sp(v)) for v in L.inc_date], [set(sp(v)) for v in R.inc_date]
    F["date_eq"] = [float(bool(a & b)) if a and b else np.nan for a, b in zip(ld, rd)]
    F["year_eq"] = [float(bool({x[:4] for x in a} & {x[:4] for x in b})) if a and b else np.nan for a, b in zip(ld, rd)]
    F["addr_tset"] = [fuzz.token_set_ratio(a.lower()[:300], b.lower()[:300]) / 100 if a and b else np.nan
                      for a, b in zip(L.address, R.address)]
    F["schema_eq"] = (L.schema.to_numpy() == R.schema.to_numpy()).astype(float)
    F["n_names"] = [len(a) + len(b) for a, b in zip(ln, rn)]
    for c in F.columns:
        if F[c].isna().all():
            F[c] = -1.0
    D = dict(name="opensanctions", L=L.assign(title=[" ".join(x[:1]) for x in ln]), R=R, truth=truth, one2one=False,
             domain="entity", C=C, X=F, clusters=(lcl, rcl))
    D["exact"] = np.where(F["id_shared"].to_numpy() > 0, np.arange(n), -1)  # exact identifier shared -> clear
    return D


def run(raw: Path, names, seeds, out: Path, dev=False):
    t0 = time.time()
    DS = {}
    for n in names:
        if n == "bpi2019":
            D = load_bpi(raw)
        elif n == "opensanctions":
            D = load_os(raw)
        else:
            D = load(n, raw); D["C"] = candidates(D); D["X"] = features(D, D["C"]); D["exact"] = exact_title(D)
        D["y"] = _y(D, D["C"])
        if "groups" in D:  # CV folds must keep a component together too
            D["groups_codes"] = np.unique(D["groups"], return_inverse=True)[1][D["C"].li.to_numpy()]
        elif "clusters" in D:  # CV folds by the left record's positive cluster
            D["groups_codes"] = np.unique(D["clusters"][0], return_inverse=True)[1][D["C"].li.to_numpy()]
        D["cand_sets"] = D["C"].groupby("li").rj.apply(set).to_dict()
        DS[n] = D
        print(f"{n}: left {len(D['L'])}, right {len(D['R'])}, matches {sum(map(len, D['truth'].values()))}, "
              f"one-to-one {D['one2one']}, pairs {len(D['C'])}, positives in candidates {D['y'].sum()} "
              f"({time.time() - t0:.0f}s)", flush=True)
    cols = sorted(set().union(*[D["X"].columns for D in DS.values()]))  # pooled model: union of every adapter's
    for n, D in DS.items():                                               # features, -1 where a data set has none
        D["X"] = D["X"].reindex(columns=cols, fill_value=-1.0)
        for dom in sorted({x["domain"] for x in DS.values()}):
            D["X"][f"dom_{dom}"] = float(D["domain"] == dom)
    cols = list(next(iter(DS.values()))["X"].columns)
    out.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        res = dict(seed=seed, per_dataset={}, pooled={}, params={})
        prep = {n: prepare(D, seed) for n, D in DS.items()}
        # per-dataset models
        for n, D in DS.items():
            S, part = prep[n]; tr = part["train"]
            X = D["X"][cols].to_numpy(float); y = D["y"]; g = D["groups_codes"] if "groups_codes" in D else D["C"].li.to_numpy()
            params, ll = tune(X[tr], y[tr], g[tr], seed)
            oof = oof_scores(X[tr], y[tr], g[tr], params, seed)
            full = make_clf("hgb", params, seed).fit(X[tr], y[tr]).predict_proba(X)[:, 1]
            res["per_dataset"][n] = evaluate(D, S, part, full, oof, dev); res["params"][n] = dict(params, cv_logloss=ll)
            print(f"seed {seed} {n} per-dataset done ({time.time() - t0:.0f}s)", flush=True)
        # pooled ("one model"): union of every training split; groups kept distinct per data set
        Xs, ys, gs = [], [], []
        for k, (n, D) in enumerate(DS.items()):
            tr = prep[n][1]["train"]
            gk = D["groups_codes"] if "groups_codes" in D else D["C"].li.to_numpy()
            Xs.append(D["X"][cols].to_numpy(float)[tr]); ys.append(D["y"][tr]); gs.append(gk[tr] + 10_000_000 * k)
        Xp, yp, gp = np.vstack(Xs), np.concatenate(ys), np.concatenate(gs)
        params, ll = tune(Xp, yp, gp, seed)
        oofp = oof_scores(Xp, yp, gp, params, seed)
        clf = make_clf("hgb", params, seed).fit(Xp, yp); res["params"]["pooled"] = dict(params, cv_logloss=ll)
        o = 0
        for n, D in DS.items():
            S, part = prep[n]; ntr = int(part["train"].sum())
            full = clf.predict_proba(D["X"][cols].to_numpy(float))[:, 1]
            res["pooled"][n] = evaluate(D, S, part, full, oofp[o:o + ntr], dev); o += ntr
        print(f"seed {seed} pooled done ({time.time() - t0:.0f}s)", flush=True)
        if dev:
            for arm in ("per_dataset", "pooled"):
                for n, r in res[arm].items():
                    print(arm, n, {a: (r[a]["certified"], round(r[a]["cal"]["automation"], 3), r[a]["cal"]["false_clear"])
                                   for a in map(str, ALPHAS)}, flush=True)
        (out / f"seed_{seed:03d}{'_dev' if dev else ''}.json").write_text(json.dumps(res, indent=1, default=float))


def merge(out: Path) -> dict:
    """Summary over every seed file: per data set, arm and target (means over seeds; false clearances summed)."""
    R = [json.loads(p.read_text()) for p in sorted(out.glob("seed_[0-9][0-9][0-9].json"))]
    S = dict(seeds=[r["seed"] for r in R], datasets={})
    for n in R[0]["per_dataset"]:
        d = S["datasets"][n] = {"licence": LICENCES[n][1], "source": LICENCES[n][0], "url": LICENCES[n][2]}
        c = [r["per_dataset"][n]["ceiling"] for r in R]
        d["ceiling"] = {k: float(np.mean([x[k] for x in c])) for k in ("blocking_recall", "top1_on_matchable", "unmatched_share")}
        d["test_rows_per_run"] = R[0]["per_dataset"][n]["0.05"]["test"]["n"]
        ek = [r["per_dataset"][n]["exact_key"] for r in R]
        d["exact_key"] = dict(automation=float(np.mean([x["automation"] for x in ek])),
                              false_clear=int(sum(x["false_clear"] for x in ek)),
                              fcr=float(np.mean([x["fcr"] for x in ek])))
        for arm in ("per_dataset", "pooled"):
            d[arm] = {}
            for al in map(str, ALPHAS):
                rr = [r[arm][n][al] for r in R]; t = [x["test"] for x in rr]
                d[arm][al] = dict(certified=int(sum(x["certified"] for x in rr)), runs=len(rr),
                                  automation=float(np.mean([x["automation"] for x in t])),
                                  fcr=float(np.mean([x["fcr"] for x in t])), recall=float(np.mean([x["recall"] for x in t])),
                                  false_clear=int(sum(x["false_clear"] for x in t)), cleared=int(sum(x["cleared"] for x in t)),
                                  runs_over_target=int(sum(x["fcr"] > float(al) for x in t)))
    (out / "summary.json").write_text(json.dumps(S, indent=1))
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", default=",".join(LICENCES))
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        print(json.dumps(merge(Path(a.out)), indent=1)); return
    lo, hi = map(int, a.seeds.split("-"))
    seeds = [99] if a.dev else list(range(lo, hi + 1))
    run(Path(a.raw), a.datasets.split(","), seeds, Path(a.out), a.dev)


if __name__ == "__main__":
    main()
