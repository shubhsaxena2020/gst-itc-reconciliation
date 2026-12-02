"""OpenSanctions matcher training pairs (pairs-20251209.json.gz, CC BY-NC 4.0, public download, non-commercial use):
stream the file and keep only judged pairs where BOTH sides are organisations (Company / Organization / LegalEntity /
PublicBody), so no personal data is used. Writes os_pairs.csv with the fields scripts/realbench.py needs.

Usage: python scripts/opensanctions_extract.py <pairs.json.gz> <out dir>
"""
import csv
import gzip
import json
import sys
from pathlib import Path

ORG = {"Company", "Organization", "LegalEntity", "PublicBody"}
IDS = ["registrationNumber", "taxNumber", "innCode", "ogrnCode", "leiCode", "vatCode", "okpoCode", "swiftBic",
       "dunsCode", "uniqueEntityId", "npiCode", "bvdId", "idNumber", "kppCode", "icijId", "permId", "ricCode"]


def flat(e):
    p = e.get("properties", {})
    g = lambda k: "|".join(sorted(set(p.get(k, []))))[:2000]  # noqa: E731
    ids = sorted({f"{k}:{v}" for k in IDS for v in p.get(k, [])})
    return [e.get("id", ""), e.get("schema", ""), g("name"), g("alias"), "|".join(sorted(set(p.get("country", []) + p.get("jurisdiction", [])))),
            "|".join(ids)[:2000], g("incorporationDate"), g("address")]


def main(src, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    n = kept = 0
    with gzip.open(src, "rt", encoding="utf-8") as f, open(out / "os_pairs.csv", "w", newline="", encoding="utf-8") as g:
        w = csv.writer(g)
        side = ["id", "schema", "name", "alias", "country", "ids", "inc_date", "address"]
        w.writerow(["judgement"] + [f"l_{c}" for c in side] + [f"r_{c}" for c in side])
        for line in f:
            n += 1
            try:
                r = json.loads(line)
            except ValueError:
                continue
            jd = r.get("judgement")
            if jd not in ("positive", "negative"):
                continue
            L, R = r.get("left", {}), r.get("right", {})
            if L.get("schema") in ORG and R.get("schema") in ORG:
                w.writerow([jd] + flat(L) + flat(R)); kept += 1
            if n % 100000 == 0:
                print(n, "lines", kept, "kept", flush=True)
    print("done", n, "lines", kept, "organisation pairs")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
