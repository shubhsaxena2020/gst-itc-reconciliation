# Public dataset catalogue for the reconciliation model (1 Dec 2026)

Searched on 1 Dec 2026:
- web search over data.gov.in / India Data Portal, GSTN statistics, Kaggle, Hugging Face (hub search), Zenodo /
  Figshare (via web search), GitHub;
- the entity-resolution benchmark sites (Leipzig, DeepMatcher/Magellan, WDC, Alaska, FEBRL);
- procurement open data (BPI Challenge, USAspending, UK Contracts Finder / OCDS).
Firecrawl was down (connection timeout), so the search used the other tools.

Rules:
- open and public sources only, used within their licences; nothing behind a login;
- raw data downloaded at run time, never redistributed in this repository.

**Rank = how useful for our task** (a purchase register matched to GSTR-2B: same supplier, invoice number, date,
amounts; one-to-one plus a few groups; a decision to clear or refer). Closeness is high / medium / low. "Labels" =
does the set say which records match?

## A. Used or ready to use

| Rank | Data set | What it is | Size | Licence | Labels | Closeness to PR-vs-GSTR-2B | Status | Notes |
|---|---|---|---|---|---|---|---|---|
| 1 | **BenchRec** (benchmarkteam, Kaggle) | real, anonymised bank-statement lines vs ledger entries | about 47k entries | CC BY 4.0 | yes (allocation targets) | high: real two-ledger reconciliation with amounts, dates, references | run (paper 6.5; `results/benchrec30`) | a unique-exact-amount rule is very strong here |
| 2 | **BPI Challenge 2019** (van Dongen, 4TU) | real purchase-to-pay log of a coatings company: PO lines, goods receipts, invoices | 251,734 PO lines, 1.6M events | CC BY 4.0 | yes (invoice -> PO line through the case id) | high: invoice -> PO line, same vendor, amounts and dates, many-to-one | run (`results/realbench`) | the closest real procurement analogue found |
| 3 | **Fuzzy Invoice Reconciliation** (abishek9324, Kaggle) | synthetic purchase register vs vendor tax data, 8 corruption types | 3,000 + 3,000 rows | MIT | yes | high, but synthetic | run (paper 6.5, zero-shot) | easier than our benchmark (no near-identical siblings) |
| 4 | **GSTR-1 / GSTR-3B return-filing statistics** (GSTN, via India Data Portal) | monthly, state-wise counts: eligible, filed by the due date, filed late | 36 states x 110 months | ODC-By 1.0 (source: gst.gov.in/download/gststatistics) | none (aggregates) | for **generator calibration**: real non-filing and late-filing rates against our assumed 6.5% non-filers | **needs a manual download**: the portals block automated clients, so `scripts/gstn_filing_compare.py` only reads CSVs downloaded by hand | not trainable; answers the protocol's Part 11.5 ("compare with the generator's rates") |
| 5 | **OpenSanctions matcher pairs** (pairs-20251209) | human-judged organisation pairs, with registration numbers | 175k organisation pairs | CC BY-NC 4.0 | yes | medium: company identity with ID numbers (GSTIN-like) | run | strongly dependent records; the bound broke (27% of runs over) |
| 6 | **Leipzig ER: DBLP-ACM, DBLP-Scholar** | bibliographic records from two sources | 2.6k x 2.3k; 2.6k x 64k | CC BY 4.0 | yes | low-medium (text, no amounts) | run | clean, keyed data: exact rules are strong |
| 7 | **Leipzig ER: Abt-Buy, Amazon-Google** | product offers with prices | 1.1k x 1.1k; 1.4k x 3.2k | CC BY 4.0 | yes | medium (name + price, like number + amount) | run | Amazon-Google never certifies (hard) |
| 8 | **Leipzig MusicBrainz 20K** | real song records, duplicated across 5 sources with generated typos (DAPO) | 19,375 records, 10k clusters | CC BY 4.0 | yes (cluster ids) | medium: realistic typing noise on short fields (title, number, length, year), like invoice keying | **new: adapter** | the corruption is generated, the base records are real |
| 9 | **Alaska** (camera, monitor, notebook) | product specifications scraped from 24-27 web sources | 29.8k / 16.7k / 23.2k records; 1-4k labelled | MIT (github.com/merialdo/research.alaska) | yes (entity ids for labelled records) | medium-low (heterogeneous attributes, many sources) | **new: adapter** | labelled subset only |
| 10 | **USAspending** prime-award transactions | real US federal contract actions and their awards | millions; a one-agency-year slice is enough | US government data; usaspending.gov terms allow commercial and non-commercial use, with some restrictions on fields | yes (transaction -> award key) | medium-high: action -> contract by recipient, amounts and dates, many-to-one | candidate (needs the bulk API; not run yet) | an invoice -> PO-like structure on real public money |
| 11 | **FEBRL 4** (ships with the `recordlinkage` package) | synthetic person records, two files with typos | 5,000 + 5,000, 5,000 links | BSD-3 (package) | yes | low (people, not invoices) | **new: adapter** (cheap) | a standard record-linkage benchmark; synthetic, so it is a pipeline check only |

## B. Considered and not used (reason)

| Data set | Reason |
|---|---|
| WDC Products (Web Data Commons) | no licence could be confirmed; the site was unreachable on 29 Nov and 1 Dec |
| DeepMatcher / Magellan extras (Walmart-Amazon, iTunes-Amazon, Beer, Fodors-Zagats); lighteval/EntityMatching on Hugging Face | no licence stated (student crawls / mirrors) |
| GLAMI duplicate detection (Hugging Face) | Apache-2.0, but the card does not say how the labels were made ("TODO"); images and multilingual text, far from invoices |
| invoice-recon-evals (GitHub) | no licence (all rights reserved by default) |
| Invoice OCR / extraction sets (FATURA2, Indian GST invoices (synthetic), SROIE-style; Hugging Face) | documents with field labels, no match labels between two ledgers |
| data.gov.in e-way bill, GST collection and registration statistics | aggregates only; useful as context, not as matching data |
| GeM / CPPP order data | no open bulk row-level download found |
| UK Contracts Finder (OCDS, OGL v3); EU TED | open, but notices link only through a procurement id, with no buyer-vs-supplier ledger pair; a weak analogue |
| OpenSanctions grouped pairs | needs a delivery token (login) |
| Leipzig North Carolina Voters | real personal data; not needed |
| BPI Challenge other years | not about invoice matching |

## C. What none of these give
No public data set pairs an Indian purchase register with GSTR-2B. GST invoices are confidential. The closest real
analogues are BPI 2019 (invoice -> PO) and BenchRec (bank vs ledger). The only way to real GST evidence is the data
request to a CA firm (not pursued for the present paper).

## D. Plan for the bulk run (pre-registered in NOTES before it runs)
- Add MusicBrainz 20K, Alaska (three verticals) and FEBRL 4 to `scripts/realbench.py`.
- USAspending: only if a one-agency slice downloads reliably on Kaggle.
- Re-run all data sets with the frozen realbench protocol (10 seeds; splits 40/10/25/25; tuning on the training split
  only; certification 1.1x / 5% start; delta 0.1), per data set and pooled.
- Compare the GSTN filing statistics with the generator's non-filer assumption, once the two CSVs are downloaded by hand.
