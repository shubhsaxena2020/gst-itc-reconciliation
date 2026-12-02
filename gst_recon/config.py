"""Every seed, rate, threshold and model setting in one place (study protocol, Part 1 rule).

Nothing else in gst_recon/ may call an unseeded random function; every random generator is built from a seed read
here. Seeds follow the protocol's Part 3 table; they were checked against every range our earlier studies used
(scripts/seed_registry.py, 30 Nov 2026): none is spent, and they feed a new generator (gst_recon.gen), so they cannot
reproduce any month already looked at. Recorded in gst_recon/splits.json before any training.
"""
GENERATOR_VERSION = "gst_recon.gen v1.2 (30 Nov 2026; v1.1 + reused numbers restart monthly in two branches, 20% of suppliers; before any test seed)"

# ---------------------------------------------------------------- splits (Part 3)
SEEDS = dict(
    train=[1000],
    tuning=[3000],
    calibration=[2000, 2001, 2002, 2003, 2004],
    test=list(range(1, 11)),            # never touched until Part 10
    test_extra=list(range(11, 31)),     # only if false-clearance counts per run are tiny (Part 10.4)
)
SELF_TEST_SEED = 77_000_001  # generator self-test / byte check only; outside every split

# ---------------------------------------------------------------- generator (Part 2.2)
FY_START = (2025, 4)                    # financial year 2025-26, periods April .. March
N_PERIODS = 12
N_SUPPLIERS = 200
DOCS_PER_SUPPLIER_MONTH = (0.4, 1.0)    # lognormal mu, sigma of a supplier's monthly invoice count (mean about 2.4)
RECURRING_SHARE = 0.25                  # suppliers billing a fixed amount (rent, retainers)
NON_FILER_SHARE = 0.065                 # habitual non-filers (protocol: about 6.5%)
NON_FILER_OMIT = 0.85                   # share of a non-filer's invoices absent from GSTR-2B
RATES = [5, 18, 40]
RATE_P = [0.36, 0.59, 0.05]
DOC_P = dict(INV=0.93, CRN=0.05, DBN=0.02)   # credit and debit notes (hard case 1)

# benign noise on books rows that remain 'ok' (probabilities per row)
NOISE = dict(fmt=0.45, typo=0.15, round=0.35, date=0.20, gstin_typo=0.05)
DATE_SHIFT_DAYS = 5
ROUND_MAX = 1.0                         # rupees; below the tolerance, so the row stays ok

# discrepancies (share of books rows), each giving a real exception
DISCREPANCY = dict(amount_mismatch=0.040, tax_head_mismatch=0.015, missing_random=0.010, duplicate=0.012)
NEVER_BOOKED = 0.030                    # share of GSTR-2B rows the buyer never booked (missing_in_books)

# hard cases (each can be switched off for the hard-case sweep, Part 10.6)
HARD = dict(
    credit_debit=True,
    grouped=True,                       # many-to-one and one-to-many
    reused_numbers=True,                # reused or non-sequential invoice numbers
)
GROUP_SHARE = 0.03                      # share of invoices that end up in a group
GROUP_MAX = 4                           # at most 4 rows per group (protocol 6.5)
GROUP_WINDOW_DAYS = 60
REUSED_SUPPLIER_SHARE = 0.20            # suppliers whose serials restart every month in two branches (serials repeat)
NONSEQ_SUPPLIER_SHARE = 0.10            # suppliers with random, non-sequential numbers

TOLERANCE_RS = 2.0                      # amount tolerance for 'ok' (protocol: Rs 2)
LATE_FILER_SHARE = 0.0                  # sensitivity only: suppliers whose invoices reach the NEXT month's GSTR-2B (default off)

# ---------------------------------------------------------------- matching (Parts 4-6)
CAND_WINDOW_DAYS = 30
M2_DATE_DAYS = 7
M2_LEV_MIN = 0.5
HGB_BASE = dict(max_depth=6, learning_rate=0.08, max_iter=300, l2_regularization=1.0)
HGB_TUNED = None                        # set by run_experiments after tuning on SEEDS["tuning"] (Part 6.2)
TUNE_TRIALS = 20
WEIGHT_CAP = 20.0                       # w = 1 + min(tax / median(tax), 20)
SUBSET_MAX = 4
SUBSET_WINDOW_DAYS = 60

# ---------------------------------------------------------------- calibration and risk (Parts 7-8)
CALIBRATOR = "isotonic"                 # protocol's preference; Platt also reported
ALPHAS = [0.005, 0.01, 0.02, 0.05]
DELTA = 0.05
THRESHOLD_GRID = (0.999, 0.5, 500)      # most conservative -> least, number of points
START_MARGIN = 1.5                      # first tested point needs 1.5x the rows that could pass with zero exceptions (label-free)
ECE_BINS = 15

# ---------------------------------------------------------------- evaluation (Part 10)
NOISE_SWEEP = [0.5, 1.0, 1.5, 2.0, 3.0]
MODEL_SEED = 0                          # random_state of every model
