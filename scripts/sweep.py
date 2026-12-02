"""Run the full experiment grid sequentially at below-normal priority (laptop-friendly).

python scripts/sweep.py --seeds 10 --out results/runs
Skips runs whose JSON already exists, so it can be resumed.
"""
import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gstrecon.experiment import run, run_shift  # noqa: E402


def below_normal():
    if os.name == "nt":
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default="results/runs")
    ap.add_argument("--noises", default="low,medium,high")
    ap.add_argument("--shift-seeds", type=int, default=10)
    ap.add_argument("--seed-list", default="", help="comma-separated seeds, in order (overrides --seeds/--shift-seeds)")
    a = ap.parse_args()
    below_normal()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    seeds = [int(x) for x in a.seed_list.split(",")] if a.seed_list else list(range(a.seeds))
    shift_seeds = seeds if a.seed_list else list(range(a.shift_seeds))
    jobs = [("main", nz, s) for s in seeds for nz in a.noises.split(",")]
    jobs += [("shift", None, s) for s in shift_seeds]
    for kind, nz, s in jobs:
        f = out / (f"{nz}_s{s:02d}.json" if kind == "main" else f"shift_s{s:02d}.json")
        if f.exists():
            continue
        t = time.time()
        res = run(nz, s) if kind == "main" else run_shift(s)
        f.write_text(json.dumps(res, indent=1, default=float))
        print(f"{time.strftime('%H:%M:%S')} done {f.name} in {time.time() - t:.0f}s", flush=True)
    print("SWEEP COMPLETE", flush=True)


if __name__ == "__main__":
    main()
