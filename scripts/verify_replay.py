"""Check that the vectorized simulation replays the original July 2024 runs exactly.

Needs the original output files (about 65 MB each), which are not in the repository:
reference/original_abm_outputs/Scenari_{A,B,C,D}.csv. Compares every run with seed < --seeds.

    python scripts/verify_replay.py --seeds 20
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from irrigation_game import abm, legacy

ROOT = Path(__file__).resolve().parents[1]
FINAL = ["final_p1", "final_p2", "final_p3"]
INIT = ["init_p1", "init_p2", "init_p3"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20, help="compare runs with seed below this (max 1000)")
    ap.add_argument("--max-rounds", type=int, default=3000)
    args = ap.parse_args()

    for topo, letter in legacy.SCENARIO_LETTER.items():
        path = ROOT / "reference" / "original_abm_outputs" / f"Scenari_{letter}.csv"
        if not path.exists():
            print(f"{topo}: {path} not found, skipped")
            continue
        ref = pd.read_csv(path, index_col=0)
        sub = ref[ref.seed < args.seeds]
        t0 = time.time()
        r = abm.simulate(legacy.abm_2024_tensor(topo), sub[INIT].to_numpy(), sub.seed.to_numpy(), max_rounds=args.max_rounds)
        want = sub[FINAL].to_numpy()
        exact = (r.final == want).all(axis=1).mean()
        print(
            f"{topo:7s} runs={len(sub):>9,}  identical={exact:.4%}  "
            f"max|diff|={np.abs(r.final - want).max():.2e}  hit_round_cap={(r.rounds == args.max_rounds).sum()}  "
            f"mean_final(original, all seeds)={ref[FINAL].to_numpy().mean():.4f}  {time.time() - t0:.1f}s"
        )


if __name__ == "__main__":
    main()
