"""Write tests/data/original_runs_sample.csv: 500 random runs per topology from the original outputs.

Only needed once; the sample is committed so the exact-replay test runs without the 260 MB of
original output files.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from irrigation_game import legacy

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parts = []
    for topo, letter in legacy.SCENARIO_LETTER.items():
        ref = pd.read_csv(ROOT / "reference" / "original_abm_outputs" / f"Scenari_{letter}.csv", index_col=0)
        sample = ref.sample(500, random_state=2025)
        sample.insert(0, "topology", topo)
        parts.append(sample)
    out = ROOT / "tests" / "data" / "original_runs_sample.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(parts).to_csv(out, index=False, float_format="%.17g")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
