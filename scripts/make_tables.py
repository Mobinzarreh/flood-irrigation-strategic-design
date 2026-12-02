"""Tables 1 and 2, computed from the model inputs, side by side with the published values.

    python scripts/make_tables.py

Outputs (results/):
  table1_payoffs.csv            Table 1, one row per player and strategy profile
  table2_risk_dominance.csv     Table 2 recomputed from the Table 1 payoffs
  table2_vs_published.csv       recomputed minus published, for every entry
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from irrigation_game import params, payoffs, published, risk_dominance

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    order = list(published.TOPOLOGY_ORDER)

    t1 = payoffs.table1().pivot_table(index=["player", "strategies"], columns="topology", values="payoff")[order]
    t1.to_csv(RESULTS / "table1_payoffs.csv", float_format="%.0f")
    pub1 = pd.DataFrame.from_dict(published.TABLE1, orient="index")[order]
    pub1.index = pd.MultiIndex.from_tuples(pub1.index, names=["player", "strategies"])
    mismatches = (t1.loc[pub1.index] != pub1).to_numpy().sum()
    print(f"Table 1: {pub1.size} published payoffs, {mismatches} differ from the computed values")

    t2 = risk_dominance.table2()[order]
    t2.to_csv(RESULTS / "table2_risk_dominance.csv", float_format="%.4f")
    pub2 = pd.DataFrame(published.TABLE2)[order]
    diff = (t2.round(3) - pub2.loc[t2.index]).round(3)
    diff.to_csv(RESULTS / "table2_vs_published.csv")
    print("\nTable 2 recomputed from Table 1 payoffs (3 decimals):")
    print(t2.round(3).to_string())
    print("\nRecomputed minus published:")
    print(diff.to_string())

    star_text = risk_dominance.risk_dominance(payoffs.payoff_tensor(params.STAR_AS_STATED)).R
    print(f"\nStar with the (alpha, beta) printed in the text (0.75, 0.8): R = {star_text:.3f}")


if __name__ == "__main__":
    main()
