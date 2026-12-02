"""Run the agent-based model for every topology and write the summaries behind Figs. 3 and 5.

Two payoff calibrations:
  abm2024  the payoff matrices of the original runs (reproduces the published Figs. 3 and 5)
  table1   the payoffs of Table 1, i.e. the model as described in the paper

    python scripts/run_abm.py --calibration abm2024
    python scripts/run_abm.py --calibration table1

Outputs (results/):
  abm_<calibration>_summary.csv          expected collaboration per topology (Fig. 5 y values)
  abm_<calibration>_by_initial.csv       mean final theta per initial condition and topology
  cpc_<calibration>_<topology>.csv       cumulative collaboration probability (Fig. 3)
  runs/abm_<calibration>_<topology>.parquet   every run (large; not committed)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from irrigation_game import abm, legacy, params, payoffs

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def tensor(calibration: str, topology: params.Topology) -> np.ndarray:
    if calibration == "abm2024":
        return legacy.abm_2024_tensor(topology.name)
    return payoffs.payoff_tensor(topology, published=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration", choices=["abm2024", "table1"], default="abm2024")
    ap.add_argument("--replications", type=int, default=1000, help="seeds per initial condition (paper: 1000)")
    ap.add_argument("--cpc-replications", type=int, default=100, help="seeds per initial condition for Fig. 3 (original: 100)")
    ap.add_argument("--max-rounds", type=int, default=3000)
    ap.add_argument("--save-runs", action="store_true", help="also write every run to results/runs/ (about 30 MB per topology)")
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    summary, by_initial = [], []
    for topo in params.TOPOLOGIES:
        V = tensor(args.calibration, topo)
        t0 = time.time()

        init, seeds = abm.initial_conditions(args.replications)
        r = abm.simulate(V, init, seeds, max_rounds=args.max_rounds)
        all_collab = (r.final == 1).all(axis=1)
        all_indep = (r.final == 0).all(axis=1)
        summary.append(
            {
                "topology": topo.name,
                "runs": len(r.final),
                "expected_collaboration": abm.expected_collaboration(r),
                "share_all_collaborate": all_collab.mean(),
                "share_all_independent": all_indep.mean(),
                "share_not_converged": (r.rounds == args.max_rounds).mean(),
                "mean_rounds": r.rounds.mean(),
                "p95_rounds": float(np.percentile(r.rounds, 95)),
            }
        )
        frame = pd.DataFrame(np.column_stack([r.init, r.final]), columns=["init_p1", "init_p2", "init_p3", "final_p1", "final_p2", "final_p3"])
        frame["seed"], frame["rounds"] = r.seeds, r.rounds
        means = frame.groupby(["init_p1", "init_p2", "init_p3"])[["final_p1", "final_p2", "final_p3"]].mean().reset_index()
        means.insert(0, "topology", topo.name)
        by_initial.append(means)
        if args.save_runs:
            (RESULTS / "runs").mkdir(exist_ok=True)
            frame.to_parquet(RESULTS / "runs" / f"abm_{args.calibration}_{topo.name.lower()}.parquet", index=False)

        init_c, seeds_c = abm.initial_conditions(args.cpc_replications)
        V_cpc = legacy.fig3_tensor(topo.name) if args.calibration == "abm2024" else V
        rc = abm.simulate(V_cpc, init_c, seeds_c, max_rounds=args.max_rounds, eps=1e-20, record_cpc=True)
        pd.DataFrame({"round": np.arange(len(rc.cpc)), "player1": rc.cpc[:, 0], "player2": rc.cpc[:, 1], "player3": rc.cpc[:, 2]}).to_csv(
            RESULTS / f"cpc_{args.calibration}_{topo.name.lower()}.csv", index=False
        )
        print(f"{topo.name:7s} expected collaboration {summary[-1]['expected_collaboration']:.4f}  ({time.time() - t0:.0f}s)")

    pd.DataFrame(summary).to_csv(RESULTS / f"abm_{args.calibration}_summary.csv", index=False, float_format="%.6f")
    pd.concat(by_initial).to_csv(RESULTS / f"abm_{args.calibration}_by_initial.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
