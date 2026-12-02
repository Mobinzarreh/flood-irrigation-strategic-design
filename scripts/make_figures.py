"""Figs. 3, 4 and 5 from the results of make_tables.py and run_abm.py.

    python scripts/make_figures.py

Outputs (figures/): fig3_cpc.{png,pdf}, fig4_upside_vs_risk.{png,pdf}, fig5_validation.{png,pdf}
and results/fig5_correlation.csv.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from irrigation_game import published

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
ORDER = list(published.TOPOLOGY_ORDER)
COLORS = {"Linear": "#4C72B0", "Tree": "#55A868", "Bus": "#C44E52", "Star": "#8172B2"}


def save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig3(calibration: str = "abm2024") -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), sharex=True, sharey=True)
    for ax, topo in zip(axes.ravel(), ORDER):
        cpc = pd.read_csv(RESULTS / f"cpc_{calibration}_{topo.lower()}.csv")
        for col, style in zip(["player1", "player2", "player3"], ["-", "--", ":"]):
            ax.plot(cpc["round"], cpc[col], style, lw=2, label=col.replace("player", "Player "))
        ax.set_title(f"{topo} topology")
        ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("Round")
    for ax in axes[:, 0]:
        ax.set_ylabel("Cumulative collaboration probability")
    axes[0, 0].legend()
    fig.suptitle("Fig. 3: temporal evolution of cumulative collaboration probability")
    save(fig, "fig3_cpc")


def fig4() -> None:
    t1 = pd.read_csv(RESULTS / "table1_payoffs.csv", index_col=[0, 1])
    upside = t1.xs("C1,C2,C3", level="strategies").iloc[0]
    R = pd.read_csv(RESULTS / "table2_risk_dominance.csv", index_col=0).loc["R"]
    pareto = [t for t in ORDER if not any(upside[o] >= upside[t] and R[o] <= R[t] and o != t for o in ORDER)]
    fig, ax = plt.subplots(figsize=(7, 5))
    for t in ORDER:
        ax.scatter(R[t], upside[t], s=140, color="#C44E52" if t in pareto else "#4C72B0", zorder=3)
        ax.annotate(f"{t}\n(R={R[t]:.3f}, ${upside[t]:,.0f})", (R[t], upside[t]), textcoords="offset points", xytext=(0, 10), ha="center")
    ax.set_xlabel("Risk dominance R (more negative = more stable)")
    ax.set_ylabel("Upside payoff (all collaborate), $")
    ax.set_title("Fig. 4: upside payoff vs. risk dominance (red: Pareto-efficient)")
    ax.margins(x=0.15, y=0.25)
    ax.grid(alpha=0.3)
    save(fig, "fig4_upside_vs_risk")


def fig5() -> None:
    rows = []
    pub_R = pd.Series({t: published.TABLE2[t]["R"] for t in ORDER})
    replay = pd.read_csv(RESULTS / "abm_abm2024_summary.csv", index_col="topology")["expected_collaboration"]
    model = pd.read_csv(RESULTS / "abm_table1_summary.csv", index_col="topology")["expected_collaboration"]
    model_R = pd.read_csv(RESULTS / "table2_risk_dominance.csv", index_col=0).loc["R"]
    series = {
        "Published: Table 2 R vs. original simulation": (pub_R, replay[ORDER]),
        "Model as described: R and simulation from Table 1 payoffs": (model_R[ORDER], model[ORDER]),
    }
    fig, ax = plt.subplots(figsize=(7, 5))
    for (label, (x, y)), marker in zip(series.items(), ["o", "s"]):
        r, p = pearsonr(x, y)
        rows.append({"series": label, "pearson_r": r, "p_value": p, **{f"R_{t}": x[t] for t in ORDER}, **{f"collab_{t}": y[t] for t in ORDER}})
        ax.scatter(x, y, s=110, marker=marker, label=f"{label}\n(r = {r:.3f}, p = {p:.3f})", zorder=3)
        slope, intercept = np.polyfit(x, y, 1)
        xs = np.linspace(min(x), max(x), 10)
        ax.plot(xs, slope * xs + intercept, lw=1, alpha=0.6)
    for t in ORDER:
        ax.annotate(t, (pub_R[t], replay[t]), textcoords="offset points", xytext=(6, -12))
    ax.set_xlabel("Risk dominance R")
    ax.set_ylabel("Expected probability of collaboration (simulation)")
    ax.set_title("Fig. 5: simulation vs. game-theoretic prediction")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)
    save(fig, "fig5_validation")
    pd.DataFrame(rows).to_csv(RESULTS / "fig5_correlation.csv", index=False, float_format="%.6f")
    for row in rows:
        print(f"{row['series']}: r = {row['pearson_r']:.4f}, p = {row['p_value']:.4f}")


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    fig3()
    fig4()
    fig5()


if __name__ == "__main__":
    main()
