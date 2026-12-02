"""Payoff matrices used by the original agent-based simulation runs (July 2024).

The simulations behind Fig. 3, Fig. 5 and the reported correlation (r = -0.995) were run before
the cooperation impact factor was reformulated into Eq. (3). They used the matrices below, copied
verbatim from the original notebooks (raw NPVs, i.e. payoff minus the $15,000 offset, which does
not affect the dynamics). Rows are outcomes indexed by 4*s1 + 2*s2 + s3 (1 = collaborate);
columns are players 1, 2, 3.

Use these to replay the published simulations exactly. Use ``payoffs.payoff_tensor`` for the model
as described in the paper (Table 1).
"""

from __future__ import annotations

import numpy as np

_I = -9231  # independent payoff (drip irrigation)

ABM_2024 = {
    "Linear": [
        [_I, _I, _I], [_I, _I, -13066], [_I, -11943, _I], [_I, -5969, -5969],
        [-10820, _I, _I], [-5969, _I, -5969], [-5445, -5445, _I], [-3857, -3857, -3857],
    ],
    "Tree": [
        [_I, _I, _I], [_I, _I, -11943], [_I, -11943, _I], [_I, -6492, -6492],
        [-10820, _I, _I], [-5445, _I, -5445], [-5445, -5445, _I], [-5393, -5393, -5393],
    ],
    "Bus": [
        [_I, _I, _I], [_I, _I, -11943], [_I, -10820, _I], [_I, -5445, -5445],
        [-10820, _I, _I], [-5445, _I, -5445], [-4922, -4922, _I], [-3516, -3516, -3516],
    ],
    "Star": [
        [_I, _I, _I], [_I, _I, -10820], [_I, -10820, _I], [_I, -5445, -5445],
        [-10820, _I, _I], [-5445, _I, -5445], [-5445, -5445, _I], [-3857, -3857, -3857],
    ],
}

# Fig. 3's tree panel was drawn from a separate run (100 seeds) whose tree matrix differs from the
# one behind Fig. 5: the pair of households 2 and 3 earns -5,969 and full collaboration -3,857.
FIG3_TREE = [
    [_I, _I, _I], [_I, _I, -11943], [_I, -11943, _I], [_I, -5969, -5969],
    [-10820, _I, _I], [-5445, _I, -5445], [-5445, -5445, _I], [-3857, -3857, -3857],
]

# Original output files for each topology (scenario letters in the original notebooks).
SCENARIO_LETTER = {"Linear": "A", "Tree": "B", "Bus": "C", "Star": "D"}


def abm_2024_tensor(topology: str) -> np.ndarray:
    """The original simulation's payoffs for ``topology`` as a (2, 2, 2, 3) tensor (Fig. 5 runs)."""
    return np.asarray(ABM_2024[topology], dtype=float).reshape(2, 2, 2, 3)


def fig3_tensor(topology: str) -> np.ndarray:
    """The payoffs behind the published Fig. 3 panel for ``topology``."""
    rows = FIG3_TREE if topology == "Tree" else ABM_2024[topology]
    return np.asarray(rows, dtype=float).reshape(2, 2, 2, 3)
