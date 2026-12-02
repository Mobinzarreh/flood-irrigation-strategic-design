"""Model inputs, as stated in Section 2.3 of the paper.

Players are the three households of the representative neighborhood (Fig. 1), numbered
1 to 3 from the water gate outward. A *coalition* is the set of households that choose
collaborative flood irrigation; everyone else uses independent drip irrigation on city water.
"""

from __future__ import annotations

from dataclasses import dataclass, field

PLAYERS = (1, 2, 3)

# Every household starts with this capital (Eq. 1). Payoffs are NPV + INITIAL_CAPITAL.
INITIAL_CAPITAL = 15_000
YEARS = 5  # planning horizon T
DISCOUNT_RATE = 0.07  # r

# Independent strategy: drip irrigation on city water. The cooperation impact factor is 1.
INDEPENDENT_CAPITAL = -150
INDEPENDENT_OPERATION = -2_400
INDEPENDENT_MAINTENANCE = -15  # 10% of the capital cost with n = 1
INDEPENDENT_GOODWILL = 200

# Collaborative strategy: shared flood irrigation.
FLOOD_OPERATION = -200
FLOOD_GOODWILL = 300
FLOOD_MAINTENANCE_RATE = 0.03  # beta in Eq. (2): C_M = beta * C_I / n

Coalition = frozenset[int]


def coalition(*players: int) -> Coalition:
    return frozenset(players)


@dataclass(frozen=True)
class Topology:
    """One irrigation layout: calibration of the cooperation impact factor and capital costs.

    ``capital[(player, coalition)]`` is the player's share of the initial capital cost (negative,
    an outflow) when exactly the households in ``coalition`` collaborate. ``player`` is always a
    member of ``coalition``.
    """

    name: str
    alpha: float
    beta: float
    capital: dict[tuple[int, Coalition], float] = field(repr=False)


def _costs(alone: dict[int, float], pairs: dict[tuple[int, int], float], full: float) -> dict:
    """``pairs[(i, j)]`` is player i's capital cost when i and j collaborate without the third."""
    out: dict[tuple[int, Coalition], float] = {}
    for i, c in alone.items():
        out[(i, coalition(i))] = c
    for (i, j), c in pairs.items():
        out[(i, coalition(i, j))] = c
    for i in PLAYERS:
        out[(i, coalition(*PLAYERS))] = full
    return out


# Base gate cost $9,000 plus distribution segments that depend on the layout (Section 2.3.1).
LINEAR = Topology(
    "Linear",
    alpha=0.6,
    beta=0.9,
    capital=_costs(
        alone={1: -10_000, 2: -11_000, 3: -12_000},
        pairs={(1, 2): -5_500, (1, 3): -6_000, (2, 1): -5_500, (2, 3): -6_000, (3, 1): -6_000, (3, 2): -6_000},
        full=-4_000,
    ),
)

TREE = Topology(
    "Tree",
    alpha=0.65,
    beta=0.95,
    capital=_costs(
        alone={1: -10_000, 2: -11_100, 3: -11_100},
        pairs={
            (1, 2): -(9_000 / 2 + 1_000),
            (1, 3): -(9_000 / 2 + 1_000),
            (2, 1): -(9_000 / 2 + 1_100),
            (2, 3): -(10_000 / 2 + 1_100),
            (3, 1): -(9_000 / 2 + 1_100),
            (3, 2): -(10_000 / 2 + 1_100),
        },
        full=-(12_200 / 3),
    ),
)

BUS = Topology(
    "Bus",
    alpha=0.7,
    beta=0.85,
    capital=_costs(
        alone={1: -10_000, 2: -10_000, 3: -11_000},
        pairs={
            (1, 2): -(9_000 / 2 + 500),
            (1, 3): -(9_000 / 2 + 1_000),
            (2, 1): -(9_000 / 2 + 500),
            (2, 3): -(9_000 / 2 + 1_000),
            (3, 1): -(9_000 / 2 + 1_000),
            (3, 2): -(9_000 / 2 + 1_000),
        },
        full=-(11_000 / 3),
    ),
)

_STAR_COSTS = _costs(
    alone={1: -10_000, 2: -10_000, 3: -10_000},
    pairs={(i, j): -(9_000 / 2 + 1_000) for i in PLAYERS for j in PLAYERS if i != j},
    full=-(12_000 / 3),
)

# STAR reproduces the published Table 1 star payoffs ($9,553 and $11,181). STAR_AS_STATED is the
# alternative (alpha, beta) = (0.75, 0.8).
STAR = Topology("Star", alpha=0.7, beta=0.85, capital=_STAR_COSTS)
STAR_AS_STATED = Topology("Star (text values)", alpha=0.75, beta=0.8, capital=_STAR_COSTS)

TOPOLOGIES = (LINEAR, TREE, BUS, STAR)
TOPOLOGY_BY_NAME = {t.name.lower(): t for t in TOPOLOGIES}
