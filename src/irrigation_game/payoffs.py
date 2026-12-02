"""NPV-based payoffs (Eqs. 1 to 3) and the payoff tensor of the three-player stag hunt (Table 1)."""

from __future__ import annotations

import numpy as np

from . import params as P
from .params import Topology, coalition


def cooperation_impact(alpha: float, beta: float, neighbors: int) -> float:
    """Eq. (3): lambda = 1 - delta * (1 - p), with p = alpha**i and delta = beta**(i**2).

    ``neighbors`` is i, the number of *other* households that collaborate.
    """
    p = alpha**neighbors
    delta = beta ** (neighbors**2)
    return 1 - delta * (1 - p)


def npv(capital: float, annual_net_cash_flow: float, impact: float = 1.0) -> float:
    """Eq. (1) without the initial-capital offset: C_I plus the discounted, impact-adjusted cash flows."""
    adjusted = annual_net_cash_flow * impact
    value = capital
    for year in range(1, P.YEARS + 1):
        value += adjusted / ((1 + P.DISCOUNT_RATE) ** year)
    return value


def independent_npv() -> float:
    cash_flow = P.INDEPENDENT_OPERATION + P.INDEPENDENT_MAINTENANCE + P.INDEPENDENT_GOODWILL
    return npv(P.INDEPENDENT_CAPITAL, cash_flow)


def collaborative_npv(topology: Topology, player: int, members: frozenset[int]) -> float:
    n = len(members)
    capital = topology.capital[(player, members)]
    maintenance = (capital * P.FLOOD_MAINTENANCE_RATE) / n  # Eq. (2)
    cash_flow = P.FLOOD_OPERATION + maintenance + P.FLOOD_GOODWILL
    return npv(capital, cash_flow, cooperation_impact(topology.alpha, topology.beta, n - 1))


def payoff(topology: Topology, player: int, strategies: tuple[int, int, int], published: bool = True) -> float:
    """Payoff of ``player`` (1-based) when households play ``strategies`` (1 = collaborate, 0 = independent).

    With ``published=True`` the value is rounded the way Table 1 reports it: collaborative payoffs
    are ``round(NPV + 15,000)``; the independent payoff is $5,769, which is 15,000 plus the
    independent NPV (-9,231.94) truncated to -9,231. Rounding it instead would give $5,768.
    """
    if strategies[player - 1] == 0:
        value = independent_npv()
        return P.INITIAL_CAPITAL + int(value) if published else P.INITIAL_CAPITAL + value
    members = coalition(*(i for i, s in zip(P.PLAYERS, strategies) if s == 1))
    value = P.INITIAL_CAPITAL + collaborative_npv(topology, player, members)
    return float(round(value)) if published else value


def payoff_tensor(topology: Topology, published: bool = True) -> np.ndarray:
    """Array V of shape (2, 2, 2, 3): ``V[s1, s2, s3, i]`` is player i+1's payoff, 1 = collaborate."""
    V = np.empty((2, 2, 2, 3))
    for s1 in (0, 1):
        for s2 in (0, 1):
            for s3 in (0, 1):
                for i in P.PLAYERS:
                    V[s1, s2, s3, i - 1] = payoff(topology, i, (s1, s2, s3), published)
    return V


def table1(topologies=P.TOPOLOGIES, published: bool = True):
    """Table 1 as a long DataFrame: one row per topology, player and coalition."""
    import pandas as pd

    rows = []
    for t in topologies:
        V = payoff_tensor(t, published)
        for i in P.PLAYERS:
            for s1 in (0, 1):
                for s2 in (0, 1):
                    for s3 in (0, 1):
                        s = (s1, s2, s3)
                        if s[i - 1] == 0 and s != (0, 0, 0):
                            continue  # the independent payoff does not depend on the others
                        label = ",".join(("C" if x else "I") + str(k) for k, x in zip(P.PLAYERS, s))
                        rows.append({"topology": t.name, "player": i, "strategies": label, "payoff": V[s1, s2, s3, i - 1]})
    return pd.DataFrame(rows)
