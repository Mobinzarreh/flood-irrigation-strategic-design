"""Strategic risk dominance of the collaborative equilibrium (Section 2.4.1, Eqs. 4 to 7).

Follows Grogan and Valencia-Romero (2019): normalized deviation losses u_i, a linearized
influence matrix A, influence weights w (the stationary distribution of A), and
R = sum_i w_i * ln(u_i / (1 - u_i)). A more negative R means a more stable collaborative equilibrium.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ALL_C = (1, 1, 1)
ALL_I = (0, 0, 0)


def _profile(i: int, own: int, j: int | None = None, sj: int | None = None, rest: int = 0) -> tuple[int, int, int]:
    s = [rest, rest, rest]
    s[i] = own
    if j is not None:
        s[j] = sj
    return tuple(s)


def deviation_losses(V: np.ndarray) -> np.ndarray:
    """Eq. (4). ``V[s1, s2, s3, i]`` with 0-based players; returns u (3,).

    u_i is the share of player i's two deviation losses that comes from the all-independent
    equilibrium, i.e. the probability of others collaborating that player i needs to collaborate.
    """
    u = np.empty(3)
    for i in range(3):
        loss_from_collab = V[ALL_C + (i,)] - V[_profile(i, 0, rest=1) + (i,)]
        loss_from_indep = V[ALL_I + (i,)] - V[_profile(i, 1, rest=0) + (i,)]
        u[i] = loss_from_indep / (loss_from_collab + loss_from_indep)
    return u


def influence_matrix(V: np.ndarray) -> np.ndarray:
    """Eq. (5): a_ij = 1/2 * (1 + (V_i(C_i, C_j, I_k) - V_i(C_i, I_j, C_k)) / (V_i(C, C, C) - V_i(C_i, I_j, I_k)))."""
    A = np.zeros((3, 3))
    for i in range(3):
        alone = V[_profile(i, 1, rest=0) + (i,)]
        span = V[ALL_C + (i,)] - alone
        for j in range(3):
            if j == i:
                continue
            k = 3 - i - j
            with_j = list(ALL_I)
            with_j[i], with_j[j] = 1, 1
            with_k = list(ALL_I)
            with_k[i], with_k[k] = 1, 1
            A[i, j] = 0.5 * (1 + (V[tuple(with_j) + (i,)] - V[tuple(with_k) + (i,)]) / span)
    return A


def influence_weights(A: np.ndarray) -> np.ndarray:
    """Eq. (6): w = A^T w with sum(w) = 1, the eigenvector of A^T for eigenvalue 1."""
    values, vectors = np.linalg.eig(A.T)
    k = int(np.argmin(np.abs(values - 1)))
    w = np.real(vectors[:, k])
    return w / w.sum()


@dataclass(frozen=True)
class RiskDominance:
    u: np.ndarray
    A: np.ndarray
    w: np.ndarray
    R: float


def risk_dominance(V: np.ndarray) -> RiskDominance:
    u = deviation_losses(V)
    A = influence_matrix(V)
    w = influence_weights(A)
    R = float(np.sum(w * np.log(u / (1 - u))))  # Eq. (7)
    return RiskDominance(u=u, A=A, w=w, R=R)


def table2(topologies=None, published: bool = True):
    """Table 2 as a DataFrame with one column per topology."""
    import pandas as pd

    from .params import TOPOLOGIES
    from .payoffs import payoff_tensor

    cols = {}
    for t in topologies or TOPOLOGIES:
        r = risk_dominance(payoff_tensor(t, published))
        col = {f"u{i + 1}": r.u[i] for i in range(3)}
        col.update({f"a{i + 1}{j + 1}": r.A[i, j] for i in range(3) for j in range(3) if i != j})
        col.update({f"w{i + 1}": r.w[i] for i in range(3)})
        col["R"] = r.R
        cols[t.name] = col
    return pd.DataFrame(cols)
