"""Agent-based model: three households play repeated stag hunts and adapt by myopic best response.

Section 2.5 of the paper. Each household i holds a probability of collaborating, theta_i. Every
round it collaborates if a uniform draw is below theta_i (Eq. 8). After the round it compares its
payoff R_i with the payoff it would have earned by switching alone, R'_i, and moves theta_i
(Eq. 9 as implemented in the original code):

    theta_i <- clip(theta_i + s * 0.02 * |R_i - R'_i| / M_i, 0, 1)

where s = +0.5 toward the strategy just played if it was the better one, -0.5 (toward the other
strategy) if switching would have paid more, and M_i is the spread of player i's payoffs
(max minus min over all eight outcomes). A run stops after ``max_rounds`` rounds or as soon as a
round changes the three thetas by less than ``eps`` in total.

The simulation is vectorized over runs but replays the original seeding exactly: a run with seed
``s`` draws its uniforms from ``numpy.random.default_rng(s)``, three per round (players 1, 2, 3),
just like the original one-run-at-a-time loop. Runs that share a seed share a random stream, so
the streams are generated once per seed and indexed per run.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STEP = 0.02
ORIGINAL_EPS = 10e-20  # the original code's early-stop tolerance (the paper reports 1e-10; see README)
GRID = np.linspace(0, 1, 11)  # initial theta values, step 0.1
BITS = np.array([4, 2, 1])  # outcome index = 4*s1 + 2*s2 + s3


def flat_payoffs(V: np.ndarray) -> np.ndarray:
    """(2,2,2,3) payoff tensor -> (8,3) table indexed by 4*s1 + 2*s2 + s3."""
    return np.asarray(V, dtype=float).reshape(8, 3)


def payoff_spread(V: np.ndarray) -> np.ndarray:
    """M_i: max minus min of player i's payoffs over all outcomes."""
    table = flat_payoffs(V)
    return table.max(axis=0) - table.min(axis=0)


def initial_conditions(replications: int, grid: np.ndarray = GRID) -> tuple[np.ndarray, np.ndarray]:
    """All 11^3 initial-theta combinations x ``replications`` seeds, in the original loop order.

    Returns (init, seeds): init is (N, 3), seeds is (N,), N = 1331 * replications.
    """
    g = np.asarray(grid, dtype=float)
    p1, p2, p3, s = np.meshgrid(g, g, g, np.arange(replications), indexing="ij")
    init = np.column_stack([p1.ravel(), p2.ravel(), p3.ravel()])
    return init, s.ravel().astype(np.int64)


@dataclass
class SimulationResult:
    init: np.ndarray  # (N, 3)
    seeds: np.ndarray  # (N,)
    final: np.ndarray  # (N, 3)
    rounds: np.ndarray  # (N,) rounds played before stopping
    cpc: np.ndarray | None = None  # (max_rounds, 3) cumulative collaboration probability, Fig. 3


def simulate(
    V: np.ndarray,
    init: np.ndarray,
    seeds: np.ndarray,
    max_rounds: int = 3000,
    eps: float = ORIGINAL_EPS,
    spread: np.ndarray | None = None,
    record_cpc: bool = False,
    block: int = 250,
) -> SimulationResult:
    """Run every (init, seed) pair to convergence or ``max_rounds``.

    ``V`` is the (2,2,2,3) payoff tensor. ``spread`` overrides M_i (defaults to the payoff spread).
    With ``record_cpc`` it also returns the cumulative collaboration probability of Fig. 3: at each
    round, the running mean of theta over all runs still going at the start of that round.
    """
    table = flat_payoffs(V)
    M = payoff_spread(V) if spread is None else np.asarray(spread, dtype=float)
    init = np.asarray(init, dtype=float)
    seeds = np.asarray(seeds, dtype=np.int64)
    n = len(init)

    unique_seeds, seed_slot = np.unique(seeds, return_inverse=True)
    generators = [np.random.default_rng(int(s)) for s in unique_seeds]

    final = init.copy()
    rounds = np.full(n, max_rounds, dtype=np.int64)
    active = np.arange(n)
    theta = init.copy()
    slot = seed_slot.copy()

    theta_sum = np.zeros((max_rounds, 3)) if record_cpc else None
    counts = np.zeros(max_rounds) if record_cpc else None

    uniforms = None
    for t in range(max_rounds):
        if len(active) == 0:
            break
        if t % block == 0:
            width = min(block, max_rounds - t)
            uniforms = np.stack([g.random(3 * width).reshape(width, 3) for g in generators])
        if record_cpc:
            theta_sum[t] = theta.sum(axis=0)
            counts[t] = len(active)

        u = uniforms[slot, t % block]  # (m, 3)
        decision = (u < theta).astype(np.int64)  # Eq. (8)
        outcome = decision @ BITS
        reward = table[outcome]  # (m, 3): each player's own payoff in column i
        switched = table[outcome[:, None] ^ BITS[None, :], np.arange(3)[None, :]]  # (m, 3)
        diff = np.abs(reward - switched)
        last = decision.astype(float)
        direction = np.where(switched > reward, 0.5 - last, last - 0.5)
        new = np.clip(theta + direction * STEP * (diff / M), 0.0, 1.0)

        delta = np.abs(theta[:, 0] - new[:, 0]) + np.abs(theta[:, 1] - new[:, 1]) + np.abs(theta[:, 2] - new[:, 2])
        stop = delta < eps
        last_round = t == max_rounds - 1
        if stop.any() or last_round:
            done = stop | last_round
            # a stopped run keeps theta as it was before the round (the original breaks before updating)
            keep = np.where(stop[:, None], theta, new)
            final[active[done]] = keep[done]
            rounds[active[done]] = np.where(stop[done], t, max_rounds)
            go = ~done
            active, theta, slot = active[go], new[go], slot[go]
        else:
            theta = new

    cpc = None
    if record_cpc:
        used = counts > 0
        cpc = np.cumsum(theta_sum[used], axis=0) / np.cumsum(counts[used])[:, None]
    return SimulationResult(init=init, seeds=seeds, final=final, rounds=rounds, cpc=cpc)


def expected_collaboration(result: SimulationResult) -> float:
    """Fig. 5's y value: mean final theta over all players, initial conditions and replications."""
    return float(result.final.mean())
