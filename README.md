# Strategic design of flood irrigation networks

Code and data that reproduce

> Zarreh, M., Grogan, P.T. **Strategic Engineering Design in Water Infrastructure: A Game-Theoretic Approach and Network Topology for Flood Irrigation Systems.** *Water Resources Management* 39, 7263–7281 (2025). https://doi.org/10.1007/s11269-025-04296-2

Flood irrigation only works if neighbors keep collaborating: they share the cost of the gate and
ditches, follow a delivery schedule and maintain the network together. Any household can leave for
drip irrigation on city water, which costs more but depends on no one. The paper models that choice
as a three-player **stag hunt** and asks how the **layout of the network** (linear, tree, bus or star)
changes how stable collaboration is.

- **Payoffs:** a 5-year NPV per household for every combination of choices, with a cooperation
  impact factor that discounts the benefits of larger groups (Table 1).
- **Game theory:** strategic **risk dominance** *R* of the collaborative equilibrium, from
  normalized deviation losses, a linearized influence matrix and influence weights (Table 2).
  More negative means more stable.
- **Simulation:** an agent-based model in which households adapt their probability of collaborating
  by myopic best response, run from all 1,331 initial conditions × 1,000 seeds per layout (Figs. 3 and 5).

## Results

| Topology | Upside payoff (all collaborate) | Risk dominance *R* | Expected collaboration (simulation) |
|---|---:|---:|---:|
| Linear | $11,143 | −0.756 | 0.927 |
| Tree | $11,062 | −0.828 | 0.937 |
| Bus | $11,524 | −1.117 | 0.964 |
| Star | $11,181 | −1.226 | 0.971 |

*R* recomputed from the Table 1 payoffs; simulation values from the original runs, reproduced exactly.

- **Star** is the most stable layout: every household has the same access and the same influence.
- **Bus** has the highest upside, because its shared backbone is the cheapest. Bus and star form the
  Pareto frontier of upside vs. stability.
- **Linear** is the least stable: the last household downstream needs the most assurance (41.6%)
  before it collaborates.
- Risk dominance predicts the simulated outcome almost perfectly (Pearson r ≈ −0.99), so the cheap
  analytical measure can stand in for the simulation when comparing designs.

| Fig. 3: collaboration over time | Fig. 5: simulation vs. risk dominance |
|---|---|
| ![Fig. 3](figures/fig3_cpc.png) | ![Fig. 5](figures/fig5_validation.png) |

## Reproduce

Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Mobinzarreh/flood-irrigation-strategic-design.git
cd flood-irrigation-strategic-design
bash reproduce.sh      # about 3 minutes on one core
```

| Step | Script | Writes |
|---|---|---|
| Tables 1 and 2, with a comparison to the published values | `scripts/make_tables.py` | `results/table1_payoffs.csv`, `results/table2_*.csv` |
| Simulation with the original payoff matrices (published Figs. 3 and 5) | `scripts/run_abm.py --calibration abm2024` | `results/abm_abm2024_*.csv`, `results/cpc_abm2024_*.csv` |
| Simulation with the Table 1 payoffs (the model as described) | `scripts/run_abm.py --calibration table1` | `results/abm_table1_*.csv`, `results/cpc_table1_*.csv` |
| Figs. 3, 4, 5 and the correlation | `scripts/make_figures.py` | `figures/`, `results/fig5_correlation.csv` |
| Tests | `uv run pytest` | 36 checks, about 5 s |

The results and figures are committed, so you can read them without running anything.

## Code

```
src/irrigation_game/
  params.py           model inputs: costs, discounting, (alpha, beta) per topology      (Section 2.3)
  payoffs.py          NPV, cooperation impact factor, payoff tensor                   (Eqs. 1-3, Table 1)
  risk_dominance.py   deviation losses, influence matrix and weights, R               (Eqs. 4-7, Table 2)
  abm.py              vectorized agent-based model, myopic best response              (Eqs. 8-9, Figs. 3, 5)
  legacy.py           payoff matrices of the original simulation runs
  published.py        the paper's numbers, for comparison
scripts/              the steps above, plus verify_replay.py and make_test_fixture.py
tests/                payoffs, risk dominance, exact replay of the original runs
reference/original_abm_outputs/cpc_*.csv   the original Fig. 3 data
```

The original simulation ran each of the 5.3 million runs in a Python loop. `abm.simulate` runs them
all at once with NumPy (about 20 seconds per layout) and still gives **bit-identical results**: a
run with seed *s* draws from `numpy.random.default_rng(s)`, three uniforms per round, exactly as
before. `tests/test_abm.py` checks this against 2,000 randomly drawn original runs, and
`scripts/verify_replay.py` checks all 5,324,000 of them when the original output files are present.

## Citation

```bibtex
@article{zarreh2025flood,
  author  = {Zarreh, Mobin and Grogan, Paul T.},
  title   = {Strategic Engineering Design in Water Infrastructure: A Game-Theoretic Approach and Network Topology for Flood Irrigation Systems},
  journal = {Water Resources Management},
  volume  = {39},
  pages   = {7263--7281},
  year    = {2025},
  doi     = {10.1007/s11269-025-04296-2}
}
```

## Funding

The research was supported in part by the Arizona State University Ira A. Fulton Schools of
Engineering Fulton Fellow and National Science Foundation Grant No. 2422337.

## License

MIT, see [LICENSE](LICENSE).
