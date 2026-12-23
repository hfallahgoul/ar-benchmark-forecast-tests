# Testing High-Dimensional Forecasts against Autoregressive Benchmarks: replication code

Replication files for Hasan Fallahgoul, "Testing High-Dimensional Forecasts against Autoregressive Benchmarks"
(https://ssrn.com/abstract=7856521). The companion paper, "Noise-Corrected Tests for High-Dimensional Forecasting
Models", is at https://ssrn.com/abstract=7610138, with code at https://github.com/hfallahgoul/high-dimensional-forecast-tests.
The code reproduces every table and figure of the paper and its online supplement from the two data files
described in [`data/README.md`](data/README.md).

## Requirements

Python 3.10 or later with the packages in `requirements.txt` (`pip install -r requirements.txt`). JAX is needed
only for Table S.1 of the online supplement. All scripts are run from the repository root and write to `output/` (large
per-replication files) and `results/` (summaries). The summaries produced for the paper are committed in
`results/`, so the tables can be checked against them.

## Order of the runs

```
python code/p2_calib.py calibrate           # fits the simulation designs to the data (seconds)
python code/p2_calib.py calibrate_mis       # misspecified-response equations (seconds)
python code/p2_calib.py calibrate_comp      # two-component GARCH for the misspecified-volatility designs (seconds)
python code/run_simulations.py 1            # every Section 5 replication; start one worker per core, WID 1, 2, ...
python code/run_application.py 1            # Section 6; one worker per core, WID 1, 2, ...
python code/tables_simulations.py           # Tables 1-3 and the rates quoted in Section 5
python code/tables_misspec.py               # Table 4 (misspecified responses and volatility), correction terms in Section 5.5
python code/table_application.py            # Table 5
python code/application_cw_gap.py           # the Clark-West comparison of Section 6.2
python code/figures.py                      # Figures 1 and 2
```

Workers claim replications and configurations through lock files in `output/`, so several can run at once and
an interrupted run can be resumed by starting the workers again (`run_queue.py WID 20` claims one replication at
a time and stops after 20 hours, for hosts that limit how long a task may run) (delete `*.claim` files without a matching
`.json` first). Each simulation replication runs the full procedure on 7,711 simulated days and takes about
eight to twenty minutes on one core (more with more predictors); the 1,740 replications of Section 5 take about 400 core-hours in all. Each of the
twelve application configurations takes between a few minutes and about half an hour.

## Map from the paper to the code

| Paper | Script | Output | Time |
|---|---|---|---|
| Section 2, the autoregressive example | `section2_example.py 20000 20261215` | one JSON line per design (`results/section2_example.jsonl`) | 6 min |
| Table 1, Table 2, Figure 1(a,b), two-sided rates, Clark-West null rates | `run_simulations.py`, then `tables_simulations.py`, `figures.py` | `results/tables_simulations.json`, `output/figures/fig_simulations.png` | 75 core-hours |
| Table 3 (power) | `run_simulations.py`, then `tables_simulations.py` | `results/tables_simulations.json` | included above |
| Table 4 (misspecified responses and volatility), Section 5.5 | `p2_calib.py calibrate_mis` and `calibrate_comp`, `run_simulations.py`, `run_queue.py`, then `tables_misspec.py` | `results/misspec_summary.json`, `results/calibration_comp.json`, `tables/tab_misspec.tex` | 130 core-hours |
| Table 5, Figure 2 | `run_application.py`, then `table_application.py`, `figures.py` | `results/table_application.json`, `output/figures/fig_application.png` | 2-3 core-hours |
| Section 6.2, Clark-West minus d^E | `application_cw_gap.py` | `results/application_cw_gap.json` | seconds |
| Supplement S2, Table S.1 (growth degrees) | `appB_growth_degrees_dE.py`, with `MIXED=0` and `MIXED=1` in the environment (it imports `appB_growth_degrees.py`) | `results/appB_growth_degrees_dE_mixed*.json` | 2 min each |
| Supplement S4, checks of Proposition S.2 | `supp_fixed_path.py` | `results/supp_fixed_path.txt` | 4 min |
| Supplement S5, Proposition S.5 and Table S.2 | `supp_counterexample.py`, `supp_tableS1.py` | `results/supp_tableS1.json` | minutes |
| Supplement S7, Table S.3 | `supp_corollary_check.py` | `results/supp_corollary_check.json` | 2 min |

## The code

| File | Content |
|---|---|
| `p2_application.py` | Data loading and cleaning, the HAR benchmark and the ridge enlargement, the weights and their Jacobians, the volatility step (GARCH(1,1) by Gaussian quasi-maximum likelihood, Student-t degrees of freedom by maximum likelihood), the statistics d^NC, d^tau, d^E and Clark-West, and the variance estimator of Section 4. `run_arrays(..., mg='expand', har_expand=True, nu_method='ml', vrec=True)` is the procedure of Algorithm 1; the paper's test is the key `dE_recB2` (V-hat at b_n = 2T). |
| `lt_core.py`, `lt_designs.py`, `lt_stein_sims.py` | Toeplitz responses, impulse responses and the closed-form Jacobians used by `p2_application.py`. |
| `p2_calib.py` | Calibration of the simulation designs to the data and the simulated paths (`simulate`), including the signal of the power designs. |
| `pilot_runner.py` | One simulation replication with the procedure of Algorithm 1. |
| `run_simulations.py`, `run_application.py` | The runs behind Sections 5 and 6. |
| `p2_fixedb.py`, `fixedb_cv*.json` | Fixed-b critical values, used only for auxiliary statistics that the runs also record. |

## Seeds

Replication r of simulation job `<label>` uses `numpy.random.default_rng([crc32('p2|calib|<label>'), r])`, so
any replication can be rerun on its own. The paper uses replications 75 to 274 of the four null designs, the two misspecified-response designs and the
two misspecified-volatility designs, and
replications 0 to 29 (estimator design) or 0 to 39 (implied-variance design) of the power cells.

## Checks

Run in a clean copy of this repository: the calibration reproduces the saved calibration to rounding error;
replication 75 of the implied-variance design, rerun from scratch, reproduces the saved per-origin series and
t-statistics to single-precision rounding; and the scripts above reproduce every number in Tables 1-5, S.1, S.2 and
S.3, Figures 1 and 2, and the Monte Carlo statements of Section 2, Section 6.2 and Supplement S4 from the
saved runs.

## Licence

The code is released under the MIT licence (see `LICENSE`). The data are not redistributed; see `data/README.md`.
