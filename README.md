# Protein variant selection and inference after selection

Protein screens can measure thousands of variants, while a follow-up experiment can test only a few. This project studies two linked decisions: which variant to measure next when the budget is limited, and what can be inferred about a variant after it has been selected. The work combines retrospective replay on published protein measurements with mathematical analysis and simulation.

## Variant selection

In a retrospective replay, each policy chooses a variant from a measured panel and receives only that variant's fitness value. The remaining values stay hidden until evaluation. The comparison uses a frozen ESM-2 score, Bayesian linear regression with Student-t predictions, and acquisition policies that either exploit or explore the panel.

The corrected Phase II study used ten newly selected development proteins. At a budget of 40 measurements, ranking by the frozen ESM-2 score reached a mean tail depth of **2.253**, compared with **1.937** for random selection. Higher tail depth means that the best variant found sits further into the high-fitness tail of its panel. An online probe statistic also tracked which of two predictive models would perform better on unrevealed candidates, with protein-level Spearman correlations of **0.806** at budget 20 and **0.939** at budget 40. When the probes counted against the measurement budget, the tested probe-guided policy did not improve on frozen-score ranking. That result makes the frozen model a useful benchmark and identifies the cost that a future adaptive policy would need to recover.

An audit found that labels and features had been misaligned in the original learned-policy runs. The Phase II results shown here are the corrected development comparison. The frozen-score and random policies were unaffected because they do not fit revealed labels. The separate 20-protein Phase II final set has not been used in this analysis.

![Policy performance across measurement budgets](figures/phase2/budget_curves_development.png)

The figure shows three representative policies on the ten newly selected development proteins, matching the budget-40 values above. Runs are averaged within each protein before the protein means are combined. The [selection summary table](results/phase2/development_summary.csv) contains all tested policies.

The [probe diagnostic figure](figures/phase2/trust_score_validity_development.png) combines all 22 development proteins. The [probe summary table](results/phase2/trust_validity_summary.csv) includes the ten-protein results reported above.

## SELECTFIT

Selecting a promising variant also changes the interpretation of its uncertainty interval. SELECTFIT examines inference for the selected variant relative to matched wild type. It combines selection-aware intervals, covariance calculations for a shared wild-type measurement, and checks that confirmation measurements are physically independent of discovery measurements.

Across 27 core simulation settings, fixed-horizon independent confirmation attained coverage from **0.943 to 0.956** against a nominal 0.95 target. Reusing the measurements that selected the winner could give much lower coverage. The numerical implementation uses the structure of the shared-reference covariance and is checked against dense calculations.

![Coverage and interval width in SELECTFIT simulations](figures/selectfit/coverage_width_tradeoff.png)

The figure compares coverage across 27 settings spanning three signal patterns, three candidate-pool sizes, and Gaussian, heteroscedastic, or shared-batch errors. Dots show the median, lines show the range, and the right column shows median interval width. The [SELECTFIT simulation table](results/selectfit/simulation_results.csv) gives each result by setting and method.

## Code and data

Good places to start in the code are the [replay](src/protein_discovery/replay.py), [Bayesian surrogate](src/protein_discovery/surrogates.py), [probe comparison](src/protein_discovery/probe_trust.py), and SELECTFIT [inference](src/protein_discovery/selectfit/inference.py) and [numerical routines](src/protein_discovery/selectfit/numerics.py). The [row-alignment tests](tests/test_row_alignment.py) check the correction that matters for the variant-selection analysis. The focused tests use synthetic inputs so they run from a fresh checkout:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -ra
```

The summary tables record the measured-data and simulation results. The assays came from [ProteinGym v1.3](https://zenodo.org/records/15293562), and the frozen protein model is [ESM-2](https://github.com/Biohub/esm-archive). Raw assay downloads and model weights are obtained from those sources. To run the model-weight code, install the optional `plm` dependencies with `python -m pip install -e ".[plm]"`.

The tests check the core implementation on synthetic data. The result tables provide the study-level comparisons, including the corrected Phase II analysis and SELECTFIT operating characteristics.

To regenerate the variant-selection figure from the included summary table, install the optional plotting dependency with `python -m pip install -e ".[plot]"`, then run `python scripts/plot_variant_selection.py`.

The same plotting dependency can regenerate the SELECTFIT figure with `python scripts/plot_selectfit.py`.
