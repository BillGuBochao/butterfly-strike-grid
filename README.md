# Butterfly arbitrage between strike checkpoints

This repository studies whether a smooth option-pricing curve can pass every convexity check used in training and still assign a negative price to a butterfly between checks. It includes the simulation, independent numerical verification, and figure sources for the manuscript *Butterfly Arbitrage Between Strike Checkpoints*.

Each of 120 synthetic datasets contains 20 noisy European call prices from $80 to $120 at one expiration. Within each dataset, all fits use the same quotes. Grid size controls the number of strike locations where training checks curvature. A one-dollar-wing butterfly centered at strike *K* buys the calls at *K*−1 and *K*+1 and sells two at *K*. A negative model price gives an upfront credit for a nonnegative payoff.

## Primary results

For each fitted curve, the audit finds the largest model credit over 4,096 butterfly centers. Counts apply a strict cutoff of **more than one cent per share**, using the unrounded value. The first row is the matched fit with the same ridge penalty and no curvature checks.

| Strike checkpoints | Spacing ($) | Median largest credit (¢/share) | Median price RMSE (¢/share) | Datasets above 1¢ |
|---:|---:|---:|---:|---:|
| None | — | 8.70 | 8.39 | 120/120 |
| 5 | 10.00 | 6.86 | 8.03 | 120/120 |
| 9 | 5.00 | 6.53 | 7.48 | 119/120 |
| 17 | 2.50 | 2.63 | 6.46 | 115/120 |
| 33 | 1.25 | 0.24 | 6.14 | 0/120 |
| 65 | 0.625 | 0.00 | 6.13 | 0/120 |
| 129 | 0.3125 | 0.00 | 6.12 | 0/120 |

With 33 checks, the largest one-dollar-wing credit across all primary fits was 0.619¢. All 120 curves still had measurable negative curvature off-grid with 129 checks. The findings describe this synthetic process, model, strike interval, and spread width.

## Reproduce the study

Use CPython 3.12 and the pinned dependencies in [requirements.txt](requirements.txt). Start in the repository root.

~~~sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
~~~

In Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Generated files are written to `outputs/`. The runner uses one BLAS thread and fixed random seeds. Data are synthetic and generated locally. For a short trial of the core simulation, use `python experiment.py --seeds 10 --out quick_test`. The selected example, report figures and published verification use the full 120 draws.

| Script | Result |
|---|---|
| [experiment.py](experiment.py) | Generates quotes, fits the price prior plus 25 Gaussian basis functions, and saves parameters and diagnostics for 6,240 baseline, soft-penalty, and exact-constraint fit records across four scenarios. |
| [summarize.py](summarize.py) | Computes distribution summaries, matched bootstrap intervals, and the representative draw. |
| [discrete_checks.py](discrete_checks.py) | Repeats the primary experiment with nonnegative butterflies enforced on each adjacent triple of check strikes. |
| [verify.py](verify.py) | Audits saved coefficients with independent option prices, primal–dual certificates, finite differences and a finer grid. |
| [wing_widths.py](wing_widths.py) | Reprices butterflies with $0.25, $0.50, $1 and $2.50 half-widths. |
| [figures.py](figures.py) | Plots grid sensitivity and an example comparing 5 and 65 checks, in PNG and vector PDF. |
| [paper_figures.py](paper_figures.py) | Rebuilds both manuscript figures from the simulation, including the 5- versus 9-check example. |
| [report.py](report.py) | Creates a supplementary four-page note in `outputs/Strike_Grid_Research.pdf` with Matplotlib’s bundled fonts. |

The ready-to-use manuscript figures are in [paper_figures/](paper_figures/). Run `pdflatex -halt-on-error preview.tex` from that directory with a LaTeX installation containing TikZ, geometry and the standard Times fonts (PSNFSS). To view the data-regenerated copies, use the same command from `outputs/paper_figures/` after `python reproduce.py`. Python generates all experimental results and the supplementary note without LaTeX.

## Published summaries

| File | Contents |
|---|---|
| [summary.csv](published/summary.csv) | Grid-by-scenario medians, quartiles, maxima, failure counts and exact binomial intervals. |
| [paired.csv](published/paired.csv) | Within-dataset differences (second grid minus first) and 95% paired percentile bootstrap intervals. |
| [discrete_summary.csv](published/discrete_summary.csv) | Adjacent-price constraint results and direct repricing checks. |
| [wings_summary.csv](published/wings_summary.csv) | Worst credits and threshold counts at each butterfly width. |
| [verification.txt](published/verification.txt) | Independent numerical checks of grid resolution, curvature, pricing, and solver accuracy. |

The runner also generates per-fit `runs.csv` and `weights.csv`, per-quote `quotes.csv`, individual results for both sensitivity audits, and the plotted data. Primary entries use `noise=0.10` dollars, `width=2.5` strike dollars and `mode=soft`, with `mode=none, grid=0` for the baseline. The 120 seeds are 73021 through 73140. Observed price equals clean price plus `noise × standardized_noise`. The same standardized draws are reused across scenarios. The 6,240 records include soft and hard solutions that coincide.

Price RMSE compares fitted and clean prices at 4,096 midpoint strikes in cents per share. IV RMSE covers 401 midpoint strikes and measures annualized implied-volatility error in percentage points. `iv_invalid` counts prices excluded from IV inversion. All primary IV inversions were valid. A curvature failure is a value below −0.000001 per dollar. `false_pass` identifies a fit that passes all enforced checks and fails on the held-out curvature grid. `worst_curvature` gives the magnitude of the deepest negative curvature, or zero.

The primary loss equals half the mean squared quote error plus 0.00005 times the sum of squared weights and ten times the mean negative-curvature shortfall at the check strikes. The grid includes its endpoints. The soft solution can be certified by the exact-grid Lagrange multipliers. Remaining cases use a slack-variable formulation. The adjacent-price sensitivity enforces all adjacent three-strike inequalities exactly on its own grid.

## References

- Ackerer, Tagasovska and Vatter (2020). *Deep Smoothing of the Implied Volatility Surface*. NeurIPS 2020. [arXiv:1906.05065](https://arxiv.org/abs/1906.05065)
- Gatheral and Jacquier (2014). *Arbitrage-free SVI volatility surfaces*. Quantitative Finance. [arXiv:1204.0646](https://arxiv.org/abs/1204.0646)
