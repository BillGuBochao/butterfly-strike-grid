"""Test adjacent-strike butterfly inequalities on the primary paired quote draws."""
import argparse
from pathlib import Path

import experiment as sim
import numpy as np
import pandas as pd


def butterflies_on_grid(grid, design):
    strikes = np.linspace(sim.LOW, sim.HIGH, grid)
    step = strikes[1] - strikes[0]
    prices = sim.bs(strikes, .25)
    features = sim.features(strikes, design.width)
    base = np.diff(prices, n=2) / step**2
    basis = np.diff(features, n=2, axis=0) / step**2
    return strikes, step, prices, features, base, basis, basis @ design.inv_transpose


def evaluate(design, coefs):
    curvature = design.prior_curv + design.curv_basis @ coefs
    price_error = design.price_diff + design.price_basis @ coefs
    strikes, base, basis = design.butterflies[1.]
    costs = base + basis @ coefs
    mid = np.argmin(costs)
    return dict(
        price_rmse_cents=100*np.sqrt(np.mean(price_error**2)),
        worst_curvature=max(0., -curvature.min()),
        negative_share=np.mean(curvature < -sim.TOL),
        offgrid_curvature_fail=bool(np.any(curvature < -sim.TOL)),
        butterfly_credit_cents=max(0., -100*costs[mid]),
        butterfly_center=strikes[mid],
    )


def summarize(rows):
    summaries = []
    for grid, group in rows.groupby('grid'):
        row = dict(grid=grid, spacing=group.spacing.iloc[0], draws=len(group))
        for flag in ('constraint_pass', 'offgrid_curvature_fail', 'false_pass'):
            valid = group[flag].dropna()
            row[flag+'_count'] = int(valid.sum()) if len(valid) else np.nan
        for key in ('worst_curvature', 'negative_share', 'butterfly_credit_cents', 'price_rmse_cents'):
            for quantile, name in ((.25,'q25'), (.5,'median'), (.75,'q75'), (.95,'q95'), (1.,'max')):
                row[key+'_'+name] = group[key].quantile(quantile)
        row['butterfly_over_1cent_count'] = int((group.butterfly_credit_cents > 1).sum())
        row['butterfly_over_0p01cent_count'] = int((group.butterfly_credit_cents > .01).sum())
        row['min_normalized_adjacent_cost'] = group.min_normalized_adjacent_cost.min()
        row['max_direct_check_discrepancy'] = group.direct_check_discrepancy.max()
        summaries.append(row)
    return pd.DataFrame(summaries)


def run(seeds, out):
    noise, width = sim.SCENARIOS[0]
    design = sim.Design(width)
    grids = {grid: butterflies_on_grid(grid, design) for grid in sim.GRIDS}
    clean = sim.truth(sim.QUOTES)
    rows = []
    for seed in range(seeds):
        rng = np.random.default_rng(sim.MASTER_SEED + seed)
        quotes = clean + noise*rng.standard_normal(len(clean))
        unconstrained = design.readout @ (quotes - design.prior_obs)
        metadata = dict(seed=seed, noise=noise, width=width)
        rows.append(dict(**metadata, grid=0, spacing=np.nan, mode='none',
                         constraint_pass=None, false_pass=None,
                         min_normalized_adjacent_cost=np.nan, direct_check_discrepancy=np.nan,
                         **evaluate(design, unconstrained)))
        for grid, grid_values in grids.items():
            strikes, step, prices, features, base, basis, whitened_basis = grid_values
            gap_at_start = base + basis @ unconstrained
            shift, _ = sim.hard_projection(whitened_basis, gap_at_start)
            coefs = unconstrained + design.inv_transpose @ shift
            # Independent evaluation through actual three-strike portfolio prices.
            fitted = prices + features @ coefs
            direct = (fitted[:-2] - 2*fitted[1:-1] + fitted[2:]) / step**2
            discrepancy = np.max(np.abs(direct - (base + basis @ coefs)))
            if discrepancy > 2e-11 or direct.min() < -1e-8:
                raise RuntimeError(f'Grid check failed at seed {seed}, grid {grid}')
            metrics = evaluate(design, coefs)
            constraint_pass = bool(np.all(direct >= -sim.TOL))
            rows.append(dict(**metadata, grid=grid, spacing=step, mode='hard_discrete',
                             constraint_pass=constraint_pass,
                             false_pass=constraint_pass and metrics['offgrid_curvature_fail'],
                             min_normalized_adjacent_cost=direct.min(),
                             direct_check_discrepancy=discrepancy, **metrics))
    draws = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    draws.to_csv(out/'discrete_runs.csv', index=False)
    summary = summarize(draws)
    summary.to_csv(out/'discrete_summary.csv', index=False)
    print(summary[['grid','constraint_pass_count','false_pass_count',
                   'butterfly_credit_cents_median','butterfly_over_1cent_count',
                   'price_rmse_cents_median']].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, default=120)
    parser.add_argument('--out', type=Path, default=sim.ROOT/'outputs')
    args = parser.parse_args()
    run(args.seeds, args.out)
