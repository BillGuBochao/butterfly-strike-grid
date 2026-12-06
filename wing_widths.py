"""Reprice three-leg butterflies across four wing widths using the saved primary fits."""
import argparse
from pathlib import Path

from verify import basis, call, samples
import numpy as np
import pandas as pd


HALF_WIDTHS = (0.25, 0.50, 1.0, 2.5)
KEYS = ["mode", "grid", "seed"]
THRESHOLDS = {"over_1_cent": 1., "over_0p01_cent": .01, "over_1e_minus6_cent": 1e-6}


def audit(out):
    weights = pd.read_csv(out / "weights.csv").query(
        "noise == 0.10 and width == 2.5 and (mode == 'soft' or mode == 'none')"
    )
    expected = pd.read_csv(out / "runs.csv").query(
        "noise == 0.10 and width == 2.5 and (mode == 'soft' or mode == 'none')"
    )
    columns = [f"w{i:02d}" for i in range(25)]
    records = []
    for half_width in HALF_WIDTHS:
        k = samples(80. + half_width, 120. - half_width, 4096)
        # Independently price all three legs, then combine the fitted call prices.
        legs = [(call(x, .25)[:, None], basis(x, 2.5)) for x in (k - half_width, k, k + half_width)]
        for start in range(0, len(weights), 32):
            batch = weights.iloc[start:start+32]
            coef = batch[columns].to_numpy().T
            left, middle, right = [prior + features @ coef for prior, features in legs]
            costs = left + right - 2 * middle
            minima = np.argmin(costs, axis=0)
            result = batch[KEYS].copy()
            result["half_width_dollars"] = half_width
            result["lowest_cost_center"] = k[minima]
            result["worst_credit_cents"] = 100 * np.maximum(0., -costs[minima, np.arange(len(batch))])
            records.append(result)
    runs = pd.concat(records, ignore_index=True)
    for threshold_name, cutoff in THRESHOLDS.items():
        runs[threshold_name] = runs.worst_credit_cents > cutoff

    for half_width, column in ((1., "butterfly_credit_cents"), (2.5, "butterfly_2p5_credit_cents")):
        subset = runs.loc[runs.half_width_dollars == half_width]
        result = subset.merge(expected[KEYS+[column]], on=KEYS, validate="one_to_one", how="outer", indicator=True)
        assert result["_merge"].eq("both").all()
        error = np.abs(result.worst_credit_cents - result[column]).max()
        assert error < 1e-8, error
        for name, cutoff in THRESHOLDS.items():
            assert result[name].eq(result[column] > cutoff).all()
        print(f"Wings ±${half_width:g}: {len(result)} paired fits, max difference = {error:.3g} cents.")

    groups = runs.groupby(["mode", "grid", "half_width_dollars"], as_index=False, sort=True)
    summary = groups.agg(
        fits=("seed", "size"),
        median_credit_cents=("worst_credit_cents", "median"),
        max_credit_cents=("worst_credit_cents", "max"),
        **{name: (name, "sum") for name in THRESHOLDS}
    )
    runs.to_csv(out / "wings_runs.csv", index=False)
    summary.to_csv(out / "wings_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent/"outputs")
    audit(parser.parse_args().out)
