"""Regenerate the two single-expiration manuscript figures from the simulation."""
import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd

import experiment as sim

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "paper_figures"
SEED = 92
NOISE = 0.10
WIDTH = 2.5


def coordinates(x, y, x_precision, y_precision):
    pairs = [f"({k:.{x_precision}f},{value:.{y_precision}f})" for k, value in zip(x, y)]
    return "\n" + "\n".join(
        "            " + " ".join(pairs[i:i + 5]) for i in range(0, len(pairs), 5)
    ) + "\n        "


def replace_plot(tex, style, data, count=1):
    """Keep the original TikZ layout, replacing the selected series by fresh coordinates."""
    pattern = r"(\\draw\[" + style + r"\] plot coordinates \{).*?(\};)"
    matches = len(re.findall(pattern, tex, flags=re.DOTALL))
    if matches != count:
        raise ValueError(f"Expected {count} {style} series in the TikZ source, found {matches}")
    values = iter(data)
    return re.sub(pattern, lambda m: m[1] + next(values) + m[2], tex, flags=re.DOTALL)


def replace_once(tex, pattern, fn):
    updated, count = re.subn(pattern, fn, tex, flags=re.DOTALL)
    if count != 1:
        raise ValueError(f"Expected exactly one match for {pattern!r}, found {count}")
    return updated


def design_panel(quotes, dest):
    tex = (SOURCE / "design_figure.tex").read_text()
    strikes = np.arange(80., 121.)
    for style, prices in (("low", sim.bs(strikes, .15)),
                          ("high", sim.bs(strikes, .35)),
                          ("mean", sim.truth(strikes))):
        tex = replace_plot(tex, style, [coordinates(strikes, prices, 0, 5)])
    points = [f"{x:.6f}/{100*NOISE*eps:.5f}" for x, eps in
              zip(quotes.strike, quotes.standardized_noise)]
    tex = replace_once(tex, r"(\\foreach \\kk/\\err in \{).*?(\}\{)",
                       lambda match: match[1] + "\n          " +
                       ",\n          ".join(", ".join(points[i:i + 4]) for i in range(0, len(points), 4)) +
                       match[2])
    (dest / "design_figure.tex").write_text(tex)


def fitted(weights, k, curvature=False):
    return sim.bs(k, .25, curvature) + sim.features(k, WIDTH, curvature) @ weights


def cost(weights, k):
    return 100*(fitted(weights, k - 1.) - 2*fitted(weights, k) + fitted(weights, k + 1.))


def result_panel(weights, dest):
    tex = (SOURCE / "report_figure.tex").read_text()
    curv_strikes = np.linspace(110., 120., 51)
    centers = np.linspace(110., 119., 46)
    for n, style, color in ((5, "five", "gridFive"), (9, "nine", "gridNine")):
        w = weights.loc[weights.grid == n].filter(regex=r"^w\d+$").to_numpy()
        if len(w) != 1:
            raise ValueError(f"Expected exactly one {n}-point fit for draw {SEED}")
        w = w[0]
        tex = replace_plot(tex, style, [coordinates(curv_strikes, fitted(w, curv_strikes, True), 1, 5),
                                        coordinates(centers, cost(w, centers), 1, 3)], count=2)
        # The paper marks the checkpoints on the curvature panel, including the node at 115.
        for k in (110, 120) if n == 5 else (110, 115, 120):
            q = fitted(w, np.array([float(k)]), True).item()
            pattern = (rf"(\\draw\[fill=[^\]]*{color}[^\]]*\] \({k},)[-\d.]+"
                       r"(\) circle\[radius=[^\]]+\];)")
            tex = replace_once(tex, pattern, lambda m: m[1] + f"{q:.5f}" + m[2])
        spread_price = cost(w, np.array([115.])).item()
        tex = replace_once(tex, rf"(\\fill\[{color}\] \(115,)[-\d.]+(\) circle)",
                           lambda m: m[1] + f"{spread_price:.3f}" + m[2])
        tex = replace_once(tex, rf"(\\node\[anchor=[^\]]*text={color}[^\]]*\] at [^;]*?\{{\\\()[+\-\d.]+(\\\)\}};)",
                           lambda m: m[1] + f"{spread_price:+.2f}" + m[2])
    (dest / "report_figure.tex").write_text(tex)


def generate(directory):
    quotes = pd.read_csv(directory / "quotes.csv").query("seed == @SEED").sort_values("strike")
    if len(quotes) != 20:
        raise ValueError(f"The figures require the 20 quote errors for draw {SEED}.")
    weights = pd.read_csv(directory / "weights.csv").query(
        "seed == @SEED and mode == 'soft' and width == @WIDTH and noise == @NOISE"
    )
    dest = directory / "paper_figures"
    dest.mkdir(exist_ok=True)
    design_panel(quotes, dest)
    result_panel(weights, dest)
    (dest / "preview.tex").write_text((SOURCE / "preview.tex").read_text())
    print(f"Rebuilt the manuscript's two vector figures in {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "outputs")
    generate(parser.parse_args().data)
