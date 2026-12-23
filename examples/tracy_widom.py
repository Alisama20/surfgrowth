"""The heights of a growing surface have the statistics of the eigenvalues of random matrices.

The distribution is not a Gaussian, and it remembers the start: a flat surface and one that grows
from a point have different ones. The lines are the exact results, without any fit.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from surfgrowth import SingleStep, grow, tracy_widom

IMAGES = Path(__file__).parent.parent / "docs" / "images"
TIME = 400


def main():
    flat = grow(SingleStep(), 4096, [TIME], runs=600, seed=1).heights.ravel()
    x = np.arange(2 * TIME + 200)
    point = grow(SingleStep(), len(x), [TIME], runs=6000, seed=2, start=abs(x - len(x) // 2))
    middle = point.heights[:, len(x) // 2]

    fig, axis = plt.subplots(figsize=(7.5, 4), layout="constrained")
    values = np.linspace(-6, 4, 201)
    for heights, beta, scale, colour, name in (
        (flat, 1, 0.5, "#2a78d6", "from a flat surface"),
        (middle, 2, 0.5 ** (1 / 3), "#e34948", "from a point"),
    ):
        # The heights are t / 2 - scale * t**(1/3) * x, where x has the exact distribution.
        places, count = np.unique(heights, return_counts=True)
        size = scale * TIME ** (1 / 3)
        scaled = (TIME / 2 - places) / size
        density = count / count.sum() * size / np.diff(places).min()
        axis.semilogy(scaled, density, "o", color=colour, ms=5, label=f"simulation, {name}")
        axis.semilogy(values, tracy_widom(values, beta)[0], color=colour, lw=1.5)
        rest = heights - heights.mean()
        exact = {1: (-0.2935, 1.6078), 2: (-0.2241, 0.8132)}[beta]
        print(
            f"{name}: variance {rest.var() / size**2:.3f} ({exact[1]:.3f}),"
            f" skewness {(rest**3).mean() / rest.std() ** 3:.3f} ({exact[0]:.3f})"
        )
    axis.set(
        xlabel=r"$(t/2 - h)$ in units of $t^{1/3}$",
        ylabel="probability density",
        ylim=(1e-5, 1),
        xlim=(-6, 4),
    )
    axis.legend(frameon=False, loc="lower center")
    axis.spines[["top", "right"]].set_visible(False)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "tracy_widom.png", dpi=110)


if __name__ == "__main__":
    main()
