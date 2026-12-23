"""Thickness of a film on a substrate that repels its surface with a force 1 / h**(p + 1).

Without noise the thickness grows with the exponent 1 / (p + 2). The noise makes the surface hit
the substrate, which also pushes it away with the exponent 1/4. The larger one wins.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from surfgrowth import Continuum, Wall, fit_power, grow, log_times

IMAGES = Path(__file__).parent.parent / "docs" / "images"
POWERS = (0, 0.5, 1, 1.5, 2, 2.5, 3, 4)


def main():
    times = log_times(1, 3000, 25)
    fig, (films, chart) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    laws = []
    for power in POWERS:
        model = Continuum(wall=Wall(power=power), step=0.1)
        film = grow(model, 256, times, runs=64, seed=1)
        law = fit_power(times, film.height, low=100, error=film.height_error)
        laws.append(law)
        print(f"p = {power}: {law.exponent:.3f} +- {law.error:.3f}")
        if power in (0, 1, 4):
            colour = {0: "#154a8a", 1: "#2a78d6", 4: "#e34948"}[power]
            films.loglog(times, film.height, color=colour, lw=2, label=f"p = {power}")
    films.set(xlabel="time", ylabel="thickness")
    films.legend(frameon=False)

    p = np.linspace(0, 4.2, 100)
    chart.plot(p, 1 / (p + 2), color="0.6", ls="--", label="1 / (p + 2)")
    chart.plot(p, np.maximum(1 / (p + 2), 1 / 4), color="0.2", label="the larger of this and 1/4")
    chart.errorbar(
        POWERS,
        [law.exponent for law in laws],
        [law.error for law in laws],
        fmt="o",
        color="#2a78d6",
        label="simulation",
    )
    chart.set(xlabel="p", ylabel="exponent of the thickness", ylim=(0.1, 0.55))
    chart.legend(frameon=False)
    for axis in (films, chart):
        axis.spines[["top", "right"]].set_visible(False)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "wetting.png", dpi=110)


if __name__ == "__main__":
    main()
