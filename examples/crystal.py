"""Which temperature gives a smooth film? Atoms that land on a crystal and jump, one by one."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from surfgrowth import Crystal, grow

IMAGE = Path(__file__).parents[1] / "docs" / "images" / "crystal.png"
LAYERS, SIZE = 15, 128
TEMPERATURES = np.arange(120, 301, 20)
SHOW = (120, 200, 300)
RATES = {0.01: "#2878d8", 1.0: "#d1495b"}


def film(temperature: float, rate: float) -> Crystal:
    """Return a metal as copper: an atom jumps easily, and to go down a step is a bit harder."""
    return Crystal(temperature, rate, hop=0.42, bond=0.25, step=0.09, funnel=True)


def main() -> None:
    cases = [(t, rate) for rate in RATES for t in TEMPERATURES]
    with ThreadPoolExecutor(4) as pool:
        films = pool.map(
            lambda case: grow(film(*case), (SIZE, SIZE), [LAYERS], runs=3, seed=0), cases
        )
        films = dict(zip(cases, films, strict=True))

    figure, axes = plt.subplot_mosaic(
        [["cold", "warm", "hot", "width"]], figsize=(12.6, 3.3),
        width_ratios=(1, 1, 1, 1.45), layout="constrained",
    )  # fmt: skip
    for name, temperature in zip(("cold", "warm", "hot"), SHOW, strict=True):
        heights = films[temperature, 0.01].heights[0]
        ax = axes[name]
        picture = ax.imshow(heights - LAYERS, cmap="cividis", vmin=-4, vmax=4)
        ax.set(xticks=[], yticks=[], title=f"{temperature} K")
    figure.colorbar(picture, ax=[axes["hot"]], label="height (layers)", shrink=0.85)
    ax = axes["width"]
    for rate, color in RATES.items():
        width = [films[t, rate].width[0] for t in TEMPERATURES]
        error = [films[t, rate].width_error[0] for t in TEMPERATURES]
        name = "1 layer in a second" if rate == 1 else "1 layer in 100 seconds"
        ax.errorbar(TEMPERATURES, width, error, fmt="o-", color=color, ms=5, lw=1.5, label=name)
        print(name, dict(zip(TEMPERATURES.tolist(), np.round(width, 2).tolist(), strict=True)))
    ax.set(xlabel="temperature (K)", ylabel="roughness (layers)", ylim=(0, None))
    ax.set_title(f"after {LAYERS} layers")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left")
    figure.savefig(IMAGE, dpi=130)


if __name__ == "__main__":
    main()
