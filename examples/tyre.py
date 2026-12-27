"""Which tyre holds the car on a wet road, against the temperature.

The water stops the rubber from sticking to the road, but not from braking: the stones shake the
rubber, and it gets warm inside. The same rubber can be good in winter and bad on a race track.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from surfgrowth import Rubber, random_surfaces, self_affine, slide

IMAGE = Path(__file__).parents[1] / "docs" / "images" / "tyre.png"
DATA = Path(__file__).parent / "data"
COLORS, INK = {"normal": "#2878d8", "racing": "#d8552b"}, "#3b3a37"
SIZE, PIXEL = 256, 8e-5  # pixels, and metres
ROAD = self_affine(roughness=3e-4, length=1e-3, hurst=0.8)  # hills of a millimetre
PRESSURE = 3e5  # Pa, the air of the tyre
TEMPERATURES = np.arange(-10, 101, 10)
SPEEDS = np.logspace(-4, 1, 11)  # m/s, how fast it slides, not how fast the car goes
BRAKE = 1.0  # m/s


def table(name: str, glass: float) -> Rubber:
    """Read a rubber. It gets softer because the road stretches it, as they measured."""
    values = np.loadtxt(DATA / f"{name}.csv", delimiter=",", skiprows=1).T
    return Rubber(*values, temperature=20, glass=glass).softer(0.175, 0.389)


def main() -> None:
    rubbers = {"normal": table("tread", -50), "racing": table("racing", -15)}
    roads = random_surfaces(ROAD, SIZE, pixel=PIXEL, runs=4, seed=0)

    def friction(case: tuple[str, float, float]) -> float:
        name, temperature, speed = case
        rubber = rubbers[name].at(temperature)
        found = [slide(road, PIXEL, PRESSURE, rubber, speed).friction for road in roads]
        return float(np.mean(found))

    with ThreadPoolExecutor(8) as pool:
        warm = {n: list(pool.map(friction, [(n, t, BRAKE) for t in TEMPERATURES])) for n in rubbers}
        fast = {n: list(pool.map(friction, [(n, 20.0, v) for v in SPEEDS])) for n in rubbers}
    print("temperature (C)   normal   racing")
    for temperature, *both in zip(TEMPERATURES, *warm.values(), strict=True):
        print(f"{temperature:15d} {both[0]:8.2f} {both[1]:8.2f}")

    figure, axes = plt.subplots(
        1, 3, figsize=(12, 4.2), layout="constrained", width_ratios=[1, 1.2, 1.2]
    )
    contact = slide(roads[0], PIXEL, PRESSURE, rubbers["normal"], BRAKE)
    print(f"normal at 20 C: it touches {100 * contact.area:.1f} % of the road")
    part = slice(0, 128)
    side = 128 * PIXEL * 1e3
    greys = LinearSegmentedColormap.from_list("road", ["#55524d", "#efece6"])
    axes[0].imshow(roads[0][part, part], cmap=greys, extent=(0, side, 0, side), origin="lower")
    rows, columns = np.nonzero(contact.touch[part, part])
    axes[0].scatter(*((np.array([columns, rows]) + 0.5) * PIXEL * 1e3), s=5, c="#d8552b", lw=0)
    axes[0].annotate(
        "", (0.8, -0.05), (0.2, -0.05), xycoords="axes fraction",
        arrowprops={"arrowstyle": "->", "color": INK, "lw": 1.5},
    )  # fmt: skip
    axes[0].set(xticks=[], yticks=[], title="where it touches 1 cm of road")
    axes[0].set_xlabel("the rubber slides", labelpad=18)
    for name, color in COLORS.items():
        axes[1].plot(TEMPERATURES, warm[name], "o-", color=color, lw=2, ms=5, label=f"{name} tyre")
        axes[2].plot(SPEEDS, fast[name], "o-", color=color, lw=2, ms=5, label=f"{name} tyre")
    axes[1].set(xlabel="temperature (°C)", title="sliding at 1 m/s", xlim=(-12, 102))
    axes[2].set(xlabel="speed of sliding (m/s)", title="at 20 °C", xscale="log")
    for ax in axes[1:]:
        ax.set(ylabel="coefficient of friction", ylim=(0, None))
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    for ax in axes:
        ax.title.set_fontsize(11)
    figure.savefig(IMAGE, dpi=130)


if __name__ == "__main__":
    main()
