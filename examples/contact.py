"""Press a flat metal on a real film, to see where they touch and how well the current goes.

The image is one of a dataset with an open license, see ``examples/data``. Its twins have the same
waves and the same heights, but in other places. So what is different comes from its grains.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from surfgrowth import Scan, press, twins

HERE = Path(__file__).parent
IMAGE = HERE.parent / "docs" / "images" / "contact.png"
BLUE, RED = "#2878d8", "#d1495b"
MODULUS = 100.0  # GPa, of the contact
PRESSURES = np.geomspace(0.03, 3, 7)  # GPa


def main() -> None:
    data = np.load(HERE / "data" / "film.npz")
    scan = Scan(data["picometres"] / 1000, float(data["pixel"]), 1.0).level(2)  # nm
    others = twins(scan, 4, seed=0)
    films = [scan.heights, *others]
    contacts = {}

    def both(case: tuple[int, int]) -> tuple[float, float]:
        k, p = case
        contacts[case] = press(films[k], scan.pixel, PRESSURES[p], MODULUS)
        # With a resistivity of 1 it is a length in nm: the material with the same resistance.
        return contacts[case].area, contacts[case].resistance(1.0)

    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(both, np.ndindex(len(films), len(PRESSURES))))
    area, path = np.array(found).T.reshape(2, len(films), len(PRESSURES))

    print("pressure (GPa)   touches (%): film, twins     extra path (nm): film, twins")
    for k, p in enumerate(PRESSURES):
        print(
            f"{p:10.2f} {100 * area[0, k]:14.2f} {100 * area[1:, k].mean():8.2f} +- "
            f"{100 * area[1:, k].std():.2f} {path[0, k]:16.1f} {path[1:, k].mean():8.1f} +- "
            f"{path[1:, k].std():.1f}"
        )

    figure, axes = plt.subplots(1, 4, figsize=(13, 3.4), layout="constrained")
    show = 4
    reach = 2.5 * scan.roughness
    for ax, film, touch, name in (
        (axes[0], films[0], contacts[0, show], "the film"),
        (axes[1], films[1], contacts[1, show], "one of its twins"),
    ):
        ax.imshow(film, cmap="Greys_r", vmin=-reach, vmax=reach)
        spots = np.ma.masked_equal(touch.pressure > 0, 0)
        ax.imshow(spots, cmap="autumn", vmin=1, vmax=2)
        ax.set(xticks=[], yticks=[], title=name)
        ax.set_xlabel(f"it touches in {100 * touch.area:.1f} %")
    for ax, values, label in (
        (axes[2], 100 * area, "part that touches (%)"),
        (axes[3], path, "resistance / resistivity (nm)"),
    ):
        ax.plot(PRESSURES, values[0], "o-", color=RED, ms=5, label="film")
        low, high = values[1:].min(axis=0), values[1:].max(axis=0)
        ax.fill_between(PRESSURES, low, high, color=BLUE, alpha=0.35, lw=0, label="4 twins")
        ax.set(xscale="log", yscale="log", xlabel="pressure (GPa)", ylabel=label)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    figure.savefig(IMAGE, dpi=130)


if __name__ == "__main__":
    main()
