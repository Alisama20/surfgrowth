"""Press a rubber seal on a rough metal until the water does not get out.

The rubber touches the rough metal only in some spots, and the water finds a way between them. With
more pressure there are fewer ways, and at some point there are none.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from surfgrowth import press, random_surfaces, self_affine

IMAGE = Path(__file__).parents[1] / "docs" / "images" / "seal.png"
BLUE, GREY = "#2878d8", "#d9d4cc"
SIZE, SIDE = 512, 256.0  # pixels, and micrometres
ROUGHNESS = 1.0  # micrometres
MODULUS = 10 / (1 - 0.5**2)  # MPa, of a rubber that does not change its volume
PRESSURES = np.arange(0.2, 1.61, 0.2)  # MPa
SURFACES = 6
WATER = 1e-3  # Pa s
RING, WIDTH = 100.0, 1.0  # millimetres: length of the seal, and width of the contact


def millilitres(leak: float) -> float:
    """Return what gets out of the ring in a day with a bar, from the leak of a square in um^3."""
    return leak * 1e-18 * 1e5 * RING / WIDTH * 86400 * 1e6


def main() -> None:
    pixel = SIDE / SIZE
    metals = random_surfaces(
        self_affine(ROUGHNESS, SIDE / 40, 0.8), SIZE, pixel=pixel, runs=SURFACES, seed=4
    )

    def water(case: tuple[int, int]) -> tuple[float, float]:
        contact = press(metals[case[0]], pixel, PRESSURES[case[1]], MODULUS)
        return contact.area, millilitres(contact.leak(WATER))

    with ThreadPoolExecutor(8) as pool:
        found = list(pool.map(water, np.ndindex(SURFACES, len(PRESSURES))))
    area, leak = np.array(found).T.reshape(2, SURFACES, len(PRESSURES))
    print("pressure (MPa)   touches (%)   millilitres in a day, of each surface")
    for k, pressure in enumerate(PRESSURES):
        print(f"{pressure:8.1f} {100 * area[:, k].mean():14.1f}      ", leak[:, k].round(4))

    figure, axes = plt.subplots(1, 4, figsize=(13, 3.5), layout="constrained")
    for ax, pressure in zip(axes, (0.4, 0.9, 1.4), strict=False):
        contact = press(metals[0], pixel, pressure, MODULUS)
        flow = contact.channels()
        ax.imshow(np.where(contact.gap > 0, np.nan, 1), cmap="Greys", vmin=0, vmax=3)
        top = flow.max() or 1
        ax.imshow(np.ma.masked_less(flow, top / 1e3), cmap="Blues", norm=LogNorm(top / 1e4, top))
        ax.set(xticks=[], yticks=[], title=f"pressed at {pressure} MPa")
        ax.set_xlabel(
            f"touches {100 * contact.area:.0f} %, {millilitres(contact.leak(WATER)):.2g} ml a day"
        )
    ax = axes[-1]
    for line in leak:
        open_ = line > 0
        ax.plot(PRESSURES[open_], line[open_], color=BLUE, lw=1, alpha=0.6)
        last = np.flatnonzero(open_)[-1]
        ax.plot(PRESSURES[last], line[last], "o", color=BLUE, ms=5)
    ax.set(yscale="log", xlabel="pressure (MPa)", ylabel="water that gets out (ml a day)")
    ax.set_title("six seals, until they close")
    ax.spines[["top", "right"]].set_visible(False)
    figure.savefig(IMAGE, dpi=130)


if __name__ == "__main__":
    main()
