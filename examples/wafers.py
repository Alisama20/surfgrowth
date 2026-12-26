"""Put two silicon wafers together without glue, and see if they stick.

This is how chips are joined today. The water of the air makes bridges between the wafers, and they
pull. If the wafers are smooth, the water joins them everywhere. If they are a little rougher, they
only touch at some peaks, and they fall apart.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from surfgrowth import capillary, press, pull, random_surfaces

IMAGE = Path(__file__).parents[1] / "docs" / "images" / "wafers.png"
BLUES, INK, AIR = ("#8fbbee", "#2878d8", "#123f7a"), "#3b3a37", "#efece6"
WAFER = Path(__file__).parent / "data" / "wafer.csv"  # a measured spectrum
WHOLE = 0.136e-9  # m, the roughness with all the waves of that spectrum
SIZE, PIXEL = 512, 0.4e-9  # pixels, and metres
SILICON = 72e9  # Pa, for two wafers
ROUGHNESS = np.linspace(0.1, 1.0, 7)  # nm, of both together
HUMIDITY = (0.1, 0.4, 0.8)
SHOWN = (0.2, 0.9)
# Roughness in nm and energy in J/m2. C. Gui and others (1999), and E. Navarro and others (2015),
# read from figure 1 of B. N. J. Persson and C. M. Mate, Eur. Phys. J. B 97, 46 (2024).
MEASURED = {
    "Navarro 2015": ("o", [(0.15, 0.13), (0.25, 0.08), (0.35, 0.065), (0.42, 0.058), (0.48, 0.05)]),
    "Gui 1999": ("s", [(0.10, 0.10), (0.90, 0.0), (1.00, 0.0)]),
}


def main() -> None:
    waves, density = 10 ** np.loadtxt(WAFER, delimiter=",").T
    spectrum = waves, 4 * np.pi**2 * density
    surface = random_surfaces(spectrum, SIZE, pixel=PIXEL, seed=0)[0] * 1e-9 / WHOLE

    def work(case: tuple[float, float]) -> float:
        roughness, humidity = case
        apart = pull(roughness * surface, PIXEL, 1e7, SILICON, *capillary(humidity))
        return apart.work

    cases = [(roughness, humidity) for humidity in HUMIDITY for roughness in ROUGHNESS]
    with ThreadPoolExecutor(8) as pool:
        energies = np.reshape(list(pool.map(work, cases)), (len(HUMIDITY), len(ROUGHNESS)))
    print("roughness (nm)   energy (J/m2) with a humidity of", *HUMIDITY)
    for roughness, line in zip(ROUGHNESS, energies.T, strict=True):
        print(f"{roughness:14.2f}  ", *(f"{one:7.3f}" for one in line))

    figure, axes = plt.subplots(
        1, 3, figsize=(12, 4.2), layout="constrained", width_ratios=[1, 1, 1.45]
    )
    energy, reach = capillary(0.4)
    for ax, roughness in zip(axes, SHOWN, strict=False):
        contact = press(
            roughness * surface, PIXEL, 0.0, SILICON, energy=energy, reach=reach, tolerance=1e-4
        )
        water = contact.gap < 2 * reach
        side = SIZE * PIXEL * 1e9
        ax.imshow(water, cmap=ListedColormap([AIR, BLUES[1]]), vmin=0, vmax=1, extent=(0, side) * 2)
        ax.set(xticks=[], yticks=[], title=f"roughness of {roughness} nm")
        ax.set_xlabel(f"water joins {100 * water.mean():.0f} % of the area")
        print(f"{roughness} nm: water in {water.mean():.2f}, touches in {contact.area:.3f}")
    ax = axes[-1]
    for line, humidity, color in zip(energies, HUMIDITY, BLUES, strict=True):
        ax.plot(ROUGHNESS, line, color=color, lw=2, label=f"calculated, humidity {humidity:.0%}")
    for name, (mark, points) in MEASURED.items():
        ax.plot(
            *np.transpose(points), mark, color=INK, ms=6, clip_on=False, label=f"measured, {name}"
        )
    ax.set(xlabel="roughness of both wafers together (nm)", ylabel="energy that joins them (J/m²)")
    ax.set(xlim=(0, 1.03), ylim=(0, 0.145))
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    figure.savefig(IMAGE, dpi=130)


if __name__ == "__main__":
    main()
