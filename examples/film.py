"""How rough will a thicker film be? Images of three thin films give the answer, or a warning.

The images come from particles that fall on a surface, and the fit does not know their rules. In
the first process the particles roll to the lowest place, and the growth is linear. In the second
one they only stay on low steps, and it is not.
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from surfgrowth import Relaxation, Restricted, Scan, fit_film, fit_power, grow

IMAGES = Path(__file__).parent.parent / "docs" / "images"
THIN, THICK = (5, 15, 40), (150, 400)
SIDE = 512
BLUES = ("#a9cbf0", "#6ba3e3", "#2a78d6")
RED = "#e34948"


def images(model):
    """One image at each thickness, with the tilt and the noise of a microscope."""
    films = grow(model, (SIDE, SIDE), [*THIN, *THICK], runs=1, seed=1, profiles=True)
    tilt = 0.02 * np.arange(SIDE)
    rng = np.random.default_rng(1)
    return [
        Scan(film[0] + tilt + rng.normal(0, 0.1, film[0].shape), pixel=1, thickness=thickness)
        for thickness, film in zip(films.times, films.profiles, strict=True)
    ]


def main():
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for axis, (name, model) in zip(
        axes[1:], (("Linear growth", Relaxation()), ("Not linear", Restricted())), strict=True
    ):
        scans = images(model)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            found = fit_film(scans[: len(THIN)])
        print(f"{name}: {found}")
        for warning in caught:
            print(f"  warning: {warning.message}")
        for scan in scans:
            value = np.hypot(found.roughness(scan.thickness, SIDE, 1)[0], found.noise)
            real = scan.level().roughness
            print(f"  thickness {scan.thickness:.0f}: {value:.3f}, image {real:.3f}")

        depth = np.geomspace(4, 500, 40)
        line = [np.hypot(found.roughness(d, SIDE, 1)[0], found.noise) for d in depth]
        axis.semilogx(depth, line, color=BLUES[-1], lw=2, label="fit to the thin films")
        rough = [scan.level().roughness for scan in scans]
        law = fit_power(THIN, rough[: len(THIN)])
        print(f"  power law: {law(THICK).round(3)}")
        axis.plot(depth, law(depth), "--", color="0.6", label="power law of the thin films")
        axis.plot(THIN, rough[:3], "o", color="#154a8a", label="thin films, used")
        axis.plot(THICK, rough[3:], "o", color=RED, label="thick films, not used")
        verdict = "warning" if caught else "no warning"
        axis.set(title=f"{name}: misfit {max(found.misfit):.0f}, {verdict}", xlabel="thickness")
        axis.set_ylabel("roughness")
        axis.set_ylim(0, 1.25 * max(rough))
        axis.legend(frameon=False, loc="lower right")

        if model == Relaxation():
            for scan, colour in zip(scans, (*BLUES, "#f0a3a2", RED), strict=True):
                wave, density = scan.level().spectrum(24)
                label = f"thickness {scan.thickness:.0f}"
                axes[0].loglog(wave, density, "o", ms=4, color=colour, label=label)
                line = found.film.spectrum(wave, scan.thickness) + found.noise**2
                style = "-" if scan.thickness in THIN else "--"
                axes[0].loglog(wave, line, style, color=colour, lw=1.5)
    axes[0].set(
        title="Spectra: fit (lines), prediction (dashes)",
        xlabel="wave number",
        ylabel="power spectral density",
    )
    axes[0].legend(frameon=False, fontsize=8)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "film.png", dpi=100)


if __name__ == "__main__":
    main()
