"""Two models in two universality classes, and the collapse of their sizes on one curve."""

from pathlib import Path

import matplotlib.pyplot as plt

from surfgrowth import Relaxation, Restricted, collapse, exponents, fit_power, grow, log_times

IMAGES = Path(__file__).parent.parent / "docs" / "images"
SIZES = (32, 64, 128, 256)
BLUES = ("#a9cbf0", "#6ba3e3", "#2a78d6", "#154a8a")


def main():
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.6), layout="constrained")
    cases = (("Relaxation", Relaxation(), "EW"), ("Restricted", Restricted(), "KPZ"))
    for (raw, scaled), (title, model, name) in zip(axes, cases, strict=True):
        exact = exponents(name)
        surfaces = [
            grow(model, size, log_times(1, 0.6 * size**exact.z, 30), runs=200, seed=size)
            for size in SIZES
        ]
        found = collapse(surfaces)
        large = grow(model, 8192, log_times(20, 1000, 15), runs=30, seed=1)
        growth = fit_power(large.times, large.width, error=large.width_error)
        print(
            f"{name}: alpha {found.alpha:.3f} +- {found.alpha_error:.3f} ({exact.alpha}),"
            f" z {found.z:.2f} +- {found.z_error:.2f} ({exact.z}),"
            f" beta {growth.exponent:.3f} +- {growth.error:.3f} ({exact.beta:.3f})"
        )
        for surface, colour in zip(surfaces, BLUES, strict=True):
            label = f"{surface.shape[0]} sites"
            raw.loglog(surface.times, surface.width, color=colour, lw=2, label=label)
            scaled.loglog(*found.curve(surface), color=colour, lw=2)
        raw.set(xlabel="time $t$", ylabel="roughness $w$", title=title)
        scaled.set(
            xlabel=f"$t / L^{{{found.z:.2f}}}$",
            ylabel=f"$w / L^{{{found.alpha:.2f}}}$",
            title=f"One curve: class of {name}",
        )
        raw.legend(frameon=False)
        for axis in (raw, scaled):
            axis.spines[["top", "right"]].set_visible(False)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "classes.png", dpi=100)


if __name__ == "__main__":
    main()
