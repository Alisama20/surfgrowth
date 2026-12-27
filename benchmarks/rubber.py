"""Friction of a rubber: against an exact solution, a theory and a measurement.

- A rigid cylinder that slides on a rubber with one relaxation time has an exact solution. S. C.
  Hunter, Journal of Applied Mechanics 28, 611 (1961), https://doi.org/10.1115/1.3641792.
- On surfaces that are rough at many scales there is the theory of B. N. J. Persson, Journal of
  Chemical Physics 115, 3840 (2001), https://doi.org/10.1063/1.1388626.
- R. Xu and B. N. J. Persson measured a wedge of steel on a lubricated rubber, Tribology Letters
  73, 134 (2025), https://doi.org/10.1007/s11249-025-02064-2. The rubber of `examples/data` is
  theirs. Nothing is fitted.
"""

from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import least_squares
from scipy.special import erf

from surfgrowth import Rubber, random_surfaces, self_affine, slide

DATA = Path(__file__).parents[1] / "examples" / "data"
TREAD = Rubber(*np.loadtxt(DATA / "tread.csv", delimiter=",", skiprows=1).T, glass=-50)


def hunter(load, radius, soft, softer, path):
    """Return the exact friction of a cylinder.

    The compliance is ``soft + softer / (1 + i w t)``, and the path is ``t`` times the speed.
    The unknowns are half of the width of the contact, its centre and a constant of the pressure.
    """
    whole = soft + softer
    short = soft * path / whole
    still = np.sqrt(4 * radius * load * whole / np.pi)

    def parts(z):
        half, centre = still * np.exp(z[0]), still * z[1]
        return half, centre, z[2] * load * whole, -(centre + path) / (2 * radius)

    def equations(z):
        half, centre, constant, slope = parts(z)
        force = np.pi * (half**2 / (4 * radius) + constant) / whole / load - 1

        # The pressure is zero at both ends.
        def ends(angle):
            s = -half * np.cos(angle)
            rest = (half**2 - s**2) / (2 * radius) + slope * s + constant
            return np.exp((s - half) / short) * rest

        corner = np.pi - min(1, np.sqrt(short / half))
        zero = quad(ends, 0, np.pi, epsabs=0, epsrel=1e-9, limit=400, points=[corner])[0]

        # The rubber that arrives has the slope of the cylinder where they begin to touch.
        def before(t):
            s, root = -half * np.cosh(t), half * np.sinh(t)
            pull = (s + root) / (2 * radius) - slope * (1 + s / root) - constant / root
            return -2 * np.exp((s + half) / path) * pull * root

        far = np.arccosh(1 + 40 * path / half)
        arrives = quad(before, 1e-13, far, epsrel=1e-10, limit=400)[0] / path
        touch = (arrives + (centre - half) / radius) * radius / half
        return force, zero / load / whole * max(1, np.sqrt(half / short)), touch

    for centre in (0, -0.3, -0.8, 0.3):
        for width in (0, -0.5, -1):
            found = least_squares(equations, (width, centre, 0), xtol=1e-14, ftol=1e-14, gtol=1e-14)
            if np.abs(found.fun).max() < 1e-7:
                half, centre, _, slope = parts(found.x)
                middle = (np.pi * slope * half**2 / 2 / load + soft * path) / whole
                return -(centre + middle) / radius
    raise RuntimeError("the equations of the cylinder did not converge")


def cylinder():
    """Compare a cylinder of 1 cm with its exact solution."""
    soft, softer, time, radius, load = 1e-7, 9e-7, 1e-3, 0.01, 100.0
    half = np.sqrt(4 * radius * load * (soft + softer) / np.pi)
    size, n = 640 * half, 2**17
    x = (np.arange(n) - n // 2) * size / n
    shape = np.maximum(-(x**2), -((8 * half) ** 2)) / (2 * radius)
    print("A cylinder\n  speed (m/s)   exact    mine")
    worst = 0
    for speed in (0.1, 0.3, 1, 3, 10, 30):
        exact = hunter(load, radius, soft, softer, speed * time)
        found = slide(
            shape[None, :], size / n, load / size,
            lambda turns: 1 / (soft + softer / (1 + 1j * time * turns)), speed, tolerance=1e-5,
        ).friction  # fmt: skip
        worst = max(worst, abs(found / exact - 1))
        print(f"  {speed:11g} {exact:7.5f} {found:7.5f}")
    print(f"  largest difference {100 * worst:.2f} %")
    assert worst < 0.005


def persson(density, waves, pressure, speed, rubber):
    """Return the friction and the area of the theory of Persson."""
    q = np.geomspace(*waves, 400)
    angle = (np.arange(64) + 0.5) * np.pi / 32
    ratio = rubber.modulus(q[:, None] * np.cos(angle) * speed) / pressure
    strength = q**3 * density(q) / (2 * np.pi)
    grows = strength * (np.abs(ratio) ** 2).mean(axis=1) / 8
    total = np.concatenate([[0], np.cumsum((grows[1:] + grows[:-1]) / 2 * np.diff(q))])
    area = erf(0.5 / np.sqrt(np.maximum(total, 1e-30)))
    touch = area * (1 + area**2) / 2
    return np.trapezoid(strength * touch * (np.cos(angle) * ratio.imag).mean(1) / 2, q), area[-1]


def rough():
    """Compare rough surfaces with the theory of Persson."""
    size, n = 2e-5, 256
    waves = 2 * np.pi / size, 32 * np.pi / size * 2
    whole = self_affine(2e-8, 1e-6, 0.8)

    def density(q):
        return np.where((q >= waves[0] * 0.999) & (q <= waves[1]), whole(q), 0)

    surfaces = random_surfaces(density, n, pixel=size / n, runs=6, seed=0)
    print("Rough surfaces\n  speed (m/s)  pressure (MPa)  area: mine theory  friction: mine theory")
    for speed in (1e-2, 1.0, 10.0):
        for pressure in (1e5, 1e6, 4e6):
            some = [slide(h, size / n, pressure, TREAD, speed) for h in surfaces]
            area, friction = np.mean([(s.area, s.friction) for s in some], axis=0)
            theory = persson(density, waves, pressure, speed, TREAD)
            print(f"  {speed:11g} {pressure / 1e6:15g} {area:11.3f} {theory[1]:6.3f}"
                  f" {friction:15.5f} {theory[0]:7.5f}")  # fmt: skip


def wedge(half=65, tip=1e-4, size=0.04, n=2**14):
    """Return the heights of a wedge with a round tip, and the pixel."""
    x = np.abs(np.arange(n) - n // 2) * size / n
    steep = 1 / np.tan(np.radians(half))
    edge = tip * steep / np.hypot(1, steep)
    circle = tip - np.sqrt(tip**2 - np.minimum(x, edge) ** 2)
    return -(circle + steep * np.maximum(x - edge, 0))[None, :], size / n


def steel():
    """Compare the wedge of steel with the measurement, at 20 degrees and in the cold."""
    heights, pixel = wedge()
    load = 3000 / (heights.size * pixel)
    # At 25 % of strain, their figure 4 says this. The rubber has particles, and it gets softer.
    rubber = TREAD.softer(0.175, 0.389)
    measured = {1e-6: 0.278, 1e-5: 0.261, 1e-4: 0.220, 1e-3: 0.202, 1e-2: 0.197}
    print("A wedge of steel\n  speed (m/s)  measured   mine  width (mm)")
    ratios = []
    for speed, friction in measured.items():
        found = slide(heights, pixel, load, rubber, speed)
        ratios.append(found.friction / friction)
        print(f"  {speed:11g} {friction:9.3f} {found.friction:6.3f}"
              f" {1e3 * found.touch.sum() * pixel:11.2f}")  # fmt: skip
    print(f"  mine / measured from {min(ratios):.3f} to {max(ratios):.3f}")
    print("  Colder, as faster speeds at 20 degrees")
    # At -20 and -40 degrees. They measured twice at 1 km/s, and this is the mean.
    cold = {0.1: 0.354, 1: 0.323, 10: 0.309, 100: 0.328, 1e3: 0.391, 1e4: 0.476, 1e5: 0.495,
            1e6: 0.428, 1e7: 0.374}  # fmt: skip
    mine = [slide(heights, pixel, load, rubber, speed).friction for speed in cold]
    for (speed, friction), found in zip(cold.items(), mine, strict=True):
        print(f"  {speed:11g} {friction:9.3f} {found:6.3f}")
    assert 0.6 < min(ratios) < max(ratios) < 1


def main():
    cylinder()
    rough()
    steel()


if __name__ == "__main__":
    main()
