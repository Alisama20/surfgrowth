"""Surfaces that stick, against exact results, measurements and the theory of another group.

K. L. Johnson, Int. J. Solids Struct. 32, 423 (1995): the exact pressure of a wave that sticks, if
the attraction has a short reach. For a ball, K. L. Johnson, K. Kendall and A. D. Roberts (1971)
have the limit of a short reach, and B. V. Derjaguin, V. M. Muller and Y. P. Toporov (1975) the one
of a long reach. Between them there is the theory of D. Maugis (1992) for a constant attraction,
here with the formula of O. Pietrement and M. Troyon (2000).

Silicon wafers stick without glue if they are smooth. The measured energies are from C. Gui and
others, J. Appl. Phys. 85, 7448 (1999), and E. Navarro and others, J. Appl. Phys. 117, 085305
(2015). I read them from figure 1 of B. N. J. Persson and C. M. Mate, Eur. Phys. J. B 97, 46 (2024),
that also has the spectrum of a wafer (figure 4) and a theory (figure 7). Nothing is fitted here:
the attraction is the one of water at the humidity of the measurements.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from surfgrowth import capillary, pull, random_surfaces

WAFER = Path(__file__).parents[1] / "examples" / "data" / "wafer.csv"
SILICON = 72e9  # Pa, the modulus of two wafers in the theory of Persson and Mate
# Roughness of both surfaces together in nm, and energy in J/m2. The humidity was 0.4 in the first
# ones, and it is not known in the others.
NAVARRO = [(0.15, 0.13), (0.25, 0.08), (0.35, 0.065), (0.42, 0.058), (0.48, 0.05)]
GUI = [(0.10, 0.10), (0.90, 0.0), (1.00, 0.0)]
# Humidity, and energy of two wafers with a roughness of 0.2 nm.
THEORY = [(0.1, 0.044), (0.3, 0.076), (0.4, 0.087), (0.5, 0.095), (0.7, 0.111), (0.9, 0.126)]


def ball() -> None:
    print("force that separates a ball, over pi w R. Limits: 1.5 and 2")
    print("Tabor   found   Maugis")
    n, radius, energy = 256, 2.0, 3e-5
    x = (np.arange(n) - n / 2) / n
    heights = -(x[:, None] ** 2 + x**2) / (2 * radius)

    def one(number: float) -> float:
        reach = (radius * energy**2) ** (1 / 3) / number
        return pull(heights, 1 / n, 1e-7, 1.0, energy, reach).strength / (np.pi * energy * radius)

    numbers = (0.1, 0.3, 1.0, 2.4)
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(one, numbers))
    for number, force in zip(numbers, found, strict=True):
        part = 4.04 * (1.127 * number) ** 1.4  # the same strongest attraction and the same energy
        maugis = 7 / 4 - (part - 1) / (part + 1) / 4
        print(f"{number:5.1f} {force:7.3f} {maugis:8.3f}")
        assert abs(force / maugis - 1) < 0.08


def wave() -> None:
    print("force that separates a wave, over the pressure of Westergaard")
    print("pixels   found    exact")
    angle = np.linspace(1e-3, 1.3, 20_000)
    exact = -(np.sin(angle) ** 2 - 0.3 * np.sqrt(np.tan(angle))).min()
    full = np.pi * 0.01
    energy = (0.3 * full) ** 2 / 2
    for n in (512, 2048):
        heights = 0.01 * np.cos(2 * np.pi * np.arange(n) / n) * np.ones((4, 1))
        apart = pull(heights, 1 / n, 0.3 * full, 1.0, energy, 2 * (energy / n) ** 0.5)
        print(f"{n:6d} {apart.strength / full:8.4f} {exact:8.4f}")
    assert abs(apart.strength / full / exact - 1) < 0.01


def wafers(size: int = 512, runs: int = 2) -> None:
    waves, density = 10 ** np.loadtxt(WAFER, delimiter=",").T
    spectrum = waves, 4 * np.pi**2 * density
    # Its roughness is 0.14 nm in an image of 2 um. A small square does not have the longest waves.
    fine = np.geomspace(waves[0], waves[-1], 4000)
    density = np.exp(np.interp(np.log(fine), np.log(waves), np.log(density)))
    whole = (2 * np.pi * trapezoid(density * fine, fine)) ** 0.5
    pixel = 0.4e-9
    surfaces = random_surfaces(spectrum, size, pixel=pixel, runs=runs, seed=0) / whole

    def energies(cases: list[tuple[float, float]]) -> np.ndarray:
        def one(case: tuple[tuple[float, float], np.ndarray]) -> float:
            (roughness, humidity), heights = case
            return pull(roughness * 1e-9 * heights, pixel, 1e7, SILICON, *capillary(humidity)).work

        with ThreadPoolExecutor(4) as pool:
            every = list(pool.map(one, [(case, one) for case in cases for one in surfaces]))
        return np.reshape(every, (len(cases), runs)).mean(axis=1)

    print("energy that joins two wafers in J/m2, without any fit")
    print("roughness (nm)   found   measured")
    for name, points in (("Navarro", NAVARRO), ("Gui", GUI)):
        for (roughness, known), found in zip(
            points, energies([(p[0], 0.4) for p in points]), strict=True
        ):
            print(f"{roughness:14.2f} {found:7.3f} {known:10.3f}   {name}")
            assert found < 0.01 if known == 0 else 0.4 < found / known < 1.25
    print("humidity   found   theory, for a roughness of 0.2 nm")
    for (humidity, known), found in zip(
        THEORY, energies([(0.2, p[0]) for p in THEORY]), strict=True
    ):
        print(f"{humidity:8.1f} {found:7.3f} {known:8.3f}")
        assert abs(found / known - 1) < 0.1


def main() -> None:
    for part in (wave, ball, wafers):
        start = time.perf_counter()
        part()
        print(f"  {time.perf_counter() - start:.0f} s\n", flush=True)


if __name__ == "__main__":
    main()
