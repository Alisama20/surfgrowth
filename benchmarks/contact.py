"""Part of a rough surface that touches, against the simulations of another group.

N. Prodanov, W. B. Dapp and M. H. Mueser, Tribology Letters 53, 433 (2014),
https://doi.org/10.1007/s11249-013-0282-z. The pressure is divided by the modulus and by the mean
slope, and the area by this pressure. Their waves go from the longest one to 1024 times less, and
the ones of here to 32 or 128 times less. They say that with a range of 32 the area can be 30 %
larger if the exponent is 0.8 and the pressure is low.
"""

import time

import numpy as np

from surfgrowth import press, random_surfaces

PUBLISHED = {
    (0.3, 0.007): 2.54, (0.5, 0.007): 2.31, (0.8, 0.007): 2.07,
    (0.3, 0.353): 1.737, (0.5, 0.353): 1.711, (0.8, 0.353): 1.646,
}  # fmt: skip


def area(hurst: float, pressure: float, size: int, runs: int) -> tuple[float, float]:
    """Return the area over the pressure, and its error."""
    longest, shortest = 2 * np.pi / (size / 2), 2 * np.pi / 4

    def spectrum(wave: np.ndarray) -> np.ndarray:
        inside = (wave > 0.999 * longest) & (wave <= shortest)
        return np.where(inside, np.maximum(wave, longest) ** (-2 - 2 * hurst), 0.0)

    rows = 2 * np.pi * np.fft.fftfreq(size)[:, None]
    columns = 2 * np.pi * np.fft.rfftfreq(size)
    ratios = []
    for surface in random_surfaces(spectrum, size, runs=runs, seed=0):
        waves = np.fft.rfft2(surface)
        slopes = [np.fft.irfft2(1j * q * waves) for q in (rows, columns)]
        slope = np.sqrt(sum((s**2).mean() for s in slopes))
        ratios.append(press(surface, 1.0, pressure * slope, 1.0).area / pressure)
    return float(np.mean(ratios)), float(np.std(ratios) / np.sqrt(runs))


def main() -> None:
    press(random_surfaces(lambda q: np.exp(-q), 16, seed=0)[0], 1.0, 0.1, 1.0)  # compile it
    print("exponent  pressure   range 32         range 128        published, range 1024")
    for (hurst, pressure), published in PUBLISHED.items():
        start = time.perf_counter()
        small = area(hurst, pressure, 256, 24)
        large = area(hurst, pressure, 512, 6) if pressure > 0.1 else area(hurst, pressure, 1024, 4)
        print(
            f"{hurst:5.1f} {pressure:10.3f}   {small[0]:.3f} +- {small[1]:.3f}  "
            f"{large[0]:.3f} +- {large[1]:.3f}  {published:.3f}   "
            f"{time.perf_counter() - start:.0f} s",
            flush=True,
        )
        assert 0.98 * published < large[0] < 1.07 * published


if __name__ == "__main__":
    main()
