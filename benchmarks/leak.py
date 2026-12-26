"""Water that goes through a seal, against theory and the simulations of another group.

W. B. Dapp, A. Luecke, B. N. J. Persson and M. H. Mueser, Phys. Rev. Lett. 108, 244301 (2012):
an elastic seal closes when it touches in 0.42(5) of its area. If the body is not elastic, and it
only cuts the hills, it is 0.5. W. B. Dapp and M. H. Mueser, Sci. Rep. 6, 19513 (2016): just before
that, the leak falls as a power of the pressure that is left, and the exponent is 69/20.
B. N. J. Persson, J. Phys.: Condens. Matter 22, 265004 (2010): with a small roughness h and a gap u,
the leak is u^3 (1 - 3/2 <h^2> / u^2).
"""

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from surfgrowth import Contact, press, random_surfaces


def rough(size: int, runs: int, large: float, small: float, hurst: float = 0.8) -> np.ndarray:
    """Return surfaces with waves between two lengths, in pixels."""
    longest, shortest = 2 * np.pi / large, 2 * np.pi / small

    def spectrum(wave: np.ndarray) -> np.ndarray:
        inside = (wave > 0.999 * longest) & (wave <= shortest)
        return np.where(inside, np.maximum(wave, longest) ** (-2 - 2 * hurst), 0.0)

    return random_surfaces(spectrum, size, runs=runs, seed=0)


def cut(heights: np.ndarray, area: float) -> Contact:
    """Return a contact without elasticity: a plane that cuts this part of the surface."""
    gap = np.maximum(np.quantile(heights, 1 - area) - heights, 0)
    return Contact(np.where(gap > 0, 0.0, 1.0), gap, 1.0)


def closes(leaks, low: float, high: float, steps: int = 8) -> float:
    """Return the point between two where the leak is zero, with halves."""
    for _ in range(steps):
        middle = (low + high) / 2
        low, high = (middle, high) if leaks(middle) > 0 else (low, middle)
    return (low + high) / 2


def small_roughness(gap: float = 30.0) -> None:
    print("how much less it leaks with a small roughness, over the theory")
    for small, most in ((4, 0.1), (8, 0.03), (16, 0.01)):
        heights = rough(256, 12, 4 * small, small)
        heights -= heights.mean(axis=(1, 2), keepdims=True)
        heights /= heights.std(axis=(1, 2), keepdims=True)

        def less(h: np.ndarray) -> float:
            contact = Contact(np.zeros_like(h), gap + h, 1.0)
            leak = np.mean([contact.leak(1 / 12, axis) for axis in (0, 1)])
            return (1 - leak / gap**3) / (1.5 / gap**2)

        with ThreadPoolExecutor(4) as pool:
            found = np.array(list(pool.map(less, heights)))
        print(f"  waves of {small:2d} to {4 * small:3d} pixels   {found.mean():.4f} +- "
              f"{found.std(ddof=1) / np.sqrt(len(found)):.4f}")  # fmt: skip
        assert abs(found.mean() - 1) < most


def percolation(size: int, runs: int) -> None:
    heights = rough(size, runs, size / 8, 4)
    waves = [2 * np.pi * np.fft.fftfreq(size)[:, None], 2 * np.pi * np.fft.rfftfreq(size)]

    def both(h: np.ndarray) -> list[list[float]]:
        slope = np.sqrt(sum((np.fft.irfft2(1j * q * np.fft.rfft2(h)) ** 2).mean() for q in waves))

        def area(axis: int) -> float:
            def leaks(pressure: float) -> float:
                return press(h, 1.0, pressure * slope, 1.0).leak(1.0, axis)

            return press(h, 1.0, closes(leaks, 0.1, 0.45) * slope, 1.0).area

        return [
            [area(axis) for axis in (0, 1)],
            [closes(lambda part, a=axis: cut(h, part).leak(1.0, a), 0.3, 0.7) for axis in (0, 1)],
        ]

    with ThreadPoolExecutor(4) as pool:
        found = np.array(list(pool.map(both, heights)))
    for k, (name, published) in enumerate((("elastic", "0.42(5)"), ("only cut", "0.5"))):
        each = found[:, k].mean(axis=1)
        print(f"{name:9s} closes at {each.mean():.3f} +- {each.std(ddof=1) / runs**0.5:.3f} "
              f"of the area, published {published}")  # fmt: skip
        assert abs(each.mean() - float(published[:4])) < 0.05


def last_channel(size: int = 128) -> None:
    x = np.cos(2 * np.pi * np.arange(size) / size)
    pixel = 2 * np.pi / size

    def leak(pressure: float) -> float:
        contact = press(x[:, None] + x, pixel, pressure, 1.0, tolerance=1e-9, steps=20_000)
        return contact.leak(1.0)

    critical = closes(leak, 0.2, 0.25, 14)
    left = np.array([0.2, 0.1, 0.05, 0.035, 0.025])
    found = np.log([leak(critical * (1 - part)) for part in left])
    slopes = np.diff(found) / np.diff(np.log(left))
    print("a square lattice of hills, until 2.5 % before it closes: exponent", slopes.round(2))
    print("published for the last part, 3.45")
    assert abs(slopes[-1] - 3.45) < 0.2


def main() -> None:
    for part, options in ((small_roughness, ()), (last_channel, ()), (percolation, (256, 16))):
        start = time.perf_counter()
        part(*options)
        print(f"  {time.perf_counter() - start:.0f} s\n", flush=True)


if __name__ == "__main__":
    main()
