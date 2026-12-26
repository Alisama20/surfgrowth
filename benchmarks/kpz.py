"""How rough does a surface of the class of KPZ get, in two to six dimensions.

Nobody has an exact answer above one dimension, and nobody knows if there is a dimension where the
surface stops being rough. The mean square of the roughness of a cube of side L after a long time is

    w2 = A L**(2 alpha) (1 + B / L)

The second part is there because the sites are not infinitely small. E. Marinari, A. Pagnani and
G. Parisi, J. Phys. A 33, 8181 (2000), found powers of 1.1(3), 0.98(8) and 0.98(9) for it in two,
three and four dimensions, so here it is 1. The smallest sizes are left out until the law goes
through the others. The error of alpha has the noise, and how much it moves without one more size,
or with another power: 0.3 more or less in two dimensions, 0.1 in three and four, and 0.2 in more.

The script measures small surfaces, and compares them with the ones of ``kpz.json``. With ``--long``
it measures large ones and writes that file, in about half an hour with 16 threads.
"""

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import chi2

from surfgrowth import Chessboard, grow

DATA = Path(__file__).parent / "kpz.json"
IMAGE = Path(__file__).parents[1] / "docs" / "images" / "dimensions.png"
POWER = {2: 0.3, 3: 0.1, 4: 0.1, 5: 0.2, 6: 0.2}
BLUE, RED, GREY = "#2878d8", "#d1495b", "#777777"
# Marinari and others up to four dimensions. For more there is only the exponent of the time, beta,
# of S. Alves, T. Oliveira and S. Ferreira, Phys. Rev. E 90, 020103 (2014), without an error, and
# alpha is 2 beta / (1 + beta).
PUBLISHED = {2: 0.393, 3: 0.3135, 4: 0.255, 5: 0.230, 6: 0.198}
PUBLISHED_ERROR = {2: 0.003, 3: 0.0015, 4: 0.003}
SHORT = {
    2: ((8, 2048), (12, 2048), (16, 2048), (24, 1024), (32, 512), (48, 256), (64, 64)),
    3: ((6, 1024), (8, 1024), (12, 512), (16, 128), (24, 32)),
    4: ((6, 512), (8, 256), (10, 128), (12, 64)),
    5: ((4, 512), (6, 256), (8, 64)),
    6: ((4, 256), (6, 32)),
}
LONG = {
    2: ((8, 8192), (12, 8192), (16, 8192), (24, 4096), (32, 4096), (48, 2048), (64, 1024),
        (96, 256), (128, 128), (192, 32), (256, 16)),
    3: ((6, 4096), (8, 4096), (12, 2048), (16, 1024), (24, 256), (32, 128), (48, 32), (64, 8)),
    4: ((6, 4096), (8, 2048), (10, 1024), (12, 512), (16, 128), (20, 64), (24, 32), (32, 8)),
    5: ((4, 2048), (6, 1024), (8, 512), (10, 128), (12, 64), (16, 16)),
    6: ((4, 1024), (6, 128), (8, 32), (10, 8)),
}  # fmt: skip


def roughness(dimension: int, size: int, runs: int) -> tuple[float, float]:
    """Mean square of the roughness after a long time, and its error, with 64 * runs surfaces."""
    memory = size ** (2 - 2 / (dimension + 3))
    # The flat start is forgotten to less than 0.1 % after 6 times the memory.
    times = np.rint(6 * memory + memory / 2 * np.arange(16))
    surface = grow(
        Chessboard(), (size,) * dimension, np.unique(times), runs=64 * runs, seed=0, details=False
    )
    each = surface.moments[:, :, 1].mean(axis=1)
    return float(each.mean()), float(each.std(ddof=1) / np.sqrt(len(each)))


def exponent(table: np.ndarray, power: float = 1.0) -> tuple[float, float, float]:
    """Return alpha, its statistical error, and the probability of points as far as these ones."""
    sizes, found, error = table.T

    def law(size: np.ndarray, alpha: float, scale: float, small: float) -> np.ndarray:
        return scale * size ** (2 * alpha) * (1 + small / size**power)

    start = (0.3, 0.15, 0.0)
    best, spread = curve_fit(law, sizes, found, start, error, absolute_sigma=True)
    far = (((law(sizes, *best) - found) / error) ** 2).sum()
    chance = chi2.sf(far, len(sizes) - 3) if len(sizes) > 3 else 1.0
    return float(best[0]), float(np.sqrt(spread[0, 0])), float(chance)


def result(dimension: int, table: np.ndarray) -> tuple[float, float, int]:
    """Return alpha with all its error, and the first size that is in the law."""
    while len(table) > 4 and exponent(table)[2] < 0.05:
        table = table[1:]
    alpha, noise, _ = exponent(table)
    more = POWER[dimension]
    others = [exponent(table, power)[0] for power in (1 - more, 1 + more)]
    others.append(exponent(table[1:])[0])
    return alpha, float(np.hypot(noise, max(abs(alpha - x) for x in others))), int(table[0, 0])


def draw(tables: dict[int, np.ndarray]) -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(9.5, 3.8), layout="constrained")
    shades = plt.colormaps["Blues"](np.linspace(0.95, 0.4, len(tables)))
    for shade, (dimension, table) in zip(shades, tables.items(), strict=True):
        left.plot(table[:, 0], np.sqrt(table[:, 1]), "o-", ms=4, lw=1, color=shade)
        left.annotate(f"{dimension}", (table[-1, 0], np.sqrt(table[-1, 1])), (6, -3),
                      textcoords="offset points", color=shade)  # fmt: skip
    left.set(xscale="log", yscale="log", xlabel="side", ylabel="roughness after a long time")
    left.set_xticks([4, 8, 16, 32, 64, 128, 256], [4, 8, 16, 32, 64, 128, 256])
    left.set_yticks([0.6, 1, 1.5, 2, 3], [0.6, 1, 1.5, 2, 3])
    left.minorticks_off()
    left.set_title("in two to six dimensions")
    line = np.linspace(2, 6, 50)
    right.plot(line, 2 / (line + 3), color=GREY, lw=1.5, label="formula of 1989, 2 / (d + 3)")
    right.plot(2, (3 - 5**0.5) / 2, "x", color=RED, label="formula of 2021, only in two")
    right.errorbar(
        [d - 0.07 for d in PUBLISHED], list(PUBLISHED.values()),
        [PUBLISHED_ERROR.get(d, 0) for d in PUBLISHED],
        fmt="s", color=RED, mfc="white", ms=6, label="other simulations",
    )  # fmt: skip
    found = np.array([result(*pair)[:2] for pair in tables.items()])
    right.errorbar(
        [d + 0.07 for d in tables], *found.T, fmt="o", color=BLUE, ms=6, label="this one"
    )
    right.set(xlabel="dimension of the surface, d", ylabel="exponent of the roughness")
    right.set(xticks=list(tables), ylim=(0.15, 0.43))
    right.legend(frameon=False)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    figure.savefig(IMAGE, dpi=130)


def main() -> None:
    long = "--long" in sys.argv
    roughness(1, 4, 1)  # compile it
    kept = {} if long else {int(d): np.array(v) for d, v in json.loads(DATA.read_text()).items()}
    print("dimension  size   mean square roughness   seconds")
    for dimension, cases in (LONG if long else SHORT).items():
        table = []
        for size, runs in cases:
            start = time.perf_counter()
            table.append((size, *roughness(dimension, size, runs)))
            print(
                f"{dimension:5d} {size:9d}   {table[-1][1]:.5f} +- {table[-1][2]:.5f} "
                f"{time.perf_counter() - start:10.1f}",
                flush=True,
            )
            if not long:
                _, before, error = next(row for row in kept[dimension] if row[0] == size)
                assert abs(table[-1][1] - before) < 5 * np.hypot(table[-1][2], error)
        if long:
            kept[dimension] = np.array(table)
            text = ",\n".join(f'"{d}": {json.dumps(v.tolist())}' for d, v in kept.items())
            DATA.write_text(f"{{\n{text}\n}}\n")

    print("\ndimension  exponent           from size   published   2 / (d + 3)")
    for dimension, table in kept.items():
        alpha, error, first = result(dimension, table)
        print(
            f"{dimension:5d}      {alpha:.4f} +- {error:.4f} {first:8d} "
            f"{PUBLISHED[dimension]:14.4f} {2 / (dimension + 3):10.4f}"
        )
    draw(kept)


if __name__ == "__main__":
    main()
