"""Ballistic deposition: particles fall and stick to the first one that they touch.

The colour is the time when each particle arrived. The library only keeps the heights, so this
script has its own loop to draw the particles.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from numba import njit

IMAGES = Path(__file__).parent.parent / "docs" / "images"


@njit
def deposit(width, top, rng):
    """Particles in a box, with the order of their arrival."""
    arrival = np.zeros((top, width))
    heights = np.zeros(width, dtype=np.int64)
    count = 0
    while heights.max() < top:
        count += 1
        site = int(rng.random() * width)
        sides = max(heights[site - 1], heights[(site + 1) % width])
        heights[site] = max(heights[site] + 1, sides)
        arrival[heights[site] - 1, site] = count
    return arrival


def main():
    arrival = deposit(1200, 420, np.random.default_rng(3))
    print(f"{(arrival > 0).sum()} particles, {(arrival > 0)[:300].mean():.2f} of the space")
    colours = LinearSegmentedColormap.from_list(
        "time", ["#0b2545", "#2a78d6", "#7fd1c7", "#f6d365", "#e34948"]
    )
    fig = plt.figure(figsize=(12, 4.2), facecolor="#fbfaf7")
    axis = fig.add_axes((0, 0, 1, 1))
    axis.imshow(
        np.ma.masked_equal(arrival, 0), origin="lower", cmap=colours, interpolation="nearest"
    )
    axis.axis("off")
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "deposit.png", dpi=100)


if __name__ == "__main__":
    main()
