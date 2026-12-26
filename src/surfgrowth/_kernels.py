"""Compiled loops. The surface is a flat array, and a table gives the neighbours of each site."""

from __future__ import annotations

import numpy as np
from numba import njit
from numpy.typing import NDArray

Heights = NDArray[np.int64]
Table = NDArray[np.int64]
Words = NDArray[np.uint64]

_SHIFTS = tuple(np.uint64(k) for k in (23, 41, 17, 45, 19))


@njit(nogil=True, cache=True)
def deposit(heights: Heights, count: int, rng: np.random.Generator) -> None:
    """Drop each particle at a random site, where it stays."""
    for _ in range(count):
        heights[int(rng.random() * len(heights))] += 1


@njit(nogil=True, cache=True)
def relax(heights: Heights, near: Table, count: int, rng: np.random.Generator) -> None:
    """Drop particles that go to the lowest neighbour, if it is lower than their site."""
    for _ in range(count):
        site = int(rng.random() * len(heights))
        lowest, place, equal = heights[site], site, 0
        for k in range(near.shape[1]):
            height = heights[near[site, k]]
            if height < lowest:
                lowest, place, equal = height, near[site, k], 1
            elif height == lowest and equal:
                # One of the equal neighbours, all with the same probability.
                equal += 1
                if rng.random() * equal < 1:
                    place = near[site, k]
        heights[place] += 1


@njit(nogil=True, cache=True)
def stick(heights: Heights, near: Table, count: int, rng: np.random.Generator) -> None:
    """Drop particles that stop at the first contact with the surface, also sideways."""
    for _ in range(count):
        site = int(rng.random() * len(heights))
        top = heights[site] + 1
        for k in range(near.shape[1]):
            top = max(top, heights[near[site, k]])
        heights[site] = top


@njit(nogil=True, cache=True)
def restrict(
    heights: Heights, near: Table, count: int, limit: int, rng: np.random.Generator
) -> None:
    """Add particles only where no step gets higher than the limit."""
    for _ in range(count):
        site = int(rng.random() * len(heights))
        top = heights[site] + 1
        for k in range(near.shape[1]):
            if top - heights[near[site, k]] > limit:
                break
        else:
            heights[site] = top


@njit(nogil=True, cache=True)
def chess(
    heights: Heights, near: Table, colours: Table, sweeps: int, rng: np.random.Generator
) -> None:
    """Try half of the sites of one colour, and then half of the other. No step is higher than 1."""
    for _ in range(sweeps):
        for sites in colours:
            for site in sites:
                if rng.random() < 0.5 and heights[near[site]].min() >= heights[site]:
                    heights[site] += 1


@njit(nogil=True, cache=True)
def chess_many(
    low: Words, high: Words, top: Heights, near: Table, colours: Table, sweeps: int, state: Words
) -> None:
    """Do the same as `chess` with 64 surfaces, one in each bit.

    A step can only be -1, 0 or 1, so the last two bits of the heights are enough: ``low`` and
    ``high``. The first site also has its whole height, in ``top``. The random numbers are the ones
    of xoshiro256++, of D. Blackman and S. Vigna.
    """
    a, b, c, d = state
    r23, r41, r17, r45, r19 = _SHIFTS
    for _ in range(sweeps):
        for sites in colours:
            for site in sites:
                one, two = low[site], high[site]
                # The last two bits of the height minus 1. If a neighbour is there, do not grow.
                under = ~one
                below = two ^ under
                stop = np.uint64(0)
                for k in range(near.shape[1]):
                    side = near[site, k]
                    stop |= ~((low[side] ^ under) | (high[side] ^ below))
                word = a + d
                word = ((word << r23) | (word >> r41)) + a
                kept = b << r17
                c ^= a
                d ^= b
                b ^= c
                a ^= d
                c ^= kept
                d = (d << r45) | (d >> r19)
                grow = word & ~stop
                high[site] = two ^ (one & grow)
                low[site] = one ^ grow
                if site == 0:
                    for bit in range(64):
                        top[bit] += (grow >> np.uint64(bit)) & np.uint64(1)
    state[:] = a, b, c, d


@njit(nogil=True, cache=True)
def unfold(
    low: Words, high: Words, top: Heights, before: Heights, bit: int, out: Heights
) -> Heights:
    """Return the heights of one of the 64 surfaces.

    It goes from the first site to the other ones. The table ``before`` has a neighbour with a lower
    number for each one.
    """
    place, one = np.uint64(bit), np.uint64(1)
    out[0] = top[bit]
    for site in range(1, len(low)):
        last = ((low[site] >> place) & one) | (((high[site] >> place) & one) << one)
        known = out[before[site]]
        step = (np.int64(last) - known) & 3
        out[site] = known + (step if step < 2 else -1)
    return out


@njit(nogil=True, cache=True)
def measure(low: Words, high: Words, top: Heights, before: Heights) -> NDArray[np.float64]:
    """Return the mean height of each of the 64 surfaces, and its moments 2, 3 and 4."""
    found = np.empty((64, 4))
    heights = np.empty(len(low), dtype=np.int64)
    for bit in range(64):
        unfold(low, high, top, before, bit, heights)
        # The powers of whole numbers around the first site have no rounding errors.
        first = heights[0]
        one = two = three = four = 0
        for height in heights:
            step = height - first
            one += step
            two += step**2
            three += step**3
            four += step**4
        size = len(heights)
        mean, square, cube, fourth = one / size, two / size, three / size, four / size
        found[bit] = (
            first + mean,
            square - mean**2,
            cube - 3 * mean * square + 2 * mean**3,
            fourth - 4 * mean * cube + 6 * mean**2 * square - 3 * mean**4,
        )
    return found


@njit(nogil=True, cache=True)
def flip(
    heights: Heights, near: Table, count: int, up: float, down: float, rng: np.random.Generator
) -> None:
    """Turn valleys into hills with one probability, and hills into valleys with another."""
    for _ in range(count):
        site = int(rng.random() * len(heights))
        side = heights[near[site, 0]] - heights[site]
        for k in range(1, near.shape[1]):
            if heights[near[site, k]] - heights[site] != side:
                break
        else:
            if rng.random() < (up if side > 0 else down):
                heights[site] += 2 * side


@njit(nogil=True, cache=True)
def diffuse(
    heights: NDArray[np.float64],
    near: Table,
    steps: int,
    step: float,
    terms: tuple[float, float, float, float, float],
    wall: tuple[float, float],
    rng: np.random.Generator,
) -> None:
    """Solve the continuum equation with the method of Euler, and the wall with its formula."""
    tension, slope, bending, force, noise = terms
    strength, power = wall
    size, sides = near.shape
    kick = np.sqrt(2 * noise * step)
    curvature = np.empty(size)
    change = np.empty(size)
    for _ in range(steps):
        for i in range(size):
            total = 0.0
            for k in range(sides):
                total += heights[near[i, k]]
            curvature[i] = total - sides * heights[i]
        for i in range(size):
            rate = tension * curvature[i] + force
            if slope != 0:
                squares = 0.0
                for k in range(0, sides, 2):
                    back = heights[i] - heights[near[i, k]]
                    ahead = heights[near[i, k + 1]] - heights[i]
                    squares += back * back + back * ahead + ahead * ahead
                rate += slope * squares / 6
            if bending != 0:
                total = 0.0
                for k in range(sides):
                    total += curvature[near[i, k]]
                rate -= bending * (total - sides * curvature[i])
            change[i] = rate * step + kick * rng.standard_normal()
        for i in range(size):
            heights[i] += change[i]
        if strength != 0:
            for i in range(size):
                height = max(heights[i], 0.0)
                push = step * strength / height ** (power + 1) if height > 0 else np.inf
                if push < 1e-3 * height:
                    heights[i] = height + push
                else:
                    # Close to the wall the force changes a lot in a step.
                    top = height ** (power + 2) + (power + 2) * strength * step
                    heights[i] = top ** (1 / (power + 2))
