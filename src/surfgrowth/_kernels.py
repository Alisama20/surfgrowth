"""Compiled loops. The surface is a flat array, and a table gives the neighbours of each site."""

from __future__ import annotations

import numpy as np
from numba import njit
from numpy.typing import NDArray

Heights = NDArray[np.int64]
Table = NDArray[np.int64]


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
