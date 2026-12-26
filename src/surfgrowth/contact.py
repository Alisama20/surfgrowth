"""Where two rough surfaces touch when something presses them."""

from __future__ import annotations

import warnings
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from numba import njit
from numpy.typing import ArrayLike, NDArray
from scipy import fft
from scipy.sparse import coo_array, diags_array
from scipy.sparse.linalg import splu

from surfgrowth.models import Array

__all__ = ["Contact", "effective_modulus", "press"]

Floats = NDArray[np.float64]


def effective_modulus(young: float, poisson: float, *other: float) -> float:
    """Modulus of the contact between two materials.

    Parameters
    ----------
    young, poisson
        Modulus of Young and ratio of Poisson of the first one.
    other
        The same two numbers for the second one. Without them, it is rigid.

    Examples
    --------
    >>> from surfgrowth import effective_modulus
    >>> print(round(effective_modulus(120, 0.34, 120, 0.34), 1))  # copper on copper, in GPa
    67.8
    """
    pairs = [(young, poisson), *([other] if other else [])]
    return float(1 / sum((1 - p**2) / e for e, p in pairs))


@dataclass(frozen=True, eq=False)
class Contact:
    """Two surfaces that touch.

    Attributes
    ----------
    pressure
        Pressure at each pixel. It is zero where they do not touch.
    gap
        Distance between them at each pixel.
    pixel
        Side of a pixel.
    """

    pressure: Array = field(repr=False)
    gap: Array = field(repr=False)
    pixel: float

    @property
    def area(self) -> float:
        """Part of the surface that really touches, from 0 to 1."""
        return float((self.pressure > 0).mean())

    @property
    def mean_gap(self) -> float:
        """Mean distance between the two surfaces, that is the volume left between them."""
        return float(self.gap.mean())

    def resistance(self, resistivity: float) -> float:
        """Resistance to an electric current or to the heat, because they touch only in some spots.

        It is for a unit of area, so divide it by the area of the piece. It does not have the
        resistance of the materials, or the one of an oxide between them.

        Parameters
        ----------
        resistivity
            The sum of the ones of both materials, for the current. For the heat, the sum of the
            inverses of their conductivities.
        """
        # The current of the spots at the same potential is the same problem as the pressure of a
        # flat punch: the potential is the resistivity times the current, over the wave number.
        spots = self.pressure > 0
        if not spots.any():
            return np.inf
        if spots.all():
            return 0.0
        green = _green(self.pressure.shape, self.pixel, 1.0) / 2
        current = spots.astype(float)
        voltage = _respond(green, current)
        way, old = np.zeros_like(current), np.inf
        for _ in range(5000):
            level = voltage[spots].mean()
            rest = np.where(spots, level - voltage, 0.0)
            new = float((rest**2).sum())
            if new <= 1e-12 * level**2 * spots.sum():
                break
            way = rest + new / old * way
            old = new
            answer = _respond(green, way)
            step = new / float((answer * way).sum())
            current += step * way
            voltage += step * answer
        return float(level / current.mean() * resistivity)

    def leak(self, viscosity: float, axis: int = 1) -> float:
        r"""Volume of a fluid that goes through the gap in a unit of time, in a square seal.

        It is for a difference of pressure of 1. For a seal of another shape, multiply it by the
        difference of pressure and by the length of the seal, and divide it by its width. It is 0
        if the contact closes all the ways.

        Parameters
        ----------
        viscosity
            The one of the fluid, for example 1e-3 Pa s for water and 1.8e-5 for air.
        axis
            Direction of the flow. It is only important if the scratches of the surface have one.

        Notes
        -----
        It solves the equation of Reynolds, :math:`\nabla \cdot (g^3 \nabla p) = 0`, where
        :math:`g` is the gap. The flow is slow, the fluid does not change its volume and its
        pressure is much lower than the one of the contact, so it does not open the gap.
        """
        if viscosity <= 0:
            raise ValueError("the viscosity must be positive")
        return float(self._current(axis)[0].mean()) / (12 * viscosity)

    def channels(self, axis: int = 1) -> Floats:
        """Return where the fluid goes: how much of it crosses each pixel, in any direction.

        It is multiplied by 12 times the viscosity, for a difference of pressure of 1 along the
        square. So between two flat bodies it is the cube of the gap.

        Parameters
        ----------
        axis
            Direction of the difference of pressure.
        """
        return np.asarray(np.hypot(*self._current(axis)))

    def _current(self, axis: int) -> tuple[Floats, Floats]:
        """Return the current along the axis, and the one across it."""
        if axis not in (0, 1):
            raise ValueError("the axis must be 0 or 1")
        gap = self.gap if axis == 1 else self.gap.T
        largest = float(gap.max()) or 1.0
        along, across = _flow(np.ascontiguousarray(gap / largest) ** 3) * largest**3
        return (along, across) if axis == 1 else (along.T, across.T)


def _flow(cells: Floats) -> Floats:
    """Return the current in each cell along the rows and across them, from its conductance.

    The ends are joined. The pressure falls by 1 for each cell, and by something else that has the
    period of the sheet.
    """
    # The pools that are closed do not carry anything, and without them there is less to solve.
    pool = _pools(cells > 0).ravel()
    size = cells.size
    here = np.arange(size).reshape(cells.shape)
    ends = np.concatenate([np.roll(here, -1, axis=k).ravel() for k in (1, 0)])
    starts = np.tile(here.ravel(), 2)
    one, two = cells.ravel()[starts], cells.ravel()[ends]
    keep = (pool[starts] > 0) & (pool[ends] > 0)
    if not keep.any():
        return np.zeros((2, *cells.shape))
    fall = np.repeat([1.0, 0.0], size)
    links = np.zeros(2 * size)
    links[keep] = 2 * one[keep] * two[keep] / (one + two)[keep]  # two halves in series
    table = coo_array((links[keep], (starts[keep], ends[keep])), shape=(size, size)).tocsr()
    table = table + table.T
    # The pressure of a pool can be any number, so choose it in one of its cells.
    free = pool > 0
    free[np.unique(pool, return_index=True)[1]] = False
    push = np.bincount(ends, links * fall, size) - np.bincount(starts, links * fall, size)
    matrix = (diags_array(table.sum(axis=0)) - table).tocsr()[free][:, free].tocsc()
    solver = splu(matrix, "MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})
    pressure = np.zeros(size)
    pressure[free] = solver.solve(push[free])
    current = (links * (fall + pressure[starts] - pressure[ends])).reshape(2, *cells.shape)
    # In the middle of a cell it is the mean of what comes in and what goes out.
    along, across = current
    return np.asarray(
        np.stack([along + np.roll(along, 1, axis=1), across + np.roll(across, 1, axis=0)]) / 2
    )


@njit(nogil=True, cache=True)
def _pools(free: NDArray[np.bool_]) -> NDArray[np.int64]:
    """Give a number to each group of cells that goes from one side to the other, and 0 to the rest.

    It walks from cell to cell without joining the ends. If it comes back to a cell from another
    copy of the sheet, the group crosses it.
    """
    rows, columns = free.shape
    pool = np.zeros((rows, columns), np.int64)
    column = np.zeros((rows, columns), np.int64)  # without joining the ends
    stack = np.empty(rows * columns, np.int64)
    count = 0
    for first in range(rows * columns):
        i, j = first // columns, first % columns
        if not free[i, j] or pool[i, j] != 0:
            continue
        count += 1
        pool[i, j], column[i, j] = count, j
        stack[0], seen, done, crosses = first, 1, 0, False
        while done < seen:
            i, j = stack[done] // columns, stack[done] % columns
            done += 1
            for a, b in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                k, m = (i + a) % rows, (j + b) % columns
                if not free[k, m]:
                    continue
                if pool[k, m] == 0:
                    pool[k, m], column[k, m] = count, column[i, j] + b
                    stack[seen] = k * columns + m
                    seen += 1
                elif column[k, m] != column[i, j] + b:
                    crosses = True
        if not crosses:
            for s in stack[:seen]:
                pool[s // columns, s % columns] = -1
    return np.maximum(pool, 0)


def _green(shape: tuple[int, ...], pixel: float, modulus: float) -> Floats:
    """Displacement of an elastic body for each wave of the pressure."""
    rows = 2 * np.pi * np.fft.fftfreq(shape[0], pixel)
    columns = 2 * np.pi * np.fft.rfftfreq(shape[1], pixel)
    wave = np.hypot(rows[:, None], columns)
    wave[0, 0] = np.inf
    return np.asarray(2 / (modulus * wave))


def _respond(green: Floats, pressure: Floats) -> Floats:
    return np.asarray(fft.irfft2(green * fft.rfft2(pressure), s=pressure.shape))


def press(
    heights: ArrayLike,
    pixel: float,
    pressure: float,
    modulus: float,
    hardness: float = np.inf,
    *,
    tolerance: float = 1e-4,
    steps: int = 2000,
) -> Contact:
    """Press a flat body on a rough surface, and find where they touch.

    If both are rough, give the sum of their heights. The bodies are elastic and thick, there is no
    friction or adhesion, and the ends of the surface are joined.

    Parameters
    ----------
    heights
        Heights of the surface.
    pixel
        Side of a pixel, with the unit of the heights.
    pressure
        Mean pressure: the force divided by the whole area.
    modulus
        The one of `effective_modulus`, with the unit of the pressure.
    hardness
        The largest pressure that the material supports. There it flows as a plastic. Without it, it
        is always elastic, as a rubber.
    tolerance
        Largest error of the gap in the points that touch, over the roughness.
    steps
        Most steps to do.

    Examples
    --------
    >>> from surfgrowth import press, random_surfaces, self_affine
    >>> surface = random_surfaces(self_affine(1, 20), 128, seed=0)[0]
    >>> print([round(press(surface, 1, p, modulus=100).area, 2) for p in (0.1, 1, 10)])
    [0.02, 0.16, 0.9]
    """
    surface = np.array(heights, dtype=float)
    if surface.ndim != 2 or not np.isfinite(surface).all():
        raise ValueError("the heights must be an image with finite numbers")
    if min(pixel, pressure, modulus) <= 0 or hardness <= pressure:
        raise ValueError(
            "the pixel, the pressure and the modulus must be positive, and the hardness larger "
            "than the pressure"
        )
    rough = float(surface.std())
    if rough == 0:
        return Contact(np.full(surface.shape, float(pressure)), np.zeros(surface.shape), pixel)
    # The unit of length is the roughness, and the one of the pressure is the modulus.
    surface = (surface - surface.mean()) / rough
    load, limit = surface.size * pressure / modulus, hardness / modulus
    green = _green(surface.shape, pixel, 1.0) / rough
    force = np.full(surface.shape, pressure / modulus)
    gap = _respond(green, force) - surface
    step = 1 / float(green.max())
    past: deque[float] = deque(maxlen=10)
    for _ in range(steps):
        level, worst = _check(force, gap, limit)
        if worst < tolerance:
            break
        # Go down the energy, and back to the nearest pressures that are possible.
        way = _nearest(force - step * gap, load, limit) - force
        bend = _respond(green, way)
        energy, slope, curve, square = _sums(force, gap, way, bend, surface)
        past.append(energy)
        good = energy + slope + curve / 2 <= max(past) + 1e-4 * slope
        _move(force, gap, way, bend, 1.0 if good else min(1.0, -slope / curve))
        step = square / curve
    else:
        warnings.warn("the contact did not converge: use more steps", stacklevel=2)
    left = np.where(force > 0, 0.0, np.maximum(gap - level, 0.0))
    return Contact(force * modulus, left * rough, pixel)


@njit(nogil=True, cache=True)
def _check(force: Floats, gap: Floats, limit: float) -> tuple[float, float]:
    """Return the level of the points that touch, and the largest error of the gap.

    The elastic points are at the level. The ones that do not touch are above it, and the plastic
    ones below it.
    """
    p, g = force.ravel(), gap.ravel()
    total, count, highest = 0.0, 0, -np.inf
    for i in range(p.size):
        if 0 < p[i] < limit:
            total += g[i]
            count += 1
        elif p[i] > 0:
            highest = max(highest, g[i])
    level = total / count if count else highest
    worst = 0.0
    for i in range(p.size):
        rest = g[i] - level
        if p[i] <= 0:
            worst = max(worst, -rest)
        elif p[i] >= limit:
            worst = max(worst, rest)
        else:
            worst = max(worst, abs(rest))
    return level, worst


@njit(nogil=True, cache=True)
def _sums(
    force: Floats, gap: Floats, way: Floats, bend: Floats, surface: Floats
) -> tuple[float, float, float, float]:
    """Return the energy, how it changes along the way, how this changes, and the way squared."""
    p, g, w, b, h = force.ravel(), gap.ravel(), way.ravel(), bend.ravel(), surface.ravel()
    energy = slope = curve = square = 0.0
    for i in range(p.size):
        energy += p[i] * (g[i] - h[i]) / 2
        slope += w[i] * g[i]
        curve += w[i] * b[i]
        square += w[i] ** 2
    return energy, slope, curve, square


@njit(nogil=True, cache=True)
def _move(force: Floats, gap: Floats, way: Floats, bend: Floats, part: float) -> None:
    """Move the pressures and the gap a part of the way."""
    p, g, w, b = force.ravel(), gap.ravel(), way.ravel(), bend.ravel()
    for i in range(p.size):
        p[i] += part * w[i]
        g[i] += part * b[i]


@njit(nogil=True, cache=True)
def _nearest(force: Floats, load: float, limit: float) -> Floats:
    """Return the nearest pressures between 0 and the limit that carry the load.

    They are the same ones minus a number, and then cut. This finds the number with the method of
    Newton, and with the middle of the interval if Newton goes out of it.
    """
    p = force.ravel()
    low, high = float(p.min()) - min(limit, load), float(p.max())
    shift = min(max(0.0, low), high)
    for _ in range(200):
        total, free = 0.0, 0
        for i in range(p.size):
            now = p[i] - shift
            if now >= limit:
                total += limit
            elif now > 0:
                total += now
                free += 1
        if abs(total / load - 1) < 1e-13:
            break
        if total > load:
            low = shift
        else:
            high = shift
        shift += (total - load) / max(free, 1)
        if not low < shift < high:
            shift = (low + high) / 2
    out = np.empty_like(force)
    q = out.ravel()
    for i in range(p.size):
        q[i] = min(max(p[i] - shift, 0.0), limit)
    return out
