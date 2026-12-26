"""Where two rough surfaces touch when something presses them."""

from __future__ import annotations

import warnings
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from numba import njit
from numpy.typing import ArrayLike, NDArray
from scipy import constants, fft
from scipy.sparse import coo_array, diags_array
from scipy.sparse.linalg import splu

from surfgrowth.models import Array

__all__ = ["Contact", "Pull", "capillary", "effective_modulus", "press", "pull"]

Floats = NDArray[np.float64]
Mask = NDArray[np.bool_]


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


def capillary(
    humidity: float,
    *,
    temperature: float = 298.15,
    tension: float = 0.072,
    molecule: float = 2.99e-29,
) -> tuple[float, float]:
    r"""Energy and reach of the adhesion by the water of the air, between two surfaces that it wets.

    Thin bridges of water join the surfaces where the gap is small. They are higher in humid air.

    Parameters
    ----------
    humidity
        Relative humidity, between 0 and 1.
    temperature
        In kelvin.
    tension
        Surface tension of the liquid, in J/m².
    molecule
        Volume of one molecule of the liquid, in m³.

    Returns
    -------
    The energy in J/m² and the reach in metres, for `press` and `pull`.

    Notes
    -----
    A bridge has the radius of Kelvin, :math:`r = \gamma v / k T \ln(1/H)`. It pulls with the
    pressure :math:`\gamma / r` if the gap is less than :math:`2 r`, so the energy is
    :math:`2 \gamma`. The reach is :math:`r`, to have the same energy and the same mean distance.

    Examples
    --------
    >>> from surfgrowth import capillary
    >>> energy, reach = capillary(0.4)
    >>> print(energy, round(reach * 1e9, 2))
    0.144 0.57
    """
    if not 0 < humidity < 1:
        raise ValueError("the humidity must be between 0 and 1")
    radius = tension * molecule / (constants.k * temperature * np.log(1 / humidity))
    return 2 * tension, float(radius)


@dataclass(frozen=True, eq=False)
class Contact:
    """Two surfaces that touch.

    Attributes
    ----------
    pressure
        Pressure at each pixel. It is zero where they do not touch. If they stick, it is negative
        where one pulls the other.
    gap
        Distance between them at each pixel.
    pixel
        Side of a pixel.
    """

    pressure: Array = field(repr=False)
    gap: Array = field(repr=False)
    pixel: float

    @property
    def touch(self) -> Mask:
        """The pixels where they touch."""
        return np.asarray((self.gap <= 0) & (self.pressure != 0))

    @property
    def area(self) -> float:
        """Part of the surface that really touches, from 0 to 1."""
        return float(self.touch.mean())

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
        spots = self.touch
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


@dataclass(frozen=True, eq=False)
class Pull:
    """What happens when somebody separates two surfaces that stick.

    Attributes
    ----------
    gap
        Mean distance between them, from the moment when they are pressed.
    pressure
        Mean pressure for each distance. It is negative when it is necessary to pull.
    area
        Part of the surface that touches.
    """

    gap: Floats = field(repr=False)
    pressure: Floats = field(repr=False)
    area: Floats = field(repr=False)

    @property
    def strength(self) -> float:
        """Force for each unit of area that separates them. It is zero if they do not stick."""
        return max(0.0, -float(self.pressure.min()))

    @property
    def work(self) -> float:
        """Work to separate them, for each unit of area.

        Between two flat surfaces it would be the energy of adhesion.
        """
        force = np.maximum(-self.pressure, 0.0)
        return float(np.sum((force[1:] + force[:-1]) / 2 * np.diff(self.gap)))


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
    energy: float = 0.0,
    reach: float | None = None,
    tolerance: float = 1e-4,
    steps: int = 2000,
) -> Contact:
    r"""Press a flat body on a rough surface, and find where they touch.

    If both are rough, give the sum of their heights. The bodies are elastic and thick, there is no
    friction, and the ends of the surface are joined. They only attract each other if there is an
    energy of adhesion.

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
    energy
        Energy of adhesion: the work to separate a unit of area, for example 0.05 J/m² for rubber.
        With it, the pressure can be zero, and the material is always elastic.
    reach
        How far this attraction goes: at this distance it is 2.7 times weaker. For most materials it
        is less than 1 nm, but with a longer one it needs fewer pixels. See the notes.
    tolerance
        Largest error of the gap in the points that touch, over the roughness. With adhesion, the
        largest error of the pressure, over the strongest attraction.
    steps
        Most steps to do.

    Notes
    -----
    With adhesion, the attraction at a distance :math:`g` is :math:`(w/\rho) e^{-g/\rho}`, where
    :math:`w` is the energy and :math:`\rho` the reach. The edge of a spot has a width of about
    :math:`E \rho^2 / w`, and it needs two pixels or more. If not, there is a warning, because the
    edge cannot move from one pixel to the next one: use smaller pixels or a longer reach. With four
    pixels the force to separate one spot has an error of less than 1 %.

    Two surfaces that stick have more than one contact with the same pressure. This is the one that
    they have when they come together. To separate them again, see `pull`.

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
    sticky = energy > 0
    if min(pixel, modulus) <= 0 or pressure < 0 or (pressure == 0 and not sticky):
        raise ValueError("the pixel, the pressure and the modulus must be positive")
    if hardness <= pressure:
        raise ValueError("the hardness must be larger than the pressure")
    rough = float(surface.std())
    if sticky:
        if hardness < np.inf:
            raise ValueError("a material with a hardness cannot have an energy of adhesion")
        length = _checked_reach(pixel, modulus, energy, reach)
        far = surface.max() - surface
        gap, force, done = _stick(
            surface - surface.mean(), _green(surface.shape, pixel, 1.0), far, energy / modulus,
            length, pressure / modulus, 0.0, 0.0, tolerance, steps,
        )  # fmt: skip
        if not done:
            warnings.warn("the contact did not converge: use more steps", stacklevel=2)
        return Contact(force * modulus, gap, pixel)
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


def _stick(
    surface: Floats,
    green: Floats,
    gap: Floats,
    energy: float,
    reach: float,
    load: float,
    spring: float,
    middle: float,
    tolerance: float,
    steps: int,
) -> tuple[Floats, Floats, bool]:
    """Find the gap between two bodies that attract each other, from another one that is near.

    It goes down the energy, that has three parts: the elastic one, the one of the attraction, and
    the work of the load. The gap cannot be negative. The method is the one of the conjugate
    gradients, and the elastic answer of the body to the forces that are left says where to go.

    The ``load`` is the pressure of the machine when the mean gap is ``middle``. If there is a
    ``spring``, the machine pushes more when the gap is larger. So it can follow the pieces of the
    curve where the contact would open alone with a constant load.
    """
    with np.errstate(divide="ignore"):
        stiff = np.where(green > 0, 1 / green, 0.0)
    guess = green.copy()
    stiff[0, 0], guess[0, 0] = spring, 1 / (spring + 1 / green.max())
    shape = surface.shape
    force = _respond(stiff, gap - middle + surface) + load
    way, old, rest = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    peak = energy / reach
    done, before = False, 0.0
    height = _height(gap, surface, force, middle, load, energy, reach)
    for _ in range(steps):
        worst = _left(gap, force, rest, peak, reach)
        done = worst < tolerance * peak
        if done:
            break
        down = _respond(guess, rest)
        before, slope = _turn(rest, old, down, way, before)
        rest, old = old, rest
        bend = _respond(stiff, way)
        step = _length(gap, way, bend, slope, peak, reach)
        for _ in range(30):
            new = np.maximum(gap + step * way, 0.0)
            answer = _respond(stiff, new - middle + surface) + load
            now = _height(new, surface, answer, middle, load, energy, reach)
            if now <= height + 1e-12 * abs(height):
                break
            step, before = step / 2, 0.0
        gap, force, height = new, answer, now
    _left(gap, force, rest, peak, reach)
    return gap, np.where(gap > 0, -peak * np.exp(-gap / reach), force), done


@njit(nogil=True, cache=True)
def _height(
    gap: Floats, surface: Floats, force: Floats, middle: float, load: float, energy: float,
    reach: float,
) -> float:  # fmt: skip
    """Return the energy of a gap."""
    g, h, f = gap.ravel(), surface.ravel(), force.ravel()
    total = 0.0
    for i in range(g.size):
        away = g[i] - middle
        total += (away + h[i]) * (f[i] - load) / 2 + load * away - energy * np.exp(-g[i] / reach)
    return total


@njit(nogil=True, cache=True)
def _left(gap: Floats, force: Floats, rest: Floats, peak: float, reach: float) -> float:
    """Write the forces that are not in balance, and return the largest one.

    Where they touch, any force that pushes is in balance.
    """
    g, f, r = gap.ravel(), force.ravel(), rest.ravel()
    worst = 0.0
    for i in range(g.size):
        now = f[i] + peak * np.exp(-g[i] / reach)
        r[i] = now if g[i] > 0 or now < 0 else 0.0
        worst = max(worst, abs(r[i]))
    return worst


@njit(nogil=True, cache=True)
def _turn(
    rest: Floats, old: Floats, down: Floats, way: Floats, before: float
) -> tuple[float, float]:
    """Choose the next way from the last one and from the forces that are left."""
    r, o, z, w = rest.ravel(), old.ravel(), down.ravel(), way.ravel()
    now = mixed = 0.0
    for i in range(r.size):
        if r[i] != 0:
            now += r[i] * z[i]
            mixed += z[i] * (r[i] - o[i])
    more = max(0.0, mixed / before) if before > 0 else 0.0
    slope = 0.0
    for i in range(r.size):
        w[i] = more * w[i] - z[i] if r[i] != 0 else 0.0
        slope += w[i] * r[i]
    if slope >= 0:
        for i in range(r.size):
            w[i] = -z[i] if r[i] != 0 else 0.0
        slope = -now
    return now, slope


@njit(nogil=True, cache=True)
def _length(
    gap: Floats, way: Floats, bend: Floats, slope: float, peak: float, reach: float
) -> float:
    """Return how far to go: until the lowest energy, if it was a parabola."""
    g, w, b = gap.ravel(), way.ravel(), bend.ravel()
    elastic = softer = 0.0
    for i in range(g.size):
        elastic += w[i] * b[i]
        softer += w[i] ** 2 * peak / reach * np.exp(-g[i] / reach)
    return -slope / max(elastic - softer, 0.1 * elastic)


def pull(
    heights: ArrayLike,
    pixel: float,
    pressure: float,
    modulus: float,
    energy: float,
    reach: float,
    *,
    tolerance: float = 1e-3,
    steps: int = 2000,
) -> Pull:
    """Press two surfaces that stick, and separate them again.

    The machine holds the mean distance between them, and not the force. So the contact opens little
    by little, and the curve does not end when it is weaker than the machine.

    Parameters
    ----------
    heights, pixel, modulus, energy, reach, tolerance, steps
        The ones of `press`.
    pressure
        The mean pressure before they go back.

    Examples
    --------
    >>> import numpy as np
    >>> from surfgrowth import pull
    >>> x = np.arange(64) - 32
    >>> ball = -(x**2 + x[:, None] ** 2) / 2 / 200
    >>> apart = pull(ball, 1, 0.0001, modulus=1, energy=0.02, reach=0.4)
    >>> round(apart.strength * 64**2 / (np.pi * 0.02 * 200), 1)  # theory: from 1.5 to 2
    1.7
    """
    contact = press(
        heights, pixel, pressure, modulus, energy=energy, reach=reach,
        tolerance=tolerance, steps=steps,
    )  # fmt: skip
    surface = np.array(heights, dtype=float)
    surface -= surface.mean()
    green = _green(surface.shape, pixel, 1.0)
    # It is much stiffer than the bodies, so it goes where the machine says.
    spring = 100 / float(green.max())
    gap, force = contact.gap, contact.pressure / modulus
    curve = [(contact.mean_gap, float(force.mean()), contact.area)]
    strongest, step, done = 0.0, reach, True
    # Where the machine is, if the load is zero: it is above the body when it pulls.
    middle = contact.mean_gap - curve[0][1] / spring
    for _ in range(2000):
        now, push, good = _stick(
            surface, green, gap + step, energy / modulus, reach, 0.0, spring, middle + step,
            tolerance, steps,
        )  # fmt: skip
        mean = float(push.mean())
        # A small part of what comes now. A spot that opens alone has no smaller steps.
        large = max(strongest, abs(curve[-1][1]), 0.05 * curve[0][1])
        change = abs(mean - curve[-1][1]) / large if large else 1.0
        if change > 0.06 and step > 0.1 * reach:
            step /= 2
            continue
        done &= good
        gap, force, middle = now, push, middle + step
        curve.append((float(gap.mean()), mean, float((gap <= 0).mean())))
        strongest = max(strongest, -mean)
        if change < 0.03:
            step *= 1.4
        if curve[-1][2] == 0 and -mean < 0.01 * strongest:
            break
    if not done:
        warnings.warn("some of the contacts did not converge: use more steps", stacklevel=2)
    gaps, forces, areas = np.array(curve).T
    return Pull(gaps, forces * modulus, areas)


def _checked_reach(pixel: float, modulus: float, energy: float, reach: float | None) -> float:
    if reach is None or reach <= 0:
        raise ValueError("the energy of adhesion needs a reach, and it must be positive")
    needed = (2 * energy * pixel / modulus) ** 0.5
    if reach < 0.999 * needed:
        warnings.warn(
            "the pixels are too large for this adhesion: use smaller ones, or a reach of "
            f"{needed:.3g} or more",
            stacklevel=3,
        )
    return reach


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
