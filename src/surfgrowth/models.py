"""Ways to grow a surface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from surfgrowth import _kernels

__all__ = [
    "Ballistic",
    "Chessboard",
    "Continuum",
    "Model",
    "RandomDeposition",
    "Relaxation",
    "Restricted",
    "SingleStep",
    "Wall",
]

Array = NDArray[Any]


@runtime_checkable
class Model(Protocol):
    """A way to grow a surface. Any object with these two methods is a model."""

    def flat(self, shape: tuple[int, ...]) -> Array:
        """Return the heights at the start."""

    def advance(
        self,
        heights: Array,
        near: NDArray[np.int64],
        start: float,
        stop: float,
        rng: np.random.Generator,
    ) -> None:
        """Grow the surface between two times, in the same array.

        Parameters
        ----------
        heights
            Heights of the sites, in one line.
        near
            Neighbours of each site: the one before and the one after, for each direction.
        start, stop
            The two times.
        rng
            Random numbers.
        """


def _count(size: int, start: float, stop: float) -> int:
    """Particles between two times, one for each site in a unit of time."""
    return round(size * stop) - round(size * start)


class _Lattice:
    def flat(self, shape: tuple[int, ...]) -> Array:
        """Return the heights at the start."""
        return np.zeros(shape, dtype=np.int64)


@dataclass(frozen=True)
class RandomDeposition(_Lattice):
    """Particles that stay where they fall. The sites do not see each other."""

    def advance(
        self, heights: Array, near: Array, start: float, stop: float, rng: np.random.Generator
    ) -> None:
        """Grow the surface between two times."""
        _kernels.deposit(heights, _count(len(heights), start, stop), rng)


@dataclass(frozen=True)
class Relaxation(_Lattice):
    """Particles that roll to the lowest neighbour (Family). Class of Edwards and Wilkinson."""

    def advance(
        self, heights: Array, near: Array, start: float, stop: float, rng: np.random.Generator
    ) -> None:
        """Grow the surface between two times."""
        _kernels.relax(heights, near, _count(len(heights), start, stop), rng)


@dataclass(frozen=True)
class Ballistic(_Lattice):
    """Particles that stick to the first one that they touch, and leave holes. Class of KPZ."""

    def advance(
        self, heights: Array, near: Array, start: float, stop: float, rng: np.random.Generator
    ) -> None:
        """Grow the surface between two times."""
        _kernels.stick(heights, near, _count(len(heights), start, stop), rng)


@dataclass(frozen=True)
class Restricted(_Lattice):
    """Particles that only stay if no step gets too high (Kim and Kosterlitz). Class of KPZ.

    Parameters
    ----------
    limit
        Largest difference between neighbours.
    """

    limit: int = 1

    def __post_init__(self) -> None:
        if self.limit < 1:
            raise ValueError("the limit must be one or more")

    def advance(
        self, heights: Array, near: Array, start: float, stop: float, rng: np.random.Generator
    ) -> None:
        """Grow the surface between two times."""
        count = _count(len(heights), start, stop)
        _kernels.restrict(heights, near, count, self.limit, rng)


@dataclass(frozen=True)
class Chessboard(_Lattice):
    """The model of `Restricted`, but half of the sites try at the same time. Class of KPZ.

    First the black sites of a chessboard, and then the white ones. Each one tries with a
    probability of a half, and it only grows if no step gets higher than one. A unit of time is a
    try of all the sites, so the times are whole numbers.

    `grow` puts 64 surfaces in the bits of each number of the computer, and it is about a hundred
    times faster than with `Restricted`. The exponents are the same.
    """

    def flat(self, shape: tuple[int, ...]) -> Array:
        """Return the heights at the start."""
        if any(size % 2 for size in shape):
            raise ValueError("the size must be even")
        return super().flat(shape)

    def advance(
        self, heights: Array, near: Array, start: float, stop: float, rng: np.random.Generator
    ) -> None:
        """Grow the surface between two times."""
        _kernels.chess(heights, near, colours(near), _whole(stop) - _whole(start), rng)


def colours(near: NDArray[np.int64]) -> NDArray[np.int64]:
    """Return the black sites of a chessboard and the white ones, from the neighbours."""
    white = np.full(len(near), -1)
    white[0], todo = 0, np.array([0])
    while len(todo):
        there = np.unique(near[todo])
        new = there[white[there] < 0]
        white[new] = 1 - white[todo[0]]
        todo = new
    return np.array([np.flatnonzero(white == 0), np.flatnonzero(white == 1)])


def _whole(time: float) -> int:
    if time != round(time):
        raise ValueError("the times must be whole numbers")
    return round(time)


@dataclass(frozen=True)
class SingleStep:
    """Neighbours that always differ by one. A valley becomes a hill, or a hill a valley.

    In one dimension it is the exclusion process of particles that jump to one side, which has
    exact results. The class is the one of KPZ, or the one of Edwards and Wilkinson if both
    probabilities are the same.

    Parameters
    ----------
    up
        Probability that a valley becomes a hill.
    down
        Probability that a hill becomes a valley.
    """

    up: float = 1.0
    down: float = 0.0

    def __post_init__(self) -> None:
        if not (0 <= self.up <= 1 and 0 <= self.down <= 1):
            raise ValueError("the probabilities must be between zero and one")

    def flat(self, shape: tuple[int, ...]) -> Array:
        """Return the heights at the start, zeros and ones in turns."""
        if any(size % 2 for size in shape):
            raise ValueError("the size must be even")
        return np.asarray(np.indices(shape).sum(axis=0) % 2, dtype=np.int64)

    def advance(
        self, heights: Array, near: Array, start: float, stop: float, rng: np.random.Generator
    ) -> None:
        """Grow the surface between two times."""
        count = _count(len(heights), start, stop)
        _kernels.flip(heights, near, count, self.up, self.down, rng)


@dataclass(frozen=True)
class Wall:
    """A substrate at height zero that repels the surface with ``strength / h**(power + 1)``.

    Parameters
    ----------
    strength
        Strength of the force.
    power
        Exponent of the potential.
    """

    strength: float = 1.0
    power: float = 2.0

    def __post_init__(self) -> None:
        if self.strength <= 0 or self.power <= -1:
            raise ValueError("the strength must be positive, and the power larger than -1")


@dataclass(frozen=True)
class Continuum:
    r"""Continuum equation with noise, on a grid of unit step.

    .. math::
        \partial_t h = \nu \nabla^2 h + \frac{\lambda}{2} (\nabla h)^2 - \kappa \nabla^4 h
        + F + \frac{b}{h^{p+1}} + \sqrt{2D}\, \eta

    Parameters
    ----------
    tension
        :math:`\nu`. Alone, it gives the equation of Edwards and Wilkinson.
    slope
        :math:`\lambda`. With it, the equation is the one of Kardar, Parisi and Zhang.
    bending
        :math:`\kappa`, for surfaces where the particles diffuse.
    force
        :math:`F`, a constant velocity.
    noise
        :math:`D`.
    wall
        Substrate that repels the surface.
    step
        Step of time. Without it, a tenth of the longest stable one.
    """

    tension: float = 1.0
    slope: float = 0.0
    bending: float = 0.0
    force: float = 0.0
    noise: float = 1.0
    wall: Wall | None = None
    step: float | None = None

    def __post_init__(self) -> None:
        if min(self.tension, self.bending, self.noise) < 0:
            raise ValueError("tension, bending and noise cannot be negative")
        if self.step is not None and self.step <= 0:
            raise ValueError("the step must be positive")

    def flat(self, shape: tuple[int, ...]) -> Array:
        """Return the heights at the start."""
        return np.zeros(shape)

    def time_step(self, dimension: int) -> float:
        """Step of time for a surface of this dimension."""
        fastest = 4 * dimension * self.tension + (4 * dimension) ** 2 * self.bending
        longest = 2 / fastest if fastest else 1.0
        if self.step is None:
            return 0.1 * longest
        if self.step > longest:
            raise ValueError(f"the step must be below {longest:.3g}")
        return self.step

    def advance(
        self, heights: Array, near: Array, start: float, stop: float, rng: np.random.Generator
    ) -> None:
        """Grow the surface between two times."""
        step = self.time_step(near.shape[1] // 2)
        wall = self.wall
        _kernels.diffuse(
            heights,
            near,
            round(stop / step) - round(start / step),
            step,
            (self.tension, self.slope, self.bending, self.force, self.noise),
            (wall.strength, wall.power) if wall else (0.0, 0.0),
            rng,
        )
        if not np.isfinite(heights).all():
            raise FloatingPointError("the surface diverges; use a shorter step or a smaller slope")
