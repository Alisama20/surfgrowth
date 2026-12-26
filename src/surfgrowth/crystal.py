"""A film that grows atom by atom at a real temperature, with kinetic Monte Carlo."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from numpy.typing import NDArray
from scipy import ndimage
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from surfgrowth.models import Array, _count, _Lattice

__all__ = ["Crystal", "islands"]

BOLTZMANN = 8.617333262e-5  # eV / K


@dataclass(frozen=True)
class Crystal(_Lattice):
    r"""Atoms that land on a crystal and jump on its surface, at a real temperature.

    An atom with ``n`` neighbours at its side jumps in each direction with the rate

    .. math::
        \nu \exp\left(-\frac{E_{hop} + n E_{bond} + E_{step}}{k T}\right)

    where the last energy is only for the jumps to another level. A unit of time in `grow` is one
    layer of atoms.

    Parameters
    ----------
    temperature
        Temperature of the film, in kelvin.
    rate
        Layers that arrive in a second.
    hop
        Energy to jump on a flat terrace, in electronvolts.
    bond
        More energy for each neighbour. If it is infinite, an atom never leaves an island.
    step
        More energy to go up or down a step, the barrier of Ehrlich and Schwoebel. With it, the
        atoms stay on top of the islands and make hills.
    attempts
        How many times an atom tries to jump in each direction, in a second.
    funnel
        The atoms that arrive go down to the lowest neighbour, until there is none, as in the
        metals. Without it, they stay where they land.
    """

    temperature: float
    rate: float
    hop: float
    bond: float = np.inf
    step: float = 0.0
    attempts: float = 1e13
    funnel: bool = False

    def __post_init__(self) -> None:
        if min(self.temperature, self.rate, self.attempts) <= 0:
            raise ValueError("the temperature, the rate and the attempts must be positive")
        if self.hop < 0 or self.bond < 0 or self.step < 0:
            raise ValueError("the energies cannot be negative")

    def jumps(self, bonds: int = 0) -> float:
        """Jumps in each direction while a layer arrives, for an atom with some neighbours."""
        energy = self.hop + (bonds * self.bond if bonds else 0.0)
        return float(self.attempts / self.rate * np.exp(-energy / (BOLTZMANN * self.temperature)))

    def advance(
        self, heights: Array, near: Array, start: float, stop: float, rng: np.random.Generator
    ) -> None:
        """Grow the surface between two times."""
        sides = near.shape[1]
        _atoms(
            heights,
            near,
            _count(len(heights), start, stop),
            np.array([sides * self.jumps(n) for n in range(sides + 1)]),
            float(np.exp(-self.step / (BOLTZMANN * self.temperature))),
            self.funnel,
            rng,
        )


@njit(nogil=True, cache=True)
def _atoms(
    heights: NDArray[np.int64],
    near: NDArray[np.int64],
    count: int,
    rates: NDArray[np.float64],
    cross: float,
    funnel: bool,
    rng: np.random.Generator,
) -> None:
    """Add some atoms, and between them do the jumps in their order, one by one.

    ``rates`` has the jumps of an atom with 0, 1, 2... neighbours while a layer arrives. The sites
    are in a list for each number of neighbours, so finding one that jumps takes always the same.
    """
    size, sides = near.shape
    kinds = sides + 1
    member = np.empty((kinds, size), np.int32)
    number = np.zeros(kinds, np.int64)
    place = np.empty(size, np.int32)
    kind = np.empty(size, np.int8)
    for i in range(size):
        n = 0
        for k in range(sides):
            n += heights[near[i, k]] >= heights[i]
        kind[i] = n
        place[i] = number[n]
        member[n, number[n]] = i
        number[n] += 1
    touched = np.empty(2 * kinds, np.int64)
    arrived = 0
    while arrived < count:
        total = float(size)
        for n in range(kinds):
            total += rates[n] * number[n]
        pick = rng.random() * total
        if pick < size:
            i = min(int(pick), size - 1)
            while funnel:
                lowest, best, equal = heights[i], i, 0
                for k in range(sides):
                    j = near[i, k]
                    if heights[j] < lowest:
                        lowest, best, equal = heights[j], j, 1
                    elif heights[j] == lowest and equal:
                        equal += 1
                        if rng.random() * equal < 1:
                            best = j
                if best == i:
                    break
                i = best
            heights[i] += 1
            arrived += 1
            touched[0] = i
            many = 1
            for k in range(sides):
                touched[many] = near[i, k]
                many += 1
        else:
            pick -= size
            n = 0
            while n < sides and pick >= rates[n] * number[n]:
                pick -= rates[n] * number[n]
                n += 1
            if number[n] == 0:  # the rounding of the sum
                continue
            i = member[n, int(rng.random() * number[n])]
            j = near[i, int(rng.random() * sides)]
            if heights[j] + 1 != heights[i] and rng.random() >= cross:
                continue
            heights[i] -= 1
            heights[j] += 1
            touched[0], touched[1] = i, j
            many = 2
            for k in range(sides):
                touched[many], touched[many + 1] = near[i, k], near[j, k]
                many += 2
        for m in range(many):
            site = touched[m]
            n = 0
            for k in range(sides):
                n += heights[near[site, k]] >= heights[site]
            old = kind[site]
            if n != old:
                number[old] -= 1
                last = member[old, number[old]]
                member[old, place[site]] = last
                place[last] = place[site]
                kind[site] = n
                place[site] = number[n]
                member[n, number[n]] = site
                number[n] += 1


def islands(heights: Array, level: int = 1) -> NDArray[np.int64]:
    """Return how many sites each island has. The ends of the surface are joined.

    Parameters
    ----------
    heights
        A surface.
    level
        An island is a group of neighbours with this height or more.

    Examples
    --------
    >>> from surfgrowth import islands
    >>> islands(np.array([1, 0, 0, 1, 1, 1, 0, 2]))
    array([2, 3])
    """
    label, count = ndimage.label(np.asarray(heights) >= level)
    if not count:
        return np.zeros(0, np.int64)
    one, other = [], []
    for axis in range(label.ndim):
        first, last = label.take(0, axis).ravel(), label.take(-1, axis).ravel()
        joined = (first > 0) & (last > 0)
        one.append(first[joined] - 1)
        other.append(last[joined] - 1)
    ends = (np.concatenate(one), np.concatenate(other))
    links = coo_array((np.ones(len(ends[0])), ends), shape=(count, count))
    _, group = connected_components(links, directed=False)
    return np.bincount(group[label[label > 0] - 1])
