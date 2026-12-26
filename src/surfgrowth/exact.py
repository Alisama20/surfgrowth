"""Results with a formula, to compare with."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import airy

from surfgrowth.models import Array, Continuum

__all__ = ["Exponents", "edwards_wilkinson_width", "exponents", "tracy_widom"]


class Exponents(NamedTuple):
    """Exponents of a class: with the size, with the time, and the one that joins them."""

    alpha: float
    beta: float
    z: float


def exponents(name: str, dimension: int = 1) -> Exponents:
    """Exponents of a universality class.

    Parameters
    ----------
    name
        ``"EW"`` for Edwards and Wilkinson, ``"KPZ"`` for Kardar, Parisi and Zhang, or ``"MBE"``
        for the linear equation with diffusion of particles.
    dimension
        Dimension of the surface. For KPZ it is exact in one, and from simulations in two
        (Pagnani and Parisi, 2015), three and four (Marinari, Pagnani and Parisi, 2000).

    Examples
    --------
    >>> from surfgrowth import exponents
    >>> exponents("EW")
    Exponents(alpha=0.5, beta=0.25, z=2.0)
    """
    if name == "KPZ" and dimension in (1, 2, 3, 4):
        alpha = (0.5, 0.3869, 0.3135, 0.255)[dimension - 1]
        z = 2 - alpha
    elif name in ("EW", "MBE") and dimension >= 1:
        z = 2.0 if name == "EW" else 4.0
        alpha = max(0.0, (z - dimension) / 2)
    else:
        raise ValueError(f"no exponents for {name!r} in dimension {dimension}")
    return Exponents(alpha, alpha / z, z)


def edwards_wilkinson_width(
    model: Continuum, shape: int | tuple[int, ...], times: ArrayLike
) -> Array:
    """Mean roughness of a linear `Continuum` model on the same lattice, with the same steps.

    Parameters
    ----------
    model
        Model without slope and without wall. The bending is included.
    shape
        Sites of the lattice.
    times
        Times.
    """
    if model.slope or model.wall:
        raise ValueError("the model must be linear")
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    waves = [4 * np.sin(np.pi * np.arange(size) / size) ** 2 for size in shape]
    square = np.sum(np.meshgrid(*waves, indexing="ij"), axis=0).ravel()[1:]
    step = model.time_step(len(shape))
    # Each wave forgets a part of its height in a step, and receives noise.
    kept = (1 - step * (model.tension * square + model.bending * square**2)) ** 2
    steps = np.rint(np.asarray(times, dtype=float) / step)[..., None]
    with np.errstate(invalid="ignore", divide="ignore"):
        sums = np.where(kept == 1, steps, (1 - kept**steps) / (1 - kept))
    return np.asarray(np.sqrt(2 * model.noise * step * sums.sum(axis=-1) / np.prod(shape)))


def tracy_widom(x: ArrayLike, beta: int = 1, points: int = 60) -> tuple[Array, Array]:
    """Density and probability of the distributions of Tracy and Widom.

    They are the ones of the largest eigenvalue of a random matrix, and also the ones of the
    heights in the class of KPZ: with ``beta=1`` if the surface starts flat, and with ``beta=2``
    if it grows from a point.

    Parameters
    ----------
    x
        Values.
    beta
        One or two.
    points
        Points of the quadrature of the determinant of Fredholm (Bornemann, 2010).
    """
    if beta not in (1, 2):
        raise ValueError("beta must be one or two")
    x = np.asarray(x, dtype=float)
    nodes, weights = np.polynomial.legendre.leggauss(points)
    # From x to infinity, where the function of Airy is zero after some units.
    half = 20 if beta == 1 else 10
    nodes, weights = half * (1 + nodes), half * weights
    root = np.sqrt(weights)

    def probability(value: float) -> float:
        places = value + nodes
        if beta == 1:
            kernel = airy((places[:, None] + places) / 2)[0] / 2
        else:
            ai, slope = airy(places)[:2]
            gap = places[:, None] - places
            same = np.eye(points, dtype=bool)
            kernel = (np.outer(ai, slope) - np.outer(slope, ai)) / np.where(same, 1, gap)
            kernel[same] = slope**2 - places * ai**2
        return float(np.linalg.det(np.eye(points) - root[:, None] * kernel * root))

    small = 1e-3
    values = np.array(
        [[probability(v + k * small) for k in (-2, -1, 0, 1, 2)] for v in x.ravel()]
    ).reshape(*x.shape, 5)
    density = values @ np.array([1, -8, 0, 8, -1]) / (12 * small)
    return density, values[..., 2]
