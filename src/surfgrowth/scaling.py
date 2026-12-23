"""Exponents and scaling of rough surfaces."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize

from surfgrowth.growth import Growth
from surfgrowth.models import Array

__all__ = ["Collapse", "PowerLaw", "collapse", "fit_power", "local_exponent"]


@dataclass(frozen=True)
class PowerLaw:
    """Law ``amplitude * x**exponent``.

    Attributes
    ----------
    exponent
        Exponent.
    error
        Statistical error of the exponent.
    amplitude
        Value for ``x = 1``.
    """

    exponent: float
    error: float
    amplitude: float

    def __call__(self, x: ArrayLike) -> Array:
        """Value of the law."""
        return np.asarray(self.amplitude * np.asarray(x, dtype=float) ** self.exponent)


def fit_power(
    x: ArrayLike, y: ArrayLike, low: float = 0, high: float = np.inf, error: ArrayLike | None = None
) -> PowerLaw:
    """Fit a power law with a line between the logarithms.

    Parameters
    ----------
    x, y
        Positive values.
    low, high
        First and last values of ``x`` for the fit.
    error
        Statistical error of each ``y``. Without it, all the points have the same weight, and the
        error of the exponent comes from their distance to the line.

    Examples
    --------
    >>> from surfgrowth import fit_power
    >>> law = fit_power([1, 2, 4, 8], [3, 6, 12, 24])
    >>> print(f"{law.exponent:.2f} {law.amplitude:.2f}")
    1.00 3.00
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    use = (x >= low) & (x <= high) & (x > 0) & (y > 0)
    if use.sum() < 3:
        raise ValueError("the fit needs three points or more")
    logs, values = np.log(x[use]), np.log(y[use])
    weights = np.ones_like(logs) if error is None else (y / np.asarray(error, dtype=float))[use]
    matrix = np.stack([logs, np.ones_like(logs)], axis=1) * weights[:, None]
    solution = np.linalg.lstsq(matrix, values * weights, rcond=None)[0]
    rest = values * weights - matrix @ solution
    spread = rest @ rest / (len(logs) - 2)
    # With the errors of the points, a bad fit makes the error larger, but a good one not smaller.
    scale = spread if error is None else max(1.0, spread)
    variance = scale * np.linalg.inv(matrix.T @ matrix)[0, 0]
    return PowerLaw(float(solution[0]), float(np.sqrt(variance)), float(np.exp(solution[1])))


def local_exponent(x: ArrayLike, y: ArrayLike) -> tuple[Array, Array]:
    """Slope between the logarithms of each two points, and the middle of each interval.

    A power law has the same slope everywhere. If it changes, a single fit is not enough.

    Parameters
    ----------
    x, y
        Positive values.
    """
    logs = np.log(np.asarray(x, dtype=float))
    slopes = np.diff(np.log(np.asarray(y, dtype=float))) / np.diff(logs)
    return np.exp((logs[1:] + logs[:-1]) / 2), np.asarray(slopes)


@dataclass(frozen=True)
class Collapse:
    """Exponents that put the roughness of several sizes on one curve (Family and Vicsek).

    Attributes
    ----------
    alpha
        Exponent of the roughness with the size, after a long time.
    z
        Exponent of that time with the size.
    alpha_error, z_error
        Statistical errors.
    mismatch
        Mean square distance between the curves, in units of the statistical error. It is close to
        one if they are the same.
    """

    alpha: float
    z: float
    alpha_error: float
    z_error: float
    mismatch: float

    @property
    def beta(self) -> float:
        """Exponent of the roughness with the time, before it feels the size."""
        return self.alpha / self.z

    def curve(self, growth: Growth) -> tuple[Array, Array]:
        """Time and roughness of one size on the common curve.

        Parameters
        ----------
        growth
            One of the sizes.
        """
        size = growth.shape[0]
        return growth.times / size**self.z, growth.width / size**self.alpha


def collapse(
    growths: Sequence[Growth],
    alpha: float = 0.5,
    z: float = 1.75,
    *,
    first: float = 10,
    samples: int = 20,
) -> Collapse:
    """Find the exponents that put several sizes on one curve.

    Parameters
    ----------
    growths
        The same model with two sizes or more.
    alpha, z
        First guess.
    first
        First time that counts. The scaling is not valid while the correlations are as short as
        the lattice.
    samples
        Number of random sets of runs for the errors.
    """
    if len({growth.shape for growth in growths}) < 2:
        raise ValueError("a collapse needs two sizes or more")

    def best(sample: Sequence[Growth], guess: tuple[float, float]) -> tuple[Array, float]:
        curves = []
        for growth in sample:
            use = growth.times >= first
            relative = growth.width_error[use] / growth.width[use]
            curves.append(
                (growth.shape[0], np.log(growth.times[use]), np.log(growth.width[use]), relative)
            )

        def distance(exponents: Array) -> float:
            moved = [
                (t - exponents[1] * np.log(size), w - exponents[0] * np.log(size), error)
                for size, t, w, error in curves
            ]
            total, count = 0.0, 0
            for i, (t, w, error) in enumerate(moved):
                for j, (other_t, other_w, other_error) in enumerate(moved):
                    inside = (t >= other_t[0]) & (t <= other_t[-1])
                    if i == j or not inside.any():
                        continue
                    there = np.interp(t[inside], other_t, other_w)
                    noise = error[inside] ** 2 + np.interp(t[inside], other_t, other_error) ** 2
                    total += float(((w[inside] - there) ** 2 / noise).sum())
                    count += int(inside.sum())
            # Curves that do not meet are the worst case.
            return total / count if count > len(moved) else 1e12

        found = minimize(distance, guess, method="Nelder-Mead", options={"xatol": 1e-4})
        return found.x, float(found.fun)

    exponents, mismatch = best(growths, (alpha, z))
    rng = np.random.default_rng(0)
    others = []
    for _ in range(samples):
        sample = [
            replace(growth, moments=growth.moments[rng.integers(growth.runs, size=growth.runs)])
            for growth in growths
        ]
        others.append(best(sample, (exponents[0], exponents[1]))[0])
    errors = np.std(others, axis=0, ddof=1)
    return Collapse(
        alpha=float(exponents[0]),
        z=float(exponents[1]),
        alpha_error=float(errors[0]),
        z_error=float(errors[1]),
        mismatch=mismatch,
    )
