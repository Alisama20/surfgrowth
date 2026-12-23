"""Grow many surfaces and measure them."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from numpy.typing import ArrayLike, NDArray

from surfgrowth.models import Array, Model

__all__ = ["Growth", "grow", "log_times"]


def log_times(first: float, last: float, count: int = 30) -> Array:
    """Return times with the same distance between their logarithms.

    Parameters
    ----------
    first, last
        First and last times.
    count
        Number of times.

    Examples
    --------
    >>> from surfgrowth import log_times
    >>> print(log_times(1, 100, 3))
    [  1.  10. 100.]
    """
    return np.asarray(np.geomspace(first, last, count))


def neighbours(shape: tuple[int, ...]) -> NDArray[np.int64]:
    """Table of the sites before and after each one, with the ends of the lattice joined."""
    sites = np.arange(np.prod(shape)).reshape(shape)
    sides = [np.roll(sites, k, axis).ravel() for axis in range(len(shape)) for k in (1, -1)]
    return np.stack(sides, axis=1).astype(np.int64)


def grow(
    model: Model,
    size: int | tuple[int, ...],
    times: ArrayLike,
    runs: int = 100,
    *,
    seed: int | None = None,
    start: ArrayLike | None = None,
    profiles: bool = False,
    threads: int | None = None,
) -> Growth:
    """Grow several surfaces with the same rules and measure them at some times.

    Parameters
    ----------
    model
        Rules of the growth, such as `Ballistic` or `Continuum`.
    size
        Sites of the lattice: a number in one dimension, or one for each direction. The ends are
        joined.
    times
        Times to measure, from the first to the last. In the models with particles, a unit of time
        is one particle for each site.
    runs
        Number of surfaces.
    seed
        Seed of the random numbers. The result does not depend on the number of threads.
    start
        Heights at time zero. Without it, the surface is flat.
    profiles
        Keep the heights at all the times, and not only at the last one.
    threads
        Surfaces that grow at once. Without it, one for each processor.

    Examples
    --------
    >>> from surfgrowth import RandomDeposition, grow
    >>> surface = grow(RandomDeposition(), size=1000, times=[4, 100], runs=50, seed=1)
    >>> print(surface.width.round(1))  # the square root of the time
    [ 2. 10.]
    """
    shape = (size,) if isinstance(size, int) else tuple(size)
    if not shape or min(shape) < 3:
        raise ValueError("the size must be three or more")
    if runs < 1:
        raise ValueError("there must be at least one run")
    times = np.atleast_1d(np.asarray(times, dtype=float))
    if times[0] < 0 or np.any(np.diff(times) <= 0):
        raise ValueError("the times must be positive, and each one after the one before")
    first = model.flat(shape)
    if start is not None:
        first = np.array(np.broadcast_to(np.asarray(start), shape), dtype=first.dtype)
    near = neighbours(shape)
    seeds = np.random.SeedSequence(seed).spawn(runs)

    def one(child: np.random.SeedSequence) -> tuple[Array, Array, Array]:
        rng = np.random.default_rng(child)
        heights = first.ravel().copy()
        before = 0.0
        moments, spectrum, kept = [], [], []
        for time in times:
            model.advance(heights, near, before, float(time), rng)
            before = float(time)
            mean = heights.mean()
            rest = heights - mean
            moments.append([mean, *((rest**k).mean() for k in (2, 3, 4))])
            waves = np.fft.rfftn(rest.reshape(shape))
            spectrum.append((waves.real**2 + waves.imag**2) / rest.size)
            if profiles or time == times[-1]:
                kept.append(heights.reshape(shape).copy())
        return np.array(moments), np.array(spectrum), np.array(kept)

    # The first one compiles the loops.
    results = [one(seeds[0])]
    with ThreadPoolExecutor(threads or os.cpu_count()) as pool:
        results += pool.map(one, seeds[1:])
    return Growth(
        model=model,
        shape=shape,
        times=times,
        moments=np.stack([moments for moments, _, _ in results]),
        spectrum=np.sum([spectrum for _, spectrum, _ in results], axis=0) / runs,
        profiles=np.stack([kept for _, _, kept in results], axis=1),
    )


@dataclass(frozen=True)
class Growth:
    """Measures of several surfaces that grow with the same rules.

    Attributes
    ----------
    model
        Rules of the growth.
    shape
        Sites in each direction.
    times
        Times of the measures.
    moments
        Mean height, and mean of the powers 2, 3 and 4 of the distance to it, for each run and
        time.
    spectrum
        Mean square of each Fourier component over the number of sites, at each time.
    profiles
        Heights at the last time, or at all of them, for each run.
    """

    model: Model
    shape: tuple[int, ...]
    times: Array
    moments: Array = field(repr=False)
    spectrum: Array = field(repr=False)
    profiles: Array = field(repr=False)

    @property
    def runs(self) -> int:
        """Number of surfaces."""
        return len(self.moments)

    @property
    def heights(self) -> Array:
        """Heights at the last time, for each run."""
        return np.asarray(self.profiles[-1])

    @cached_property
    def height(self) -> Array:
        """Mean height at each time."""
        return np.asarray(self.moments[:, :, 0].mean(axis=0))

    @cached_property
    def height_error(self) -> Array:
        """Statistical error of `height`."""
        return self._error(self.moments[:, :, 0])

    @cached_property
    def width(self) -> Array:
        """Roughness at each time: the root mean square distance to the mean height of a run."""
        return np.asarray(np.sqrt(self.moments[:, :, 1].mean(axis=0)))

    @cached_property
    def width_error(self) -> Array:
        """Statistical error of `width`."""
        return np.asarray(self._error(self.moments[:, :, 1]) / (2 * np.maximum(self.width, 1e-300)))

    @cached_property
    def cumulants(self) -> Array:
        """Cumulants 1 to 4 of the height of a site, over all the sites and runs, at each time."""
        mean, second, third, fourth = np.moveaxis(self.moments, 2, 0)
        middle = mean.mean(axis=0)
        off = mean - middle
        two = (second + off**2).mean(axis=0)
        three = (third + 3 * off * second + off**3).mean(axis=0)
        four = (fourth + 4 * off * third + 6 * off**2 * second + off**4).mean(axis=0)
        return np.array([middle, two, three, four - 3 * two**2])

    @property
    def skewness(self) -> Array:
        """Skewness of the height of a site, zero for a Gaussian."""
        return np.asarray(self.cumulants[2] / self.cumulants[1] ** 1.5)

    @property
    def kurtosis(self) -> Array:
        """Excess kurtosis of the height of a site, zero for a Gaussian."""
        return np.asarray(self.cumulants[3] / self.cumulants[1] ** 2)

    def structure_factor(self, index: int = -1) -> tuple[Array, Array]:
        """Wave numbers and structure factor at one of the times.

        In a rough surface it goes as ``k**-(2 * alpha + dimension)`` for the waves that are
        shorter than the correlation length. With several directions, it is the mean over each
        ring of wave numbers.

        Parameters
        ----------
        index
            Position of the time in `times`.
        """
        axes = [2 * np.pi * np.fft.fftfreq(size) for size in self.shape[:-1]]
        axes.append(2 * np.pi * np.fft.rfftfreq(self.shape[-1]))
        wave = np.sqrt(sum(axis**2 for axis in np.meshgrid(*axes, indexing="ij", sparse=True)))
        values = self.spectrum[index]
        if len(self.shape) == 1:
            return wave[1:], values[1:]
        ring = np.rint(wave / (2 * np.pi / max(self.shape))).astype(int).ravel()
        keep = ring[(ring > 0) & (wave.ravel() <= np.pi)]
        number = np.bincount(ring)
        rings = np.unique(keep)
        return (
            np.bincount(ring, wave.ravel())[rings] / number[rings],
            np.bincount(ring, values.ravel())[rings] / number[rings],
        )

    def _error(self, values: Array) -> Array:
        if self.runs == 1:
            return np.full(values.shape[1], np.nan)
        return np.asarray(values.std(axis=0, ddof=1) / np.sqrt(self.runs))
