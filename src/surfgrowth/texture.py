"""Random surfaces with the roughness that you want, or with the one of an image."""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numpy.typing import ArrayLike

from surfgrowth.film import Scan
from surfgrowth.models import Array

__all__ = ["random_surfaces", "self_affine", "twins"]

Spectrum = Callable[[Array], Array]


def self_affine(roughness: float, length: float, hurst: float = 1.0) -> Spectrum:
    r"""Return the power spectral density of a surface that is rough at many scales.

    .. math::
        C(q) = 4 \pi H R^2 \ell^2 \left[1 + (q \ell)^2\right]^{-1-H}

    Parameters
    ----------
    roughness
        Root mean square distance to the mean height, :math:`R`.
    length
        Size of the hills, :math:`\ell`. Two points that are farther do not know each other.
    hurst
        Exponent :math:`H`, between 0 and 1 in most of the surfaces. The hills are smooth if it is
        large. With 1/2 the correlation is exactly ``exp(-r / length)``.

    Returns
    -------
    A function of the wave number, for `random_surfaces`.
    """
    if min(roughness, length, hurst) <= 0:
        raise ValueError("the roughness, the length and the exponent must be positive")
    scale = 4 * np.pi * hurst * (roughness * length) ** 2

    def density(wave: Array) -> Array:
        return np.asarray(scale * (1 + (np.asarray(wave) * length) ** 2) ** (-1 - hurst))

    return density


def random_surfaces(
    spectrum: Spectrum | tuple[ArrayLike, ArrayLike],
    shape: int | tuple[int, int],
    *,
    pixel: float = 1.0,
    heights: ArrayLike | None = None,
    runs: int = 1,
    seed: int | None = None,
    rounds: int = 50,
) -> Array:
    """Draw surfaces at random. All of them have the same statistics, and each one is different.

    Parameters
    ----------
    spectrum
        Power spectral density: a function of the wave number, such as `self_affine` or the
        spectrum of a `Film`, or a table with the wave numbers and the values.
    shape
        Pixels in each direction. The ends are joined.
    pixel
        Side of a pixel.
    heights
        A sample of heights, as an image or random numbers of `scipy.stats`. The surfaces have the
        same distribution of heights: deep valleys, flat tops or some high peaks. Without it, it is
        a Gaussian.
    runs
        Number of surfaces.
    seed
        Seed of the random numbers.
    rounds
        Steps to have the spectrum and the heights at the same time.

    Returns
    -------
    The surfaces, with the shape ``(runs, *shape)``.
    """
    shape = (shape, shape) if isinstance(shape, int) else shape
    if len(shape) != 2 or min(shape) < 4 or runs < 1 or pixel <= 0:
        raise ValueError("it needs two sizes of 4 or more, a run and a positive pixel")
    columns = 2 * np.pi * np.fft.rfftfreq(shape[1], pixel)
    rows = 2 * np.pi * np.fft.fftfreq(shape[0], pixel)
    wave = np.hypot(rows[:, None], columns)
    if callable(spectrum):
        density = np.asarray(spectrum(wave), dtype=float).copy()
    else:
        places, values = (np.asarray(part, dtype=float) for part in spectrum)
        logs = np.log(np.maximum(wave, places[0]))
        density = np.exp(np.interp(logs, np.log(places), np.log(values)))
    density[0, 0] = 0.0
    if not np.isfinite(density).all() or (density < 0).any():
        raise ValueError("the spectrum must be finite and cannot be negative")
    size = shape[0] * shape[1]
    # White noise has a mean of ``size`` in the square of each component.
    filter_ = np.sqrt(density) / pixel
    wanted = None
    if heights is not None:
        sample = np.sort(np.asarray(heights, dtype=float).ravel())
        wanted = np.quantile(sample, (np.arange(size) + 0.5) / size)
        wanted = (wanted - wanted.mean()) / wanted.std()
        weight = np.full(density.shape[1], 2.0)
        weight[0] = 1.0
        weight[-1] = 1.0 if shape[1] % 2 == 0 else 2.0
        wanted *= np.sqrt((density * weight).sum() / size) / pixel

    def one(rng: np.random.Generator) -> Array:
        waves = np.fft.rfft2(rng.standard_normal(shape)) * filter_
        if wanted is None:
            return np.asarray(np.fft.irfft2(waves, s=shape))
        return _both(waves, wanted, shape, rounds)

    return _many(one, runs, seed)


def _many(one: Callable[[np.random.Generator], Array], runs: int, seed: int | None) -> Array:
    seeds = np.random.default_rng(seed).spawn(runs)
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        return np.stack(list(pool.map(one, seeds)))


def _both(waves: Array, wanted: Array, shape: tuple[int, int], rounds: int) -> Array:
    """Return a surface with the strength of some waves and also with some heights.

    It changes the heights, then the waves, and again. What is left to choose are the phases.
    """
    strength = np.abs(waves)
    surface = _ranked(np.fft.irfft2(waves, s=shape), wanted)
    for _ in range(rounds):
        waves = np.fft.rfft2(surface)
        waves *= strength / np.maximum(np.abs(waves), 1e-300)
        surface = _ranked(np.fft.irfft2(waves, s=shape), wanted)
    return surface


def twins(scan: Scan, runs: int = 1, *, seed: int | None = None, rounds: int = 50) -> Array:
    """Draw surfaces with the same waves and the same heights as an image, in other places.

    The spectrum and the distribution of heights are the ones of the image, and all the rest is
    random. So if a property of the image is different from the one of its twins, there is
    something more in it: grains, scratches or terraces.

    Parameters
    ----------
    scan
        The image. Use `Scan.level` before.
    runs
        Number of surfaces.
    seed
        Seed of the random numbers.
    rounds
        Steps to have the spectrum and the heights at the same time.

    Notes
    -----
    The ends of an image are different, and joining them would be a step that is not in the sample.
    So the twins have the waves of its periodic part, and their ends are joined without a step.
    """
    if runs < 1:
        raise ValueError("it needs a run")
    joined = _periodic(scan.heights)
    strength = np.abs(np.fft.rfft2(joined))
    heights = np.sort(scan.heights, axis=None)
    heights = (heights - heights.mean()) * (joined.std() / heights.std())
    shape = (joined.shape[0], joined.shape[1])

    def one(rng: np.random.Generator) -> Array:
        noise = np.fft.rfft2(rng.standard_normal(shape))
        return _both(noise / np.abs(noise) * strength, heights, shape, rounds)

    return _many(one, runs, seed)


def _periodic(image: Array) -> Array:
    """Return the image without the step between its ends, and with a mean of zero.

    What it takes away is smooth: L. Moisan, *Periodic plus smooth image decomposition* (2011).
    """
    edge = np.zeros_like(image)
    step = image[-1] - image[0]
    edge[0] += step
    edge[-1] -= step
    step = image[:, -1] - image[:, 0]
    edge[:, 0] += step
    edge[:, -1] -= step
    rows, columns = (2 * np.cos(2 * np.pi * np.arange(n) / n) for n in image.shape)
    bend = rows[:, None] + columns[: image.shape[1] // 2 + 1] - 4
    bend[0, 0] = 1.0
    smooth = np.fft.rfft2(edge) / bend
    smooth[0, 0] = 0.0
    return np.asarray(image - image.mean() - np.fft.irfft2(smooth, s=image.shape))


def _ranked(surface: Array, wanted: Array) -> Array:
    """Change the heights, and keep their order from the lowest to the highest one."""
    out = np.empty(surface.size)
    out[np.argsort(surface, axis=None)] = wanted
    return out.reshape(surface.shape)
