"""From images of thin films to the roughness of a thicker one."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import trapezoid
from scipy.optimize import brentq, minimize

from surfgrowth.models import Array

__all__ = ["Film", "FilmFit", "Scan", "fit_film"]


@dataclass(frozen=True)
class Scan:
    """Image of the heights of a film, from an atomic force microscope for example.

    All the lengths must have the same unit, such as nanometres.

    Attributes
    ----------
    heights
        Heights of the pixels, in two dimensions.
    pixel
        Side of a pixel.
    thickness
        Thickness of the film. Zero is the substrate.
    """

    heights: Array = field(repr=False)
    pixel: float
    thickness: float

    def __post_init__(self) -> None:
        """Check the values."""
        heights = np.asarray(self.heights, dtype=float)
        if heights.ndim != 2 or min(heights.shape) < 16:
            raise ValueError("the heights must be an image of 16 x 16 pixels or more")
        if not np.isfinite(heights).all():
            raise ValueError("the heights must be finite")
        if self.pixel <= 0 or self.thickness < 0:
            raise ValueError("the pixel must be positive, and the thickness cannot be negative")
        object.__setattr__(self, "heights", heights)

    @property
    def size(self) -> float:
        """Shortest side of the image."""
        return float(min(self.heights.shape) * self.pixel)

    @property
    def roughness(self) -> float:
        """Root mean square distance to the mean height. Use `level` before."""
        return float(self.heights.std())

    @property
    def skewness(self) -> float:
        """Skewness of the heights. It is close to zero if the growth is linear."""
        rest = self.heights - self.heights.mean()
        return float((rest**3).mean() / (rest**2).mean() ** 1.5)

    def level(self, degree: int = 1, *, lines: bool = False) -> Scan:
        """Remove the tilt of the sample, and the curvature of the scanner.

        Parameters
        ----------
        degree
            Degree of the surface to remove: one for a plane.
        lines
            Remove first the median of each row, for the jumps between the lines of a microscope.
            It also removes a part of the long waves of the film.
        """
        heights = self.heights - np.median(self.heights, axis=1, keepdims=True) * lines
        y, x = (np.linspace(-1, 1, n) for n in heights.shape)
        terms = [
            np.outer(y**i, x**j).ravel() for i in range(degree + 1) for j in range(degree + 1 - i)
        ]
        matrix = np.stack(terms, axis=1)
        solution = np.linalg.solve(matrix.T @ matrix, matrix.T @ heights.ravel())
        return replace(self, heights=heights - (matrix @ solution).reshape(heights.shape))

    def spectrum(self, bands: int = 30) -> tuple[Array, Array]:
        """Wave numbers and power spectral density, the mean over the directions.

        The density has the unit of a length to the fourth power. Its integral over the wave
        numbers, over ``4 * pi**2``, is the square of the roughness.

        Parameters
        ----------
        bands
            Number of bands of wave numbers, with the same distance between their logarithms.
        """
        wave, power = _periodogram(self)
        keep = (wave > 1.5 * 2 * np.pi / self.size) & (wave <= np.pi / self.pixel)
        wave, power = wave[keep], power[keep]
        edges = np.geomspace(wave.min(), wave.max() * (1 + 1e-9), bands + 1)
        band = np.digitize(wave, edges)
        number = np.bincount(band)
        full = np.flatnonzero(number)
        return (
            np.exp(np.bincount(band, np.log(wave))[full] / number[full]),
            np.bincount(band, power)[full] / number[full],
        )


@dataclass(frozen=True)
class Film:
    """A film that grows with noise while its surface gets smoother.

    Attributes
    ----------
    volume
        Volume of the units that arrive at random. It sets the noise.
    smoothing
        Coefficients of the ways to get smoother, with the power of the wave number as the key:
        1 for viscous flow, 2 for evaporation and condensation, 3 for diffusion in the volume, and
        4 for diffusion on the surface. A wave decays as ``exp(-coefficient * k**power * d)``,
        with ``d`` the thickness.
    substrate
        Wave numbers and power spectral density of the substrate. Without it, it is flat.
    """

    volume: float
    smoothing: Mapping[int, float]
    substrate: tuple[Array, Array] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Check the values."""
        if self.volume < 0 or any(value < 0 for value in self.smoothing.values()):
            raise ValueError("the volume and the smoothing cannot be negative")

    def decay(self, wave: ArrayLike, thickness: float) -> Array:
        """Logarithm of the decay of the power of a wave that is already there.

        Parameters
        ----------
        wave
            Wave numbers.
        thickness
            Thickness that grows on top of it.
        """
        wave = np.asarray(wave, dtype=float)
        parts = [2 * thickness * c * wave**n for n, c in self.smoothing.items()]
        return np.asarray(np.sum(parts, axis=0))

    def spectrum(self, wave: ArrayLike, thickness: float) -> Array:
        """Power spectral density of the surface.

        Parameters
        ----------
        wave
            Wave numbers.
        thickness
            Thickness of the film.
        """
        wave = np.asarray(wave, dtype=float)
        decay = np.maximum(self.decay(wave, thickness), 1e-12)
        density = self.volume * thickness * -np.expm1(-decay) / decay
        if self.substrate is not None:
            places, values = (np.log(part) for part in self.substrate)
            logs = np.log(np.maximum(wave, 1e-300))
            density = density + np.exp(np.interp(logs, places, values) - decay)
        return np.asarray(density)

    def roughness(self, thickness: float, size: float, pixel: float) -> float:
        """Roughness of an image, from the waves between its size and two pixels.

        Parameters
        ----------
        thickness
            Thickness of the film.
        size, pixel
            Side of the image and of its pixels. A larger image has more long waves, so it is
            rougher.
        """
        if not 0 < pixel < size:
            raise ValueError("the pixel must be positive and smaller than the image")
        logs = np.linspace(np.log(2 * np.pi / size), np.log(np.pi / pixel), 400)
        wave = np.exp(logs)
        parts = self.spectrum(wave, thickness) * wave**2 / (2 * np.pi)
        return float(np.sqrt(trapezoid(parts, logs)))

    def thickness(self, roughness: float, size: float, pixel: float) -> float:
        """Find the thickest film with a roughness below a limit.

        It is infinite if the roughness stops before the limit, and zero if the film is always
        rougher.

        Parameters
        ----------
        roughness
            Limit of the roughness.
        size, pixel
            Side of the image and of its pixels.
        """

        def excess(log: float) -> float:
            return self.roughness(np.exp(log), size, pixel) - roughness

        # The film can be smoother than the substrate at the start, so the last crossing counts.
        logs = np.log(size) + np.linspace(-14, 14, 141)
        above = np.array([excess(log) > 0 for log in logs])
        if above.all():
            return 0.0
        if not above[-1]:
            return float("inf")
        last = int(np.flatnonzero(~above)[-1])
        return float(np.exp(brentq(excess, logs[last], logs[last + 1])))

    def surface(
        self, thickness: float, shape: tuple[int, int], pixel: float, seed: int | None = None
    ) -> Scan:
        """Make a random surface with the statistics of the film.

        Parameters
        ----------
        thickness
            Thickness of the film.
        shape
            Number of pixels in each direction.
        pixel
            Side of a pixel.
        seed
            Seed of the random numbers.
        """
        noise = np.fft.fft2(np.random.default_rng(seed).normal(size=shape))
        density = self.spectrum(_waves(shape, pixel), thickness)
        density[0, 0] = 0
        return Scan(np.fft.ifft2(noise * np.sqrt(density) / pixel).real, pixel, thickness)


@dataclass(frozen=True)
class FilmFit:
    """Film that agrees with some images.

    Attributes
    ----------
    film
        The film.
    errors
        Statistical errors of the volume and of each coefficient of the smoothing.
    noise
        Roughness of each pixel on its own, from the microscope or from the steps of the atoms.
    misfit
        For each image, mean square distance between its spectrum and the one of the film, in
        units of the statistical error. It is about one if the film explains the image. Above
        three, another process is at work and a prediction is not safe.
    samples
        Films that agree with random images like the ones of the fit. Their spread is the error.
    """

    film: Film
    errors: tuple[float, ...]
    noise: float
    misfit: tuple[float, ...]
    samples: tuple[Film, ...] = field(repr=False)

    def roughness(self, thickness: float, size: float, pixel: float) -> tuple[float, float]:
        """Roughness of an image, without `noise`, and its error.

        The error is the statistical one of the fit. It does not know if another process starts
        in a thicker film.

        Parameters
        ----------
        thickness
            Thickness of the film.
        size, pixel
            Side of the image and of its pixels.
        """
        values = [film.roughness(thickness, size, pixel) for film in self.samples]
        return self.film.roughness(thickness, size, pixel), float(np.std(values))

    def thickness(self, roughness: float, size: float, pixel: float) -> tuple[float, float, float]:
        """Thickest film with a roughness below a limit, and the two ends of its error.

        They are infinite if the roughness stops before the limit, and zero if the film is always
        rougher. Two thirds of the samples are between the two ends.

        Parameters
        ----------
        roughness
            Limit of the roughness.
        size, pixel
            Side of the image and of its pixels.
        """
        values = sorted(film.thickness(roughness, size, pixel) for film in self.samples)
        low, high = (values[round(part * (len(values) - 1))] for part in (1 / 6, 5 / 6))
        return self.film.thickness(roughness, size, pixel), low, high


def fit_film(
    scans: Sequence[Scan],
    smoothing: Sequence[int] = (2, 4),
    *,
    shortest: float | None = None,
    longest: float | None = None,
    samples: int = 40,
) -> FilmFit:
    """Find the film that agrees with images at one or more thicknesses.

    All the images must come from the same process. An image with zero thickness gives the
    substrate. The images are levelled with a plane first. There is a warning if the film does not
    explain the images.

    Parameters
    ----------
    scans
        Images. With thicknesses that are far from each other, the coefficients are better known.
    smoothing
        Powers of the wave number in `Film.smoothing`.
    shortest, longest
        Wavelengths to use. By default, from four pixels to a third of the image. The tip of a
        microscope does not see waves that are shorter than itself.
    samples
        Number of random sets of images for the errors.

    Examples
    --------
    >>> from surfgrowth import Film, fit_film
    >>> film = Film(volume=0.5, smoothing={4: 20.0})
    >>> scans = [film.surface(d, (256, 256), pixel=2, seed=d) for d in (5, 20)]
    >>> found = fit_film(scans, smoothing=[4])
    >>> value, error = found.roughness(100, size=512, pixel=2)
    >>> print(f"{value:.2f} +- {error:.2f}, exact {film.roughness(100, 512, 2):.2f}")
    0.33 +- 0.01, exact 0.33
    """
    images = [scan.level() for scan in scans if scan.thickness > 0]
    bare = [scan.level() for scan in scans if scan.thickness == 0]
    powers_of_wave = tuple(smoothing)
    if not images:
        raise ValueError("there must be one image of the film or more")
    if not powers_of_wave or min(powers_of_wave) <= 0:
        raise ValueError("the powers of the smoothing must be positive")
    substrate = None
    if bare:
        spectra = [scan.spectrum() for scan in bare]
        wave = np.sort(np.concatenate([part[0] for part in spectra]))
        values = [np.interp(np.log(wave), np.log(k), np.log(s)) for k, s in spectra]
        substrate = wave, np.exp(np.mean(values, axis=0))
    data = [_Data(scan, shortest, longest) for scan in images]

    # Rough values to start, with the waves in the middle of the images.
    middle = np.exp(np.mean([np.log(part.wave).mean() for part in data]))
    depth = np.exp(np.mean([np.log(part.thickness) for part in data]))
    density = np.mean([np.exp(np.log(part.power).mean()) for part in data])
    start = [density / depth, *(1 / (2 * depth * middle**n) for n in powers_of_wave)]
    start.append(1e-3 * density / data[0].pixel ** 2)
    scale = np.array(start)

    def model(values: Array, part: _Data) -> Callable[[Array], Array]:
        film = _film(values[:-1], powers_of_wave, substrate)
        return lambda wave: film.spectrum(wave, part.thickness) + values[-1] * part.pixel**2

    def cost(logs: Array, powers: Sequence[Array]) -> tuple[float, Array]:
        """Minus the logarithm of the likelihood (Whittle), and its slope."""
        values = scale * np.exp(logs)
        total, slope = 0.0, np.zeros(len(logs))
        for part, power in zip(data, powers, strict=True):
            middle = part.expected(model(values, part))
            ratio = power / middle
            total += float(part.weight @ (np.log(middle) + ratio))
            pull = part.weight * part.mixing * (1 - ratio) / middle
            # How the spectrum changes with the volume, with each coefficient and with the noise.
            film = _film(values[:-1], powers_of_wave, substrate)
            bare = np.exp(-film.decay(part.wave, part.thickness))
            fresh = replace(film, volume=1.0, substrate=None).spectrum(part.wave, part.thickness)
            old = film.spectrum(part.wave, part.thickness) - values[0] * fresh
            slope[0] += pull @ fresh
            slope[-1] += pull.sum() * part.pixel**2
            whole = part.thickness * bare
            for i, power_of_wave in enumerate(powers_of_wave, 1):
                rate = 2 * part.thickness * part.wave**power_of_wave
                decay = np.maximum(film.decay(part.wave, part.thickness), 1e-12)
                slope[i] += pull @ (rate * (values[0] * (whole - fresh) / decay - old))
        return total, slope * values

    def best(logs: Array, powers: Sequence[Array]) -> Array:
        bounds = [(-25, 25)] * len(logs)
        found = minimize(cost, logs, powers, jac=True, method="L-BFGS-B", bounds=bounds)
        return np.asarray(found.x)

    logs = np.zeros(len(scale))
    for _ in range(4):
        # The window mixes the waves that are close. The correction depends on the film.
        for part in data:
            part.correct(model(scale * np.exp(logs), part))
        logs = best(logs, [part.power for part in data])

    values = scale * np.exp(logs)
    expected = [part.expected(model(values, part)) for part in data]
    misfit = tuple(part.misfit(mean) for part, mean in zip(data, expected, strict=True))
    if max(misfit) > 3:
        warnings.warn(
            f"the images do not follow a linear film: the misfit is {max(misfit):.0f} and it should"
            " be about one, so do not trust the predictions",
            stacklevel=2,
        )
    rng = np.random.default_rng(0)
    others = []
    for _ in range(samples):
        powers = [
            mean * rng.gamma(part.weight) / part.weight
            for part, mean in zip(data, expected, strict=True)
        ]
        # A coefficient that is zero in the fit can be larger in a sample.
        others.append(scale * np.exp(best(np.maximum(logs, -6), powers)))
    return FilmFit(
        film=_film(values[:-1], powers_of_wave, substrate),
        errors=tuple(float(error) for error in np.std(others, axis=0)[:-1]),
        noise=float(np.sqrt(values[-1])),
        misfit=misfit,
        samples=tuple(_film(other[:-1], powers_of_wave, substrate) for other in others),
    )


def _film(values: Array, powers: tuple[int, ...], substrate: tuple[Array, Array] | None) -> Film:
    pairs = zip(powers, values[1:], strict=True)
    return Film(float(values[0]), {n: float(value) for n, value in pairs}, substrate)


def _waves(shape: tuple[int, ...], pixel: float) -> Array:
    """Wave number of each component of the Fourier transform."""
    y, x = (2 * np.pi * np.fft.fftfreq(size, pixel) for size in shape)
    return np.asarray(np.hypot(y[:, None], x))


def _periodogram(scan: Scan) -> tuple[Array, Array]:
    """Wave numbers and power of an image. A window hides that its ends are different."""
    window = np.outer(*(np.hanning(size + 1)[:-1] for size in scan.heights.shape))
    window /= np.sqrt((window**2).mean())
    waves = np.fft.fft2((scan.heights - scan.heights.mean()) * window)
    power = (waves.real**2 + waves.imag**2) * scan.pixel**2 / scan.heights.size
    return _waves(scan.heights.shape, scan.pixel), power


# Number of waves that the window makes equal, for the errors: (35 / 18)**2.
_MIXED = (35 / 18) ** 2


class _Data:
    """Power of an image, with the waves of the same length together."""

    def __init__(self, scan: Scan, shortest: float | None, longest: float | None) -> None:
        self.thickness, self.pixel = scan.thickness, scan.pixel
        self.grid, power = _periodogram(scan)
        low = 2 * np.pi / (longest or scan.size / 3)
        high = 2 * np.pi / (shortest or 4 * scan.pixel)
        self.keep = (self.grid >= low * (1 - 1e-9)) & (self.grid <= high * (1 + 1e-9))
        if self.keep.sum() < 100:
            raise ValueError("the image has too few waves between the two wavelengths")
        # Rings as thin as the distance between two waves. `correct` knows how wide they are.
        ring = np.rint(self.grid[self.keep] * scan.size / (2 * np.pi)).astype(int)
        self.place = np.unique(ring, return_inverse=True)[1]
        self.number = np.bincount(self.place)
        self.wave = np.bincount(self.place, self.grid[self.keep]) / self.number
        self.power = np.bincount(self.place, power[self.keep]) / self.number
        # Each wave is twice in the transform.
        self.weight = self.number / 2 / _MIXED
        self.mixing = np.ones(len(self.wave))

    def expected(self, spectrum: Callable[[Array], Array]) -> Array:
        """Mean power of the image if the surface has some spectrum."""
        return np.asarray(spectrum(self.wave) * self.mixing)

    def correct(self, spectrum: Callable[[Array], Array]) -> None:
        """Calculate how the window mixes the waves of some spectrum."""
        mixed = spectrum(self.grid)
        for axis in (0, 1):
            sides = np.roll(mixed, 1, axis) + np.roll(mixed, -1, axis)
            mixed = 2 / 3 * mixed + sides / 6
        ratio = np.bincount(self.place, mixed[self.keep]) / self.number
        self.mixing = ratio / spectrum(self.wave)

    def misfit(self, expected: Array) -> float:
        """Mean square of the distance in 12 bands, over the statistical error."""
        edges = np.geomspace(self.wave[0], self.wave[-1] * (1 + 1e-9), 13)
        band = np.digitize(self.wave, edges)
        weight = np.bincount(band, self.weight)
        full = weight > 3
        mean = np.bincount(band, self.weight * (self.power / expected - 1))[full] / weight[full]
        return float((mean**2 * weight[full]).mean())
