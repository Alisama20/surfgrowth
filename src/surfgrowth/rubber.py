"""A rubber that slides on something rough, and the friction because it gets warm inside."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import fft

from surfgrowth.contact import Contact, Floats, press

__all__ = ["Rubber", "Slide", "slide"]

Complex = NDArray[np.complex128]
Index = NDArray[np.intp]


@dataclass(frozen=True, eq=False)
class Rubber:
    r"""A material that is soft if it is slow, and hard if it is fast or cold.

    It has the table that a laboratory measures: it shakes a piece at some frequencies.

    Attributes
    ----------
    frequency
        Frequencies in Hz, from the smallest one. Outside of them the last values stay.
    storage
        Storage modulus :math:`E'`, the part that gives the energy back. For example in Pa.
    loss
        Loss modulus :math:`E''`, the part that becomes heat.
    poisson
        Ratio of Poisson. Rubber does not change its volume, so it is 1/2.
    temperature
        The one of the table, in degrees Celsius.
    glass
        Temperature where it becomes a glass. It is only for `at`.
    shift
        The two constants of Williams, Landel and Ferry at the temperature of the table, if you
        have measured them. Without them, `at` takes the ones that are common to most polymers.
    """

    frequency: Floats = field(repr=False)
    storage: Floats = field(repr=False)
    loss: Floats = field(repr=False)
    poisson: float = 0.5
    temperature: float = 20.0
    glass: float | None = None
    shift: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        """Check the values."""
        table = [np.asarray(x, dtype=float) for x in (self.frequency, self.storage, self.loss)]
        if table[0].ndim != 1 or len({x.shape for x in table}) != 1:
            raise ValueError("the frequencies and the two moduli must be lists of the same length")
        if min(x.min() for x in table) <= 0 or (np.diff(table[0]) <= 0).any():
            raise ValueError("the values must be positive, and the frequencies must grow")
        for name, values in zip(("frequency", "storage", "loss"), table, strict=True):
            object.__setattr__(self, name, values)

    def modulus(self, turns: ArrayLike) -> Complex:
        """Return the complex modulus of a contact, as `effective_modulus` for a rigid surface.

        Parameters
        ----------
        turns
            Angular frequencies, in radians per second. The negative ones have the opposite loss.
        """
        turns = np.asarray(turns, dtype=float)
        place = np.log(np.maximum(np.abs(turns) / (2 * np.pi), self.frequency[0]))
        known = np.log(self.frequency)
        storage = np.exp(np.interp(place, known, np.log(self.storage)))
        loss = np.exp(np.interp(place, known, np.log(self.loss)))
        return np.asarray((storage + 1j * np.sign(turns) * loss) / (1 - self.poisson**2))

    def at(self, temperature: float) -> Rubber:
        r"""Return the same rubber at another temperature.

        If it is colder, the molecules need more time to move, and it is the same as to go faster.
        The frequencies are divided by

        .. math::
            \log_{10} a = -\frac{c_1 (T - T_0)}{c_2 + T - T_0},

        that is the equation of Williams, Landel and Ferry. It is not valid below the temperature
        of the glass.

        Parameters
        ----------
        temperature
            In degrees Celsius.
        """
        if self.shift is not None:
            one, two = self.shift
        elif self.glass is not None:
            two = 51.6 + self.temperature - self.glass
            one = 17.44 * 51.6 / two
        else:
            raise ValueError("it needs the temperature of the glass, or the two constants")
        more = temperature - self.temperature
        if two + more <= 0 or (self.glass is not None and temperature < self.glass):
            raise ValueError("it is a glass at this temperature")
        slower = 10 ** (-one * more / (two + more))
        return replace(
            self, frequency=self.frequency / slower, temperature=temperature,
            shift=None if self.shift is None else (one * two / (two + more), two + more),
        )  # fmt: skip

    def softer(self, storage: float, loss: float) -> Rubber:
        """Return the same rubber with both moduli multiplied by a number.

        A rubber with carbon or silica gets softer if it is stretched, because the network of the
        particles breaks. The laboratory measures these numbers with larger and larger shakes. On
        a road the rubber is stretched by some tens of per cent.
        """
        return replace(self, storage=self.storage * storage, loss=self.loss * loss)


@dataclass(frozen=True, eq=False)
class Slide(Contact):
    """A rubber that slides. It is also a `Contact`, with its area and its gap.

    Attributes
    ----------
    friction
        Coefficient of friction: the force along the surface divided by the load. It is only the
        part of the energy that is lost inside the rubber, as on a wet road.
    """

    friction: float


def slide(
    heights: ArrayLike,
    pixel: float,
    pressure: float,
    rubber: Rubber | Callable[[Floats], Complex],
    speed: float,
    *,
    tolerance: float = 1e-4,
    steps: int = 300,
) -> Slide:
    r"""Slide a flat rubber on a rough surface that is rigid, and find where they touch.

    The rubber goes always at the same speed, to the last column. Each hill of the surface pushes
    it, and it comes back late. So it pushes more on the front of the hills than on their back,
    and that is a friction, also without any adhesion.

    Parameters
    ----------
    heights
        Heights of the surface. The ends are joined. If nothing changes from one row to the next
        one, give only one row.
    pixel
        Side of a pixel, with the unit of the heights.
    pressure
        Mean pressure: the force divided by the whole area.
    rubber
        A `Rubber`, or a function that returns the complex modulus of some angular frequencies.
    speed
        In a second, with the unit of the pixel.
    tolerance
        Largest error of the gap in the points that touch, over the roughness.
    steps
        Most times that it changes the points that touch.

    Notes
    -----
    A pressure that is a wave with the wave number :math:`q` shakes the rubber with the frequency
    :math:`\omega = q_x v`, and it moves its surface by :math:`2 p / (|q| E(\omega))`. The points
    that touch are not known. For some points it solves the equations with the method GMRES, takes
    away the ones that pull, adds the ones that go through the surface, and does it again.

    The rubber does not get warm here. In a real road it does above some centimetres per second,
    and then the friction is lower.

    Examples
    --------
    >>> import numpy as np
    >>> from surfgrowth import Rubber, random_surfaces, self_affine, slide
    >>> rubber = Rubber([1, 1e3, 1e6], [5e6, 1e7, 1e9], [5e5, 3e6, 3e8])
    >>> road = random_surfaces(self_affine(2e-5, 2e-4), 128, pixel=1e-5, seed=0)[0]
    >>> print([round(slide(road, 1e-5, 1e5, rubber, v).friction, 2) for v in (1e-4, 0.01, 1)])
    [0.02, 0.04, 0.06]
    """
    surface = np.array(heights, dtype=float)
    if surface.ndim != 2 or not np.isfinite(surface).all():
        raise ValueError("the heights must be an image with finite numbers")
    if min(pixel, pressure) <= 0 or speed < 0:
        raise ValueError("the pixel and the pressure must be positive, and the speed not negative")
    material = rubber.modulus if isinstance(rubber, Rubber) else rubber
    rough = float(surface.std())
    if rough == 0:
        flat = np.full(surface.shape, float(pressure))
        return Slide(flat, np.zeros(surface.shape), pixel, 0.0)
    surface = (surface - surface.mean()) / rough
    shape = surface.shape
    along = 2 * np.pi * fft.rfftfreq(shape[1], pixel)[None, :]
    wave = np.hypot(2 * np.pi * fft.fftfreq(shape[0], pixel)[:, None], along)
    stiff = wave * material(along * speed) * rough / (2 * pressure)
    if shape[1] % 2 == 0:
        stiff[:, -1] = stiff[:, -1].real  # the shortest wave does not have a direction
    soft = np.divide(1, stiff, out=np.zeros_like(stiff), where=wave > 0)
    stiff[0, 0] = np.abs(stiff[wave > 0]).min() / 2

    # Begin with an elastic body, that has the modulus of the waves that are steep.
    power = np.abs(fft.rfft2(surface)) ** 2 * wave**2
    slow = np.where(along > 0, along, along[0, 1]) * speed
    middle = np.exp((power * np.log(np.abs(material(slow)))).sum() / power.sum())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        force = press(surface * rough, pixel, pressure, float(middle), tolerance=0.01).pressure
    force = force / pressure
    touch = force > 0
    for step in range(steps):
        spots = np.flatnonzero(touch)
        gap = _answer(soft, force) - surface
        rest = gap.flat[spots].mean() - gap.flat[spots]
        goal = tolerance / 3 * np.sqrt(len(spots))
        left = float(np.linalg.norm(rest))
        if left > goal:
            close = goal if step > 2 else max(goal, left / 50)  # the first points are not good
            more, left = _solve(soft, stiff, shape, spots, rest, close)
            force.flat[spots] += more
            gap = _answer(soft, force) - surface
        gap -= gap.flat[spots].mean()
        pull = force < 0
        inside = ~touch & (gap < -tolerance)
        if left <= 1.01 * goal and not pull.any() and not inside.any():
            break
        if step >= 8 and pull.any():
            inside[:] = False  # a point that pulls also brings its neighbours, so it goes first
        touch = (touch & ~pull) | inside
        force = np.maximum(force, 0.0)
        force /= force.mean()
    else:
        warnings.warn("the contact did not converge: use more steps", stacklevel=2)
    slope = fft.irfft2(1j * along * fft.rfft2(_answer(soft, force)), s=shape)
    friction = float((np.maximum(force, 0.0) * slope).mean()) * rough
    clean = np.where(touch, 0.0, np.maximum(gap, 0.0)) * rough
    return Slide(np.maximum(force, 0.0) * pressure, clean, pixel, friction)


def _answer(soft: Complex, force: Floats) -> Floats:
    """Return how the surface of the rubber moves."""
    return np.asarray(fft.irfft2(soft * fft.rfft2(force), s=force.shape))


def _solve(
    soft: Complex, stiff: Complex, shape: tuple[int, ...], spots: Index, rest: Floats, goal: float,
    most: int = 80,
) -> tuple[Floats, float]:  # fmt: skip
    """Find the forces on some points that move them by some distances. Their sum is zero.

    It is the method GMRES. To guess, it takes the forces as if all the points were touching.
    """

    def apply(kernel: Complex, values: Floats) -> Floats:
        whole = np.zeros(shape)
        whole.flat[spots] = values
        answer = _answer(kernel, whole).flat[spots]
        return np.asarray(answer - answer.mean())

    size = float(np.linalg.norm(rest))
    ways, guesses = [rest / size], []
    matrix = np.zeros((most + 1, most))
    target = np.zeros(most + 1)
    target[0] = size
    for k in range(most):
        guesses.append(apply(stiff, ways[k]))
        new = apply(soft, guesses[k])
        for j in range(k + 1):
            matrix[j, k] = new @ ways[j]
            new -= matrix[j, k] * ways[j]
        matrix[k + 1, k] = np.linalg.norm(new)
        part, left, *_ = np.linalg.lstsq(matrix[: k + 2, : k + 1], target[: k + 2], rcond=None)
        error = float(np.sqrt(left[0])) if len(left) else 0.0
        if error < goal or matrix[k + 1, k] < 1e-14 * matrix[0, 0]:
            break
        ways.append(new / matrix[k + 1, k])
    return np.asarray(sum(p * g for p, g in zip(part, guesses, strict=True))), error
