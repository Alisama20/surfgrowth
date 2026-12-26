"""Measures and exponents."""

import numpy as np
import pytest

from surfgrowth import (
    Continuum,
    Relaxation,
    Restricted,
    SingleStep,
    Wall,
    collapse,
    edwards_wilkinson_width,
    exponents,
    fit_power,
    grow,
    local_exponent,
    log_times,
    tracy_widom,
)


def test_the_result_does_not_depend_on_the_threads():
    one, many = (grow(Relaxation(), 32, [5, 20], 20, seed=1, threads=n) for n in (1, 8))
    assert np.array_equal(one.moments, many.moments)
    assert np.array_equal(one.heights, many.heights)
    assert one.runs == 20


def test_the_cumulants_are_the_ones_of_all_the_heights():
    surface = grow(Restricted(), 40, [5, 30], runs=25, seed=2, profiles=True)
    assert surface.profiles.shape == (2, 25, 40)
    for index in range(2):
        heights = surface.profiles[index].ravel()
        rest = heights - heights.mean()
        assert surface.height[index] == pytest.approx(heights.mean())
        assert surface.cumulants[1][index] == pytest.approx(rest.var())
        assert surface.skewness[index] == pytest.approx((rest**3).mean() / rest.var() ** 1.5)
        assert surface.kurtosis[index] == pytest.approx((rest**4).mean() / rest.var() ** 2 - 3)


@pytest.mark.parametrize("shape", [128, (32, 32)])
def test_the_structure_factor_of_a_surface_in_equilibrium(shape):
    surface = grow(Continuum(step=0.02), shape, [1500 if shape == 128 else 100], 200, seed=3)
    wave, values = surface.structure_factor()
    long = wave < 0.7
    assert values[long] * wave[long] ** 2 == pytest.approx(1, rel=0.3)
    # All the components together are the roughness.
    if shape == 128:
        total = (2 * values[:-1].sum() + values[-1]) / shape
        assert total == pytest.approx(surface.width[0] ** 2)


def test_a_surface_can_start_with_any_shape():
    x = np.arange(200)
    surface = grow(SingleStep(), 200, [0, 60], runs=200, seed=4, start=abs(x - 100), profiles=True)
    assert np.array_equal(surface.profiles[0][0], abs(x - 100))
    # A wedge becomes a parabola, with the mean of Tracy and Widom (Johansson, 2000).
    ratio = (x[70:131] - 100) / 60
    exact = 30 * (1 + ratio**2) + 1.7711 * (30 * (1 - ratio**2) ** 2) ** (1 / 3)
    assert surface.profiles[1].mean(axis=0)[70:131] == pytest.approx(exact, abs=1.5)


@pytest.mark.parametrize(("model", "name"), [(Relaxation(), "EW"), (Restricted(), "KPZ")])
def test_the_sizes_collapse_with_the_exponents_of_the_class(model, name):
    exact = exponents(name)
    surfaces = [
        grow(model, size, log_times(2, 3 * size**exact.z, 20), 200, seed=size)
        for size in (32, 64, 128)
    ]
    found = collapse(surfaces, first=8)
    assert found.alpha == pytest.approx(exact.alpha, abs=0.04)
    assert found.z == pytest.approx(exact.z, abs=0.2)
    assert found.beta == pytest.approx(found.alpha / found.z)
    assert found.mismatch < 4
    assert 0 < found.alpha_error < 0.03
    time, width = found.curve(surfaces[0])
    assert time[-1] == pytest.approx(surfaces[0].times[-1] / 32**found.z)
    assert width[-1] == pytest.approx(surfaces[0].width[-1] / 32**found.alpha)


@pytest.mark.parametrize(("power", "theta"), [(0.0, 0.5), (4.0, 0.25)])
def test_the_thickness_of_a_wetting_film_grows_as_a_power(power, theta):
    model = Continuum(wall=Wall(power=power), step=0.1)
    film = grow(model, 128, log_times(10, 1000, 12), runs=64, seed=1)
    law = fit_power(film.times, film.height, low=30, error=film.height_error)
    assert law.exponent == pytest.approx(theta, abs=0.03)


def test_a_power_law():
    x = np.geomspace(1, 100, 9)
    law = fit_power(x, 2 * x**0.3)
    assert law.exponent == pytest.approx(0.3)
    assert law(7) == pytest.approx(2 * 7**0.3)
    assert law.error < 1e-10
    middle, slopes = local_exponent(x, 2 * x**0.3)
    assert middle == pytest.approx(np.sqrt(x[1:] * x[:-1]))
    assert slopes == pytest.approx(0.3)


def test_the_error_of_a_power_law_is_the_spread_of_many_fits():
    rng = np.random.default_rng(1)
    x = np.geomspace(1, 100, 12)
    laws = [
        fit_power(x, x**0.5 * np.exp(0.01 * rng.normal(size=12)), error=0.01 * x**0.5)
        for _ in range(300)
    ]
    spread = np.std([law.exponent for law in laws])
    assert np.median([law.error for law in laws]) == pytest.approx(spread, rel=0.15)


@pytest.mark.parametrize(
    ("beta", "moments"),
    [(1, (-1.2065336, 1.6077810, 0.2934645)), (2, (-1.7710868, 0.8131948, 0.2240842))],
)
def test_the_distributions_of_tracy_and_widom(beta, moments):
    x, step = np.linspace(-9, 9, 361, retstep=True)
    density, probability = tracy_widom(x, beta)
    mean = (density * x).sum() * step
    variance = (density * (x - mean) ** 2).sum() * step
    skewness = (density * (x - mean) ** 3).sum() * step / variance**1.5
    assert (mean, variance, skewness) == pytest.approx(moments, abs=1e-5)
    assert probability[[0, -1]] == pytest.approx([0, 1], abs=1e-6)


def test_the_exponents_of_the_classes():
    assert exponents("MBE") == (1.5, 0.375, 4)
    assert exponents("EW", 2) == (0, 0, 2)
    assert exponents("KPZ", 2).beta == pytest.approx(0.24, abs=0.002)
    for dimension in (1, 2, 3, 4):
        alpha, beta, z = exponents("KPZ", dimension)
        assert alpha + z == 2
        assert beta == alpha / z
    with pytest.raises(ValueError, match="no exponents"):
        exponents("KPZ", 5)


def test_wrong_arguments():
    model = Relaxation()
    with pytest.raises(ValueError, match="three or more"):
        grow(model, 2, [1])
    with pytest.raises(ValueError, match="at least one run"):
        grow(model, 8, [1], runs=0)
    with pytest.raises(ValueError, match="each one after"):
        grow(model, 8, [2, 1])
    with pytest.raises(ValueError, match="two sizes"):
        collapse([grow(model, 8, [1, 2], 2)])
    with pytest.raises(ValueError, match="three points"):
        fit_power([1, 2], [1, 2])
    with pytest.raises(ValueError, match="one or two"):
        tracy_widom(0, 4)
    with pytest.raises(ValueError, match="must be linear"):
        edwards_wilkinson_width(Continuum(slope=1), 8, 1)
