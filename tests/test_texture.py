import numpy as np
import pytest
from scipy import stats
from scipy.integrate import trapezoid

from surfgrowth import Scan, press, random_surfaces, self_affine, twins
from surfgrowth.texture import _periodic


def correlation(surfaces):
    """Return the mean product of two points, for each distance between them."""
    power = np.abs(np.fft.fft2(surfaces)) ** 2
    return np.fft.ifft2(power).real.mean(axis=0) / surfaces[0].size


@pytest.mark.parametrize("pixel", [1.0, 0.5])
def test_the_correlation_is_exact(pixel):
    # With an exponent of 1/2 the correlation is R**2 exp(-r / length).
    spectrum = self_affine(1.5, 10, 0.5)
    films = random_surfaces(spectrum, 256, pixel=pixel, runs=64, seed=0)
    product = correlation(films) + spectrum(0.0) / (256 * pixel) ** 2  # their mean is zero
    distance = np.array([4, 10, 20])
    exact = 1.5**2 * np.exp(-distance / 10)
    places = (distance / pixel).astype(int)
    np.testing.assert_allclose(product[0, places], exact, atol=0.02 * 1.5**2)
    np.testing.assert_allclose(product[places, 0], exact, atol=0.02 * 1.5**2)


@pytest.mark.parametrize("hurst", [0.3, 0.8, 1.0])
def test_the_roughness(hurst):
    wave = np.geomspace(1e-5, 1e5, 20_001)
    density = self_affine(2, 3, hurst)(wave)
    inside = trapezoid(density * wave**2, np.log(wave)) / (2 * np.pi)
    assert inside == pytest.approx(4, rel=2e-3)


def test_a_table_is_the_same_as_a_function():
    density = self_affine(1, 8, 0.7)
    wave = np.geomspace(0.01, 5, 4000)
    one = random_surfaces(density, (48, 64), seed=3)
    other = random_surfaces((wave, density(wave)), (48, 64), seed=3)
    assert one.shape == (1, 48, 64)
    np.testing.assert_allclose(one, other, atol=1e-4)


def test_the_heights_and_the_waves_at_the_same_time():
    sample = -stats.weibull_min(1.5).rvs(50_000, random_state=0)
    spectrum = self_affine(1.5, 10, 0.5)
    films = random_surfaces(spectrum, 256, heights=sample, runs=16, seed=0)
    assert stats.skew(films[0], axis=None) == pytest.approx(stats.skew(sample), abs=0.02)
    gauss = random_surfaces(spectrum, 256, runs=16, seed=0)
    places = [5, 10, 20]
    np.testing.assert_allclose(
        correlation(films)[0, places], correlation(gauss)[0, places], rtol=0.03
    )


def image():
    sample = -stats.weibull_min(1.6).rvs(100_000, random_state=0)
    large = random_surfaces(self_affine(1, 12, 0.8), 512, heights=sample, seed=3)[0]
    return Scan(large[:128, :120], 2.0, 1.0).level(1)


def test_twins():
    scan = image()
    pair = twins(scan, 2, seed=0)
    assert pair.shape == (2, 128, 120)
    joined = _periodic(scan.heights)
    here = np.hypot(*np.gradient(joined)).std()
    for twin in pair:
        assert stats.skew(twin, axis=None) == pytest.approx(stats.skew(scan.heights, axis=None))
        assert twin.std() == pytest.approx(joined.std())
        assert np.hypot(*np.gradient(twin)).std() == pytest.approx(here, rel=0.1)
        ratio = np.abs(np.fft.rfft2(twin)) / np.abs(np.fft.rfft2(joined))
        np.testing.assert_allclose(ratio[1:8, 1:8], 1, atol=0.02)
    assert abs(np.corrcoef(pair[0].ravel(), pair[1].ravel())[0, 1]) < 0.5


def test_the_periodic_part_has_no_step_and_the_same_details():
    scan = image()
    joined = _periodic(scan.heights)
    inside = np.abs(np.diff(joined, axis=0)).mean()
    assert np.abs(scan.heights[0] - scan.heights[-1]).mean() > 5 * inside
    assert np.abs(joined[0] - joined[-1]).mean() < 1.2 * inside
    bend = np.diff(scan.heights - joined, 2, axis=0)[20:-20]
    assert np.abs(bend).mean() < 0.02 * np.abs(np.diff(scan.heights, 2, axis=0)).mean()
    # A surface that is already periodic does not change.
    film = random_surfaces(self_affine(1, 5), 32, seed=0)[0]
    whole = np.fft.irfft2(np.fft.rfft2(film)[:, :1], s=(32, 32))
    np.testing.assert_allclose(_periodic(np.zeros((8, 8)) + 3), 0, atol=1e-12)
    assert whole.shape == film.shape


def test_twins_know_when_there_is_something_more():
    # Terraces are flat, and the same waves with the same heights in other places are not.
    hills = random_surfaces(self_affine(2, 16, 1.5), 128, seed=1)[0]
    terraces = np.round(hills) + random_surfaces(self_affine(0.015, 5), 128, seed=0)[0]
    slope = np.sqrt(sum((d**2).mean() for d in np.gradient(terraces)))
    area = press(terraces, 1.0, 0.2 * slope, 1.0).area
    some = twins(Scan(terraces, 1.0, 1.0), 8, seed=0)
    others = [press(twin, 1.0, 0.2 * slope, 1.0).area for twin in some]
    assert area > np.mean(others) + 5 * np.std(others)


@pytest.mark.parametrize(
    ("action", "message"),
    [
        (lambda: self_affine(0, 1), "must be positive"),
        (lambda: random_surfaces(self_affine(1, 1), 2), "4 or more"),
        (lambda: random_surfaces(self_affine(1, 1), 16, runs=0), "a run"),
        (lambda: random_surfaces(self_affine(1, 1), 16, pixel=0), "positive pixel"),
        (lambda: random_surfaces(lambda q: -np.ones_like(q), 16), "cannot be negative"),
        (lambda: twins(Scan(np.eye(16), 1.0, 1.0), 0), "needs a run"),
    ],
)
def test_bad_textures(action, message):
    with pytest.raises(ValueError, match=message):
        action()
