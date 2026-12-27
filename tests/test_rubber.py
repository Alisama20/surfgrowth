import numpy as np
import pytest

from surfgrowth import Rubber, Slide, effective_modulus, press, random_surfaces, self_affine, slide

TABLE = Rubber([1, 1e3, 1e6], [5e6, 1e7, 1e9], [5e5, 3e6, 3e8], glass=-50)


def one_time(turns):
    """Return the modulus of a rubber with a relaxation time of a millisecond."""
    return 1 / (1e-7 + 9e-7 / (1 + 1e-3j * turns))


def test_modulus_is_the_table():
    values = TABLE.modulus(2 * np.pi * np.array([1.0, 1e3, 1e6]))
    np.testing.assert_allclose(values * 0.75, [5e6 + 5e5j, 1e7 + 3e6j, 1e9 + 3e8j])


def test_modulus_outside_and_backwards():
    np.testing.assert_allclose(TABLE.modulus(0.0) * 0.75, 5e6)
    assert TABLE.modulus(1e12) == TABLE.modulus(2e6 * np.pi)
    assert TABLE.modulus(-50.0) == np.conj(TABLE.modulus(50.0))


def test_temperature_moves_the_table():
    # Williams, Landel and Ferry from the glass: 70 degrees above it, 17.44 * 70 / 121.6 decades.
    cold = TABLE.at(-50)
    np.testing.assert_allclose(np.log10(TABLE.frequency / cold.frequency), 17.44 * 70 / 121.6)
    assert (TABLE.at(60).frequency > TABLE.frequency).all()
    np.testing.assert_allclose(TABLE.at(-10).at(20).frequency, TABLE.frequency)


def test_measured_shift():
    rubber = Rubber([1.0, 10.0], [1e6, 2e6], [1e5, 1e5], shift=(8.0, 120.0))
    np.testing.assert_allclose(rubber.at(0).frequency, [10 ** (-1.6), 10 ** (-0.6)])
    np.testing.assert_allclose(rubber.at(0).at(40).frequency, rubber.at(40).frequency)


def test_softer():
    values = TABLE.softer(0.2, 0.4)
    np.testing.assert_allclose(values.storage, TABLE.storage * 0.2)
    np.testing.assert_allclose(values.loss, TABLE.loss * 0.4)


@pytest.mark.parametrize("speed", [1e-3, 0.1, 10.0])
def test_wave_that_touches_everywhere(speed):
    # The pressure is late by the angle of the loss: q^2 a^2 Im(E) / (4 p).
    n, pixel, high, load = 32, 1e-5, 1e-6, 4e6
    q = 2 * np.pi / (n * pixel)
    heights = high * np.cos(q * pixel * np.arange(n))[None, :]
    found = slide(heights, pixel, load, one_time, speed, tolerance=1e-9)
    assert found.area == 1
    exact = (q * high) ** 2 * one_time(q * speed).imag / (4 * load)
    np.testing.assert_allclose(found.friction, exact, rtol=1e-9)
    back = slide(heights[:, ::-1], pixel, load, one_time, speed, tolerance=1e-9)
    np.testing.assert_allclose(back.friction, exact, rtol=1e-9)


def test_waves_across_do_not_brake():
    heights = 1e-6 * np.cos(2 * np.pi * np.arange(32) / 32)[:, None] * np.ones(16)
    assert abs(slide(heights, 1e-5, 1e5, one_time, 1.0).friction) < 1e-12


@pytest.mark.parametrize(("speed", "exact"), [(0.1, 0.008562), (1.0, 0.050424), (10.0, 0.021114)])
def test_cylinder(speed, exact):
    # The numbers come from the equations of Hunter (1961), see `benchmarks/rubber.py`.
    radius, load, n = 0.01, 100.0, 2**14
    half = np.sqrt(4 * radius * load / 1e6 / np.pi)
    size = 160 * half
    x = (np.arange(n) - n // 2) * size / n
    heights = np.maximum(-(x**2), -((8 * half) ** 2)) / (2 * radius)
    found = slide(heights[None, :], size / n, load / size, one_time, speed)
    assert found.friction == pytest.approx(exact, rel=0.01)


def test_without_loss_it_is_press():
    heights = random_surfaces(self_affine(1.0, 8.0, 0.8), 64, seed=3)[0]
    still = press(heights, 1.0, 0.05, 2.0, tolerance=1e-5)
    found = slide(heights, 1.0, 0.05, lambda turns: np.full(turns.shape, 2.0 + 0j), 1.0)
    assert isinstance(found, Slide)
    assert abs(found.friction) < 1e-6
    assert found.area == pytest.approx(still.area, abs=0.003)
    np.testing.assert_allclose(found.pressure.mean(), 0.05)
    np.testing.assert_allclose(found.gap, still.gap, atol=0.01)


def test_rough_surface():
    heights = random_surfaces(self_affine(2e-5, 2e-4, 0.8), 64, pixel=1e-5, seed=0)[0]
    found = slide(heights, 1e-5, 2e5, TABLE, 0.1)
    assert 0 < found.area < 1
    assert found.friction > 0
    assert (found.pressure >= 0).all()
    assert (found.gap >= 0).all()
    assert not (found.pressure * found.gap).any()
    assert found.pressure.mean() == pytest.approx(2e5)
    # It does not change with the direction if the surface turns too, nor with the mean height.
    turned = slide(5 + heights[::-1], 1e-5, 2e5, TABLE, 0.1)
    assert turned.friction == pytest.approx(found.friction, rel=1e-3)


def test_still_rubber_does_not_brake():
    heights = random_surfaces(self_affine(2e-5, 2e-4), 32, pixel=1e-5, seed=0)[0]
    assert abs(slide(heights, 1e-5, 2e5, TABLE, 0.0).friction) < 1e-9


def test_flat_surface():
    found = slide(np.ones((8, 8)), 1.0, 3.0, TABLE, 1.0)
    assert found.friction == 0
    assert (found.pressure == 3).all()


def test_no_convergence():
    heights = random_surfaces(self_affine(2e-5, 2e-4), 32, pixel=1e-5, seed=0)[0]
    with pytest.warns(UserWarning, match="did not converge"):
        slide(heights, 1e-5, 1e4, TABLE, 1.0, steps=1)


def test_poisson():
    soft = Rubber([1, 2], [1e6, 1e6], [1.0, 1.0], poisson=0.3)
    assert soft.modulus(1.0).real == pytest.approx(effective_modulus(1e6, 0.3))


@pytest.mark.parametrize(
    "table", [([1, 2], [1, 2], [1]), ([2, 1], [1, 1], [1, 1]), ([1, 2], [1, 0], [1, 1])]
)
def test_wrong_table(table):
    with pytest.raises(ValueError, match="must"):
        Rubber(*table)


def test_wrong_temperature():
    with pytest.raises(ValueError, match="glass"):
        TABLE.at(-60)
    with pytest.raises(ValueError, match="glass"):
        Rubber([1, 2], [1, 1], [1, 1]).at(30)


@pytest.mark.parametrize(
    ("heights", "pixel", "pressure", "speed"),
    [([1.0, 2.0], 1, 1, 1), (np.eye(8) * np.nan, 1, 1, 1), (np.eye(8), 0, 1, 1),
     (np.eye(8), 1, 0, 1), (np.eye(8), 1, 1, -1)],
)  # fmt: skip
def test_wrong_slide(heights, pixel, pressure, speed):
    with pytest.raises(ValueError, match="must"):
        slide(heights, pixel, pressure, TABLE, speed)
