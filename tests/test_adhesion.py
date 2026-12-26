import numpy as np
import pytest

from surfgrowth import capillary, press, pull, random_surfaces, self_affine
from surfgrowth.contact import _green, _height, _left, _length, _turn


def ball(n, radius):
    x = (np.arange(n) - n / 2) / n
    return -(x[:, None] ** 2 + x**2) / (2 * radius)


def tabor(energy, radius, number):
    """Give the reach for a number of Tabor. The modulus is 1."""
    return (radius * energy**2) ** (1 / 3) / number


def test_the_force_that_separates_a_ball():
    # K. L. Johnson, K. Kendall and A. D. Roberts (1971), 3/2 pi w R for a short reach, and
    # B. V. Derjaguin, V. M. Muller and Y. P. Toporov (1975), 2 pi w R for a long one.
    radius, energy = 2.0, 3e-5
    found = [
        pull(ball(256, radius), 1 / 256, 1e-7, 1.0, energy, tabor(energy, radius, number)).strength
        for number in (2.4, 0.5, 0.1)
    ]
    short, middle, long = np.array(found) / (np.pi * energy * radius)
    assert short == pytest.approx(1.5, rel=0.05)
    assert short < middle < long
    assert long == pytest.approx(2, rel=0.03)


def test_a_ball_without_load():
    # JKR: the radius of the spot is (9 pi w R^2 / 2 E)^(1/3), and nobody presses it.
    radius, energy = 2.0, 6e-5
    contact = press(
        ball(256, radius), 1 / 256, 0.0, 1.0, energy=energy, reach=tabor(energy, radius, 2.8)
    )
    assert contact.pressure.mean() == pytest.approx(0, abs=1e-3 * energy)
    exact = (4.5 * np.pi * energy * radius**2) ** (1 / 3)
    assert np.sqrt(contact.area / np.pi) == pytest.approx(exact, rel=0.05)


def test_a_wave_that_sticks():
    # K. L. Johnson (1995): p = p* sin^2(a) - sqrt(2 w E tan(a) / L), where the part a / (pi / 2)
    # touches, and p* is the pressure of Westergaard.
    n, height = 1024, 0.01
    wave = height * np.cos(2 * np.pi * np.arange(n) / n) * np.ones((4, 1))
    full = np.pi * height
    energy = (0.3 * full) ** 2 / 2
    apart = pull(wave, 1 / n, 0.3 * full, 1.0, energy, 2 * np.sqrt(energy / n))
    angle = np.linspace(1e-3, 1.3, 5000)
    exact = np.sin(angle) ** 2 - 0.3 * np.sqrt(np.tan(angle))
    assert apart.strength / full == pytest.approx(-exact.min(), rel=0.02)
    some = (apart.area > 0.2) & (apart.area < 0.5)
    here = np.interp(np.pi / 2 * apart.area[some], angle, exact)
    np.testing.assert_allclose(apart.pressure[some] / full, here, atol=0.02)
    # When they are far there is no force, and there was some work to do.
    assert apart.area[-1] == 0
    assert 0 < apart.work < energy


def test_two_flat_surfaces():
    # Nothing is elastic here, so the force is the one of the attraction.
    apart = pull(np.zeros((16, 16)), 1.0, 1e-3, 1.0, energy=0.2, reach=2.0)
    assert apart.strength == pytest.approx(0.2 / 2.0, rel=0.1)
    assert apart.work == pytest.approx(0.2, rel=0.05)
    np.testing.assert_allclose(apart.pressure[2:], -0.1 * np.exp(-apart.gap[2:] / 2), atol=2e-4)


@pytest.fixture(scope="module")
def rough():
    return random_surfaces(self_affine(1.0, 30, 0.8), 128, seed=1)[0]


def test_the_forces_are_in_balance(rough):
    energy, reach, load = 0.02, 0.3, 0.01
    contact = press(rough, 1.0, load, 1.0, energy=energy, reach=reach, tolerance=1e-5)
    touch = contact.touch
    assert contact.area == touch.mean()
    assert (contact.gap >= 0).all()
    assert contact.pressure.mean() == pytest.approx(load, rel=1e-3)
    pulls = -energy / reach * np.exp(-contact.gap / reach)
    np.testing.assert_allclose(contact.pressure[~touch], pulls[~touch])
    assert (contact.pressure[touch] > pulls[touch] - 1e-5).all()
    # The gap is the shape of the surface plus the elastic displacement, up to a constant.
    green = _green(rough.shape, 1.0, 1.0)
    moved = np.fft.irfft2(green * np.fft.rfft2(contact.pressure), s=rough.shape) - rough
    level = moved[touch].mean()
    np.testing.assert_allclose(contact.gap, moved - level, atol=2e-4)


def test_adhesion_makes_the_contact_larger(rough):
    areas = [press(rough, 1.0, 0.01, 1.0).area]
    areas += [press(rough, 1.0, 0.01, 1.0, energy=w, reach=0.3).area for w in (1e-6, 0.01, 0.04)]
    assert areas[1] == pytest.approx(areas[0], rel=0.02)
    assert areas[1] < areas[2] < areas[3]


def test_the_units_of_the_adhesion_are_not_important(rough):
    one = press(rough, 1.0, 0.01, 1.0, energy=0.02, reach=0.3)
    other = press(1e-9 * rough, 1e-9, 1e4, 1e6, energy=0.02e-3, reach=0.3e-9)
    assert one.area == other.area
    assert other.mean_gap == pytest.approx(1e-9 * one.mean_gap)


def test_the_resistance_counts_what_touches(rough):
    contact = press(rough, 1.0, 0.01, 1.0, energy=0.04, reach=0.3)
    assert (contact.pressure[contact.touch] < 0).any()  # some spots pull
    assert contact.resistance(1.0) < press(rough, 1.0, 0.01, 1.0).resistance(1.0)


def test_the_water_of_the_air():
    # The radius of Kelvin of water at 25 degrees is 0.52 nm over the logarithm.
    energy, reach = capillary(1 / np.e)
    assert energy == pytest.approx(0.144)
    assert reach == pytest.approx(0.523e-9, rel=0.01)
    assert capillary(0.9)[1] > 5 * capillary(0.4)[1]
    for wrong in (0, 1, 1.2):
        with pytest.raises(ValueError, match="between 0 and 1"):
            capillary(wrong)


def test_warnings_of_the_adhesion(rough):
    with pytest.warns(UserWarning, match="too large for this adhesion"):
        press(rough, 1.0, 0.01, 1.0, energy=0.1, reach=0.2)
    with pytest.warns(UserWarning, match="did not converge"):
        press(rough, 1.0, 0.01, 1.0, energy=0.01, reach=0.3, steps=3)
    with pytest.warns(UserWarning, match="did not converge"):
        pull(ball(32, 2.0), 1 / 32, 1e-7, 1.0, 3e-5, 1e-2, steps=2)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"energy": 0.1}, "needs a reach"),
        ({"energy": 0.1, "reach": 0.0}, "needs a reach"),
        ({"energy": 0.1, "reach": 1.0, "hardness": 5.0}, "cannot have an energy"),
        ({"pressure": 0.0}, "must be positive"),
        ({"pressure": -1.0, "energy": 0.1, "reach": 1.0}, "must be positive"),
    ],
)
def test_bad_adhesion(rough, change, message):
    options = {"heights": rough, "pixel": 1.0, "pressure": 1.0, "modulus": 1.0}
    with pytest.raises(ValueError, match=message):
        press(**(options | change))


def test_the_loops_of_the_adhesion_do_the_same_as_python():
    rng = np.random.default_rng(0)
    gap = np.maximum(rng.normal(size=(8, 8)), 0)
    force, way, bend, old, down, surface = rng.normal(size=(6, 8, 8))
    one, two = np.zeros((2, 8, 8))
    assert _left(gap, force, one, 0.3, 0.5) == pytest.approx(
        _left.py_func(gap, force, two, 0.3, 0.5)
    )
    np.testing.assert_allclose(one, two)
    options = (gap, surface, force, 0.1, 0.2, 0.3, 0.5)
    assert _height(*options) == pytest.approx(_height.py_func(*options))
    options = (gap, way, bend, -1.0, 0.3, 0.5)
    assert _length(*options) == pytest.approx(_length.py_func(*options))
    for before in (0.0, 2.0, 1e-3):
        first, second = way.copy(), way.copy()
        ends = _turn(one, old, down, first, before), _turn.py_func(one, old, down, second, before)
        assert ends[0] == pytest.approx(ends[1])
        np.testing.assert_allclose(first, second)
