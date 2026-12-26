import numpy as np
import pytest
from scipy import ndimage

from surfgrowth import Contact, effective_modulus, press, random_surfaces, self_affine
from surfgrowth.contact import _check, _move, _nearest, _pools, _sums


@pytest.mark.parametrize("part", [0.1, 0.5, 0.9])
def test_one_wave(part):
    # H. M. Westergaard (1939): a wave of height A touches all over at the pressure pi E* A / L.
    n = 1024
    wave = 0.01 * np.cos(2 * np.pi * np.arange(n) / n) * np.ones((4, 1))
    contact = press(wave, 1 / n, part * np.pi * 0.01 * 70, 70)
    assert contact.area == pytest.approx(2 / np.pi * np.arcsin(np.sqrt(part)), abs=2 / n)
    assert contact.pressure.mean() == pytest.approx(part * np.pi * 0.01 * 70)


def ball(n, radius):
    x = (np.arange(n) - n / 2) / n
    return -(x[:, None] ** 2 + x**2) / (2 * radius)


def test_a_ball():
    # H. Hertz (1882). The other balls, one for each side of the square, are far.
    contact = press(ball(512, 2.0), 1 / 512, 2e-4, 1.0)
    radius = (3 * 2e-4 * 2 / 4) ** (1 / 3)
    assert np.sqrt(contact.area / np.pi) == pytest.approx(radius, rel=0.02)
    assert contact.pressure.max() == pytest.approx(3 * 2e-4 / (2 * np.pi * radius**2), rel=0.02)


def test_the_resistance_of_one_spot():
    # R. Holm: a round spot between two thick bodies has (r1 + r2) / (4 a). In a square with
    # other spots around it is less: M. G. Cooper and others (1969), (1 - a / b)**1.5.
    contact = press(ball(512, 2.0), 1 / 512, 2e-5, 1.0)
    radius = np.sqrt(contact.area / np.pi)
    exact = (1 - radius * np.sqrt(np.pi)) ** 1.5 / (4 * radius)
    assert contact.resistance(1.0) == pytest.approx(exact, rel=0.02)
    assert contact.resistance(3.0) == pytest.approx(3 * contact.resistance(1.0))


@pytest.fixture(scope="module")
def rough():
    return random_surfaces(self_affine(1.0, 20, 0.8), 256, seed=1)[0]


def test_the_stiffness_gives_the_resistance(rough):
    # J. R. Barber (2003): 1 / R = 2 / ((r1 + r2) E*) dp / dgap. It is exact for any surface.
    low, high = (press(rough, 1.0, p, 1.0, tolerance=1e-7) for p in (0.00299, 0.00301))
    stiffness = 2e-5 / (low.mean_gap - high.mean_gap)
    here = press(rough, 1.0, 0.003, 1.0).resistance(1.0)
    assert here == pytest.approx(1 / (2 * stiffness), rel=0.005)


def test_what_touches_and_what_does_not(rough):
    contact = press(rough, 1.0, 0.01, 1.0, tolerance=1e-6)
    touch = contact.pressure > 0
    assert contact.area == touch.mean()
    assert (contact.pressure >= 0).all()
    assert (contact.gap >= 0).all()
    assert (contact.gap[touch] == 0).all()
    # The gap is the shape of the surface plus the elastic displacement, up to a constant.
    wave = 2 * np.pi * np.hypot(np.fft.fftfreq(256)[:, None], np.fft.rfftfreq(256))
    wave[0, 0] = np.inf
    moved = np.fft.irfft2(2 / wave * np.fft.rfft2(contact.pressure), s=(256, 256)) - rough
    level = moved[touch].mean()
    np.testing.assert_allclose(moved[touch], level, atol=1e-5)
    np.testing.assert_allclose(contact.gap[~touch], moved[~touch] - level, atol=1e-5)


def test_a_soft_material_supports_its_hardness(rough):
    # If it is very soft, all that touches is at the limit: the area is the load / the hardness.
    contact = press(rough, 1.0, 0.003, 1.0, hardness=0.02)
    assert contact.pressure.max() <= 0.02
    assert contact.pressure.mean() == pytest.approx(0.003)
    assert contact.area == pytest.approx(0.15, rel=0.1)
    hard, elastic = press(rough, 1.0, 0.003, 1.0, hardness=10), press(rough, 1.0, 0.003, 1.0)
    np.testing.assert_allclose(hard.pressure, elastic.pressure)
    assert elastic.area < contact.area


def test_one_peak_that_is_much_higher(rough):
    spike = rough.copy()
    spike[10, 20] += 50
    contact = press(spike, 1.0, 0.005, 1.0)  # a warning would be an error
    assert contact.pressure.argmax() == 10 * 256 + 20


def test_the_units_are_not_important(rough):
    one = press(rough, 1.0, 0.01, 1.0)
    other = press(1e-9 * rough, 1e-9, 0.7e9, 70e9)
    assert one.area == other.area
    assert other.mean_gap == pytest.approx(1e-9 * one.mean_gap)


def test_flat_surfaces_touch_everywhere():
    contact = press(np.full((8, 8), 3.0), 1.0, 2.0, 100.0)
    assert contact.area == 1
    assert contact.mean_gap == 0
    assert contact.resistance(1.0) == 0
    assert Contact(np.zeros((8, 8)), np.ones((8, 8)), 1.0).resistance(1.0) == np.inf


def test_effective_modulus():
    assert effective_modulus(100, 0.0) == pytest.approx(100)
    assert effective_modulus(100, 0.0, 100, 0.0) == pytest.approx(50)
    assert effective_modulus(100, 0.5) == pytest.approx(100 / 0.75)


def test_few_steps(rough):
    with pytest.warns(UserWarning, match="did not converge"):
        press(rough, 1.0, 0.01, 1.0, steps=3)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"heights": np.ones(5)}, "must be an image"),
        ({"heights": np.full((4, 4), np.nan)}, "finite"),
        ({"pixel": 0}, "must be positive"),
        ({"pressure": -1}, "must be positive"),
        ({"modulus": 0}, "must be positive"),
        ({"hardness": 0.5}, "larger than the pressure"),
    ],
)
def test_bad_contacts(change, message):
    options = {"heights": np.eye(4), "pixel": 1.0, "pressure": 1.0, "modulus": 1.0}
    with pytest.raises(ValueError, match=message):
        press(**(options | change))


def test_the_compiled_loops_do_the_same_as_python():
    force = np.random.default_rng(0).normal(size=(12, 12))
    limit = 1.2
    for load in (0.01, 20.0, 170.0):
        found = _nearest(force, load, limit)
        np.testing.assert_allclose(_nearest.py_func(force, load, limit), found)
        assert found.sum() == pytest.approx(load)
        assert found.min() >= 0
        assert found.max() <= limit
        # The nearest pressures are the first ones minus a number, where there is no limit.
        free = (found > 0) & (found < limit)
        assert np.ptp((force - found)[free]) < 1e-12
        gap = np.random.default_rng(1).normal(size=(12, 12))
        assert _check.py_func(found, gap, limit) == pytest.approx(_check(found, gap, limit))
    full = np.full((4, 4), limit)
    assert _check.py_func(full, full, limit) == (limit, 0.0)


def test_the_sums_of_a_step():
    force, gap, way, bend, surface = np.random.default_rng(0).normal(size=(5, 6, 8))
    exact = ((force * (gap - surface)).sum() / 2, (way * gap).sum(), (way * bend).sum())
    for sums, move in ((_sums, _move), (_sums.py_func, _move.py_func)):
        found = sums(force, gap, way, bend, surface)
        assert found == pytest.approx((*exact, (way**2).sum()))
        moved = force.copy(), gap.copy()
        move(*moved, way, bend, 0.3)
        assert moved[0] == pytest.approx(force + 0.3 * way)
        assert moved[1] == pytest.approx(gap + 0.3 * bend)


def gap_only(gap):
    """Return a contact with this gap, to test only the fluid."""
    return Contact(np.where(gap > 0, 0.0, 1.0), np.asarray(gap, dtype=float), 1.0)


def test_leak_between_flat_bodies_and_scratches():
    # Water between two flat bodies at one micrometre, with a bar of pressure.
    flat = gap_only(np.full((8, 8), 1e-6))
    assert flat.leak(1e-3) * 1e5 == pytest.approx(1e-18 * 1e5 / 12e-3)
    assert flat.channels() == pytest.approx(np.full((8, 8), 1e-18))
    # Scratches: in series if the fluid crosses them, and in parallel if it goes along them.
    gap = np.tile(1 + 0.5 * np.cos(2 * np.pi * np.arange(12) / 12), (6, 1))
    contact = gap_only(gap)
    assert contact.leak(1 / 12, axis=1) == pytest.approx(1 / np.mean(gap**-3.0))
    assert contact.leak(1 / 12, axis=0) == pytest.approx(np.mean(gap**3))
    assert contact.channels(axis=0) == pytest.approx(gap**3)


def test_leak_of_a_chessboard():
    # With two conductances in the squares of a chessboard, it is the root of their product.
    k = np.where(np.add.outer(np.arange(2), np.arange(2)) % 2, 1.0, 4.0)
    sides = np.array([8, 16, 32, 64])
    found = [gap_only(np.kron(k, np.ones((n, n))) ** (1 / 3)).leak(1 / 12) for n in sides]
    error = 2 - np.array(found)
    assert 0 < error[-1] < 0.01
    # The corners make it slow: the current there is a power of the distance.
    assert (error[1:] / error[:-1] < 0.6).all()


@pytest.mark.parametrize("seed", range(8))
def test_leak_with_the_exact_matrix(seed):
    rng = np.random.default_rng(seed)
    rows, columns = 5, 6
    cells = rng.random((rows, columns)) * (rng.random((rows, columns)) < 0.7)
    n = cells.size
    matrix, push, straight = np.zeros((n, n)), np.zeros(n), 0.0
    for i in range(rows):
        for j in range(columns):
            for k, m, fall in ((i, (j + 1) % columns, 1), ((i + 1) % rows, j, 0)):
                a, b = cells[i, j], cells[k, m]
                link = 2 * a * b / (a + b) if a * b > 0 else 0.0
                here, there = i * columns + j, k * columns + m
                matrix[here, here] += link
                matrix[there, there] += link
                matrix[here, there] -= link
                matrix[there, here] -= link
                push[there] += link * fall
                push[here] -= link * fall
                straight += link * fall
    exact = (straight - push @ np.linalg.pinv(matrix) @ push) / n
    found = gap_only(np.cbrt(cells)).leak(1 / 12)
    assert found == pytest.approx(exact, abs=1e-12)
    assert (found == 0) == (exact < 1e-12)


def test_the_ways_that_cross_the_sheet():
    rng = np.random.default_rng(0)
    crossed = 0
    for _ in range(60):
        rows, columns = rng.integers(3, 7, 2)
        free = rng.random((rows, columns)) < rng.uniform(0.4, 0.8)
        # Many copies, without joining the ends. Does a cell reach the same one of another column?
        copies = 9
        label = ndimage.label(np.tile(free, (copies, copies)))[0]
        label = label.reshape(copies, rows, copies, columns).transpose(0, 2, 1, 3)
        middle = label[copies // 2, copies // 2]
        others = np.delete(label, copies // 2, axis=1)
        reach = ((others == middle) & free).any(axis=(0, 1))
        for pools in (_pools, _pools.py_func):
            assert ((pools(free) > 0) == reach).all()
        crossed += reach.any()
    assert 10 < crossed < 50


def test_a_closed_seal_does_not_leak():
    gap = np.ones((16, 16))
    gap[:, 5] = 0
    assert gap_only(gap).leak(1.0) == 0
    assert (gap_only(gap).channels() == 0).all()
    assert gap_only(gap).leak(1 / 12, axis=0) == pytest.approx(15 / 16)
    assert gap_only(np.zeros((4, 4))).leak(1.0) == 0
    # A way in diagonal that goes twice around.
    gap = np.zeros((8, 16))
    for step in range(16):
        gap[step % 8, step] = gap[step % 8, (step + 1) % 16] = 1
    assert gap_only(gap).leak(1.0) > 0


def test_leak_of_a_rough_gap_that_is_open():
    # For small heights h over a mean gap u, it is 1 - 3/2 <h^2> / u^2 (Persson, 2010).
    heights = random_surfaces(self_affine(1.0, 12, 0.8), 128, seed=0, runs=16)
    heights -= heights.mean(axis=(1, 2), keepdims=True)
    gap = 20.0
    ratio = [
        np.mean([gap_only(gap + h).leak(1 / 12, axis) for axis in (0, 1)]) / gap**3 for h in heights
    ]
    less = 1.5 * np.mean(heights**2) / gap**2
    assert 1 - np.mean(ratio) == pytest.approx(less, rel=0.03)


@pytest.mark.parametrize(("viscosity", "axis"), [(0, 1), (-1, 0), (1, 2)])
def test_wrong_leaks(viscosity, axis):
    with pytest.raises(ValueError, match=r"viscosity must be positive|axis must be"):
        gap_only(np.ones((4, 4))).leak(viscosity, axis)
