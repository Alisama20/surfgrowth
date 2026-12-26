import numpy as np
import pytest

from surfgrowth import Crystal, grow, islands
from surfgrowth.crystal import BOLTZMANN, _atoms
from surfgrowth.growth import neighbours


def test_the_cold_atoms_stay_where_they_land():
    # Without jumps each site gets a number of Poisson, so the width is the root of the layers.
    model = Crystal(temperature=20, rate=1, hop=0.5)
    assert model.jumps() < 1e-100
    films = grow(model, (64, 64), [0.5, 4], runs=16, seed=0)
    np.testing.assert_allclose(films.width**2, [0.5, 4], rtol=0.03)


def test_nothing_is_lost():
    model = Crystal(300, 1, 0.5, 0.2, step=0.05, funnel=True)
    heights = grow(model, (20, 30), [3], runs=4, seed=0).heights
    np.testing.assert_array_equal(heights.sum(axis=(1, 2)), 3 * 600)


@pytest.mark.parametrize("bond", [0.15, 0.2])
def test_the_equilibrium_is_exact(bond):
    # A line where the energy is bond / 2 for each unit of |h_i - h_j|. The mean step is known.
    # Few atoms arrive while they jump, so it is almost in equilibrium.
    model = Crystal(600, 3e4, 0.3, bond, step=0.05)
    heights = grow(model, 64, [1.0], runs=96, seed=1).heights
    steps = np.abs(np.diff(heights, axis=1, append=heights[:, :1])).mean(axis=1)
    error = steps.std() / np.sqrt(len(steps))
    exact = 1 / np.sinh(bond / (2 * BOLTZMANN * 600))
    assert abs(steps.mean() - exact) < 4 * error + 0.02 * exact
    assert error < 0.03 * exact


def test_the_islands_of_a_hotter_film_are_farther():
    # Theory: with islands that never break, their number goes as (rate / jumps)**(1/3).
    numbers = []
    for jumps in (1e4, 1e6):
        # The energy that gives this number of jumps for each atom that arrives.
        hop = BOLTZMANN * 300 * np.log(1e13 / jumps)
        model = Crystal(300, 1, hop)
        assert model.jumps() == pytest.approx(jumps)
        heights = grow(model, (128, 128), [0.1], runs=8, seed=0).heights
        numbers.append(np.mean([len(islands(h)) for h in heights]))
    slope = np.log(numbers[0] / numbers[1]) / np.log(100)
    assert slope == pytest.approx(1 / 3, abs=0.03)


def test_the_barrier_makes_hills():
    flat, hills = (
        grow(Crystal(300, 1, 0.45, step=step), (64, 64), [10], runs=4, seed=0).width[0]
        for step in (0.0, 0.15)
    )
    assert flat < 0.6
    assert hills > 2 * flat


def test_falling_makes_a_cold_film_smoother():
    stay, fall = (
        grow(Crystal(20, 1, 0.5, funnel=funnel), (64, 64), [10], runs=4, seed=0).width[0]
        for funnel in (False, True)
    )
    assert fall < 0.4 * stay


def test_jumps():
    model = Crystal(300, 0.1, 0.4, 0.2)
    kt = BOLTZMANN * 300
    assert model.jumps() == pytest.approx(1e14 * np.exp(-0.4 / kt))
    assert model.jumps(2) == pytest.approx(1e14 * np.exp(-0.8 / kt))
    assert Crystal(300, 0.1, 0.4).jumps(1) == 0


@pytest.mark.parametrize(
    "options",
    [
        {"temperature": 0},
        {"rate": 0},
        {"attempts": -1},
        {"hop": -0.1},
        {"bond": -0.1},
        {"step": -0.1},
    ],
)
def test_bad_crystals(options):
    with pytest.raises(ValueError, match=r"must be positive|cannot be negative"):
        Crystal(**({"temperature": 300, "rate": 1, "hop": 0.5} | options))


def test_islands():
    film = np.zeros((6, 6), int)
    film[0, 0] = film[0, 5] = film[5, 0] = 1  # one island through the ends
    film[2, 2:4] = 2
    film[3, 4] = 1  # it only touches a corner
    assert sorted(islands(film)) == [1, 2, 3]
    assert sorted(islands(film, level=2)) == [2]
    assert len(islands(film, level=3)) == 0


@pytest.mark.parametrize("funnel", [False, True])
def test_the_compiled_loop_does_the_same_as_python(funnel):
    near = neighbours((5, 6))
    results = []
    for function in (_atoms, _atoms.py_func):
        heights = np.zeros(30, dtype=np.int64)
        rates = np.array([400.0, 40, 4, 0.4, 0.04])
        function(heights, near, 60, rates, 0.3, funnel, np.random.default_rng(3))
        results.append(heights)
    np.testing.assert_array_equal(*results)
    assert results[0].sum() == 60
