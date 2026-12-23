"""Rules of each model, against formulas and exact results."""

import numpy as np
import pytest

from surfgrowth import (
    Ballistic,
    Continuum,
    Model,
    RandomDeposition,
    Restricted,
    SingleStep,
    Wall,
    _kernels,
    edwards_wilkinson_width,
    grow,
)
from surfgrowth.growth import neighbours


def test_random_deposition_grows_as_the_square_root_of_the_time():
    surface = grow(RandomDeposition(), 50, [10, 1000], runs=2000, seed=1)
    exact = np.sqrt(surface.times * (1 - 1 / 50))
    assert np.all(abs(surface.width - exact) < 4 * surface.width_error)
    assert surface.height == pytest.approx(surface.times)


def test_a_particle_rolls_to_both_sides_with_the_same_probability():
    near = neighbours((9,))
    rng = np.random.default_rng(1)
    places = np.zeros(9)
    for _ in range(20_000):
        heights = np.zeros(9, dtype=np.int64)
        heights[4] = 1
        _kernels.relax(heights, near, 1, rng)
        places += heights
    places[4] -= 20_000
    assert places[4] == 0
    assert places[3] / 20_000 == pytest.approx(1.5 / 9, abs=0.01)
    assert places[5] / 20_000 == pytest.approx(1.5 / 9, abs=0.01)


def test_particles_fill_a_hole():
    heights = np.array([5, 5, 0, 5, 5, 5])
    _kernels.relax(heights, neighbours((6,)), 12, np.random.default_rng(1))
    assert heights.sum() == 25 + 12
    assert heights[2] > 0


@pytest.mark.parametrize("shape", [64, (16, 12)])
def test_the_steps_have_a_limit(shape):
    for model, limit in ((Restricted(), 1), (Restricted(3), 3), (SingleStep(), 1)):
        heights = grow(model, shape, [50], runs=3, seed=2).heights
        for axis in range(1, heights.ndim):
            steps = abs(heights - np.roll(heights, 1, axis))
            assert steps.max() == limit
            if isinstance(model, SingleStep):
                assert steps.min() == 1


def test_ballistic_deposition_leaves_holes():
    surface = grow(Ballistic(), 256, [100], runs=5, seed=1)
    assert surface.height[0] > 200


def test_the_single_step_model_has_the_exact_fluctuations_of_its_class():
    # Borodin, Ferrari, Praehofer and Sasamoto (2007), from a flat start.
    surface = grow(SingleStep(), 1024, [400], runs=300, seed=4)
    time = surface.times[0]
    assert surface.height[0] == pytest.approx(time / 2 + 0.6033 * time ** (1 / 3), abs=0.15)
    assert surface.cumulants[1][0] / time ** (2 / 3) == pytest.approx(0.40195, rel=0.05)
    assert surface.skewness[0] == pytest.approx(-0.2935, abs=0.05)


def test_the_single_step_model_can_grow_in_both_directions():
    surface = grow(SingleStep(0.5, 0.5), 32, [1000], runs=2000, seed=5)
    assert surface.height[0] == pytest.approx(0.5, abs=5 * surface.height_error[0])
    # The steps are up or down at random, with the ends joined.
    assert surface.width[0] ** 2 == pytest.approx((32 + 1) / 12, rel=0.05)


@pytest.mark.parametrize(
    ("model", "shape"),
    [(Continuum(), 32), (Continuum(0.5, bending=0.2, noise=2), 24), (Continuum(), (8, 12))],
)
def test_linear_equations_have_the_exact_roughness(model, shape):
    surface = grow(model, shape, [0.5, 5, 50], runs=1000, seed=6)
    exact = edwards_wilkinson_width(model, shape, surface.times)
    assert np.all(abs(surface.width - exact) < 4 * surface.width_error)


def test_the_slope_does_not_change_the_final_roughness_in_one_dimension():
    size = 24
    surface = grow(Continuum(slope=1.5, step=0.02), size, [400], runs=600, seed=7)
    assert surface.width[0] ** 2 == pytest.approx((size**2 - 1) / (12 * size), rel=0.06)
    assert surface.height[0] > 100  # but it gives a velocity


@pytest.mark.parametrize("power", [0.0, 1.0, 3.5])
def test_the_wall_pushes_a_surface_without_noise(power):
    times = np.array([0.1, 1, 100])
    surface = grow(Continuum(wall=Wall(2.0, power), noise=0), 8, times, runs=1)
    exact = ((power + 2) * 2 * times) ** (1 / (power + 2))
    assert surface.height == pytest.approx(exact, rel=1e-3)
    assert np.isnan(surface.height_error).all()


def test_the_wall_keeps_the_surface_above_it():
    surface = grow(Continuum(force=-1, wall=Wall()), 64, [100], runs=5, seed=1)
    assert surface.heights.min() > 0
    assert surface.height[0] < 5


@pytest.mark.parametrize(
    ("kernel", "arguments"),
    [
        (_kernels.relax, ()),
        (_kernels.stick, ()),
        (_kernels.restrict, (2,)),
        (_kernels.flip, (0.7, 0.4)),
    ],
)
def test_the_compiled_loops_do_the_same_as_python(kernel, arguments):
    near = neighbours((4, 6))
    start = np.indices((4, 6)).sum(axis=0).ravel() % 2
    results = []
    for function in (kernel, kernel.py_func):
        heights = start.astype(np.int64)
        function(heights, near, 500, *arguments, np.random.default_rng(3))
        results.append(heights)
    assert np.array_equal(*results)
    assert not np.array_equal(results[0], start)


def test_the_compiled_equations_do_the_same_as_python():
    results = []
    for deposit, diffuse in (
        (_kernels.deposit, _kernels.diffuse),
        (_kernels.deposit.py_func, _kernels.diffuse.py_func),
    ):
        rng = np.random.default_rng(3)
        particles = np.zeros(20, dtype=np.int64)
        deposit(particles, 100, rng)
        heights = np.zeros(20)
        diffuse(heights, neighbours((20,)), 50, 0.02, (1, 0.5, 0.1, 0.2, 1), (1.0, 1.0), rng)
        results.append(np.concatenate([particles, heights]))
    assert results[0] == pytest.approx(results[1])


def test_an_object_with_two_methods_is_a_model():
    class Layers:
        def flat(self, shape):
            return np.zeros(shape)

        def advance(self, heights, near, start, stop, rng):
            heights += stop - start

    assert isinstance(Layers(), Model)
    assert grow(Layers(), 8, [1, 3], runs=2).height == pytest.approx([1, 3])


def test_wrong_models():
    with pytest.raises(ValueError, match="one or more"):
        Restricted(0)
    with pytest.raises(ValueError, match="between zero and one"):
        SingleStep(1.5)
    with pytest.raises(ValueError, match="must be even"):
        grow(SingleStep(), 9, [1])
    with pytest.raises(ValueError, match="must be positive"):
        Wall(strength=0)
    with pytest.raises(ValueError, match="cannot be negative"):
        Continuum(tension=-1)
    with pytest.raises(ValueError, match="step must be positive"):
        Continuum(step=0)
    with pytest.raises(ValueError, match=r"step must be below 0\.5"):
        grow(Continuum(step=0.6), 8, [1])
    with pytest.raises(FloatingPointError, match="diverges"):
        grow(Continuum(slope=80), 64, [20], runs=1, seed=1)
