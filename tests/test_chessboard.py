"""The model that grows 64 surfaces at once, bit by bit and against an exact result."""

from itertools import product

import numpy as np
import pytest

from surfgrowth import Chessboard, _kernels, grow
from surfgrowth.growth import neighbours
from surfgrowth.models import colours

WORD = 2**64 - 1


def xoshiro(state):
    """Return the next number of xoshiro256++, with the integers of Python."""

    def turn(x, k):
        return ((x << k) | (x >> (64 - k))) & WORD

    a, b, c, d = state
    found = (turn((a + d) & WORD, 23) + a) & WORD
    kept = (b << 17) & WORD
    c, d = c ^ a, d ^ b
    b, a = b ^ c, a ^ d
    state[:] = a, b, c ^ kept, turn(d, 45)
    return found


def test_the_random_numbers():
    # The first ones of the reference code with this state.
    state = [1, 2, 3, 4]
    assert [xoshiro(state) for _ in range(4)] == [
        41943041,
        58720359,
        3588806011781223,
        3591011842654386,
    ]


@pytest.mark.parametrize("shape", [(12,), (6, 4), (4, 4, 4)])
@pytest.mark.parametrize("compiled", [True, False])
def test_each_bit_is_a_surface(shape, compiled):
    near = neighbours(shape)
    sites = colours(near)
    size = len(near)
    chess, unfold = _kernels.chess_many, _kernels.unfold
    if not compiled:
        chess, unfold = chess.py_func, unfold.py_func
    low, high = np.zeros((2, size), dtype=np.uint64)
    top, state = np.zeros(64, dtype=np.int64), np.array([1, 2, 3, 4], dtype=np.uint64)
    with np.errstate(over="ignore"):
        chess(low, high, top, near, sites, 9, state)
    # The same, with whole numbers and one surface after another.
    heights, numbers = np.zeros((64, size), dtype=int), [1, 2, 3, 4]
    for _ in range(9):
        for site in sites.ravel():
            word = xoshiro(numbers)
            wants = np.array([word >> bit & 1 for bit in range(64)], dtype=bool)
            heights[:, site] += wants & (heights[:, near[site]].min(axis=1) >= heights[:, site])
    assert state.tolist() == numbers
    before, out = near.min(axis=1), np.empty(size, dtype=np.int64)
    measure = _kernels.measure if compiled else _kernels.measure.py_func
    assert measure(low, high, top, before)[:, 1] == pytest.approx(heights.var(axis=1))
    for bit in range(64):
        assert (unfold(low, high, top, before, bit, out) == heights[bit]).all()


def exact_width(size):
    """Mean square width of a ring after a long time, from all its shapes."""
    shapes, matrix = [(0,) * size], []
    for shape in shapes:
        chances = {shape: 1.0}
        for colour in (0, 1):
            after = {}
            for old, chance in chances.items():
                sites = range(colour, size, 2)
                can = [i for i in sites if min(old[i - 1], old[(i + 1) % size]) >= old[i]]
                for grows in product((0, 1), repeat=len(can)):
                    new = list(old)
                    for site, step in zip(can, grows, strict=True):
                        new[site] += step
                    new = tuple(new)
                    after[new] = after.get(new, 0) + chance / 2 ** len(can)
            chances = after
        row = {}
        for new, chance in chances.items():
            moved = tuple(h - min(new) for h in new)
            if moved not in shapes:
                shapes.append(moved)
            row[moved] = row.get(moved, 0) + chance
        matrix.append(row)
    table = np.array([[row.get(shape, 0) for shape in shapes] for row in matrix])
    chance = np.linalg.matrix_power(table, 1 << 14)[0]
    return chance @ np.var(shapes, axis=1)


@pytest.mark.parametrize("size", [4, 6])
def test_the_width_after_a_long_time_is_exact(size):
    surface = grow(Chessboard(), size, np.arange(50, 1050, 20), runs=640, seed=1, details=False)
    width = surface.moments[:, :, 1].mean(axis=1)
    error = width.std(ddof=1) / np.sqrt(len(width))
    assert error < 0.002
    assert width.mean() == pytest.approx(exact_width(size), abs=4 * error)


def test_one_surface_grows_as_the_64_of_them():
    # `advance` has one surface and the random numbers of NumPy, and `grow` has the fast loop.
    model, near = Chessboard(), neighbours((16, 16))
    slow = np.zeros((300, 256), dtype=np.int64)
    rng = np.random.default_rng(3)
    for heights in slow:
        model.advance(heights, near, 0, 12, rng)
        model.advance(heights, near, 12, 40, rng)
    with np.errstate(over="ignore"):
        few, same = np.zeros((2, 256), dtype=np.int64)
        for sweep, heights in ((_kernels.chess, few), (_kernels.chess.py_func, same)):
            sweep(heights, near, colours(near), 3, np.random.default_rng(1))
        assert (few == same).all()
    fast = grow(model, (16, 16), [12, 40], runs=1280, seed=3)
    assert fast.runs == 1280
    assert fast.heights.shape == (1280, 16, 16)
    for one, many in (
        (slow.mean(axis=1), fast.moments[:, -1, 0]),
        (slow.var(axis=1), fast.moments[:, -1, 1]),
    ):
        error = np.hypot(one.std() / np.sqrt(300), many.std() / np.sqrt(1280))
        assert one.mean() == pytest.approx(many.mean(), abs=4 * error)


def test_the_measures_do_not_depend_on_the_details():
    times = [3, 10]
    short = grow(Chessboard(), (8, 8), times, runs=70, seed=5, details=False)
    whole = grow(Chessboard(), (8, 8), times, runs=70, seed=5, profiles=True)
    assert short.runs == whole.runs == 70
    assert (short.moments == whole.moments).all()
    assert whole.profiles.shape == (2, 70, 8, 8)
    rest = whole.profiles - whole.profiles.mean(axis=(2, 3), keepdims=True)
    assert pytest.approx(whole.moments[:, :, 0]) == whole.profiles.mean(axis=(2, 3)).T
    for power in (2, 3, 4):
        exact = (rest**power).mean(axis=(2, 3)).T
        assert exact == pytest.approx(whole.moments[:, :, power - 1], abs=1e-12)
    # Parseval: all the waves together are the square of the width.
    everything = np.fft.fft2(whole.heights - whole.heights.mean(axis=(1, 2), keepdims=True))
    assert (abs(everything) ** 2).sum() / 64 / 64 / 70 == pytest.approx(whole.width[-1] ** 2)
    only = grow(Chessboard(), (8, 8), times, runs=70, seed=5, profiles=True, details=False)
    assert (only.profiles == whole.profiles).all()
    with pytest.raises(ValueError, match="without details"):
        short.structure_factor()
    with pytest.raises(ValueError, match="without details"):
        _ = short.heights


def test_the_start_can_be_any_surface_with_low_steps():
    start = np.array([5, 6, 7, 6, 5, 4, 3, 4])
    begin = grow(Chessboard(), 8, [0, 4], start=start, runs=64, seed=1, profiles=True)
    assert (begin.profiles[0] == start).all()
    assert (begin.profiles[1] >= start).all()
    with pytest.raises(ValueError, match="higher than one"):
        grow(Chessboard(), 8, [1], start=2 * start)


def test_wrong_boards():
    with pytest.raises(ValueError, match="even"):
        grow(Chessboard(), 7, [1])
    with pytest.raises(ValueError, match="whole numbers"):
        grow(Chessboard(), 8, [1.5])
    with pytest.raises(ValueError, match="whole numbers"):
        Chessboard().advance(np.zeros(8, dtype=int), neighbours((8,)), 0, 0.5, None)
