# surfgrowth

[![CI](https://github.com/Alisama20/surfgrowth/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/surfgrowth/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/surfgrowth)](https://pypi.org/project/surfgrowth/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A Python library for surfaces that grow with noise, such as a film of particles, a front of fire or a layer of snow. Very different rules give the same exponents, and the library measures them.

- **Models** with particles, and the continuum equations of Edwards–Wilkinson and Kardar–Parisi–Zhang, in any dimension.
- **Roughness**, structure factor and statistics of the heights, with their errors.
- **Exponents**: fits, local slopes, and the collapse of several sizes on one curve.
- **Exact results** to compare with, such as the distributions of Tracy and Widom.
- **Wetting**: a film on a substrate that repels its surface.

The loops are compiled with Numba and run in parallel.

<img width="860" alt="Cut of a deposit of particles that stick to the first one that they touch, with branches and holes. The colour is the time of arrival" src="docs/images/deposit.png">

## Installation

```bash
pip install surfgrowth
```

## Quick start

Particles that only stay if no step gets higher than one:

```python
from surfgrowth import Restricted, fit_power, grow, log_times

surface = grow(Restricted(), size=4096, times=log_times(20, 1000, 15), runs=50, seed=1)

surface.width  # roughness at the 15 times
law = fit_power(surface.times, surface.width, error=surface.width_error)
law.exponent, law.error  # 0.327 and 0.001; the exact value for long times is 1/3
```

In a surface with a finite size the roughness stops. Several sizes give all the exponents at once:

```python
from surfgrowth import collapse

sizes = [
    grow(Restricted(), size, log_times(1, size**1.5, 30), runs=200, seed=1)
    for size in (32, 64, 128, 256)
]
found = collapse(sizes)
found.alpha, found.z  # 0.51 and 1.56; exact, 1/2 and 3/2
```

The same with an equation, and in two dimensions:

```python
from surfgrowth import Continuum

film = grow(
    Continuum(tension=1, slope=2, step=0.02), size=(64, 64), times=[10, 100], runs=10, seed=1
)
film.heights  # 10 surfaces of 64 x 64
```

A unit of time is one particle for each site. The ends of the surface are joined.

## Models

| Model | Rule | Class |
|---|---|---|
| `RandomDeposition()` | a particle stays where it falls | none: the sites are independent |
| `Relaxation()` | it rolls to the lowest neighbour | Edwards–Wilkinson |
| `Ballistic()` | it sticks to the first one that it touches | KPZ |
| `Restricted(limit)` | it only stays if the steps are low | KPZ |
| `SingleStep(up, down)` | a valley becomes a hill, or a hill a valley | KPZ, or Edwards–Wilkinson if both are equal |
| `Continuum(tension, slope, bending, force, noise, wall)` | equation with noise | depends on the terms |

| Class, in one dimension | Roughness and size, $`\alpha`$ | Roughness and time, $`\beta`$ | Time and size, $`z`$ |
|---|---|---|---|
| Edwards–Wilkinson | 1/2 | 1/4 | 2 |
| Kardar–Parisi–Zhang | 1/2 | 1/3 | 3/2 |

Any object with the methods `flat(shape)` and `advance(heights, near, start, stop, rng)` is a model too.

## Examples

The picture above is [`deposit.py`](examples/deposit.py).

[`classes.py`](examples/classes.py): two models, and all their sizes on one curve.

<img width="700" alt="Roughness against time for four sizes in two models, and the same data on a single curve for each one" src="docs/images/classes.png">

[`tracy_widom.py`](examples/tracy_widom.py): the heights have the same statistics as the largest eigenvalue of a random matrix, and they remember how the surface started. The lines are the exact results for long times, without a fit. The points of the second case are still a little to the right at this time.

<img width="640" alt="Distribution of the heights from a flat surface and from a point, on the two curves of Tracy and Widom" src="docs/images/tracy_widom.png">

[`wetting.py`](examples/wetting.py): thickness of a film on a substrate that repels its surface with a force $`1/h^{p+1}`$. It grows with the exponent $`1/(p+2)`$ until the noise takes over, at $`p = 2`$.

<img width="760" alt="Thickness against time for three forces, and its exponent against p, which goes down to one quarter and stays there" src="docs/images/wetting.png">

[`surfaces.py`](examples/surfaces.py): four rules in two dimensions.

<img width="860" alt="Four maps of heights: noise, small grains, large smooth regions with fine grain, and round hills" src="docs/images/surfaces.png">

## Accuracy

| Quantity | Reference | Difference |
|---|---|---|
| Roughness of the linear equation | exact sum over waves | 0.1%, the statistical error |
| Variance of the heights of `SingleStep` from a flat surface | exact, 0.402 $`t^{2/3}`$ [1] | 0.2%, with an error of 1% |
| Skewness of the same heights at $`t = 1000`$ | −0.2935 for long times | −0.278 |
| Square of the final roughness of the KPZ equation in one dimension | exact | 1%, the statistical error |
| Thickness of a film without noise | formula | 1e-4 |
| Exponent of a wetting film, for $`p`$ from 0 to 4 | the larger of $`1/(p+2)`$ and 1/4 [2] | 0.013 or less |

A particle takes 3 to 22 ns in one thread, so a surface of 1000 sites grows 1000 layers in about 0.01 s.

How it works is in [`docs/method.md`](docs/method.md).

## Limits

- The exponents of a simulation are lower or higher than the ones for long times and large sizes. Look at `local_exponent` before a fit.
- `Ballistic` gets to its class very slowly. Between $`t = 100`$ and $`t = 1000`$ its exponent is still about 0.30.
- The continuum equation uses a grid of unit step and the method of Euler. With a large slope it diverges, and the program says so.
- The surface has one height at each site: no holes below it, and no overhangs.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). The original coursework is in the tag [`coursework`](https://github.com/Alisama20/surfgrowth/tree/coursework).

## References

1. A. Borodin, P. L. Ferrari, M. Prähofer and T. Sasamoto, *Journal of Statistical Physics* **129**, 1055 (2007).
2. R. Lipowsky, *Physical Review B* **32**, 1731 (1985).

## Author

**A. S. Amari Rabah**

Project began as part of the coursework for *Critical and Cooperative Phenomena: Renormalisation Group* — Master's Degree in Physics and Mathematics (Fisymat), University of Granada, Spain.

## License

[MIT](LICENSE)
