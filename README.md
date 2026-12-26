# surfgrowth

[![CI](https://github.com/Alisama20/surfgrowth/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/surfgrowth/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/surfgrowth)](https://pypi.org/project/surfgrowth/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Grow a rough surface atom by atom, or draw one at random as rough as you want, and find out what it does: where it touches another one, how well current and heat go through, and how rough a thicker film will be.**

<img width="860" alt="An image of a real film with flat triangular grains, and a random surface with the same waves and the same heights. In red, where a flat metal touches them: 6.0 % of the film and 2.4 % of the random one. Two plots with the part that touches and the resistance against pressure" src="docs/images/contact.png">

A flat metal on a real film, in the first image [7]. The second one is a *twin*: a random surface with the same waves and the same heights. The film touches 2.7 times more, because its grains have flat tops. The roughness is 2.9 nm in both, so it does not tell you this.

- **Crystals**: atoms that land and jump at a real temperature, one by one. Which temperature gives a smooth film?
- **Random surfaces** by Monte Carlo, with the spectrum and the heights that you want, or with the ones of an image.
- **Contact**: where two rough solids touch, the gap between them, and the resistance to the current and to the heat.
- **Films**: from images of a microscope to the parameters of the growth, and to the roughness of a thicker film.
- **Models** with particles, and the continuum equations of Edwards–Wilkinson and Kardar–Parisi–Zhang, in any dimension.
- **Roughness**, structure factor and statistics of the heights, with their errors.
- **Exponents**: fits, local slopes, and the collapse of several sizes on one curve.
- **Exact results** to compare with, such as the distributions of Tracy and Widom.
- **Wetting**: a film on a substrate that repels its surface.

The loops are compiled with Numba and run in parallel. The results are compared with exact theory, with measurements and with other groups: see the [table](#accuracy).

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

## Which temperature gives a smooth film?

`Crystal` is a kinetic Monte Carlo of atoms on a crystal. An atom jumps more if it is hot, and less if it has neighbours. The times are real, in kelvin and in layers for each second:

```python
from surfgrowth import Crystal, grow

metal = Crystal(temperature=220, rate=0.01, hop=0.42, bond=0.25, step=0.09, funnel=True)
film = grow(metal, size=(128, 128), times=[0.1, 15], runs=4, seed=0)

film.width  # roughness with 0.1 and with 15 layers: 0.30 and 0.89 layers
```

<img width="860" alt="Three films of 15 layers. At 120 K it is a fine noise, at 200 K there are small hills, and at 300 K large flat terraces. With one layer in 100 seconds the roughness goes up with the temperature, and falls at 300 K. With one layer in a second it is still going up at 300 K" src="docs/images/crystal.png">

When it is cold the atoms stay where they land. When it is warm they make islands, and they cannot go down from them, so there are hills. When it is hot they go down and each layer is full before the next one. So a little more heat can make a film worse. If the film grows 100 times faster, it needs more temperature for the same result.

The energies are in electronvolts, and they can come from the literature or from a measurement. In copper I compared the distance between the islands with 50 films, measured by another group from 213 to 263 K [8]. With only one parameter, `hop=0.42`, the typical error is 14 %. `islands` gives the size of each island.

## Random surfaces

Most calculations of friction, contact, light or leaks begin with random surfaces that have a known spectrum:

```python
from surfgrowth import random_surfaces, self_affine

spectrum = self_affine(roughness=1.4e-6, length=20e-6, hurst=0.8)  # metres
surfaces = random_surfaces(spectrum, 512, pixel=0.5e-6, runs=4, seed=0)
```

- The spectrum can be any function, the one of a `Film`, or a table with measured values.
- With `heights=sample` they also have the distribution of heights of a sample, for example with deep valleys after polishing.
- `twins(scan, runs)` draws surfaces with the waves and the heights of an image. If a property of the image is out of the range of its twins, the spectrum does not have all the information: there are grains, scratches or terraces.

## What happens if you press them

Two pieces of copper, with the roughness of the surfaces of above, at 10 MPa:

```python
import numpy as np
from surfgrowth import effective_modulus, press

modulus = effective_modulus(120e9, 0.34, 120e9, 0.34)  # Pa
contacts = [press(one, 0.5e-6, 10e6, modulus, hardness=1.2e9) for one in surfaces]

np.mean([c.area for c in contacts])  # 0.0085: only 0.85 % of the surface touches
np.mean([c.mean_gap for c in contacts])  # 2.8e-06 m
np.mean([c.resistance(2 / 390) for c in contacts])  # 2.3e-06 m2 K / W
```

All the heat goes through these spots, and it is as if there was 0.9 mm more of copper. With `2 * 1.7e-8`, the resistivity of both pieces, the same function gives the electrical resistance. It is what decides in a switch, in a connector, or between a chip and its cooler.

Without `hardness` the materials are elastic, as a rubber or a very smooth film. For two rough surfaces give the sum of their heights. The solids are thick, and there is no friction, adhesion or air between them.

## Images of real films

With images of thin films, from an atomic force microscope for example, `fit_film` finds how fast the noise arrives and how fast the surface gets smoother. It then calculates the roughness at any other thickness:

```python
from surfgrowth import Scan, fit_film

scans = [Scan(heights, pixel=2.0, thickness=d) for heights, d in images]  # arrays, all in nm
found = fit_film(scans)

# Roughness at 200 nm in an image of 1000 nm, and its error
found.roughness(200, size=1000, pixel=2)
# Thickness where the roughness gets to 1.5 nm, and its error
found.thickness(1.5, size=1000, pixel=2)
# About one for each image if the growth is linear
found.misfit
```

<img width="860" alt="Spectra of five films, and roughness against thickness for a linear process, where the fit predicts the thick films, and for another one, where it does not and there is a warning" src="docs/images/film.png">

It uses the linear theory of growth [3–5]. There is a warning if the images say that the growth is something else, and then the prediction is not safe. The images can come from any reader that gives an array, such as [SurfaceTopography](https://pypi.org/project/SurfaceTopography/).

I tested it with 44 films from an open dataset of A. F. C. Licha, I. S. S. Carrasco and F. D. A. Aarão Reis, who simulated sputtering atom by atom [6]. The fit saw 10, 30 and 100 layers. This is the typical error of the roughness with more layers:

| | Films | Fit, 300 layers | Fit, 1000 layers | Power law, 300 layers | Power law, 1000 layers |
|---|---|---|---|---|---|
| No warning | 5 | 7% | 17% | 2% | 9% |
| Warning | 39 | 41% | 54% | 19% | 40% |

So look at the warning first. Without it, a prediction is good up to three times the thickness, and the power law of `fit_power` is the best one for a single size of the image. The fit also gives the spectrum, other sizes, the effect of the substrate and the parameters of the process. With a warning, measure a thicker film. The script is [`sputtering.py`](benchmarks/sputtering.py).

## Models

| Model | Rule | Class |
|---|---|---|
| `RandomDeposition()` | a particle stays where it falls | none: the sites are independent |
| `Relaxation()` | it rolls to the lowest neighbour | Edwards–Wilkinson |
| `Ballistic()` | it sticks to the first one that it touches | KPZ |
| `Restricted(limit)` | it only stays if the steps are low | KPZ |
| `SingleStep(up, down)` | a valley becomes a hill, or a hill a valley | KPZ, or Edwards–Wilkinson if both are equal |
| `Continuum(tension, slope, bending, force, noise, wall)` | equation with noise | depends on the terms |
| `Crystal(temperature, rate, hop, bond, step)` | the atoms jump at a real temperature | depends on the energies |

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

[`contact.py`](examples/contact.py), [`crystal.py`](examples/crystal.py) and [`film.py`](examples/film.py) make the pictures of the contact, the crystals and the films. [`surfaces.py`](examples/surfaces.py): four rules in two dimensions.

<img width="860" alt="Four maps of heights: noise, small grains, large smooth regions with fine grain, and round hills" src="docs/images/surfaces.png">

## Accuracy

| Quantity | Reference | Difference |
|---|---|---|
| Distance between the islands in 50 films of copper, with one parameter | measured, from 213 to 263 K [8] | 14%, the typical one |
| Part of a rough surface that touches, at two pressures and for three exponents | simulations of another group [9] | 2% to 5% more, with a shorter range of waves |
| Contact of one wave, and of a ball | exact [10, 11] | one pixel, and 2% |
| Resistance of one round spot | formula [12] | 2% |
| Resistance of a rough surface against its stiffness | exact [13] | 0.5% or less |
| Steps of a crystal in equilibrium, in one dimension | exact | 2%, the statistical error |
| Number of islands against the jumps, exponent | theory, 1/3 [14] | 0.03 or less |
| Correlation of the random surfaces | exact | 2% |
| Roughness of the linear equation | exact sum over waves | 0.1%, the statistical error |
| Variance of the heights of `SingleStep` from a flat surface | exact, 0.402 $`t^{2/3}`$ [1] | 0.2%, with an error of 1% |
| Skewness of the same heights at $`t = 1000`$ | −0.2935 for long times | −0.278 |
| Square of the final roughness of the KPZ equation in one dimension | exact | 1%, the statistical error |
| Thickness of a film without noise | formula | 1e-4 |
| Volume of a particle from images of `Relaxation` | exact, 1 | 0.05 |
| Roughness of a linear film 25 times thicker than the images | exact | 0.6% in the mean of 30 fits, and 3% in one |
| Exponent of a wetting film, for $`p`$ from 0 to 4 | the larger of $`1/(p+2)`$ and 1/4 [2] | 0.013 or less |

A particle takes 3 to 22 ns in one thread, so a surface of 1000 sites grows 1000 layers in about 0.01 s.

The first two rows are [`copper.py`](benchmarks/copper.py) and [`contact.py`](benchmarks/contact.py), and the others are tests. How it works is in [`docs/method.md`](docs/method.md).

## Limits

- The exponents of a simulation are lower or higher than the ones for long times and large sizes. Look at `local_exponent` before a fit.
- `Ballistic` gets to its class very slowly. Between $`t = 100`$ and $`t = 1000`$ its exponent is still about 0.30.
- The continuum equation uses a grid of unit step and the method of Euler. With a large slope it diverges, and the program says so.
- The surface has one height at each site: no holes below it, and no overhangs.
- `Crystal` is a simple cubic lattice, and the energies only count neighbours. So the roughness of a thick film of a real metal is only approximate. For silver films of 25 layers from 135 to 280 K [15], the typical error is 26% with the best energies that I tried.
- `press` needs spots of some pixels. If many of them are only one pixel, the area is right for a soft metal, but the resistance depends on the pixel.
- The twins have exactly the waves of the image, so they do not know how different another place of the sample is.
- `fit_film` needs images of 512 x 512 pixels to notice that the growth is not linear. In my tests the warning came in 16 of 16 sets of that size, and in 4 of 16 with 128 x 128. I have not tested it with a series of real films yet.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). The original coursework is in the tag [`coursework`](https://github.com/Alisama20/surfgrowth/tree/coursework).

## References

1. A. Borodin, P. L. Ferrari, M. Prähofer and T. Sasamoto, *Journal of Statistical Physics* **129**, 1055 (2007).
2. R. Lipowsky, *Physical Review B* **32**, 1731 (1985).
3. W. M. Tong and R. S. Williams, *Annual Review of Physical Chemistry* **45**, 401 (1994).
4. D. G. Stearns, D. P. Gaines, D. W. Sweeney and E. M. Gullikson, *Journal of Applied Physics* **84**, 1003 (1998).
5. C. Herring, *Journal of Applied Physics* **21**, 301 (1950).
6. A. F. C. Licha, I. S. S. Carrasco and F. D. A. Aarão Reis, *Simulation data for sputter-deposition thin-film growth*, Zenodo (2026), [10.5281/zenodo.22969229](https://doi.org/10.5281/zenodo.22969229), CC-BY 4.0.
7. N. Parker, S. Lee, K. Azizie and others, *Synthesis and Characterization data of ~200 La-doped BaSnO3 thin films relevant to devices grown by molecular-beam epitaxy*, Zenodo (2026), [10.5281/zenodo.23348710](https://doi.org/10.5281/zenodo.23348710), CC-BY 4.0.
8. I. Furman, O. Biham, J.-K. Zuo, A. K. Swan and J. F. Wendelken, *Epitaxial growth of Cu on Cu(001): experiments and simulations*, *Physical Review B* **62**, R10649 (2000). [arXiv:cond-mat/0101453](https://arxiv.org/abs/cond-mat/0101453)
9. N. Prodanov, W. B. Dapp and M. H. Müser, *On the contact area and mean gap of rough, elastic contacts*, *Tribology Letters* **53**, 433 (2014). [doi:10.1007/s11249-013-0282-z](https://doi.org/10.1007/s11249-013-0282-z)
10. H. M. Westergaard, *Bearing pressures and cracks*, *Journal of Applied Mechanics* **6**, A49 (1939).
11. H. Hertz, *Journal für die reine und angewandte Mathematik* **92**, 156 (1882).
12. M. G. Cooper, B. B. Mikic and M. M. Yovanovich, *Thermal contact conductance*, *International Journal of Heat and Mass Transfer* **12**, 279 (1969).
13. J. R. Barber, *Bounds on the electrical resistance between contacting elastic rough bodies*, *Proceedings of the Royal Society A* **459**, 53 (2003).
14. J. A. Venables, G. D. T. Spiller and M. Hanbücken, *Nucleation and growth of thin films*, *Reports on Progress in Physics* **47**, 399 (1984).
15. K. J. Caspersen, C. R. Stoldt, A. R. Layson, M. C. Bartelt, P. A. Thiel and J. W. Evans, *Physical Review B* **63**, 085401 (2001).

## Author

**A. S. Amari Rabah**

Project began as part of the coursework for *Critical and Cooperative Phenomena: Renormalisation Group* — Master's Degree in Physics and Mathematics (Fisymat), University of Granada, Spain.

## License

[MIT](LICENSE)
