# surfgrowth

[![CI](https://github.com/Alisama20/surfgrowth/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/surfgrowth/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/surfgrowth)](https://pypi.org/project/surfgrowth/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Alisama20/surfgrowth/blob/main/examples/surfgrowth.ipynb)

**Grow a rough surface atom by atom, or draw one at random as rough as you want, and find out what it does: where it touches another one, if they stick, how much a rubber brakes on it, how well current and heat go through, how much water gets out, and how rough a thicker film will be.**

<img width="860" alt="An image of a real film with flat triangular grains, and a random surface with the same waves and the same heights. In red, where a flat metal touches them: 6.0 % of the film and 2.4 % of the random one. Two plots with the part that touches and the resistance against pressure" src="docs/images/contact.png">

A flat metal on a real film, in the first image [7]. The second one is a *twin*: a random surface with the same waves and the same heights. The film touches 2.7 times more, because its grains have flat tops. The roughness is 2.9 nm in both, so it does not tell you this.

- **Crystals**: atoms that land and jump at a real temperature, one by one. Which temperature gives a smooth film?
- **Random surfaces** by Monte Carlo, with the spectrum and the heights that you want, or with the ones of an image.
- **Contact**: where two rough solids touch, the gap between them, and the resistance to the current and to the heat.
- **Adhesion**: if two surfaces stick alone, and the force and the work to separate them.
- **Friction** of a rubber that slides on a rough surface, such as a tyre on a wet road, at any speed and temperature [31, 32].
- **Seals**: how much fluid goes through the gap, by which channels, and at which pressure it stops.
- **Films**: from images of a microscope to the parameters of the growth, and to the roughness of a thicker film.
- **Models** with particles, and the continuum equations of Edwards–Wilkinson and Kardar–Parisi–Zhang, in any dimension.
- **Roughness**, structure factor and statistics of the heights, with their errors.
- **Exponents**: fits, local slopes, and the collapse of several sizes on one curve. With `Chessboard` 64 surfaces grow at once, to measure what nobody knows how to calculate.
- **Exact results** to compare with, such as the distributions of Tracy and Widom.
- **Wetting**: a film on a substrate that repels its surface.

The loops are compiled with Numba and run in parallel. The results are compared with exact theory, with measurements and with other groups: see the [table](#accuracy).

<img width="860" alt="Cut of a deposit of particles that stick to the first one that they touch, with branches and holes. The colour is the time of arrival" src="docs/images/deposit.png">

## Installation

```bash
pip install surfgrowth
```

Or try it first in the browser, with nothing to install: [this notebook](https://colab.research.google.com/github/Alisama20/surfgrowth/blob/main/examples/surfgrowth.ipynb) has a road, a seal, two tyres, a crystal and a place for your own image.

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

Without `hardness` the materials are elastic, as a rubber or a very smooth film. For two rough surfaces give the sum of their heights. The solids are thick, and there is no friction or air between them.

## How much does a seal leak?

A rubber on a rough metal touches it only in some spots, and the water finds a way between them. This is the leak at 1 MPa of contact, for a difference of 1 bar in the water:

```python
from surfgrowth import press, random_surfaces, self_affine

metal = random_surfaces(self_affine(1e-6, 6.4e-6, 0.8), 512, pixel=0.5e-6, seed=4)[0]
seal = press(metal, 0.5e-6, 1e6, modulus=13.3e6)  # m and Pa

seal.area  # 0.29: it only touches in 29 %
seal.leak(viscosity=1e-3) * 1e5  # 3.4e-15 m3 / s, for a square of any side
seal.channels()  # a map with the way of the water
```

<img width="860" alt="Three maps of the same seal. At 0.4 MPa there are many channels, at 0.9 MPa only some, and at 1.4 MPa the water goes through a few narrow ones. A plot with six seals: the leak falls from 30 ml a day to less than 0.001, and then they close" src="docs/images/seal.png">

An O-ring of 100 mm with a contact of 1 mm has 100 of these squares side by side, so it loses 0.03 ml in a day. The leak falls ten times for each 0.3 MPa more. When the rubber touches in 42 % of the area, there is no way from one side to the other, and the leak stops. It is [`seal.py`](examples/seal.py).

Rubber also sticks a little to the metal, and this helps:

```python
sticky = press(metal, 0.5e-6, 1e6, modulus=13.3e6, energy=0.05, reach=62e-9)  # J/m2 and m

sticky.area  # 0.36
sticky.leak(viscosity=1e-3) * 1e5  # 6.4e-16 m3 / s, five times less
```

## Will they stick without glue?

Chips are joined today by putting two silicon wafers together. The water of the air makes thin bridges between them, and they pull. `capillary` gives the energy and the reach of this attraction, and `pull` presses two surfaces and separates them again:

```python
from surfgrowth import capillary, pull

both = random_surfaces(self_affine(0.2e-9, 40e-9, 0.8), 256, pixel=0.8e-9, seed=3)[0]
apart = pull(both, 0.8e-9, 1e7, 72e9, *capillary(humidity=0.4))  # two wafers of silicon

apart.work  # 0.12 J/m2, of the 0.144 that two flat wafers would have
apart.strength  # 1.5e+08 Pa to separate them everywhere at the same time
```

<img width="860" alt="Two maps of 0.2 micrometres. With a roughness of 0.2 nm the water joins all the area, and with 0.9 nm it joins 8 %, in small spots. A plot of the energy against the roughness for three humidities, with the measured points: with a humidity of 40 % it falls from 0.12 J/m2 at 0.1 nm to almost zero at 1 nm" src="docs/images/wafers.png">

A tenth of a nanometre decides it. With a roughness of 0.2 nm the water is everywhere, and with 0.9 nm it is only in some spots, and the wafers fall apart. The lines use the spectrum of a real wafer [28] and nothing is fitted. They say which wafers of two other groups [29, 30] stick and which ones do not, but the energies are from 14 to 46 % less than the measured ones at the same humidity. It is [`wafers.py`](examples/wafers.py).

The same functions work for a tape, a gecko or a soft stamp, with the energy of the material. See the [limits](#limits) for the reach.

## How well does a tyre brake on a wet road?

On a wet road the rubber does not stick. It brakes because the stones shake it, and it gets warm inside. `slide` calculates it from the table that a laboratory measures of the rubber: how stiff it is and how much energy it loses at each frequency.

```python
import numpy as np
from surfgrowth import Rubber, random_surfaces, self_affine, slide

frequency, storage, loss = np.loadtxt("tread.csv", delimiter=",", skiprows=1).T  # Hz and Pa
rubber = Rubber(frequency, storage, loss, temperature=20, glass=-50)
rubber = rubber.softer(0.175, 0.389)  # it is stretched, and the laboratory measured this too
road = random_surfaces(self_affine(3e-4, 1e-3, 0.8), 256, pixel=8e-5, seed=0)[0]  # metres

found = slide(road, 8e-5, pressure=3e5, rubber=rubber.at(0), speed=1.0)  # at 0 °C and 1 m/s
found.friction, found.area  # 0.26, and it touches 4.7 % of the road
```

<img width="860" alt="A map of 1 cm of road with the spots where the rubber touches it, on the high places. Two plots of the friction of a normal tyre and of a racing one. Against the temperature, the racing one goes from 0.04 at -10 degrees to 0.76 at 40 degrees, and the normal one from 0.34 to 0.22. Against the speed, the racing one has a maximum at 1 cm/s" src="docs/images/tyre.png">

Both rubbers are real [34, 35], and the road is a random one. The racing tyre holds more than three times more when it is warm, and below 10 °C it is worse than the normal one: it is almost a glass. This is why the cars warm the tyres before a race, and why there are winter tyres. It is [`tyre.py`](examples/tyre.py), and the rubbers are in [`examples/data`](examples/data).

With one relaxation time a cylinder that slides has an exact solution [33], and `slide` gives it. Against a wedge of steel on a lubricated rubber [34] nothing is fitted, and the friction is from 8 to 34 % less than the measured one at 20 °C. In the cold it is from a third to 80 % of it, because there the steel also goes through the lubricant, but the maximum is at the same speed. See the [limits](#limits) before you use the numbers of a road.

## Images of real films

With images of thin films, from an atomic force microscope for example, `fit_film` finds how fast the noise arrives and how fast the surface gets smoother. It then calculates the roughness at any other thickness:

```python
from surfgrowth import Scan, fit_film

scans = [Scan(heights, pixel=2.0, thickness=d) for heights, d in images]  # arrays, all in nm
# or from the files of the microscope: read_scan("film.gwy", thickness=20)
found = fit_film(scans)

# Roughness at 200 nm in an image of 1000 nm, and its error
found.roughness(200, size=1000, pixel=2)
# Thickness where the roughness gets to 1.5 nm, and its error
found.thickness(1.5, size=1000, pixel=2)
# About one for each image if the growth is linear
found.misfit
```

<img width="860" alt="Spectra of five films, and roughness against thickness for a linear process, where the fit predicts the thick films, and for another one, where it does not and there is a warning" src="docs/images/film.png">

It uses the linear theory of growth [3–5]. There is a warning if the images say that the growth is something else, and then the prediction is not safe. `read_scan` reads the files of [Gwyddion](https://gwyddion.net), that is free and opens almost all the microscopes. The images can also come from any reader that gives an array, such as [SurfaceTopography](https://pypi.org/project/SurfaceTopography/).

I tested it with 44 films from an open dataset of A. F. C. Licha, I. S. S. Carrasco and F. D. A. Aarão Reis, who simulated sputtering atom by atom [6]. The fit saw 10, 30 and 100 layers. This is the typical error of the roughness with more layers:

| | Films | Fit, 300 layers | Fit, 1000 layers | Power law, 300 layers | Power law, 1000 layers |
|---|---|---|---|---|---|
| No warning | 5 | 7% | 17% | 2% | 9% |
| Warning | 39 | 41% | 54% | 19% | 40% |

So look at the warning first. Without it, a prediction is good up to three times the thickness, and the power law of `fit_power` is the best one for a single size of the image. The fit also gives the spectrum, other sizes, the effect of the substrate and the parameters of the process. With a warning, measure a thicker film. The script is [`sputtering.py`](benchmarks/sputtering.py).

And with real films? I found open images of three processes, with six thicknesses each: crystals of PdTe₂ from 17 to 50 nm [36], and two polymers from 3 to 29 µm [37]. I took one film out, and predicted it with the other five:

| | Warnings | Fit | Power law | The film with the closest thickness |
|---|---|---|---|---|
| PdTe₂ | 6 of 6 | 49% | 37% | 59% |
| P3HB | 6 of 6 | 28% | 24% | 28% |
| P3HB-co-P3HV | 6 of 6 | 14% | 16% | 38% |

None of them grows as the linear theory says, and the warning came every time. In PdTe₂ the grains get larger, and in the polymers the roughness almost does not change with the thickness. So the fit is not better than the power law there. The script is [`films.py`](benchmarks/films.py).

## A problem without an answer

The surfaces of the class of Kardar, Parisi and Zhang grow as the edge of a fire on a paper, a colony of bacteria, or some films. In one dimension everything is exact. In two, the dimension of a real film, nobody knows the exponents, and since 1989 there are formulas that try to guess them. And nobody knows if in more dimensions the surface is still rough.

`Chessboard` keeps 64 surfaces in the bits of each number, and it is about a hundred times faster than `Restricted`. So a normal computer can measure it:

| Dimensions of the surface | Exponent $`\alpha`$ | Other simulations | Formula of 1989 [22], $`2/(d+3)`$ |
|---|---|---|---|
| 2 | 0.392 ± 0.002 | 0.393 ± 0.003 [19], 0.3869 ± 0.0004 [20] | 0.400 |
| 3 | 0.317 ± 0.005 | 0.314 ± 0.002 [19] | 0.333 |
| 4 | 0.255 ± 0.007 | 0.255 ± 0.003 [19] | 0.286 |
| 5 | 0.211 ± 0.014 | 0.23 [21] | 0.250 |

<img width="760" alt="The roughness after a long time against the side, for surfaces of two to five dimensions, and the exponent of each one. The points are on the ones of other simulations, and below the formula of 1989" src="docs/images/dimensions.png">

The formula of 1989 is outside the errors in all of them, and also the one of 2021 [23], that says 0.382 in two dimensions. Some theories say that the surface is not rough above four dimensions, but in five it still is. In two, my value agrees with the one of 2000, and it is 1.2% over the one of 2015, that has surfaces up to 480 sites wide and mine up to 256. All of this took half an hour. The script is [`benchmarks/kpz.py`](benchmarks/kpz.py).

## Models

| Model | Rule | Class |
|---|---|---|
| `RandomDeposition()` | a particle stays where it falls | none: the sites are independent |
| `Relaxation()` | it rolls to the lowest neighbour | Edwards–Wilkinson |
| `Ballistic()` | it sticks to the first one that it touches | KPZ |
| `Restricted(limit)` | it only stays if the steps are low | KPZ |
| `Chessboard()` | the same, but half of the sites try at once: the fastest one | KPZ |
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
| Energy that joins two silicon wafers, for six humidities, without any fit | theory of another group [28] | 5% or less |
| The same against the roughness | measured by two groups [29, 30] | 14% to 46% less in five, 15% more in one, and almost zero in the two that do not stick |
| Force that separates a wave that sticks | exact [24] | 0.4% |
| Friction of a cylinder on a rubber, for six speeds | exact [33] | 0.12% or less |
| Friction of a rubber on a rough surface that it touches almost everywhere | theory [31] | 3% or less |
| The same if it only touches some peaks | theory [31] | 37% to 48% more, with 50% more area. The theory is not exact there |
| Friction of a wedge of steel on a lubricated rubber at 20 °C, for five speeds, without any fit | measured [34] | 8% to 34% less |
| Force that separates a ball that sticks, for four reaches | theory [27], between two exact limits [25, 26] | 1% to 5% more, with another form of the attraction |
| Part of the area where a seal closes | simulations of another group, 0.42(5) [16] | 0.44 |
| The same if the body is not elastic | 0.5 [16] | 0.51 |
| Leak with a small roughness, against a smooth gap | theory [17] | 0.5% of the difference, with 16 pixels for the shortest wave |
| Leak just before the last channel closes, exponent | 3.45 [18] | 0.1 |
| Exponent $`\alpha`$ of KPZ in two, three and four dimensions | simulations of another group [19] | 0.3%, 1.1% and 0.1%, inside the errors |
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

The first eleven rows are scripts in [`benchmarks/`](benchmarks), and the others are tests. How it works is in [`docs/method.md`](docs/method.md).

## Limits

- The exponents of a simulation are lower or higher than the ones for long times and large sizes. Look at `local_exponent` before a fit.
- `Ballistic` gets to its class very slowly. Between $`t = 100`$ and $`t = 1000`$ its exponent is still about 0.30.
- The continuum equation uses a grid of unit step and the method of Euler. With a large slope it diverges, and the program says so.
- The surface has one height at each site: no holes below it, and no overhangs.
- `Crystal` is a simple cubic lattice, and the energies only count neighbours. So the roughness of a thick film of a real metal is only approximate. For silver films of 25 layers from 135 to 280 K [15], the typical error is 26% with the best energies that I tried.
- `press` needs spots of some pixels. If many of them are only one pixel, the area is right for a soft metal, but the resistance depends on the pixel.
- With adhesion the edge of a spot needs two pixels or more, and there is a warning if it does not have them. In a soft body the real reach, less than 1 nm, would need too many pixels, so use a longer one. In the seal of above a reach of 90 nm, in place of 62, gives 4% less area and 27% more leak. The force to separate flat parts depends much more on it: it is the energy over the reach. The material is elastic, without hardness.
- `slide` only has the energy that is lost inside the rubber, as on a wet or dusty road. On a dry one there is also adhesion. It does not have the heat: above some centimetres per second the spots get hot, and the friction is lower. The theory is linear, so a large stretch is only in the numbers of `softer`.
- The friction of a rubber depends on the smallest stones that you include. In the road of above it is 0.16, 0.22, 0.26 and 0.34 with pixels of 160, 80, 40 and 20 µm. Nobody has a safe rule for where to stop, so compare rubbers or roads with the same pixel, and do not trust one number alone.
- The twins have exactly the waves of the image, so they do not know how different another place of the sample is.
- `fit_film` needs images of 512 x 512 pixels to notice that the growth is not linear. In my tests the warning came in 16 of 16 sets of that size, and in 4 of 16 with 128 x 128. In 18 predictions with real films it came in all.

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
16. W. B. Dapp, A. Lücke, B. N. J. Persson and M. H. Müser, *Self-affine elastic contacts: percolation and leakage*, *Physical Review Letters* **108**, 244301 (2012). [doi:10.1103/PhysRevLett.108.244301](https://doi.org/10.1103/PhysRevLett.108.244301)
17. B. N. J. Persson, *Fluid dynamics at the interface between contacting elastic solids with randomly rough surfaces*, *Journal of Physics: Condensed Matter* **22**, 265004 (2010). [doi:10.1088/0953-8984/22/26/265004](https://doi.org/10.1088/0953-8984/22/26/265004)
18. W. B. Dapp and M. H. Müser, *Fluid leakage near the percolation threshold*, *Scientific Reports* **6**, 19513 (2016). [doi:10.1038/srep19513](https://doi.org/10.1038/srep19513)
19. E. Marinari, A. Pagnani and G. Parisi, *Critical exponents of the KPZ equation via multi-surface coding numerical simulations*, *Journal of Physics A* **33**, 8181 (2000). [doi:10.1088/0305-4470/33/46/303](https://doi.org/10.1088/0305-4470/33/46/303)
20. A. Pagnani and G. Parisi, *Numerical estimate of the Kardar-Parisi-Zhang universality class in (2+1) dimensions*, *Physical Review E* **92**, 010101 (2015). [doi:10.1103/PhysRevE.92.010101](https://doi.org/10.1103/PhysRevE.92.010101)
21. S. G. Alves, T. J. Oliveira and S. C. Ferreira, *Universality of fluctuations in the Kardar-Parisi-Zhang class in high dimensions and its upper critical dimension*, *Physical Review E* **90**, 020103 (2014). [doi:10.1103/PhysRevE.90.020103](https://doi.org/10.1103/PhysRevE.90.020103)
22. J. M. Kim and J. M. Kosterlitz, *Growth in a restricted solid-on-solid model*, *Physical Review Letters* **62**, 2289 (1989). [doi:10.1103/PhysRevLett.62.2289](https://doi.org/10.1103/PhysRevLett.62.2289)
23. M. S. Gomes-Filho, A. L. A. Penna and F. A. Oliveira, *The Kardar-Parisi-Zhang exponents for the 2 + 1 dimensions*, *Results in Physics* **26**, 104435 (2021). [doi:10.1016/j.rinp.2021.104435](https://doi.org/10.1016/j.rinp.2021.104435)
24. K. L. Johnson, *The adhesion of two elastic bodies with slightly wavy surfaces*, *International Journal of Solids and Structures* **32**, 423 (1995). [doi:10.1016/0020-7683(94)00111-9](https://doi.org/10.1016/0020-7683(94)00111-9)
25. K. L. Johnson, K. Kendall and A. D. Roberts, *Surface energy and the contact of elastic solids*, *Proceedings of the Royal Society A* **324**, 301 (1971). [doi:10.1098/rspa.1971.0141](https://doi.org/10.1098/rspa.1971.0141)
26. B. V. Derjaguin, V. M. Muller and Y. P. Toporov, *Effect of contact deformations on the adhesion of particles*, *Journal of Colloid and Interface Science* **53**, 314 (1975). [doi:10.1016/0021-9797(75)90018-1](https://doi.org/10.1016/0021-9797(75)90018-1)
27. D. Maugis, *Adhesion of spheres: the JKR-DMT transition using a Dugdale model*, *Journal of Colloid and Interface Science* **150**, 243 (1992). [doi:10.1016/0021-9797(92)90285-T](https://doi.org/10.1016/0021-9797(92)90285-T)
28. B. N. J. Persson and C. M. Mate, *Role of humidity and surface roughness on direct wafer bonding*, *European Physical Journal B* **97**, 46 (2024), CC-BY 4.0. [doi:10.1140/epjb/s10051-024-00680-w](https://doi.org/10.1140/epjb/s10051-024-00680-w)
29. C. Gui, M. Elwenspoek, N. Tas and J. G. E. Gardeniers, *The effect of surface roughness on direct wafer bonding*, *Journal of Applied Physics* **85**, 7448 (1999). [doi:10.1063/1.369377](https://doi.org/10.1063/1.369377)
30. E. Navarro, Y. Brechet, A. Barthelemy, I. Radu, J.-P. Raskin and T. Pardoen, *Adhesion and separation models for direct hydrophilic bonding*, *Journal of Applied Physics* **117**, 085305 (2015). [doi:10.1063/1.4913481](https://doi.org/10.1063/1.4913481)

31. B. N. J. Persson, *Theory of rubber friction and contact mechanics*, *Journal of Chemical Physics* **115**, 3840 (2001). [doi:10.1063/1.1388626](https://doi.org/10.1063/1.1388626)
32. M. L. Williams, R. F. Landel and J. D. Ferry, *The temperature dependence of relaxation mechanisms in amorphous polymers and other glass-forming liquids*, *Journal of the American Chemical Society* **77**, 3701 (1955). [doi:10.1021/ja01619a008](https://doi.org/10.1021/ja01619a008)
33. S. C. Hunter, *The rolling contact of a rigid cylinder with a viscoelastic half space*, *Journal of Applied Mechanics* **28**, 611 (1961). [doi:10.1115/1.3641792](https://doi.org/10.1115/1.3641792)
34. R. Xu and B. N. J. Persson, *Sliding friction of hard sliders on rubber: theory and experiment*, *Tribology Letters* **73**, 134 (2025), CC-BY 4.0. [doi:10.1007/s11249-025-02064-2](https://doi.org/10.1007/s11249-025-02064-2)
35. N. Miyashita and B. N. J. Persson, *Tire tread block dynamics*, *Tribology Letters* **74**, 62 (2026), CC-BY 4.0. [doi:10.1007/s11249-026-02150-z](https://doi.org/10.1007/s11249-026-02150-z)
36. K. Yoshimura and B. Assaf, *AFM data for "g-Factor–Enhanced Upper Critical Field in Superconducting PdTe2 due to Quantum Confinement"*, Zenodo (2025), [10.5281/zenodo.17970187](https://doi.org/10.5281/zenodo.17970187), CC-BY 4.0.
37. A. TS Ireddy and F. D. E. Ghorabe, *Atomic Force Microscopy data of Poly-3-hydroxybutarate and Poly-3-hydroxyvalerate films*, Zenodo (2024), [10.5281/zenodo.10649355](https://doi.org/10.5281/zenodo.10649355), CC-BY-SA 4.0.

## Author

**A. S. Amari Rabah**

Project began as part of the coursework for *Critical and Cooperative Phenomena: Renormalisation Group* — Master's Degree in Physics and Mathematics (Fisymat), University of Granada, Spain.

## License

[MIT](LICENSE)
