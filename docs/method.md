# Method

## What is measured

The surface has a height $`h_i`$ at each site of a lattice of side $`L`$, with the ends joined. Its roughness is

```math
w^2 = \left\langle \overline{\left(h_i - \bar h\right)^2} \right\rangle,
```

where the bar is the mean over the sites of one surface, and the brackets are the mean over the runs. For most models [1],

```math
w = L^{\alpha}\, F\!\left(\frac{t}{L^z}\right), \qquad F(u) \sim u^{\beta} \ \text{for small } u, \qquad F(u) \to \text{constant for large } u,
```

with $`\beta = \alpha / z`$. The surface first forgets the lattice, then grows with $`t^\beta`$, and stops when the correlations reach its size. The exponents do not depend on the details of the rules, only on the symmetries. Models with the same exponents are in the same class.

Random deposition is not in any of these classes. Its sites are independent, so $`w^2 = t\,(1 - 1/L)`$ for ever: $`\beta = 1/2`$, and there is no $`\alpha`$.

`width_error` comes from the differences between runs. `cumulants`, `skewness` and `kurtosis` are the ones of the height of a site, over all the sites and runs, so they also have the fluctuations of the mean height. The structure factor $`S(k) = \langle |\hat h_k|^2 \rangle / N`$ goes as $`k^{-(2\alpha + d)}`$ and gives $`\alpha`$ with a single size.

## Models with particles

The surface is a flat array, and a table has the neighbours of each site. The same loops then work in any dimension. In each step a site is chosen at random:

- `Relaxation`: the particle goes to the lowest neighbour if it is lower than the site [2]. Between equal neighbours, each one has the same probability.
- `Ballistic`: $`h_i \leftarrow \max(h_i + 1, h_j)`$ for the neighbours $`j`$.
- `Restricted`: $`h_i \leftarrow h_i + 1`$ if no step gets higher than the limit [3].
- `SingleStep`: the neighbours always differ by one. If all of them are higher, $`h_i \leftarrow h_i + 2`$. In one dimension a step down is a particle and a step up is a hole, and this is the exclusion process.

`Chessboard` has the rule of `Restricted` with a limit of one, but the sites do not go one after another. First all the black sites of a chessboard, and then all the white ones, and each one tries with a probability of 1/2. The neighbours of a site have the other colour, so the order inside a colour does not matter. The class is the same, because the symmetries are the same.

This lets one operation of the computer work for 64 surfaces, as in [26]. A step can only be −1, 0 or 1, so two neighbours are at the same height, or one is above the other, and the last two bits of each height are enough to know it. There are two numbers of 64 bits for each site: one with the last bit of the 64 surfaces, and one with the bit before. With the last two bits of $`h_i - 1`$, a neighbour that has the same ones is lower, and the site cannot grow. The whole heights come back from the steps, from site to site. The random bits are the ones of xoshiro256++ [25], and one number has the choices of the 64 surfaces, that are independent.

Each run has its own random numbers, so the result with a seed does not depend on the number of threads.

## Continuum equation

```math
\partial_t h = \nu \nabla^2 h + \frac{\lambda}{2} (\nabla h)^2 - \kappa \nabla^4 h + F + \frac{b}{h^{p+1}} + \sqrt{2D}\,\eta .
```

With $`\nu`$ alone it is the equation of Edwards and Wilkinson [4], and with $`\lambda`$ the one of Kardar, Parisi and Zhang [5]. The method is the one of Euler, with a noise of variance $`2D\,\Delta t`$ at each site. The square of the slope is

```math
(\nabla h)^2 \approx \frac{1}{3} \left[ (h_{i+1} - h_i)^2 + (h_{i+1} - h_i)(h_i - h_{i-1}) + (h_i - h_{i-1})^2 \right],
```

because in one dimension the final roughness then does not depend on $`\lambda`$, as in the exact equation [6].

The force of the wall changes a lot in one step when the surface is close to it. Euler would throw the surface far away. Without the other terms the equation has a formula, and the program uses it after each step:

```math
h \leftarrow \left[ h^{p+2} + (p + 2)\, b\, \Delta t \right]^{1/(p+2)} .
```

`edwards_wilkinson_width` gives the roughness of the linear equation for the same lattice and the same steps. Each wave is independent and has a geometric series.

## Collapse

`collapse` moves the curves $`\log w(\log t)`$ of all the sizes with $`\alpha`$ and $`z`$. It takes each point of a curve, finds the others there with a line between their points, and adds the square of the distance over the statistical errors. The exponents that make this sum smallest are the result. The errors come from the same calculation with random sets of the runs.

## Statistics of the heights

In the class of KPZ, for long times,

```math
h(t) \simeq v\,t + (\Gamma t)^{1/3}\, \chi ,
```

and $`\chi`$ has one of the distributions of Tracy and Widom: the one of the orthogonal matrices from a flat start, and the one of the unitary matrices from a point [7]. For `SingleStep()`, with $`h \simeq t/2 - a\,t^{1/3}\chi`$, the constant $`a`$ is $`1/2`$ from a flat start [8] and $`2^{-1/3}`$ from a point [9].

From a point, the mean height is about one unit below this law at all the times that I tried, from 50 to 800. On the scale of the fluctuations this shift goes away as $`t^{-1/3}`$.

`tracy_widom` calculates their probability as a determinant of $`1 - K`$, with the points of a quadrature as rows and columns [10].

## Wetting

A film grows on a substrate, and its surface feels a force $`b / h^{p+1}`$ away from it. Without noise, $`h \sim t^{1/(p+2)}`$. The noise also makes the surface wander over a distance $`t^{\beta}`$, with $`\beta = 1/4`$. As it cannot cross the substrate, it moves away by at least that distance. The exponent is the larger one [11]:

```math
\theta = \max\left( \frac{1}{p+2},\ \frac{1}{4} \right).
```

The two are equal at $`p = 2`$.

## Films

A film gets thicker by $`d`$. Units of volume $`\Omega`$ arrive at random, and each wave of the surface decays with its own rate [12, 13]. The power spectral density is then

```math
S(k, d) = \Omega\, \frac{1 - e^{-2 r(k) d}}{2 r(k)} + S_0(k)\, e^{-2 r(k) d}, \qquad r(k) = \sum_n c_n k^n ,
```

where $`S_0`$ is the one of the substrate. The power $`n`$ says how the surface gets smoother: 1 for viscous flow, 2 for evaporation and condensation, 3 for diffusion in the volume, and 4 for diffusion on the surface [14]. `fit_film` uses 2 and 4 unless you choose others. The roughness of an image of side $`L`$ with pixels of side $`a`$ is

```math
w^2 = \int_{2\pi/L}^{\pi/a} S(k)\, \frac{k\, dk}{2\pi} .
```

The fit has these steps:

1. Each image loses a plane, and is multiplied by the window of Hann, because its ends are different.
2. The powers of the waves of the same length are together in one ring. The window mixes each wave with its neighbours. The program calculates this with the spectrum of the fit, and repeats it.
3. The power of a random surface has an exponential distribution, so the parameters are the ones with the largest likelihood, and not the ones of least squares. A constant is added for the noise of the pixels.
4. The errors come from 40 fits to random powers with the same mean.

`misfit` compares each image with the fit in 12 bands of wavelengths. In 348 fits to linear films it was never above 2.5, so there is a warning above 3.

An image with zero thickness is the substrate. Its spectrum is used as it is, so its statistical error goes to the thin films, and disappears in the thick ones.

## Crystals

`Crystal` is a kinetic Monte Carlo on a simple cubic lattice with one height at each site. The atom at the top of a site, with $`n`$ neighbours at its side, jumps in each of the four directions with the rate

```math
\nu \exp\left(-\frac{E_{hop} + n E_{bond} + E_{step}}{k T}\right),
```

and $`E_{step}`$ is only there if the jump goes to another level [15, 16]. New atoms arrive at random sites. In each step the program chooses one event, an atom that arrives or one that jumps, with a probability proportional to its rate. The time is the number of layers that have arrived. The sites are in lists by their number of neighbours, so no step is lost in atoms that cannot jump [17]. The barrier is an exception: the jump is tried with the rate without it, and accepted with $`\exp(-E_{step}/kT)`$.

The rates forward and backward obey detailed balance with the energy of the bonds, so there is a test in equilibrium. In one dimension the steps between neighbours are then independent, and their mean is known.

With `funnel`, an atom that arrives goes down to the lowest neighbour until there is none lower. This happens in metals even when they are very cold, and it is why they are smoother at low temperature than random deposition [18].

If an island never breaks, the distance between islands depends only on the jumps that an atom does while a layer arrives. Their number goes as this ratio to the power of $`-1/3`$ [19].

## Random surfaces

`random_surfaces` gives a random phase and a random amplitude to each wave, with the mean power of the spectrum. The heights are then Gaussian. `self_affine` is the spectrum

```math
S(k) = 4\pi H\, w^2 \ell^2 \left(1 + k^2 \ell^2\right)^{-1-H},
```

with roughness $`w`$, length $`\ell`$ and exponent $`H`$.

With `heights`, the surface must have a spectrum and a distribution of heights at the same time. The program goes from one to the other [20]: it puts the wanted strength of each wave and keeps the phases, then it puts the wanted heights and keeps their order. It repeats this 50 times. The heights are exact at the end, and the spectrum is approximate.

`twins` does the same with the waves and the heights of an image, from random phases. An image has different ends, and this step would be in the spectrum as false short waves. So the program first takes away the smoothest surface that has the same step [21].

The twins of an image differ less than two places of the same sample, because all of them have exactly the same waves. Take their spread as a lower limit of the error.

## Contact

Two rough solids are the same as a flat rigid one and an elastic one with the sum of the heights and the modulus

```math
\frac{1}{E^*} = \frac{1 - \nu_1^2}{E_1} + \frac{1 - \nu_2^2}{E_2} .
```

A pressure wave of wavenumber $`q`$ moves the surface by $`2 / (E^* q)`$ times its amplitude, so the displacement comes from a Fourier transform. The pressures $`p`$ are the ones that make the energy smallest,

```math
\frac{1}{2} \int p\, u[p] - \int p\, h, \qquad 0 \le p \le H, \qquad \langle p \rangle = p_0 ,
```

where $`H`$ is the hardness, infinite for an elastic solid. The first limit says that there is no adhesion, which is in the next section, and the second one that the metal flows. The method is the projected gradient with the steps of Barzilai and Borwein [22]: it goes down the energy, comes back to the nearest pressures that are possible, and repeats. It stops when the gap is right at all the points with an error of 1e-4 of the roughness: zero where there is contact, positive where there is not, and negative where the metal flowed.

The solids are periodic in the plane and infinitely thick. The hardness is a constant, and the metal that flows does not go anywhere, so this is only valid if it is a small part.

The current goes from one solid to the other only through the spots. At the spots the potential has the same value, and far from them it is flat. The potential of a current through the surface has the same kernel $`1/q`$ as the elastic problem, so the resistance comes from a similar calculation with conjugate gradients. In elastic contacts it does not need the spots [23]:

```math
\frac{1}{R} = \frac{2}{(\rho_1 + \rho_2)\, E^*} \left| \frac{dp}{dg} \right| ,
```

with the mean gap $`g`$. The tests compare the two. The same is valid for heat, with the inverse of the conductivity in place of the resistivity.

## Adhesion

Two surfaces at a distance $`g`$ attract each other with the pressure $`(w/\rho)\, e^{-g/\rho}`$, where $`w`$ is the energy to separate a unit of area and $`\rho`$ the reach. With another form of the attraction and the same $`w`$ and $`\rho`$ the results are similar [30]. Now the unknown is the gap, and its energy is

```math
\frac{1}{2} \int (g + h - \bar{g} - \bar{h})\, K[g + h] + \int p_0\, g - w \int e^{-g/\rho} , \qquad g \ge 0 ,
```

where $`K`$ is the inverse of the elastic response of above. The method is conjugate gradients, with the elastic response as a preconditioner, and it begins again from the slope when a step does not go down. It stops when the pressures are in balance: where there is a gap the elastic pressure is the attraction, and where they touch it can only be larger.

There can be more than one minimum. Two bodies jump into contact when they come together, and they jump out later when they separate. So `press` begins with the bodies far from each other, and `pull` goes on from there, with small steps of the mean distance between them. The machine is very stiff, so a part of the contact can open without all of it.

The edge of a spot has a width of about $`E^* \rho^2 / w`$. If it is less than a pixel, the edge stays at one line of pixels, and the force to separate a wave is 10 % too high. With two pixels the error is 1.4 %, and with four it is 0.4 %.

A film of water between two surfaces that it wets pulls with the pressure of Laplace, $`\gamma / r`$, until the gap is $`2r`$, where $`r`$ is the radius of Kelvin

```math
r = \frac{\gamma\, v}{k T \ln (1/H)}
```

for a relative humidity $`H`$ and a molecule of volume $`v`$ [31]. `capillary` gives the exponential attraction with the same energy, $`2\gamma`$, and the same mean distance, $`r`$.

The energy to join two wafers is the area below the curve of `pull`, from zero load until they are far. The surfaces have the spectrum of a wafer, read from a figure [31], from 0.8 to 205 nm. The shortest waves are as long as some atoms, so an elastic solid is only an approximation there.

## Rubber that slides

A rigid surface with heights $`h`$ goes under a rubber with the speed $`v`$, always the same. In the frame of the surface nothing changes with time, so the wave $`\mathbf{q}`$ of the pressure shakes the rubber with the frequency $`\omega = q_x v`$, and it moves

```math
u(\mathbf{q}) = \frac{2 (1 - \nu^2)}{|\mathbf{q}|\, E(q_x v)}\, p(\mathbf{q}) ,
```

with the complex modulus $`E = E' + i E''`$ of the laboratory. The friction is the force along the surface over the load, $`\mu = \langle p\, \partial_x u \rangle / \langle p \rangle`$. If the rubber touches a wave of amplitude $`a`$ everywhere, it is $`q^2 a^2\, \mathrm{Im}E / [4 (1 - \nu^2) \langle p \rangle]`$.

The conditions of the contact are the ones of `press`: where they touch the pressure is positive, and where they do not, there is a gap. But now the response is not symmetric, because the rubber is late, so there is no energy to minimise. The method has two loops:

1. For some points that touch, GMRES finds the pressures that put the rubber on the surface there. Its guess is the inverse of the response, as if all the points were touching.
2. The points that pull go out of the contact, and the ones where the surface goes through the rubber come in. After eight steps no point comes in until none pulls, because a point that pulls brings its neighbours with it.

It begins with `press`, for an elastic body with the modulus of the waves that are steep. In my tests it takes from 3 to 40 steps, with speeds where it is a rubber, a glass, or something between them.

A colder rubber is like a faster one. The frequencies of the table are divided by $`a`$, with

```math
\log_{10} a = -\frac{17.44\, (T - T_g)}{51.6 + T - T_g}
```

from the temperature of the glass $`T_g`$ [32]. The two numbers are a mean of many polymers, so give your own ones in `shift` if you have them.

`benchmarks/rubber.py` solves the equations of Hunter [33] for a cylinder and one relaxation time. The three unknowns are the width of the contact, its centre and a constant of the pressure, and the three conditions are the load, that the pressure is zero at both ends, and that the rubber arrives with the slope of the cylinder. It also has the theory of Persson [34] for rough surfaces, that is exact when they touch everywhere, and a wedge of steel that other people measured [35].

## Leak of a seal

A thin layer of fluid with the viscosity $`\eta`$ between two walls at a distance $`g`$ carries $`g^3 / 12 \eta`$ for a unit of slope of its pressure. This is the equation of Reynolds:

```math
\nabla \cdot \left( \frac{g^3}{12 \eta}\, \nabla p \right) = 0 .
```

The gap comes from `press`, and it is zero where the bodies touch. The pressure of the fluid is $`-x`$ and something that has the period of the surface, so the ends are joined here too. Between the centres of two pixels there are two halves in series, so the link between them is $`2 k_1 k_2 / (k_1 + k_2)`$ with $`k = g^3`$. All the links together are a network of resistances, and the program solves it with a direct method, because the values go over many orders of magnitude.

Before that, it takes out the pools that are closed. It walks from pixel to pixel without joining the ends, and if it comes back to a pixel from another copy of the surface, there is a way that crosses it. If there is none, the leak is exactly zero.

The fluid is slow, it does not push the solids, and there is no suction at the narrow places. The last channel has to be some pixels wide, so very close to the pressure where the seal closes the leak depends on the pixel.

## Exponents in more dimensions

After a long time the square of the roughness of a cube of side $`L`$ is

```math
w^2 = A\, L^{2\alpha} \left(1 + \frac{B}{L}\right) .
```

The second part is there because the sites have a size, and the power of 1 is close to the ones that other people measured in two, three and four dimensions: 1.1(3), 0.98(8) and 0.98(9) [26]. But a later work with larger surfaces found 0.56(5) in two [28]. `benchmarks/kpz.py` starts with all the sizes, and takes out the smallest one until the law goes through the points. The error has the noise, and also how much the exponent moves with one size less, and with a power from 0.7 to 1.3, or from 0.56 in two dimensions. With 0.56 the exponent in two dimensions is 0.390, and with 1 it is 0.392.

## Tests

- Formulas: random deposition, the linear equation in one and two dimensions and with bending, the steps of `SingleStep` in equilibrium, and the film without noise.
- Exact results of the exclusion process: velocity, variance and skewness.
- The final roughness of the KPZ equation, which does not depend on the slope.
- The exponents of both classes from a collapse, and the ones of a wetting film.
- The moments of the distributions of Tracy and Widom.
- Images of films with known parameters: the mean of the fits, and their spread against the error that each one gives.
- Images from the continuum equation, and a warning for the ones of `Ballistic`.
- Crystals: random deposition when it is cold, the steps in equilibrium, and the number of islands.
- Random surfaces: the correlation, the roughness between two waves, and the heights.
- Contact: one wave [24], a ball, one spot, and the resistance against the stiffness. Also that the pressures and the gaps obey their conditions.
- Adhesion: the pressure of a wave for any area [29], a ball between its two limits, two flat bodies, and the balance of the forces of a rough surface.
- Rubber: one wave, a cylinder [33], the limit without any loss against `press`, a wave across the speed, and the temperature there and back.
- Images of a microscope: files that the tests write as the format says.
- Leak: flat bodies, scratches along and across the fluid, a chessboard of two gaps, a small roughness [27], and small networks against the inverse of their matrix.
- `Chessboard`: bit by bit against 64 surfaces with whole numbers, and the roughness of small rings against all their shapes.
- The compiled loops, against the same loops in Python.

## References

1. F. Family and T. Vicsek, *Journal of Physics A* **18**, L75 (1985).
2. F. Family, *Journal of Physics A* **19**, L441 (1986).
3. J. M. Kim and J. M. Kosterlitz, *Physical Review Letters* **62**, 2289 (1989).
4. S. F. Edwards and D. R. Wilkinson, *Proceedings of the Royal Society A* **381**, 17 (1982).
5. M. Kardar, G. Parisi and Y.-C. Zhang, *Physical Review Letters* **56**, 889 (1986).
6. C.-H. Lam and F. G. Shin, *Physical Review E* **57**, 6506 (1998).
7. M. Prähofer and H. Spohn, *Physical Review Letters* **84**, 4882 (2000).
8. A. Borodin, P. L. Ferrari, M. Prähofer and T. Sasamoto, *Journal of Statistical Physics* **129**, 1055 (2007).
9. K. Johansson, *Communications in Mathematical Physics* **209**, 437 (2000).
10. F. Bornemann, *Mathematics of Computation* **79**, 871 (2010).
11. R. Lipowsky, *Physical Review B* **32**, 1731 (1985).
12. W. M. Tong and R. S. Williams, *Annual Review of Physical Chemistry* **45**, 401 (1994).
13. D. G. Stearns, D. P. Gaines, D. W. Sweeney and E. M. Gullikson, *Journal of Applied Physics* **84**, 1003 (1998).
14. C. Herring, *Journal of Applied Physics* **21**, 301 (1950).
15. G. Ehrlich and F. G. Hudda, *Journal of Chemical Physics* **44**, 1039 (1966).
16. R. L. Schwoebel and E. J. Shipsey, *Journal of Applied Physics* **37**, 3682 (1966).
17. A. B. Bortz, M. H. Kalos and J. L. Lebowitz, *Journal of Computational Physics* **17**, 10 (1975).
18. J. W. Evans, D. E. Sanders, P. A. Thiel and A. E. DePristo, *Physical Review B* **41**, 5410 (1990).
19. J. A. Venables, G. D. T. Spiller and M. Hanbücken, *Reports on Progress in Physics* **47**, 399 (1984).
20. T. Schreiber and A. Schmitz, *Physical Review Letters* **77**, 635 (1996).
21. L. Moisan, *Journal of Mathematical Imaging and Vision* **39**, 161 (2011).
22. E. G. Birgin, J. M. Martínez and M. Raydan, *SIAM Journal on Optimization* **10**, 1196 (2000).
23. J. R. Barber, *Proceedings of the Royal Society A* **459**, 53 (2003).
24. H. M. Westergaard, *Journal of Applied Mechanics* **6**, A49 (1939).
25. D. Blackman and S. Vigna, *ACM Transactions on Mathematical Software* **47**, 36 (2021).
26. E. Marinari, A. Pagnani and G. Parisi, *Journal of Physics A* **33**, 8181 (2000).
27. B. N. J. Persson, *Journal of Physics: Condensed Matter* **22**, 265004 (2010).
28. A. Pagnani and G. Parisi, *Physical Review E* **92**, 010101 (2015).
29. K. L. Johnson, *International Journal of Solids and Structures* **32**, 423 (1995).
30. M. H. Müser, *Beilstein Journal of Nanotechnology* **5**, 419 (2014).
31. B. N. J. Persson and C. M. Mate, *European Physical Journal B* **97**, 46 (2024).
32. M. L. Williams, R. F. Landel and J. D. Ferry, *Journal of the American Chemical Society* **77**, 3701 (1955).
33. S. C. Hunter, *Journal of Applied Mechanics* **28**, 611 (1961).
34. B. N. J. Persson, *Journal of Chemical Physics* **115**, 3840 (2001).
35. R. Xu and B. N. J. Persson, *Tribology Letters* **73**, 134 (2025).
