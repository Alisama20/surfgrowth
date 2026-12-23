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

## Tests

- Formulas: random deposition, the linear equation in one and two dimensions and with bending, the steps of `SingleStep` in equilibrium, and the film without noise.
- Exact results of the exclusion process: velocity, variance and skewness.
- The final roughness of the KPZ equation, which does not depend on the slope.
- The exponents of both classes from a collapse, and the ones of a wetting film.
- The moments of the distributions of Tracy and Widom.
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
