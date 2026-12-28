# Changelog

The format is the one of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- A notebook that opens in Colab, with nothing to install (#22).

## [0.6.0] - 2026-12-27

### Added

- `slide`: the friction of a rubber on a rough surface, and `Rubber`, its measured moduli at any speed and temperature (#20).
- `read_scan` for the images of Gwyddion, in its own format and as text (#9).
- Comparisons of the friction with the exact solution of a cylinder, with a theory and with a measurement.
- A test of `fit_film` with 18 real films of three processes. None of them grows as the linear theory says, and the warning came in all (#9).
- An example with a normal tyre and a racing one on a wet road.

## [0.5.0] - 2026-12-26

### Added

- Adhesion: `press(..., energy=, reach=)` for surfaces that stick, and `pull`, the force and the work to separate them (#18).
- `capillary`: the attraction by the water of the air, for any humidity.
- Comparisons with the measured energy that joins silicon wafers, with the theory of another group, and with exact results for a wave and a ball.
- An example with two wafers that stick without glue, or do not.

## [0.4.0] - 2026-12-26

### Added

- `Contact.leak`: how much fluid goes through a seal, and `Contact.channels`, a map with its way (#15).
- `Chessboard`: a model of the class of KPZ that grows 64 surfaces in each number of the computer (#16).
- `exponents("KPZ", d)` for three and four dimensions.
- `grow(..., details=False)` only measures the roughness, with less time and memory.
- Comparisons with the seals of another group, and with the exponents of KPZ in two to five dimensions.

## [0.3.0] - 2026-12-26

### Added

- `Crystal`: kinetic Monte Carlo of atoms that land and jump at a real temperature, and `islands`, the size of each island (#11).
- `random_surfaces`: Monte Carlo surfaces with any spectrum and any distribution of heights. `self_affine` is the usual spectrum, and `twins` takes both from an image (#12).
- `press`: where two rough solids touch, for elastic materials and for metals that flow, with the gap and the resistance to the current and to the heat (#13).
- Comparisons with measured films of copper and with the contact simulations of another group.

### Changed

- The README cites the theory and the open dataset of the tests. The dataset is in `CITATION.cff` too.

## [0.2.0] - 2026-12-23

### Added

- `fit_film`: the parameters of a film from images at several thicknesses, with their errors, and the roughness at any other thickness. There is a warning if the growth is not linear (#7).
- `Scan` for an image: level, roughness, skewness and power spectral density.
- `Film`: spectrum and roughness of a linear film, the thickness where it gets to a limit, and random surfaces with its statistics.
- A test of the predictions with films from another group.

## [0.1.0] - 2026-12-23

First version as a package. The original coursework is in the tag [`coursework`](https://github.com/Alisama20/surfgrowth/tree/coursework).

### Added

- `grow`: many surfaces of any model in parallel, with their roughness, structure factor and statistics (#5).
- Models: `RandomDeposition`, `Relaxation`, `Ballistic`, `Restricted`, `SingleStep` and `Continuum`, in any dimension.
- `fit_power`, `local_exponent` and `collapse` for the exponents.
- `edwards_wilkinson_width`, `tracy_widom` and `exponents`, to compare with.
- Tests, types, examples and an explanation of the method.

### Fixed

- The exponents of the wetting film came from a formula with random numbers added. They now come from a simulation, and the formula is only right up to p = 2 (#1).
- Random deposition is not in the class of KPZ (#2).
- With equal heights, a particle rolled to the left more often than to the right (#3).
- The collapse divided by a roughness that was still growing in the large sizes (#4).

[0.2.0]: https://github.com/Alisama20/surfgrowth/releases/tag/v0.2.0
[0.1.0]: https://github.com/Alisama20/surfgrowth/releases/tag/v0.1.0
