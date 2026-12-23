# Changelog

The format is the one of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- The README starts with the films, and cites the theory and the open dataset of the tests. The dataset is in `CITATION.cff` too.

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
