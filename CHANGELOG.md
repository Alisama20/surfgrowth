# Changelog

The format is the one of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow [Semantic Versioning](https://semver.org/).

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

[0.1.0]: https://github.com/Alisama20/surfgrowth/releases/tag/v0.1.0
