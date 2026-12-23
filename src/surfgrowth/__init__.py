"""Surfaces that grow with noise: models, roughness, exponents and scaling."""

from surfgrowth.exact import Exponents, edwards_wilkinson_width, exponents, tracy_widom
from surfgrowth.film import Film, FilmFit, Scan, fit_film
from surfgrowth.growth import Growth, grow, log_times
from surfgrowth.models import (
    Ballistic,
    Continuum,
    Model,
    RandomDeposition,
    Relaxation,
    Restricted,
    SingleStep,
    Wall,
)
from surfgrowth.scaling import Collapse, PowerLaw, collapse, fit_power, local_exponent

__version__ = "0.2.0"

__all__ = [
    "Ballistic",
    "Collapse",
    "Continuum",
    "Exponents",
    "Film",
    "FilmFit",
    "Growth",
    "Model",
    "PowerLaw",
    "RandomDeposition",
    "Relaxation",
    "Restricted",
    "Scan",
    "SingleStep",
    "Wall",
    "collapse",
    "edwards_wilkinson_width",
    "exponents",
    "fit_film",
    "fit_power",
    "grow",
    "local_exponent",
    "log_times",
    "tracy_widom",
]
