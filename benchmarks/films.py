"""Try `fit_film` with images of real films, of three processes and six thicknesses each.

The images of PdTe2 are of K. Yoshimura and B. Assaf, https://doi.org/10.5281/zenodo.17970187.
It downloads them (16 MB) to a folder::

    python benchmarks/films.py folder

The ones of two polymers are of A. TS Ireddy and F. D. E. Ghorabe,
https://doi.org/10.5281/zenodo.10649355. They are in a ``.rar`` file, so extract it first::

    python benchmarks/films.py folder ITMO_PHA-AFM-SCAN-Data

It takes one film out, fits the others and predicts it, also with the power law of `fit_power` and
with the roughness of the film with the closest thickness.
"""

import sys
import urllib.request
import warnings
from pathlib import Path

import numpy as np

from surfgrowth import fit_film, fit_power, read_scan

TELLURIDE = {17: "C240918A", 26: "C241125A", 30: "C240806B", 36: "C240808B", 40: "C240808A",
             50: "C240806A"}  # fmt: skip
POLYMERS = {
    "P3HB": ("Set.1_P3HB.(Homopolymer)", [7.0, 11.7, 17.0, 21.3, 23.3, 29.3]),
    "P3HBV": ("Set.2_P3HB-co-P3HV.(Heteropolymer)", [3.0, 8.7, 13.0, 18.7, 21.0, 27.3]),
}


def telluride(folder):
    """Return the images of PdTe2, in nanometres."""
    scans = {}
    for thickness, name in TELLURIDE.items():
        path = Path(folder, f"{thickness}nm_{name}_Surface.gwy")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            address = f"https://zenodo.org/api/records/17970187/files/{path.name}/content"
            urllib.request.urlretrieve(address, path)
        scans[thickness] = [read_scan(path, thickness, channel="HeightTrace").level()]
    return scans


def polymer(folder, name, size=30):
    """Return the images of a polymer, in micrometres."""
    where, thicknesses = POLYMERS[name]
    paths = Path(folder, where, f"Size_{size}um", "TXT")
    scans = {}
    for number, thickness in enumerate(thicknesses, 1):
        files = sorted(paths.glob(f"{name}_Thickness.{number}_*.txt"))
        scans[thickness] = [read_scan(path, thickness, unit=1e-6).level() for path in files]
    return scans


def test(name, scans, scale):
    """Predict each film with the others. Return the warnings and the errors."""
    rough = {d: np.sqrt(np.mean([s.roughness**2 for s in some])) for d, some in scans.items()}
    print(f"{name}: roughness", ", ".join(f"{d:g}: {scale * r:.3g}" for d, r in rough.items()))
    rows = []
    for out in scans:
        rest = [scan for d, some in scans.items() if d != out for scan in some]
        shape, pixel = scans[out][0].heights.shape, scans[out][0].pixel
        with warnings.catch_warnings(record=True) as told:
            warnings.simplefilter("always")
            # The tip does not see the short waves.
            found = fit_film(rest, shortest=8 * pixel, samples=2)
        film = np.hypot(found.film.roughness(out, shape[0] * pixel, pixel), found.noise)
        others = [d for d in scans if d != out]
        law = fit_power(others, [rough[d] for d in others])(out)
        near = rough[min(others, key=lambda d: abs(d - out))]
        rows.append([len(told) > 0, *(value / rough[out] for value in (film, law, near))])
        print(f"  {out:5g}: misfit up to {max(found.misfit):4.1f}{' *' if told else '  '}  "
              "fit / real {1:.2f}, power law {2:.2f}, closest film {3:.2f}".format(*rows[-1]),
              flush=True)  # fmt: skip
    logs = np.abs(np.log(np.array(rows, dtype=float)[:, 1:]))
    error = 100 * (np.exp(np.median(logs, axis=0)) - 1)
    print(f"  warnings: {sum(row[0] for row in rows)} of {len(rows)}. Typical error: fit "
          "{:.0f} %, power law {:.0f} %, closest film {:.0f} %".format(*error))  # fmt: skip


def main(folder, polymers=None):
    test("PdTe2 (nm)", telluride(folder), 1)
    for name in POLYMERS if polymers else ():
        test(f"{name} (thickness in um, roughness in nm)", polymer(polymers, name), 1000)


if __name__ == "__main__":
    main(*sys.argv[1:])
