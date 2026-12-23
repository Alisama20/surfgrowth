"""Test the predictions of `fit_film` with films that another group simulated.

A. F. C. Licha, I. S. S. Carrasco and F. D. A. Aarao Reis published the heights of films that grow
by sputtering, with atoms that move on the surface. Download ``height.zip`` (534 MB) from
https://doi.org/10.5281/zenodo.22969229 and run::

    python benchmarks/sputtering.py height.zip [cases]

The fit sees the films with 10, 30 and 100 layers, and predicts the ones with 300 and 1000.
"""

import collections
import random
import re
import sys
import warnings
import zipfile

import numpy as np

from surfgrowth import Scan, fit_film, fit_power

LAYERS = (10, 30, 100, 300, 1000)
NAME = re.compile(r"_G(\d+)_E([\d.]+)_R1_N1024_.*_S1_T(\d+)")


def main(path, count=40):
    archive = zipfile.ZipFile(path)
    films = collections.defaultdict(dict)
    for name in archive.namelist():
        if found := NAME.search(name):
            case = int(found[1]), float(found[2])
            films[case][int(found[3]) // 1024**2] = name
    cases = [case for case in sorted(films) if set(LAYERS) <= set(films[case])]
    random.seed(1)
    cases = sorted(random.sample(cases, min(count, len(cases))))
    warnings.simplefilter("ignore")
    print("     G      E  misfit   film / real: 300  1000   power law / real: 300  1000")
    for case in cases:
        scans = []
        for layers in LAYERS:
            text = archive.read(films[case][layers]).replace(b",", b" ").split()
            heights = np.array(text, dtype=float).reshape(1024, 1024)
            scans.append(Scan(heights, 1, heights.mean()).level())
        found = fit_film(scans[:3])
        law = fit_power([s.thickness for s in scans[:3]], [s.roughness for s in scans[:3]])
        ratios = [
            np.hypot(found.film.roughness(s.thickness, 1024, 1), found.noise) / s.roughness
            for s in scans[3:]
        ]
        ratios += [law(s.thickness) / s.roughness for s in scans[3:]]
        numbers = "{:18.2f}{:6.2f}{:24.2f}{:6.2f}".format(*ratios)
        print(f"{case[0]:6d} {case[1]:6.3f} {max(found.misfit):7.1f}{numbers}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))
