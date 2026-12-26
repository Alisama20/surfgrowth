"""Distance between the islands of a copper film, against measurements at three temperatures.

I. Furman, O. Biham, J.-K. Zuo, A. K. Swan and J. F. Wendelken, *Epitaxial growth of Cu on
Cu(001): experiments and simulations*, https://arxiv.org/abs/cond-mat/0101453. They measured 0.3
layers of copper with an electron beam, and the points are the ones of their figure. The only
parameter of the simulation is the energy that an atom needs to jump.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from surfgrowth import Crystal, grow, islands

# Seconds that a layer takes, and distance between the islands in angstroms.
MEASURED = {
    213: [
        (148, 37.7), (175, 37.1), (438, 42.0), (552, 42.1), (833, 46.6), (1244, 50.3),
        (1601, 49.0), (1870, 53.5), (2000, 51.8), (3367, 59.2), (4569, 58.9), (5334, 66.6),
        (6778, 66.5), (7665, 77.3), (9088, 76.7), (15121, 98.5), (23033, 116.6),
    ],
    223: [
        (97, 37.4), (130, 38.8), (174, 40.0), (265, 42.9), (387, 45.3), (424, 47.9),
        (433, 48.0), (472, 47.1), (666, 52.2), (666, 55.1), (785, 57.1), (906, 55.3),
        (933, 57.3), (964, 59.4), (1191, 62.9), (1424, 64.7), (1853, 66.1), (2050, 67.9),
        (2581, 72.6), (3629, 74.5),
    ],
    263: [
        (121, 75.9), (177, 82.2), (248, 91.4), (344, 99.1), (472, 104.0), (781, 120.5),
        (1027, 129.3), (1324, 143.3), (1801, 149.8), (1916, 160.1), (2029, 160.1), (2130, 164.8),
        (3011, 177.4),
    ],
}  # fmt: skip
LATTICE = 2.556
SIZE = 256


def distance(temperature: float, seconds: float, hop: float) -> float:
    """Return the distance between the islands of a film, if they do not break."""
    model = Crystal(temperature, 1 / seconds, hop)
    films = grow(model, (SIZE, SIZE), [0.3], runs=2, seed=0).heights
    return LATTICE * SIZE / np.sqrt(np.mean([len(islands(film)) for film in films]))


def main() -> None:
    points = [(t, s, d) for t, some in MEASURED.items() for s, d in some]
    logs = {}
    for hop in (0.40, 0.42, 0.44):
        with ThreadPoolExecutor(4) as pool:
            found = pool.map(lambda point, hop=hop: distance(*point[:2], hop), points)
        logs[hop] = np.log([f / d for f, (_, _, d) in zip(found, points, strict=True)])
        print(f"{hop:.2f} eV: typical error {100 * np.sqrt((logs[hop] ** 2).mean()):.0f} %")
    best = min(logs, key=lambda hop: (logs[hop] ** 2).mean())
    for temperature in MEASURED:
        here = np.array([t == temperature for t, _, _ in points])
        print(f"{temperature} K, {here.sum()} films: simulation / measured "
              f"{np.exp(logs[best][here].mean()):.2f}, and between films it changes "
              f"{100 * logs[best][here].std():.0f} %")  # fmt: skip
    assert np.sqrt((logs[best] ** 2).mean()) < 0.15


if __name__ == "__main__":
    main()
