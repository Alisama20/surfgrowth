"""Films: images, fits and predictions."""

import numpy as np
import pytest

from surfgrowth import Ballistic, Continuum, Film, Scan, fit_film, grow

FILM = Film(0.6, {2: 0.15, 4: 0.4})


def test_the_surface_of_a_film_has_its_roughness():
    surfaces = [FILM.surface(40, (256, 256), 0.5, seed=i) for i in range(20)]
    squares = [surface.roughness**2 for surface in surfaces]
    error = np.std(squares, ddof=1) / np.sqrt(20)
    assert np.mean(squares) == pytest.approx(FILM.roughness(40, 128, 0.5) ** 2, abs=4 * error)


def test_the_spectrum_of_a_film_without_smoothing_is_the_one_of_random_deposition():
    film = Film(2.0, {4: 0.0})
    assert film.spectrum([0.1, 1, 10], 7) == pytest.approx(14)


def test_the_spectrum_of_an_image_is_the_one_of_the_film():
    scans = [FILM.surface(20, (256, 256), 2.0, seed=i) for i in range(20)]
    wave = scans[0].spectrum()[0]
    mean = np.mean([scan.spectrum()[1] for scan in scans], axis=0)
    use = wave > 0.3  # with less waves in the ring, the statistical error is larger
    assert mean[use] == pytest.approx(FILM.spectrum(wave[use], 20), rel=0.1)


def test_level_removes_the_tilt_and_the_jumps_between_lines():
    scan = FILM.surface(20, (64, 80), 1, seed=1)
    y, x = np.mgrid[:64, :80]
    tilted = Scan(scan.heights + 0.3 * x - 0.2 * y + 5, 1, 20)
    assert tilted.level().heights == pytest.approx(scan.level().heights)
    curved = Scan(scan.heights + 0.01 * x * y - 0.02 * y**2, 1, 20)
    assert curved.level(2).heights == pytest.approx(scan.level(2).heights)
    jumps = Scan(scan.heights + np.random.default_rng(1).normal(size=(64, 1)) * 9, 1, 20)
    assert jumps.level(lines=True).heights == pytest.approx(scan.level(lines=True).heights)
    assert abs(scan.skewness) < 0.5


def test_a_fit_finds_the_film_with_its_errors():
    fits = []
    for run in range(12):
        noise = np.random.default_rng(run)
        scans = []
        for thickness in (5, 40):
            # A piece of a larger surface, with the tilt and the noise of a microscope.
            whole = FILM.surface(thickness, (400, 400), 1, seed=100 * run + thickness).heights
            tilt = 0.02 * np.arange(200)
            image = whole[:200, :200] + tilt + 0.05 * noise.normal(size=(200, 200))
            scans.append(Scan(image, 1, thickness))
        fits.append(fit_film(scans))
    volumes = np.array([fit.film.volume for fit in fits])
    assert volumes.mean() == pytest.approx(0.6, abs=4 * volumes.std(ddof=1) / np.sqrt(12))
    assert np.max([fit.misfit for fit in fits]) < 3

    exact = FILM.roughness(400, 200, 1)
    values, errors = np.transpose([fit.roughness(400, 200, 1) for fit in fits])
    assert values.mean() == pytest.approx(exact, rel=0.03)
    assert np.median(errors) == pytest.approx(values.std(ddof=1), rel=0.7)


def test_a_fit_agrees_with_the_solution_of_the_equation():
    surface = grow(
        Continuum(tension=0.15, bending=0.4, noise=0.3), (96, 96), [4, 30], 6, seed=2, profiles=True
    )
    # The images are periodic and small, so each one is a tile of a larger one.
    scans = [
        Scan(image, 1, time)
        for time, images in zip(surface.times, surface.profiles, strict=True)
        for image in images
    ]
    found = fit_film(scans, shortest=8)
    assert found.film.volume == pytest.approx(2 * 0.3, rel=0.15)
    value, error = found.roughness(30, 96, 1)
    assert value == pytest.approx(surface.width[1], abs=0.05 + 3 * error)


def test_the_substrate_disappears_under_the_film():
    wave = np.geomspace(1e-3, 3, 100)
    rough = Film(0.6, {4: 0.4}, (wave, 40 / (1 + (6 * wave) ** 2) ** 2))
    scans = [rough.surface(d, (256, 256), 1, seed=d) for d in (0, 3, 30)]
    found = fit_film(scans, [4])
    assert found.film.volume == pytest.approx(0.6, rel=0.2)
    # The spread between substrates is 7%, and it disappears under the film.
    for thickness, error in ((0, 0.2), (3, 0.1), (300, 0.06)):
        exact = rough.roughness(thickness, 256, 1)
        assert found.film.roughness(thickness, 256, 1) == pytest.approx(exact, rel=error)


def test_there_is_a_warning_if_the_growth_is_not_linear():
    surface = grow(Ballistic(), (512, 512), [10, 30, 100], runs=1, seed=1, profiles=True)
    images = zip(surface.times, surface.profiles, strict=True)
    with pytest.warns(UserWarning, match="do not follow a linear film"):
        found = fit_film([Scan(image[0], 1, time) for time, image in images])
    assert max(found.misfit) > 3


def test_the_thickness_for_a_roughness():
    fit = fit_film([FILM.surface(d, (256, 256), 1, seed=d) for d in (5, 40)])
    middle, low, high = fit.thickness(0.7, 256, 1)
    assert low < middle < high
    assert fit.film.roughness(middle, 256, 1) == pytest.approx(0.7)
    assert fit.thickness(50, 256, 1) == (np.inf, np.inf, np.inf)


def test_a_rough_substrate_can_be_too_much():
    wave = np.geomspace(1e-3, 3, 50)
    rough = Film(0.6, {4: 0.4}, (wave, np.full(50, 400.0)))
    fit = fit_film([rough.surface(d, (128, 128), 1, seed=d) for d in (0, 3, 30)], [4])
    assert fit.thickness(0.01, 128, 1) == (0, 0, 0)


def test_wrong_images_and_films():
    image = np.zeros((32, 32))
    with pytest.raises(ValueError, match="16 x 16"):
        Scan(np.zeros(100), 1, 1)
    with pytest.raises(ValueError, match="finite"):
        Scan(image * np.nan, 1, 1)
    with pytest.raises(ValueError, match="must be positive"):
        Scan(image, 0, 1)
    with pytest.raises(ValueError, match="cannot be negative"):
        Film(-1, {4: 1})
    with pytest.raises(ValueError, match="smaller than the image"):
        FILM.roughness(1, 1, 2)
    with pytest.raises(ValueError, match="one image of the film"):
        fit_film([Scan(image, 1, 0)])
    with pytest.raises(ValueError, match="powers"):
        fit_film([Scan(image, 1, 1)], [])
    with pytest.raises(ValueError, match="too few waves"):
        fit_film([Scan(image, 1, 1)], shortest=25, longest=30)
