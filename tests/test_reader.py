import struct

import numpy as np
import pytest

from surfgrowth import read_scan


def text(value):
    return value.encode() + b"\0"


def part(name, kind, content):
    return text(name) + kind.encode() + content


def thing(name, *parts):
    inner = b"".join(parts)
    return text(name) + struct.pack("<I", len(inner)) + inner


def image(heights, wide, unit="m"):
    """Return an image as the format of Gwyddion says."""
    rows, columns = heights.shape
    return thing(
        "GwyDataField",
        part("xres", "i", struct.pack("<i", columns)),
        part("yres", "i", struct.pack("<i", rows)),
        part("xreal", "d", struct.pack("<d", wide)),
        part("yreal", "d", struct.pack("<d", wide * rows / columns)),
        part("si_unit_z", "o", thing("GwySIUnit", part("unitstr", "s", text(unit)))),
        part("data", "D", struct.pack("<I", heights.size) + heights.astype("<f8").tobytes()),
    )


@pytest.fixture
def heights():
    return np.random.default_rng(0).normal(size=(16, 32)) * 1e-9


def write(path, *parts):
    path.write_bytes(b"GWYP" + thing("GwyContainer", *parts))
    return path


@pytest.fixture
def file(tmp_path, heights):
    return write(
        tmp_path / "film.gwy",
        part("/0/data", "o", image(heights * 1e9, 1e-6, "V")),
        part("/0/data/title", "s", text("Phase")),
        part("/0/data/visible", "b", b"\1"),
        part("/1/data", "o", image(heights, 1e-6)),
        part("/1/data/title", "s", text("Height")),
        part("/2/data", "o", image(-heights, 1e-6)),
        part("/names", "S", struct.pack("<I", 2) + text("one") + text("two")),
        part("/numbers", "I", struct.pack("<I2i", 2, 3, 4)),
        part("/long", "q", struct.pack("<q", 5)),
    )


def test_first_image_with_heights(file, heights):
    scan = read_scan(file, 20)
    np.testing.assert_allclose(scan.heights, heights * 1e9)
    assert scan.pixel == pytest.approx(1000 / 32)
    assert scan.thickness == 20


def test_channel_and_unit(file, heights):
    scan = read_scan(str(file), 0.02, channel="/2/data", unit=1e-6)
    np.testing.assert_allclose(scan.heights, -heights * 1e6)
    assert scan.pixel == pytest.approx(1 / 32)


def test_wrong_channel(file):
    with pytest.raises(ValueError, match="Height, Phase"):
        read_scan(file, 20, channel="Friction")


def test_without_heights(tmp_path, heights):
    path = write(tmp_path / "phase.gwy", part("/0/data", "o", image(heights, 1e-6, "deg")))
    with pytest.raises(ValueError, match="heights in metres"):
        read_scan(path, 20)


def test_unknown_part(tmp_path):
    with pytest.raises(ValueError, match="unknown kind"):
        read_scan(write(tmp_path / "new.gwy", part("/0", "Z", b"\0\0\0\0")), 20)


def test_text(tmp_path, heights):
    lines = "\n".join("\t".join(f"{x:.12e}" for x in row) for row in heights * 1e9)
    path = tmp_path / "film.txt"
    head = "# Channel: Height\n# Width: 2.00 µm\n# Height: 1000 nm\n# Value units: nm\n"
    path.write_text(head + lines, encoding="utf8")
    scan = read_scan(path, 5)
    np.testing.assert_allclose(scan.heights, heights * 1e9)
    assert scan.pixel == pytest.approx(2000 / 32)


def test_text_without_size(tmp_path):
    path = tmp_path / "film.txt"
    path.write_text("# Channel: Height\n1 2\n3 4\n")
    with pytest.raises(ValueError, match="width"):
        read_scan(path, 5)


def test_pixels_that_are_not_squares(tmp_path):
    path = tmp_path / "film.txt"
    path.write_text("# Width: 1 nm\n# Height: 3 nm\n" + "1 2 3 4\n" * 4)
    with pytest.raises(ValueError, match="squares"):
        read_scan(path, 5)


def test_other_file(tmp_path):
    path = tmp_path / "film.png"
    path.write_bytes(b"\x89PNG")
    with pytest.raises(ValueError, match="Gwyddion"):
        read_scan(path, 5)
