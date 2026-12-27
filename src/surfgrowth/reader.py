"""Read the images of an atomic force microscope."""

from __future__ import annotations

import struct
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from surfgrowth.film import Scan

__all__ = ["read_scan"]

SIZES = {"b": 1, "c": 1, "i": 4, "q": 8, "d": 8}
KINDS = {"D": "<f8", "I": "<i4", "Q": "<i8", "C": "u1"}


def read_scan(
    path: str | PathLike[str],
    thickness: float,
    *,
    channel: str | None = None,
    unit: float = 1e-9,
) -> Scan:
    """Read an image of the heights of a film.

    It reads the files of Gwyddion, ``.gwy``, and its text with a header, ``.txt``. Gwyddion is free
    and it opens the files of almost all the microscopes, so it can also change them to these two.

    Parameters
    ----------
    path
        File.
    thickness
        Thickness of the film, in the unit of below.
    channel
        Title of the image, if the file has more than one. Without it, it is the first one with
        heights.
    unit
        Unit of all the lengths of the answer, in metres. By default, a nanometre.

    Returns
    -------
    The image. Use `Scan.level` to take the tilt away.
    """
    path = Path(path)
    content = path.read_bytes()
    if content[:4] == b"GWYP":
        images = _images(content)
    elif content[:1] == b"#":
        images = {"": _text(content.decode("utf8", "replace"))}
    else:
        raise ValueError(f"{path.name} is not a file of Gwyddion")
    if channel is None:
        channel = next((name for name, image in images.items() if image[2] == "m"), None)
        if channel is None:
            raise ValueError(f"{path.name} does not have heights in metres")
    if channel not in images:
        raise ValueError(f"{path.name} has these images: {', '.join(sorted(images))}")
    heights, (high, wide), _ = images[channel]
    pixels = high / heights.shape[0], wide / heights.shape[1]
    if not np.isclose(*pixels, rtol=1e-3, atol=0):
        raise ValueError("the pixels must be squares")
    return Scan(heights / unit, pixels[1] / unit, thickness)


Image = tuple[np.ndarray[Any, np.dtype[np.float64]], tuple[float, float], str]


def _images(content: bytes) -> dict[str, Image]:
    """Return the images of a file of Gwyddion, by title."""
    (_, whole), _ = _value(content, 4, "o")
    images = {}
    for key, value in whole.items():
        if key.endswith("/data") and isinstance(value, tuple) and value[0] == "GwyDataField":
            image = value[1]
            unit = image.get("si_unit_z", ("", {}))[1].get("unitstr", "")
            heights = np.array(image["data"], dtype=float).reshape(image["yres"], image["xres"])
            title = whole.get(key + "/title", key)
            images[title] = heights, (image["yreal"], image["xreal"]), unit
    return images


def _value(content: bytes, at: int, kind: str) -> tuple[Any, int]:
    """Return a value of a file of Gwyddion, and the place where it ends."""
    if kind in SIZES:
        end = at + SIZES[kind]
        return struct.unpack(f"<{'?' if kind == 'b' else kind}", content[at:end])[0], end
    if kind == "s":
        end = content.index(b"\0", at)
        return content[at:end].decode("utf8", "replace"), end + 1
    if kind == "o":  # an object: its name, its size, and its parts with their names
        stop = content.index(b"\0", at)
        end = stop + 5 + int.from_bytes(content[stop + 1 : stop + 5], "little")
        name, at, parts = content[at:stop].decode("utf8", "replace"), stop + 5, {}
        while at < end:
            stop = content.index(b"\0", at)
            key, inner = content[at:stop].decode("utf8", "replace"), chr(content[stop + 1])
            parts[key], at = _value(content, stop + 2, inner)
        return (name, parts), end
    count, at = int.from_bytes(content[at : at + 4], "little"), at + 4
    if kind in KINDS:
        values = np.frombuffer(content, KINDS[kind], count, at)
        return values, at + values.nbytes
    if kind not in "SO":
        raise ValueError(f"the file has a part of an unknown kind, {kind!r}")
    many = []
    for _ in range(count):
        one, at = _value(content, at, kind.lower())
        many.append(one)
    return many, at


def _text(content: str) -> Image:
    """Return the image of a text of Gwyddion."""
    lines = content.splitlines()
    head = [line[1:].partition(":") for line in lines if line.startswith("#")]
    words = {name.strip().lower(): value.split() for name, _, value in head}
    prefix = {"m": 1.0, "mm": 1e-3, "µm": 1e-6, "um": 1e-6, "nm": 1e-9, "Å": 1e-10, "pm": 1e-12}
    if not {"width", "height"} <= set(words):
        raise ValueError("the text needs the width and the height of the image")
    sizes = [float(words[name][0]) * prefix[words[name][1]] for name in ("height", "width")]
    heights = np.array([line.split() for line in lines if line and line[0] != "#"], dtype=float)
    unit = " ".join(words.get("value units", ["m"]))
    if unit in prefix:
        heights, unit = heights * prefix[unit], "m"
    return heights, (sizes[0], sizes[1]), unit
