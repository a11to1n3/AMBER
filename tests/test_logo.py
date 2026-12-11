"""The logo files: they exist where the docs and the README look for them, they
draw without any other file, the link preview has the size GitHub asks for, and
``docs/make_pattern.py`` draws the pattern from its model.
"""

import importlib.util
import re
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
LOGOS = ROOT / "docs" / "_static" / "logo"
CONF = (ROOT / "docs" / "conf.py").read_text(encoding="utf-8")


def _pattern():
    name = "amber_make_pattern"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "docs" / "make_pattern.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _docs_setting(name):
    found = re.search(rf"^{name} = '([^']+)'", CONF, re.MULTILINE)
    assert found, f"docs/conf.py does not set {name}"
    return ROOT / "docs" / found.group(1)


@pytest.mark.parametrize("name", ["html_logo", "html_favicon"])
def test_the_docs_use_a_file_that_exists(name):
    assert _docs_setting(name).is_file()


def test_the_docs_load_every_style_sheet_they_have():
    listed = re.search(r"^html_css_files = \[(.*)\]", CONF, re.MULTILINE).group(1)
    sheets = sorted(sheet.name for sheet in (ROOT / "docs" / "_static").glob("*.css"))
    assert sorted(re.findall(r"'([^']+)'", listed)) == sheets


def test_the_readme_shows_the_icon_in_its_title():
    title = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()[0]
    # The name is text, for search engines, and the icon no taller than its line.
    # PyPI shows the README too, so the picture has a full address.
    found = re.fullmatch(
        r'# <img src="https://raw\.githubusercontent\.com/a11to1n3/AMBER/main/([^"]+)"'
        r' height="(\d+)" align="top" alt="[^"]+"> AMBER ABM',
        title,
    )
    assert found and (ROOT / found.group(1)).is_file()
    assert int(found.group(2)) <= 40


@pytest.mark.parametrize("path", sorted(LOGOS.glob("*.svg")), ids=lambda p: p.name)
def test_a_drawing_needs_no_font_and_no_other_file(path):
    root = ET.parse(path).getroot()
    names = {element.tag.rsplit("}", 1)[-1] for element in root.iter()}
    assert not names & {"text", "image", "use", "style", "script"}
    ids = {element.get("id") for element in root.iter() if element.get("id")}
    references = re.findall(r"url\(([^)]*)\)", path.read_text(encoding="utf-8"))
    assert {reference.lstrip("#") for reference in references} <= ids
    assert root.get("viewBox") and root.get("width") and root.get("height")


def test_the_logo_folder_explains_every_file():
    guide = (LOGOS / "README.md").read_text(encoding="utf-8")
    for path in LOGOS.iterdir():
        assert path.name == "README.md" or f"`{path.name}`" in guide, path.name


@pytest.mark.parametrize("path", sorted(LOGOS.glob("*.svg")), ids=lambda p: p.name)
def test_a_drawing_uses_only_the_colours_the_guide_names(path):
    colours = set(re.findall(r"#[0-9A-Fa-f]{6}", path.read_text(encoding="utf-8")))
    guide = (LOGOS / "README.md").read_text(encoding="utf-8")
    assert colours and colours <= set(re.findall(r"#[0-9A-Fa-f]{6}", guide))


def test_the_browser_tab_icon_has_the_usual_sizes():
    data = (LOGOS / "favicon.ico").read_bytes()
    reserved, kind, count = struct.unpack("<HHH", data[:6])
    assert (reserved, kind) == (0, 1)
    assert {data[6 + 16 * i] for i in range(count)} == {16, 32, 48}


def test_the_link_preview_fits_githubs_limits():
    data = (LOGOS / "social-preview.png").read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    # GitHub asks for 1280 x 640 pixels and less than 1 MB.
    assert struct.unpack(">II", data[16:24]) == (1280, 640)
    assert len(data) < 1_000_000


# The runs in the pattern and in the link preview.
RUNS = pytest.mark.parametrize("n, steps, seed", [(7, 17, 281), (5, 21, 443)])


@RUNS
def test_every_drop_turns_to_the_average_direction_around_it(n, steps, seed):
    directions = _pattern().headings(n, steps, seed)
    assert directions.shape == (steps + 1, n)
    for before, after in zip(directions, directions[1:]):
        for i in range(n):
            around = before[[i - 1, i, (i + 1) % n]]
            average = np.arctan2(np.sin(around).sum(), np.cos(around).sum())
            assert np.cos(after[i] - average) == pytest.approx(1)


@RUNS
def test_the_drops_start_out_mixed_and_end_up_pointing_right(n, steps, seed):
    directions = _pattern().headings(n, steps, seed)
    agreement = abs(np.exp(1j * directions).mean(axis=1))
    assert agreement[0] < 0.25 and agreement[-1] > 0.999
    assert (np.cos(directions[-1]) > 0.98).all()


@pytest.mark.parametrize(
    "heading, tip", [(0, (172, 50)), (90, (100, -22)), (180, (28, 50)), (-90, (100, 122))]
)
def test_a_drop_points_where_its_agent_is_heading(heading, tip):
    start = _pattern().drop(100, 50, np.radians(heading), 1)[1:].split("C")[0]
    assert tuple(map(float, start.split())) == pytest.approx(tip)


def test_the_picture_of_the_pattern_comes_from_the_script():
    number = re.compile(r"(?<![#\w.])-?\d+(?:\.\d+)?")
    drawn = _pattern().pattern()
    stored = (LOGOS / "amber-pattern.svg").read_text(encoding="utf-8")
    # Other processors may round the last digit of a coordinate differently.
    assert number.sub("0", drawn) == number.sub("0", stored)
    assert list(map(float, number.findall(drawn))) == pytest.approx(
        list(map(float, number.findall(stored))), abs=0.11
    )
