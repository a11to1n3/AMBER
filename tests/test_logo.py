"""The logo files: they exist where the docs and the README look for them, they
draw without any other file, and the link preview has the size GitHub asks for.
"""

import re
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LOGOS = ROOT / "docs" / "_static" / "logo"
CONF = (ROOT / "docs" / "conf.py").read_text(encoding="utf-8")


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


def test_the_readme_shows_the_mark_beside_its_title():
    title = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()[0]
    # The title stays text, for search engines and for PyPI.
    assert title.startswith("# AMBER ABM ")
    # PyPI shows the README too, so the picture has a full address.
    source = re.search(
        r'<img src="https://raw\.githubusercontent\.com/a11to1n3/AMBER/main/([^"]+)"',
        title,
    )
    assert (ROOT / source.group(1)).is_file()
    assert re.search(r'alt="[^"]+"', title)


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
