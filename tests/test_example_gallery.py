"""The example gallery: its page, its pictures and the script that draws them.

``docs/make_gallery.py`` lists the pictures in ``PICTURES``. These tests
check that the list, the files in ``docs/examples/images`` and the examples
page agree, that the README and the docs home page show pictures that exist,
and that the script can draw every picture from the examples.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
IMAGES = ROOT / "docs" / "examples" / "images"
PAGE = (ROOT / "docs" / "examples" / "index.rst").read_text(encoding="utf-8")
DOCS_HOME = (ROOT / "docs" / "index.rst").read_text(encoding="utf-8")
README = (ROOT / "README.md").read_text(encoding="utf-8")

# The pre-commit hook ``check-added-large-files`` refuses files over 1024 KB.
LARGEST_PICTURE = 1024 * 1024


def _script():
    name = "amber_make_gallery"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "docs" / "make_gallery.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _words(text: str) -> str:
    return " ".join(text.split())


def test_the_pictures_listed_in_the_script_are_the_files_in_the_folder():
    listed = {picture.file for picture in _script().PICTURES}
    assert listed == {path.name for path in IMAGES.iterdir()}
    for name in listed:
        assert 0 < (IMAGES / name).stat().st_size < LARGEST_PICTURE, name


def test_every_picture_is_made_from_examples_that_exist():
    for picture in _script().PICTURES:
        assert picture.sources, picture.name
        for source in picture.sources:
            assert (EXAMPLES / source).is_file(), (picture.name, source)


def test_the_page_shows_every_picture_with_its_caption():
    page, home = _words(PAGE), _words(DOCS_HOME)
    for picture in _script().PICTURES:
        if picture.name == "models":
            assert f"examples/images/{picture.file}" in home
            assert picture.caption in home
            continue
        # Once in the grid at the top and once in the model's own section.
        assert PAGE.count(f"images/{picture.file}") == 2, picture.name
        assert picture.caption in page, picture.name
        for source in picture.sources:
            assert f"examples/{source}" in page, (picture.name, source)


def test_every_picture_on_the_page_has_a_text_for_screen_readers():
    shown = re.findall(r"\.\. (?:image|figure):: (\S+)\n((?:[ ]+:\w+:.*\n)*)", PAGE)
    assert len(shown) == 2 * (len(_script().PICTURES) - 1)
    for path, options in shown:
        assert (ROOT / "docs" / "examples" / path).is_file(), path
        assert re.search(r":alt: \S", options), path


def test_the_page_lists_every_example_and_only_files_that_exist():
    on_disk = {path.name for path in EXAMPLES.iterdir() if path.suffix in {".py", ".ipynb"}}
    on_page = set(re.findall(r"examples/([\w.]+\.(?:py|ipynb))", PAGE))
    assert on_page == on_disk


def test_every_notebook_installs_amber_first_and_opens_in_colab():
    notebooks = sorted(EXAMPLES.glob("*.ipynb"))
    assert notebooks
    for path in notebooks:
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        code = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
        # A notebook may name an extra and the oldest release it runs with.
        assert re.fullmatch(r'%pip install -q (ambr|"ambr(\[(?:mesa|sbi)\])?>=[0-9.]+")', code[0].strip()), path.name
        link = (
            "https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/"
            f"examples/{path.name}"
        )
        assert link in PAGE, path.name


def test_the_grid_links_to_sections_of_the_page():
    targets = re.findall(r":target: #([\w-]+)", PAGE)
    assert len(targets) == len(_script().PICTURES) - 1
    for target in targets:
        assert f".. _{target}:" in PAGE, target


def test_the_readme_shows_a_picture_of_this_repository():
    shown = re.findall(
        r"https://raw\.githubusercontent\.com/a11to1n3/AMBER/main/([\w./-]+)", README
    )
    assert shown
    for path in shown:
        assert (ROOT / path).is_file(), path
    for path in re.findall(r"\.\. image:: (examples/\S+)", DOCS_HOME):
        assert (ROOT / "docs" / path).is_file(), path


def test_a_gif_plays_back_the_frames_it_was_given(tmp_path):
    pytest.importorskip("matplotlib")
    Image = pytest.importorskip("PIL.Image")
    script = _script()
    names = [script.SURFACE, script.BLUE, script.ORANGE, script.GREEN]
    colours = (script._colours(names) * 255).round().astype(np.uint8)
    rng = np.random.default_rng(0)
    frames = [colours[rng.integers(0, len(colours), size=(12, 20))] for _ in range(5)]
    frames.insert(2, frames[1].copy())  # a frame that changes nothing

    path = tmp_path / "frames.gif"
    script.write_gif(path, frames, [100] * len(frames), names)

    played = []
    with Image.open(path) as gif:
        for index in range(gif.n_frames):
            gif.seek(index)
            played.append(np.asarray(gif.convert("RGB")).copy())
    # The still frame may be stored as a longer showing of the one before it.
    expected = [frames[0]]
    for frame in frames[1:]:
        if not np.array_equal(frame, expected[-1]) or len(played) == len(frames):
            expected.append(frame)
    assert len(played) == len(expected)
    for shown, frame in zip(played, expected):
        assert np.array_equal(shown, frame)


def test_the_script_draws_every_picture_from_the_examples(tmp_path):
    pytest.importorskip("matplotlib")
    Image = pytest.importorskip("PIL.Image")
    script = _script()

    assert script.main(["--small", "--out", str(tmp_path)]) == 0

    for picture in script.PICTURES:
        with Image.open(tmp_path / picture.file) as image:
            width, height = image.size
            assert width >= 300 and height >= 300, picture.name
            # The committed pictures have the sizes the script draws.
            with Image.open(IMAGES / picture.file) as committed:
                assert committed.size == image.size, picture.name
            if picture.file.endswith(".gif"):
                assert image.n_frames > 1, picture.name
                for index in range(image.n_frames):
                    image.seek(index)
                    image.load()


def test_the_script_refuses_a_picture_it_does_not_know(capsys):
    with pytest.raises(SystemExit):
        _script().main(["no_such_picture"])
    assert "unknown picture" in capsys.readouterr().err
