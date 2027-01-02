"""The "Speeding up a Mesa model" page: its code, and its numbers against the record."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from tests.test_from_mesa_page import _block as _from_mesa_block
from tests.test_from_mesa_page import _mesa, _milliseconds, _run
from tests.test_doc_fences import _extract_rst

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "docs/mesa_adapter.rst").read_text(encoding="utf-8")
FLAT = " ".join(PAGE.split())
LIFE = _extract_rst(PAGE)[0]
NAMES = {"life": "Game of Life", "schelling": "Schelling"}


def _code(text: str) -> str:
    """The statements of ``ColumnLife.step`` without comments and layout."""
    body = text[text.index("class ColumnLife(ConwaysGameOfLife):"):]
    body = body[body.index("with columns("):body.index(".ravel()")]
    return " ".join(line.strip() for line in body.splitlines() if not line.strip().startswith("#"))


def test_the_life_example_prints_the_output_shown(tmp_path):
    _mesa()
    shown = re.search(r"\.\. code-block:: text\n\n((?:   .*\n)+)", PAGE).group(1)
    lines = [line[3:] for line in shown.splitlines()]
    assert _run(LIFE, tmp_path).splitlines() == lines
    # Both models end with the same number of living cells.
    assert len({line.split(" ", 1)[1] for line in lines}) == 1


def test_the_property_layer_example_prints_the_grid_size(tmp_path):
    _mesa()
    snippet = next(block for block in _extract_rst(PAGE) if "create_property_layer" in block)
    shown = PAGE.split("print(recording.document[\"cells\"][\"width\"]", 1)[1]
    shown = shown.split(".. code-block:: text\n\n", 1)[1].split("\n\n", 1)[0]
    lines = [line[3:] for line in shown.splitlines()]
    assert _run(snippet, tmp_path).splitlines() == lines


def test_the_page_the_script_and_the_notebook_have_the_same_step():
    script = (ROOT / "examples/mesa_with_columns.py").read_text(encoding="utf-8")
    notebook = json.loads((ROOT / "examples/from_mesa.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(cell["source"]) for cell in notebook["cells"]]
    in_notebook = next(source for source in cells if "class ColumnLife(" in source)
    assert _code(LIFE) == _code(script) == _code(in_notebook)
    # The wealth exchange of the notebook is the one on "Coming from Mesa".
    exchange = _from_mesa_block("import mesa").split("class MoneyAgent")[1].split("class MoneyModel")[0]
    assert any(exchange.strip() in source for source in cells)


def _record():
    report = json.loads((ROOT / "benchmarks/results/mesa_columns.json").read_text())
    assert all(cell["same_end_state"] for cell in report["cells"])
    assert all(len([s for s in cell["samples"] if s["phase"] == "timed"]) == 5 for cell in report["cells"])
    return report, {(c["model"], c["lane"], c["side"]): c for c in report["cells"]}


def _rows():
    report, cells = _record()
    for model, name in NAMES.items():
        for side in report["protocol"]["sides"]:
            theirs, ours = (cells[(model, lane, side)] for lane in ("mesa", "mesa-with-columns"))
            yield side, [name, f"{theirs['agents']:,}", _milliseconds(theirs["median_ms_per_step"]),
                         _milliseconds(ours["median_ms_per_step"])]


def _span(model: str) -> str:
    """How many times faster the block makes ``model`` on the two larger grids."""
    _, cells = _record()
    ratios = [cells[(model, "mesa", side)]["median_ms_per_step"]
              / cells[(model, "mesa-with-columns", side)]["median_ms_per_step"] for side in (100, 300)]
    digits = 0 if min(ratios) >= 10 else 1
    return f"{min(ratios):.{digits}f} to {max(ratios):.{digits}f} times"


def test_the_tables_are_the_benchmark_record():
    report, _ = _record()
    table = PAGE[PAGE.index(".. list-table:: Milliseconds per step"):PAGE.index("With 10,000 cells or more")]
    rows = [[" ".join(cell.split()) for cell in re.split(r"\n\s+- ", row)]
            for row in re.split(r"\n   \* - ", table)[1:]]
    assert rows == [["Model", "Agents", "Mesa", "Mesa with ``columns``"], *(row for _, row in _rows())]
    readme = (ROOT / "benchmarks/README.md").read_text(encoding="utf-8")
    lines = [f"| {name} | {side} × {side} | {' | '.join(rest)} |" for side, (name, *rest) in _rows()]
    assert "\n".join(lines) in readme
    environment = report["environment"]
    assert environment["cpu"] == "Apple M2 Pro" and environment["python"].startswith("3.13")
    assert environment["mesa"] == "3.5.4" and "Python 3.13 and Mesa 3.5.4" in FLAT
    assert f"AMBER at commit `{environment['revision'][:7]}`" in " ".join(readme.split())


def test_the_sentences_follow_from_the_record():
    _, cells = _record()
    life, schelling = _span("life"), _span("schelling")
    assert f"With 10,000 cells or more the Game of Life runs {life} faster" in FLAT
    assert f"with about 8,000 households or more Schelling's model runs {schelling} faster" in FLAT
    for lane, text in (("mesa-with-columns", "takes {} ms per step"), ("mesa", "instead of {} ms")):
        assert text.format(_milliseconds(cells[("life", lane, 100)]["median_ms_per_step"])) in FLAT
    for model in NAMES:
        assert (cells[(model, "mesa", 10)]["median_ms_per_step"]
                < cells[(model, "mesa-with-columns", 10)]["median_ms_per_step"])

    def flat(name):
        return " ".join((ROOT / name).read_text(encoding="utf-8").split())

    assert f"{life} faster for the Game of Life, {schelling} for Schelling's model" in flat("docs/from_mesa.rst")
    assert f"Game of Life runs {life} faster from 10,000 cells" in flat("README.md")
    for name in ("CHANGELOG.md", "docs/changelog.rst"):
        assert f"Game of Life runs {life} faster" in flat(name)
        assert f"Schelling example {schelling} faster" in flat(name)


def test_the_wealth_exchange_in_columns_is_a_different_model():
    """The page's example of a step whose result a block changes."""
    mesa = _mesa()
    from ambr.mesa import columns

    namespace: dict = {}
    exec(_from_mesa_block("import mesa").split("\nmodel = ")[0], namespace)

    class AtOnce(namespace["MoneyModel"]):
        def step(self):
            with columns(self.agents, "wealth") as a:
                donors = a.where(a.wealth > 0)
                donors.wealth -= 1
                a.at[self.rng.choice(len(a), size=len(donors))].scatter_add(wealth=1)

    model = AtOnce(n=200, rng=1)
    for _ in range(20):
        model.step()
    wealth = [agent.wealth for agent in model.agents]
    assert sum(wealth) == 200 and min(wealth) >= 0 and max(wealth) > 1
    assert isinstance(model, mesa.Model)


@pytest.mark.parametrize("page", ["docs/index.rst", "docs/from_mesa.rst", "docs/viewer.rst"])
def test_the_page_is_linked(page):
    assert "mesa_adapter" in (ROOT / page).read_text(encoding="utf-8")
