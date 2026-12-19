"""The "Coming from AgentPy" page.

Every Python block runs as printed. By default each block runs for seed 1,
and the text under it is that run's printed line. The other tests check
the page text.

The ranges in the prose are the minimum and maximum over seeds 1 to 5.
Run that check with this command.

    AMBER_DOC_SEED_RANGES=1 pytest tests/test_from_agentpy_page.py

The same check also runs if AgentPy can be imported, or if AGENTPY_PYTHON
names an interpreter that has AgentPy. Those runs compare the two programs.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_doc_fences import _extract_rst

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "docs/from_agentpy.rst").read_text(encoding="utf-8")
PYTHON_BLOCKS = _extract_rst(PAGE)
FLAT = " ".join(PAGE.split())

# (AgentPy block, AMBER block, column or None, format)
PAIRS = (
    (0, 1, 0, ".3f"),
    (2, 3, 1, ".3f"),
    (2, 3, 2, ".3f"),
    (4, 5, 1, ".3f"),
    (6, 7, 1, ".2f"),
    (8, 9, None, ".3f"),
    (10, 11, 1, ".2f"),
)

NEEDLES = (
    "class WealthModel(ap.Model)",
    "class WealthModel(am.Model)",
    "class VirusModel(ap.Model)",
    "class VirusModel(am.Model)",
    "class BoidsModel(ap.Model)",
    "class BoidsModel(am.Model)",
    "class SegregationModel(ap.Model)",
    "class SegregationModel(am.Model)",
    "class ForestModel(ap.Model)",
    "class ForestModel(am.Model)",
    "class ButtonModel(ap.Model)",
    "class ButtonModel(am.Model)",
)

_CACHE: dict[int, tuple[str, list | None]] = {}

_HARNESS = """
def _jsonable(value):
    if isinstance(value, (list, tuple)):
        return [_jsonable(part) for part in value]
    if isinstance(value, bool):
        return value
    try:
        if int(value) == value:
            return int(value)
    except (TypeError, ValueError):
        pass
    return float(value)


import json as _json
_values = [_jsonable(main(seed)) for seed in (1, 2, 3, 4, 5)]
print("RANGE " + _json.dumps(_values))
"""


def _agentpy_runs() -> bool:
    if os.environ.get("AGENTPY_PYTHON"):
        return True
    return importlib.util.find_spec("agentpy") is not None


def _ranges_on() -> bool:
    if os.environ.get("AMBER_DOC_SEED_RANGES") == "1":
        return True
    return _agentpy_runs()


def _text_blocks() -> list[str]:
    blocks = []
    pattern = re.compile(r"\.\.\s*code-block::\s*text\n\n((?:   .*\n|\n)+)")
    for match in pattern.finditer(PAGE):
        lines = [line[3:] if line.startswith("   ") else line for line in match.group(1).splitlines()]
        blocks.append("\n".join(lines).strip() + "\n")
    return blocks


TEXT_BLOCKS = _text_blocks()


def _python_for(code: str) -> str:
    if re.search(r"^import agentpy\b", code, re.M):
        path = os.environ.get("AGENTPY_PYTHON")
        if path:
            return path
        if importlib.util.find_spec("agentpy") is not None:
            return sys.executable
        pytest.skip("agentpy is not installed; set AGENTPY_PYTHON to run these blocks")
    return sys.executable


def _column(rows: list, index):
    if index is None:
        return rows
    return [row[index] for row in rows]


def _phrase(values, fmt: str) -> str:
    return f"{min(values):{fmt}} to {max(values):{fmt}}"


def _run(index: int, tmp_path: Path) -> tuple[str, list | None]:
    if index in _CACHE:
        return _CACHE[index]
    code = PYTHON_BLOCKS[index]
    python = _python_for(code)
    script = tmp_path / f"block_{index}.py"
    extra = _HARNESS if _ranges_on() else ""
    script.write_text(code + extra, encoding="utf-8")
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""),
        "PYTHONUTF8": "1",
        "MPLBACKEND": "Agg",
    }
    proc = subprocess.run(
        [python, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=240,
        env=env,
        cwd=tmp_path,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"block {index} exit={proc.returncode}\n"
            f"stdout:\n{(proc.stdout or '')[-1500:]}\n"
            f"stderr:\n{(proc.stderr or '')[-2000:]}"
        )
    lines = proc.stdout.splitlines()
    assert lines, proc.stdout
    if _ranges_on():
        assert lines[-1].startswith("RANGE "), proc.stdout
        shown = "\n".join(lines[:-1]) + "\n"
        values = json.loads(lines[-1][len("RANGE ") :])
    else:
        shown = proc.stdout if proc.stdout.endswith("\n") else proc.stdout + "\n"
        values = None
    _CACHE[index] = (shown, values)
    return _CACHE[index]


def test_the_page_has_one_block_per_program():
    assert len(PYTHON_BLOCKS) == 12
    assert len(TEXT_BLOCKS) == 12
    for index, needle in enumerate(NEEDLES):
        assert needle in PYTHON_BLOCKS[index]


def test_the_page_welcomes_agentpy_users():
    assert "This page is for readers who have written a model with" in PAGE
    assert "0.1.5" in PAGE
    assert "December 2021" in PAGE
    assert "Judgement" not in PAGE
    assert "scheduler" not in PAGE.lower()
    assert "BSD 3-Clause License" in PAGE
    assert "Joël Foramitti" in PAGE
    assert "THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS" in PAGE
    assert "https://doi.org/10.21105/joss.03065" in PAGE
    assert "wider of the two ranges" in FLAT


def test_the_gallery_refs_exist():
    index = (ROOT / "docs/examples/index.rst").read_text(encoding="utf-8")
    for name in (
        "example-wealth",
        "example-virus-spread",
        "example-flocking",
        "example-segregation",
        "example-forest-fire",
        "example-button-network",
        "example-virus-on-network",
    ):
        assert f".. _{name}:" in index
        assert f":ref:`" in PAGE and name in PAGE


@pytest.mark.parametrize("index", range(12))
def test_the_block_prints_the_line_under_it(index, tmp_path):
    shown, _values = _run(index, tmp_path)
    assert shown == TEXT_BLOCKS[index]


def _require_ranges():
    if not _ranges_on():
        pytest.skip("set AMBER_DOC_SEED_RANGES=1 to check seeds 1 to 5")


def _sides(amber_index: int, agentpy_index: int, tmp_path: Path) -> list[list]:
    sides = [_run(amber_index, tmp_path)[1]]
    if _agentpy_runs():
        sides.append(_run(agentpy_index, tmp_path)[1])
    return sides


def test_the_ranges_match_seeds_one_to_five(tmp_path):
    _require_ranges()
    for ap_index, amber_index, column, fmt in PAIRS:
        amber_values = _column(_run(amber_index, tmp_path)[1], column)
        # The flocking ranges depend on the processor and the NumPy version.
        # The page has those of two computers.
        exact = ap_index != 4
        assert not exact or _phrase(amber_values, fmt) in FLAT
        if not _agentpy_runs():
            continue
        ap_values = _column(_run(ap_index, tmp_path)[1], column)
        assert not exact or _phrase(ap_values, fmt) in FLAT
        gap = abs(_mean(ap_values) - _mean(amber_values))
        spread = max(
            max(ap_values) - min(ap_values),
            max(amber_values) - min(amber_values),
        )
        assert gap <= spread + 1e-12, (gap, spread, ap_values, amber_values)


def test_the_qualitative_claims_hold_for_every_seed(tmp_path):
    _require_ranges()
    wealth = _sides(1, 0, tmp_path)
    assert all(row[1] == 100 for rows in wealth for row in rows)
    assert "100 coins" in FLAT

    virus = _sides(3, 2, tmp_path)
    assert all(row[0] == 200 for rows in virus for row in rows)
    assert all(row[1] + 1e-12 >= row[2] for rows in virus for row in rows)
    assert "200 edges" in FLAT

    for rows in _sides(5, 4, tmp_path):
        assert all(row[1] > row[0] for row in rows)
    assert "more aligned at the end than at the start" in FLAT

    for rows in _sides(7, 6, tmp_path):
        assert all(row[1] >= row[0] for row in rows)

    forest = [_column(rows, None) for rows in _sides(9, 8, tmp_path)]
    assert all(min(values) >= 0.95 for values in forest)
    assert "almost every tree" in FLAT

    for rows in _sides(11, 10, tmp_path):
        assert all(abs(row[0] - 0.01) < 1e-9 for row in rows)
        assert all(row[1] > row[0] for row in rows)
    assert "starts at 0.01" in FLAT


def _mean(values) -> float:
    return sum(values) / len(values)
