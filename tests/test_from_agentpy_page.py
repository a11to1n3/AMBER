"""The "Coming from AgentPy" page.

Every Python block runs as printed. The text block under it is the output
for seed 1. The ranges in the prose are the minimum and maximum over seeds
1 to 5, formatted the same way as those lines.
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

_CACHE: dict[int, tuple[str, list]] = {}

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


def _run(index: int, tmp_path: Path) -> tuple[str, list]:
    if index in _CACHE:
        return _CACHE[index]
    code = PYTHON_BLOCKS[index]
    python = _python_for(code)
    script = tmp_path / f"block_{index}.py"
    script.write_text(code + _HARNESS, encoding="utf-8")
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
    assert lines[-1].startswith("RANGE "), proc.stdout
    shown = "\n".join(lines[:-1]) + "\n"
    values = json.loads(lines[-1][len("RANGE ") :])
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


def test_the_ranges_match_seeds_one_to_five(tmp_path):
    for ap_index, amber_index, column, fmt in PAIRS:
        ap_values = _column(_run(ap_index, tmp_path)[1], column)
        amber_values = _column(_run(amber_index, tmp_path)[1], column)
        for values in (ap_values, amber_values):
            phrase = _phrase(values, fmt)
            assert phrase in FLAT, phrase
        gap = abs(_mean(ap_values) - _mean(amber_values))
        spread = max(max(ap_values) - min(ap_values), max(amber_values) - min(amber_values))
        assert gap <= spread + 1e-12, (gap, spread, ap_values, amber_values)


def test_the_qualitative_claims_hold_for_every_seed(tmp_path):
    wealth_ap = _run(0, tmp_path)[1]
    wealth_am = _run(1, tmp_path)[1]
    assert all(row[1] == 100 for row in wealth_ap + wealth_am)
    assert "100 coins" in FLAT

    virus_ap = _run(2, tmp_path)[1]
    virus_am = _run(3, tmp_path)[1]
    assert all(row[0] == 200 for row in virus_ap + virus_am)
    assert all(row[1] + 1e-12 >= row[2] for row in virus_ap + virus_am)
    assert "200 edges" in FLAT

    for index in (4, 5):
        rows = _run(index, tmp_path)[1]
        assert all(row[1] > row[0] for row in rows)
        assert all(row[1] > 0.5 for row in rows)
    assert "one half" in FLAT

    for index in (6, 7):
        rows = _run(index, tmp_path)[1]
        assert all(row[1] >= row[0] for row in rows)

    forest_ap = _column(_run(8, tmp_path)[1], None)
    forest_am = _column(_run(9, tmp_path)[1], None)
    assert min(forest_ap) >= 0.95 and min(forest_am) >= 0.95
    assert "almost every tree" in FLAT

    for index in (10, 11):
        rows = _run(index, tmp_path)[1]
        assert all(abs(row[0] - 0.01) < 1e-9 for row in rows)
        assert all(row[1] > row[0] for row in rows)
    assert "starts at 0.01" in FLAT


def _mean(values) -> float:
    return sum(values) / len(values)
