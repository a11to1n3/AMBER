"""The GPU notebook: what Colab needs to open it, and its code cells.

``examples/gpu_quickstart.ipynb`` runs one model with ``model.run()`` and with
``model.gpu().run()``. These tests check what the notebook tells Colab (the
release to install, a GPU runtime, no stored outputs), that the README and
the docs link to it, and that its code cells run. The cells run here with
smaller populations: once as on a machine without a GPU and, where CuPy finds
a GPU, once on it. ``tests/test_example_notebooks.py`` runs them as written.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

import ambr as am

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "examples" / "gpu_quickstart.ipynb"
PYPROJECT = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
COLAB_LINK = (
    "https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/gpu_quickstart.ipynb"
)
PAGES_WITH_THE_LINK = (
    "README.md",
    "docs/going_faster.rst",
    "docs/api/gpu.rst",
    "docs/examples/index.rst",
)

# The populations in the notebook, and the ones these tests run in their place.
SMALLER = {
    '"n": 1_000_000': '"n": 2_000',
    "(100_000, 1_000_000, 10_000_000)": "(500, 1_000, 2_000)",
}


def _cells() -> list[dict]:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]


def _code() -> list[str]:
    return ["".join(cell["source"]) for cell in _cells() if cell["cell_type"] == "code"]


def _release(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text)[:3])


def _run_cells(capsys) -> tuple[dict, str]:
    """Run the code cells with smaller populations.

    Returns the names the cells define and the text they print.
    """
    os.environ.setdefault("MPLBACKEND", "Agg")
    whole = "\n".join(_code())
    for written in SMALLER:
        assert whole.count(written) == 1, written
    names: dict[str, object] = {"__name__": "__main__"}
    for index, text in enumerate(_code()):
        for written, smaller in SMALLER.items():
            text = text.replace(written, smaller)
        # IPython commands such as ``%pip install`` are not Python.
        text = "".join(
            line for line in text.splitlines(keepends=True)
            if not line.lstrip().startswith(("%", "!"))
        )
        if text.strip():
            exec(compile(text, f"{NOTEBOOK.name}:cell{index}", "exec"), names)
    names["plt"].close("all")
    return names, capsys.readouterr().out


def test_the_notebook_installs_the_release_it_names():
    intro = "".join(_cells()[0]["source"])
    needed = re.search(r"It needs AMBER (\d+\.\d+\.\d+) or later", intro)
    assert needed, intro
    assert _code()[0].strip() == f'%pip install -q "ambr>={needed[1]}"'
    # The other tests run the cells with this source tree, which must be that
    # release or a later one.
    this_tree = re.search(r'^version = "([\d.]+)"', PYPROJECT, flags=re.MULTILINE)
    assert _release(this_tree[1]) >= _release(needed[1])


def test_colab_opens_the_notebook_on_a_gpu():
    metadata = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["metadata"]
    assert metadata["accelerator"] == "GPU"
    assert metadata["colab"]["gpuType"] == "T4"


def test_the_notebook_is_stored_without_outputs():
    for cell in _cells():
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None


@pytest.mark.parametrize("page", PAGES_WITH_THE_LINK)
def test_the_readme_and_the_docs_link_to_the_notebook_on_colab(page):
    assert COLAB_LINK in (ROOT / page).read_text(encoding="utf-8")


def test_the_code_cells_run_without_a_gpu(monkeypatch, capsys):
    pytest.importorskip("matplotlib")
    monkeypatch.setattr(am, "GPU_AVAILABLE", False)

    names, printed = _run_cells(capsys)

    assert "No GPU was found" in printed
    assert "cpu: 20,000 coins" in printed
    assert "gpu:" not in printed
    assert printed.count("no GPU") == 3  # one row of the timing table per size
    assert "gpu_results" not in names
    results = names["results"]
    assert results.info["device"] == "cpu"
    assert results.agents["wealth"].sum() == 20_000
    share = results.model["richest_share"]
    assert len(share) == 100
    assert 0.10 < share[0] < 0.13 and 0.20 < share[-1] < 0.30, (share[0], share[-1])
    assert names["modes"] == ["vectorized"]
    assert names["report"].agree


def test_the_code_cells_run_on_a_gpu(capsys):
    pytest.importorskip("matplotlib")
    if not am.GPU_AVAILABLE:
        pytest.skip("needs CuPy and a CUDA device")

    names, printed = _run_cells(capsys)

    assert "GPU:" in printed
    assert "No GPU was found" not in printed and "no GPU" not in printed
    assert "cpu: 20,000 coins" in printed and "gpu: 20,000 coins" in printed
    results, gpu_results = names["results"], names["gpu_results"]
    assert (results.info["device"], gpu_results.info["device"]) == ("cpu", "gpu")
    assert gpu_results.agents["wealth"].sum() == 20_000
    # The two devices draw different random numbers; the shares are close.
    shares = results.model["richest_share"][-1], gpu_results.model["richest_share"][-1]
    assert abs(shares[0] - shares[1]) < 0.05, shares
    assert names["modes"] == ["vectorized", "gpu"]
    assert names["report"].agree
