"""Durable smokes for the README and quickstart wealth examples.

The README, the docs home page and the quickstart start with the same model.
The first tests here run that code as printed and compare its output with the
output shown on the pages, and check that the Colab notebook holds the same
code. The others cover related wealth models.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import ambr as am
from tests.test_doc_fences import _extract_md, _extract_rst

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
DOCS_HOME = (ROOT / "docs/index.rst").read_text(encoding="utf-8")
QUICKSTART = (ROOT / "docs/quickstart.rst").read_text(encoding="utf-8")
EXAMPLES_PAGE = (ROOT / "docs/examples/index.rst").read_text(encoding="utf-8")
NOTEBOOK = ROOT / "examples" / "quickstart.ipynb"

FIRST_OUTPUT = "The richest 10% own 12% of the coins after step 1, 28% after step 200"


def _run(code: str, tmp_path: Path) -> str:
    """Run ``code`` as a script and return what it prints."""
    script = tmp_path / "example.py"
    script.write_text(code, encoding="utf-8")
    path = [str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]
    proc = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=90,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(filter(None, path)),
            "PYTHONUTF8": "1",
        },
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_every_page_starts_with_the_same_example():
    first = _extract_md(README)[0]
    assert _extract_rst(DOCS_HOME)[0] == first
    assert _extract_rst(QUICKSTART)[0] == first


def test_the_first_example_prints_the_output_shown(tmp_path):
    for page in (README, DOCS_HOME, QUICKSTART):
        assert FIRST_OUTPUT in page
    assert _run(_extract_md(README)[0], tmp_path).strip() == FIRST_OUTPUT


@pytest.mark.parametrize("page", ["README", "quickstart"])
def test_the_column_version_runs_after_the_first_example(page, tmp_path):
    fences = _extract_md(README) if page == "README" else _extract_rst(QUICKSTART)
    first, columns = fences[:2]
    assert "class ColumnWealthModel(WealthModel):" in columns
    check = """
results = ColumnWealthModel({"n": 1_000, "steps": 200, "seed": 42}).run()
share = results.model["richest_share"]
assert results.agents["wealth"].sum() == 10_000
assert share[0] < 0.13 and share[-1] > 0.25, (share[0], share[-1])
"""
    _run(first + columns.replace("100_000", "1_000") + check, tmp_path)


def test_the_quickstart_notebook_runs_the_examples_of_the_pages():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    code = ["".join(cell["source"]).strip() for cell in cells if cell["cell_type"] == "code"]
    first, columns = _extract_md(README)[:2]
    assert code[0] == "%pip install -q ambr"
    assert first.strip() in code
    assert columns.strip() in code


def test_colab_links_open_notebooks_of_this_repository():
    link = re.compile(r"https://colab\.research\.google\.com/github/a11to1n3/AMBER/blob/main/([\w./-]+\.ipynb)")
    for page in (README, DOCS_HOME, QUICKSTART, EXAMPLES_PAGE):
        paths = link.findall(page)
        assert paths
        for path in paths:
            assert (ROOT / path).is_file(), path


def test_readme_oop_wealth():
    """README Lane A / OOP wealth transfer (AgentList + per-agent methods)."""

    class WealthAgent(am.Agent):
        def setup(self):
            self.wealth = 1

        def transfer(self):
            if self.wealth > 0:
                other = self.model.agents.by_id(self.model.agents.random())
                other.wealth += 1
                self.wealth -= 1

    class WealthModel(am.Model):
        def setup(self):
            self.agents = am.AgentList(self, self.p.n, WealthAgent)

        def step(self):
            self.agents.transfer()

        def update(self):
            self.record_model("total", int(self.agents.wealth.sum()))

    results = WealthModel({"n": 50, "steps": 20, "seed": 1, "show_progress": False}).run()
    model_df = results.model
    assert "total" in model_df.columns
    assert model_df.height == 20
    # Wealth is conserved: every agent starts with 1.
    assert int(model_df["total"][-1]) == 50
    assert results.agents.height == 50


def test_readme_vectorized_wealth_view_api():
    """README vectorized wealth using the view API (where / assign / scatter_add).

    ``agents.array(...)`` is read-only on the CPU Polars path; the public sample
    must use the view API so ``.cpu(mode="vectorized").run()`` succeeds.
    """

    class WealthModel(am.Model):
        model_reporters = {"total_wealth": lambda m: int(m.agents.wealth.sum())}

        def setup(self):
            self.add_agents(100, wealth=self.rng.integers(1, 10, size=100))

        def step_vectorized(self):
            donors = self.agents.where(self.agents.wealth > 0)
            donors.wealth -= 1
            recipients = self.rng.choice(self.agents.ids.to_numpy(), size=len(donors))
            self.agents.at[recipients].scatter_add(wealth=1)

    results = (
        WealthModel({"steps": 100, "seed": 42, "show_progress": False})
        .cpu(mode="vectorized")
        .run()
    )
    model_df = results.model
    assert "total_wealth" in model_df.columns
    assert model_df.height == 100
    # Conservation: total wealth is constant across steps.
    totals = model_df["total_wealth"].to_list()
    assert len(set(totals)) == 1
    assert results.agents.height == 100
    assert "wealth" in results.agents.columns


def test_quickstart_analytical_record_model_in_update():
    """record_model must be called from update() (or model_reporters), not only step()."""
    import numpy as np

    class AnalyticalWealthModel(am.Model):
        def setup(self):
            self.add_agents(100, wealth=self.rng.integers(1, 10, size=100))

        def step(self):
            donors = self.agents.where(self.agents.wealth > 0)
            donors.wealth -= 1
            ids = self.agents.ids.to_numpy()
            recipients = self.rng.choice(ids, size=len(donors))
            self.agents.at[recipients].scatter_add(wealth=1)

        def update(self):
            wealth = self.agents.wealth
            self.record_model("mean_wealth", float(wealth.mean()))
            self.record_model("wealth_std", float(wealth.std() or 0.0))
            self.record_model("gini", self._gini(wealth.to_numpy()))

        @staticmethod
        def _gini(values):
            if values.size == 0 or values.sum() == 0:
                return 0.0
            sorted_vals = np.sort(values)
            n = len(sorted_vals)
            cum = np.cumsum(sorted_vals)
            return (n + 1 - 2 * cum.sum() / cum[-1]) / n

    results = AnalyticalWealthModel(
        {"steps": 10, "seed": 42, "show_progress": False}
    ).run()
    cols = set(results.model.columns)
    assert {"mean_wealth", "wealth_std", "gini", "t"} <= cols
    assert results.model.height == 10
