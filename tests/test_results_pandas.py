"""Results as pandas DataFrames, which the ``ambr[pandas]`` extra installs for."""

import re
from pathlib import Path

import pytest

import ambr as am


ROOT = Path(__file__).resolve().parents[1]


class Savers(am.Model):
    def setup(self):
        self.add_agents(5, wealth=1.5, name="a", active=True)

    def step(self):
        self.agents.wealth = self.agents.wealth + 1.0

    def update(self):
        self.record_model("total", float(self.agents.wealth.sum()))


def test_results_convert_to_pandas():
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")

    results = Savers({"steps": 3, "seed": 1}).run()
    model = results.model.to_pandas()
    agents = results.agents.to_pandas().sort_values("id")

    assert isinstance(model, pd.DataFrame) and isinstance(agents, pd.DataFrame)
    assert model["total"].tolist() == [12.5, 17.5, 22.5]
    assert agents["id"].tolist() == [0, 1, 2, 3, 4]
    assert agents["wealth"].tolist() == [4.5] * 5
    assert agents["name"].tolist() == ["a"] * 5
    assert agents["active"].tolist() == [True] * 5


def test_the_pandas_extra_and_the_minimum_dependency_job_agree():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

    extra = re.search(r"^pandas = \[(.*?)^\]", pyproject, re.M | re.S)
    assert extra
    floors = dict(re.findall(r'"([a-z]+)>=([0-9.]+)"', extra.group(1)))
    assert set(floors) == {"pandas", "pyarrow"}
    for name, floor in floors.items():
        assert f'"{name}=={floor}"' in ci
