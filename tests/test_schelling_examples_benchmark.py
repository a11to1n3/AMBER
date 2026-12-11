"""The Schelling examples benchmark runner times every lane and records what it ran."""
import importlib.util
import json
from pathlib import Path

import pytest

RUNNER = Path(__file__).resolve().parents[1] / "benchmarks" / "run_schelling_examples.py"


@pytest.fixture
def runner():
    spec = importlib.util.spec_from_file_location("run_schelling_examples", RUNNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def lanes():
    try:
        # The runner builds Mesa's example from a SchellingScenario, which
        # older Mesa releases do not have.
        from mesa.examples.basic.schelling.model import SchellingScenario  # noqa: F401
    except ImportError:
        return ["amber-columns", "amber-households"]
    return ["mesa", "mesa-collector", "amber-columns", "amber-households"]


def test_every_lane_is_timed_step_by_step(runner, tmp_path):
    out = tmp_path / "report.json"
    runner.main(["--sides", "8", "12", "--steps", "4", "--runs", "2", "--warmups", "1",
                 "--lanes", *lanes(), "--out", str(out)])
    report = json.loads(out.read_text())
    assert report["protocol"]["sides"] == [8, 12] and "finished_utc" in report
    assert [(cell["side"], cell["lane"]) for cell in report["cells"]] == [
        (side, lane) for side in (8, 12) for lane in lanes()]
    for cell in report["cells"]:
        samples = cell["samples"]
        assert [s["phase"] for s in samples] == ["warmup", "timed", "timed"]
        assert [s["seed"] for s in samples] == [1, 2, 3]
        for sample in samples:
            assert len(sample["step_ms"]) == 4 and min(sample["step_ms"]) > 0
            assert sample["ms_per_step"] == pytest.approx(sum(sample["step_ms"]) / 4, rel=1e-3)
            assert 0 <= sample["content_share"] <= 1
        assert cell["minimum_ms_per_step"] <= cell["median_ms_per_step"] <= cell["maximum_ms_per_step"]
        # About 80% of the cells hold a household; the AMBER lanes fill exactly that many.
        cells = cell["side"] ** 2
        assert 0.6 * cells < cell["households"] < cells
        if cell["lane"].startswith("amber"):
            assert cell["households"] == round(0.8 * cells)
    environment = report["environment"]
    # The package directory, relative to the repository when it is inside it.
    assert environment["ambr_path"] in ("src/ambr", "ambr")
    assert (environment["mesa"] is None) == ("mesa" not in lanes())


def test_the_runner_keeps_an_existing_record(runner, tmp_path):
    out = tmp_path / "report.json"
    out.write_text("{}")
    with pytest.raises(SystemExit):
        runner.main(["--sides", "8", "--lanes", "amber-columns", "--out", str(out)])
    assert out.read_text() == "{}"


def test_the_amber_lanes_time_the_example_models(runner):
    columns = runner.load_example("schelling_vectorized").SchellingModel
    households = runner.load_example("segregation_model").SegregationModel
    assert set(runner.columns_parameters(10, 0.8, 0.5)) <= set(columns.params)
    assert set(runner.households_parameters(10, 0.8, 0.5)) <= set(households.params)
    assert runner.columns_parameters(10, 0.8, 0.5)["n"] == 80


RECORD = RUNNER.parent / "results" / "schelling_examples.json"
README = (RUNNER.parent / "README.md").read_text(encoding="utf-8")


def _milliseconds(value):
    """Two significant digits, as the README prints a time per step."""
    if value >= 100:
        return f"{round(value, -1):,.0f}"
    for limit, digits in ((10, 0), (1, 1), (0.1, 2)):
        if value >= limit:
            return f"{value:.{digits}f}"
    return f"{value:.3f}"


def test_the_readme_table_is_the_record():
    report = json.loads(RECORD.read_text())
    cells = {(cell["lane"], cell["side"]): cell for cell in report["cells"]}
    environment, protocol = report["environment"], report["protocol"]
    for side in protocol["sides"]:
        row = [f"{side} × {side}", f"{cells[('amber-columns', side)]['households']:,}"]
        row += [_milliseconds(cells[(lane, side)]["median_ms_per_step"])
                for lane in ("mesa", "mesa-collector", "amber-columns", "amber-households")]
        assert "| " + " | ".join(row) + " |" in README
    assert (protocol["steps"], protocol["runs"], protocol["warmups"], protocol["seed"]) == (20, 5, 1, 1)
    assert (protocol["density"], protocol["threshold"]) == (0.8, 0.5)
    for fact in (f"Python {environment['python']}", f"Polars {environment['polars']}",
                 f"Mesa {environment['mesa']}", f"commit `{environment['revision'][:7]}`",
                 environment["cpu"]):
        assert fact in README, fact
    timed = [s for cell in report["cells"] for s in cell["samples"] if s["phase"] == "timed"]
    assert sorted({s["seed"] for s in timed}) == [2, 3, 4, 5, 6]
    # "more than 99% of the households are content" after the last step.
    assert min(s["content_share"] for s in timed) > 0.99
    assert not any(marker in RECORD.read_text() for marker in ("/Users/", "/home/", "C:\\"))


def test_the_changelog_quotes_the_record():
    report = json.loads(RECORD.read_text())
    cells = {(cell["lane"], cell["side"]): cell for cell in report["cells"]}
    assert cells[("amber-columns", 100)]["households"] == 8_000
    mesa, columns, households = (_milliseconds(cells[(lane, 100)]["median_ms_per_step"])
                                 for lane in ("mesa", "amber-columns", "amber-households"))
    root = RUNNER.parents[1]
    for path in ("CHANGELOG.md", "docs/changelog.rst"):
        text = " ".join((root / path).read_text(encoding="utf-8").replace("`", "").split())
        assert (f"a step with 8,000 households takes {mesa} ms in Mesa's example, {columns} ms in "
                f"examples/schelling_vectorized.py and {households} ms in "
                "examples/segregation_model.py") in text, path
    fastest = min(("mesa", "amber-columns", "amber-households"),
                  key=lambda lane: cells[(lane, 10)]["median_ms_per_step"])
    assert fastest == "mesa" and cells[("amber-columns", 10)]["households"] == 80
