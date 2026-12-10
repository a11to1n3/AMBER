"""The Mesa-style benchmark runner ends every lane in the same state."""
import importlib.util
import json
from pathlib import Path

import pytest

RUNNER = Path(__file__).resolve().parents[1] / "benchmarks" / "run_mesa_style.py"


@pytest.fixture
def runner(monkeypatch):
    # Coverage uses the tracing API that stops batching under a debugger.
    monkeypatch.setattr("ambr._auto_batch.gettrace", lambda: None)
    spec = importlib.util.spec_from_file_location("run_mesa_style", RUNNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def lanes():
    try:
        import mesa  # noqa: F401
    except ImportError:
        return ["amber", "amber-loop"]
    return ["amber", "amber-loop", "mesa"]


def test_every_lane_ends_in_the_same_state(runner, tmp_path):
    out = tmp_path / "report.json"
    runner.main(["--agents", "64", "300", "--steps", "4", "--runs", "2", "--warmups", "1",
                 "--lanes", *lanes(), "--out", str(out)])
    report = json.loads(out.read_text())
    assert report["checks"] and all(check["same_final_state"] for check in report["checks"])
    assert {check["lanes"] == sorted(lanes()) for check in report["checks"]} == {True}
    for cell in report["cells"]:
        assert cell["status"] == "complete"
        assert [s["phase"] for s in cell["samples"]].count("timed") == 2
        assert cell["minimum_s"] <= cell["median_s"] <= cell["maximum_s"]
    batched = {(cell["workload"], cell["n"]): cell["auto_batch"]
               for cell in report["cells"] if cell["lane"] == "amber"}
    # The own-field rule runs as one batch per step; the exchange reads the
    # shared random stream and runs in the Python loop.
    assert all(batched["decay", n]["batches"] == 4 for n in (64, 300))
    assert all(batched["exchange", n]["batches"] == 0 for n in (64, 300))
    assert {entry["kind"] for entry in batched["exchange", 300]["fallbacks"]} == {"shared_random"}
    # Records name paths relative to the repository, not local directories.
    assert not Path(report["environment"]["ambr_path"]).is_absolute()
    assert all(not Path(entry["file"]).is_absolute()
               for entry in batched["exchange", 300]["fallbacks"])


def test_an_existing_report_is_not_overwritten(runner, tmp_path):
    out = tmp_path / "report.json"
    out.write_text("{}")
    with pytest.raises(SystemExit):
        runner.main(["--agents", "10", "--steps", "1", "--runs", "1", "--warmups", "0",
                     "--lanes", "amber", "--out", str(out)])
    assert out.read_text() == "{}"
