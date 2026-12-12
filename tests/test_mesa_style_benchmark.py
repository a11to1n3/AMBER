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
    # The own-field rule and the random-partner exchange each run as one batch
    # per step. The exchange pass makes the same draws as the Python loop.
    assert all(batched["decay", n]["batches"] == 4 for n in (64, 300))
    assert all(batched["exchange", n]["batches"] == 4 for n in (64, 300))
    assert all(batched["exchange", n]["agent_calls"] == 4 * n for n in (64, 300))
    assert all(batched["exchange", n]["fallbacks"] == [] for n in (64, 300))
    # Records name paths relative to the repository, not local directories.
    assert not Path(report["environment"]["ambr_path"]).is_absolute()
    assert runner.relative(runner.ROOT / "src" / "ambr" / "model.py") == "src/ambr/model.py"


def _rng_digest(rng):
    import hashlib

    import numpy as np

    version, state, gauss = rng.getstate()
    digest = hashlib.sha256()
    digest.update(int(version).to_bytes(4, "little"))
    digest.update(np.asarray(state, dtype=np.uint32).tobytes())
    if gauss is None:
        digest.update(b"\x00")
    else:
        digest.update(b"\x01")
        digest.update(np.float64(gauss).tobytes())
    return digest.hexdigest()


def test_exchange_final_state_is_pinned(runner):
    # Release loop at d9835a9, n=128, 15 steps, seed 42. Wealth is the int64
    # column in id order. The RNG digest is the MT version, the state words
    # and the cached Gaussian.
    wealth_hash = "3ebba34cf4dc4334d1fbc235d4d20f823b531aec39523507247e566071585621"
    rng_hash = "81d37acd858b31cceae573d39c8929a1abde2305caa530b6dc5aaa6b06a22a4a"
    for auto_batch in (True, False):
        model = runner.AmberModel({
            "n": 128, "workload": "exchange", "steps": 15, "seed": 42, "show_progress": False,
        })
        results = model.run(auto_batch=auto_batch)
        wealth = results.agents.sort("id")["wealth"].to_numpy()
        assert wealth.dtype == runner.np.int64 and int(wealth.sum()) == 128
        assert runner.digest(wealth) == wealth_hash
        assert _rng_digest(model.random) == rng_hash
        if auto_batch:
            assert results.info["auto_batch"]["batches"] == 15
            assert results.info["auto_batch"]["fallbacks"] == []


def test_an_existing_report_is_not_overwritten(runner, tmp_path):
    out = tmp_path / "report.json"
    out.write_text("{}")
    with pytest.raises(SystemExit):
        runner.main(["--agents", "10", "--steps", "1", "--runs", "1", "--warmups", "0",
                     "--lanes", "amber", "--out", str(out)])
    assert out.read_text() == "{}"
