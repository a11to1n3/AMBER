"""Tests for AMBER's Simulation-Based Inference (sbi) calibration helpers."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import ambr as am
from ambr.gpu_ensemble import (
    BatchedWellMixedSIR,
    GPUEnsembleRunner,
    SBICalibrationResult,
    batch_simulate,
    sbi_batch_calibrate,
)

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "examples" / "sbi_epidemic_calibration.ipynb"


def _sir_summary(traj):
    i_frac = am.to_host(traj["I_frac"])
    steps = i_frac.shape[1]
    peak = i_frac.max(axis=1)
    peak_t = i_frac.argmax(axis=1) / max(steps - 1, 1)
    auc = i_frac.mean(axis=1)
    idx = np.linspace(0, steps - 1, 6, dtype=int)
    return np.column_stack([peak, peak_t, auc, i_frac[:, idx]]).astype(np.float32)


def test_public_sbi_exports_and_lazy_imports():
    for name in ("batch_simulate", "SBICalibrationResult", "sbi_batch_calibrate"):
        assert name in am.__all__
        assert hasattr(am, name)

    code = (
        "import sys, ambr\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'sbi' not in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_ensemble_runner_prefer_gpu_false_and_validation():
    runner = GPUEnsembleRunner(BatchedWellMixedSIR())
    with pytest.raises(ValueError, match="at least one parameter"):
        runner.run(20, 5, {})
    with pytest.raises(ValueError, match="non-empty"):
        runner.run(20, 5, {"beta": [], "gamma": [], "i0_frac": []})
    with pytest.raises(ValueError, match="equal length"):
        runner.run(20, 5, {"beta": [0.2, 0.3], "gamma": [0.1], "i0_frac": [0.05, 0.05]})

    out = runner.run(
        40,
        6,
        {
            "beta": np.array([0.2, 0.3]),
            "gamma": np.array([0.1, 0.1]),
            "i0_frac": np.array([0.05, 0.05]),
        },
        seed=0,
        prefer_gpu=False,
    )
    assert isinstance(out["I_frac"], np.ndarray)
    assert out["I_frac"].shape == (2, 6)


def test_batch_simulate_shapes_chunking_and_reproducibility():
    model = BatchedWellMixedSIR()
    theta_2d = np.array(
        [
            [0.20, 0.10],
            [0.30, 0.10],
            [0.40, 0.12],
            [0.25, 0.08],
            [0.35, 0.15],
        ],
        dtype=np.float32,
    )
    out_a = batch_simulate(
        model,
        theta_2d,
        ["beta", "gamma"],
        _sir_summary,
        n_agents=60,
        steps=12,
        batch_size=3,
        fixed_params={"i0_frac": 0.05},
        seed=7,
        prefer_gpu=False,
    )
    out_b = batch_simulate(
        model,
        theta_2d,
        ["beta", "gamma"],
        _sir_summary,
        n_agents=60,
        steps=12,
        batch_size=3,
        fixed_params={"i0_frac": 0.05},
        seed=7,
        prefer_gpu=False,
    )
    assert out_a.shape == (5, 9) and out_a.dtype == np.float32
    np.testing.assert_allclose(out_a, out_b)

    # Chunk 0 of batch_size=3 must match batch_size=5 on the first 3 rows.
    out_full = batch_simulate(
        model,
        theta_2d[:3],
        ["beta", "gamma"],
        _sir_summary,
        n_agents=60,
        steps=12,
        batch_size=5,
        fixed_params={"i0_frac": 0.05},
        seed=7,
        prefer_gpu=False,
    )
    np.testing.assert_allclose(out_a[:3], out_full)

    # 1D input returns 1D summary vector.
    out_1d = batch_simulate(
        model,
        theta_2d[0],
        ["beta", "gamma"],
        _sir_summary,
        n_agents=60,
        steps=12,
        fixed_params={"i0_frac": 0.05},
        seed=7,
        prefer_gpu=False,
    )
    assert out_1d.shape == (9,) and out_1d.dtype == np.float32

    # 1D scalar summary_fn gets reshaped to (M, 1).
    scalar_out = batch_simulate(
        model,
        theta_2d[:2],
        ["beta", "gamma"],
        lambda tr: am.to_host(tr["I_frac"]).max(axis=1),
        n_agents=40,
        steps=8,
        fixed_params={"i0_frac": 0.05},
        seed=1,
        prefer_gpu=False,
    )
    assert scalar_out.shape == (2, 1)


def test_batch_simulate_validation_errors():
    model = BatchedWellMixedSIR()
    with pytest.raises(ValueError, match="param_names"):
        batch_simulate(model, [[0.2]], [], _sir_summary, 20, 5, prefer_gpu=False)
    with pytest.raises(ValueError, match="batch_size"):
        batch_simulate(model, [[0.2]], ["beta"], _sir_summary, 20, 5, batch_size=0, prefer_gpu=False)
    with pytest.raises(ValueError, match="columns"):
        batch_simulate(model, [[0.2, 0.1]], ["beta"], _sir_summary, 20, 5, prefer_gpu=False)
    with pytest.raises(ValueError, match="at least one"):
        batch_simulate(model, np.empty((0, 1)), ["beta"], _sir_summary, 20, 5, prefer_gpu=False)
    with pytest.raises(ValueError, match="1D or 2D"):
        batch_simulate(model, np.zeros((1, 1, 1)), ["beta"], _sir_summary, 20, 5, prefer_gpu=False)
    with pytest.raises(ValueError, match="summary_fn must return shape"):
        batch_simulate(
            model,
            [[0.2, 0.1], [0.3, 0.1]],
            ["beta", "gamma"],
            lambda _tr: np.zeros((5, 2)),
            20,
            5,
            fixed_params={"i0_frac": 0.05},
            prefer_gpu=False,
        )


def test_sbi_calibration_result_credible_interval():
    samples_arr = np.column_stack(
        [np.linspace(0.0, 1.0, 101), np.linspace(10.0, 20.0, 101)]
    ).astype(np.float32)
    res = SBICalibrationResult(
        param_names=("beta", "gamma"),
        samples={"beta": samples_arr[:, 0], "gamma": samples_arr[:, 1]},
        samples_array=samples_arr,
        posterior_mean={"beta": 0.5, "gamma": 15.0},
        posterior_std={"beta": float(np.std(samples_arr[:, 0])), "gamma": float(np.std(samples_arr[:, 1]))},
        posterior_median={"beta": 0.5, "gamma": 15.0},
        posterior=None,
        theta=samples_arr,
        x=np.zeros((101, 2), dtype=np.float32),
        num_simulations=101,
        rounds=1,
        simulation_seconds=0.1,
        training_seconds=0.2,
        device="cpu",
    )
    ci = res.credible_interval(alpha=0.10)
    assert ci["beta"][0] == pytest.approx(0.05, abs=1e-4)
    assert ci["beta"][1] == pytest.approx(0.95, abs=1e-4)
    assert ci["gamma"][0] == pytest.approx(10.5, abs=1e-3)
    assert ci["gamma"][1] == pytest.approx(19.5, abs=1e-3)
    with pytest.raises(ValueError, match="alpha"):
        res.credible_interval(alpha=0.0)
    with pytest.raises(ValueError, match="alpha"):
        res.credible_interval(alpha=1.0)


def test_sbi_batch_calibrate_missing_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "sbi", None)
    with pytest.raises(ImportError, match="ambr\\[sbi\\]"):
        sbi_batch_calibrate(
            BatchedWellMixedSIR(),
            {"beta": (0.1, 0.5)},
            _sir_summary,
            np.zeros(9, dtype=np.float32),
            n_agents=40,
            steps=8,
            num_simulations=10,
            fixed_params={"gamma": 0.1, "i0_frac": 0.05},
        )


def test_sbi_npe_and_sequential_snpe_with_real_sbi():
    torch = pytest.importorskip("torch")
    pytest.importorskip("sbi")

    model = BatchedWellMixedSIR()
    obs_a = batch_simulate(
        model,
        [0.30, 0.10],
        ["beta", "gamma"],
        _sir_summary,
        n_agents=400,
        steps=30,
        fixed_params={"i0_frac": 0.02},
        seed=101,
    )
    obs_b = batch_simulate(
        model,
        [0.18, 0.14],
        ["beta", "gamma"],
        _sir_summary,
        n_agents=400,
        steps=30,
        fixed_params={"i0_frac": 0.02},
        seed=202,
    )

    res = sbi_batch_calibrate(
        model,
        {"beta": (0.08, 0.55), "gamma": (0.04, 0.25)},
        _sir_summary,
        obs_a,
        n_agents=400,
        steps=30,
        num_simulations=120,
        rounds=1,
        batch_size=60,
        fixed_params={"i0_frac": 0.02},
        num_posterior_samples=200,
        training_kwargs={"max_num_epochs": 15},
        seed=0,
    )
    assert res.param_names == ("beta", "gamma")
    assert res.samples_array.shape == (200, 2)
    assert res.theta.shape == (120, 2) and res.x.shape == (120, 9)
    assert np.all(np.isfinite(res.samples_array))
    assert res.num_simulations == 120 and res.rounds == 1
    assert res.simulation_seconds >= 0.0 and res.training_seconds >= 0.0
    assert res.device == ("gpu" if am.GPU_AVAILABLE else "cpu")
    ci = res.credible_interval(0.05)
    assert ci["beta"][0] < ci["beta"][1]
    assert ci["gamma"][0] < ci["gamma"][1]

    # Amortized re-query on a second observation with zero extra simulations.
    extra = res.posterior.sample(
        (50,),
        x=torch.tensor(obs_b, dtype=torch.float32),
        show_progress_bars=False,
    )
    assert extra.shape == (50, 2) and torch.isfinite(extra).all()

    # 2-round sequential NPE.
    seq = sbi_batch_calibrate(
        model,
        {"beta": (0.08, 0.55), "gamma": (0.04, 0.25)},
        _sir_summary,
        obs_a,
        n_agents=200,
        steps=20,
        num_simulations=40,
        rounds=2,
        batch_size=40,
        fixed_params={"i0_frac": 0.02},
        num_posterior_samples=50,
        training_kwargs={"max_num_epochs": 5},
        seed=1,
    )
    assert seq.rounds == 2 and seq.num_simulations == 80
    assert seq.samples_array.shape == (50, 2)


def test_sbi_notebook_cells_execute():
    pytest.importorskip("torch")
    pytest.importorskip("sbi")
    pytest.importorskip("matplotlib")

    import os

    os.environ.setdefault("MPLBACKEND", "Agg")
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    replacements = {
        "N_AGENTS = 10_000": "N_AGENTS = 400",
        "STEPS = 60": "STEPS = 24",
        "NUM_SIMULATIONS = 2_000": "NUM_SIMULATIONS = 80",
        "NUM_POSTERIOR_SAMPLES = 2_000": "NUM_POSTERIOR_SAMPLES = 100",
        "BATCH_SIZE = 256": "BATCH_SIZE = 40",
        'training_kwargs={"max_num_epochs": 80}': 'training_kwargs={"max_num_epochs": 5}',
    }
    ns: dict[str, object] = {"__name__": "__main__"}
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        code = "".join(cell["source"])
        for old, new in replacements.items():
            code = code.replace(old, new)
        code = "".join(
            line for line in code.splitlines(keepends=True)
            if not line.lstrip().startswith(("%", "!"))
        )
        if code.strip():
            exec(compile(code, f"{NOTEBOOK.name}:cell{idx}", "exec"), ns)
    ns["plt"].close("all")
    assert "result" in ns and "samples_b" in ns
