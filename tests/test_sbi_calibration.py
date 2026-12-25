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
    BatchedNetworkSIR,
    BatchedOpinion,
    BatchedSchelling,
    BatchedSpatialSEIR,
    BatchedWealth,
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
    for name in (
        "batch_simulate",
        "SBICalibrationResult",
        "sbi_batch_calibrate",
        "BatchedNetworkSIR",
        "BatchedSpatialSEIR",
        "BatchedWealth",
        "BatchedOpinion",
        "BatchedSchelling",
    ):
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


def test_sbi_error_guards_and_non_divisible_chunking():
    pytest.importorskip("torch")
    pytest.importorskip("sbi")

    sir = BatchedWellMixedSIR()
    obs = np.zeros(9, dtype=np.float32)

    with pytest.raises(ValueError, match="at least one"):
        sbi_batch_calibrate(sir, {}, _sir_summary, obs, 40, 6)
    with pytest.raises(ValueError, match="low < high"):
        sbi_batch_calibrate(sir, {"beta": (0.5, 0.1)}, _sir_summary, obs, 40, 6)
    with pytest.raises(ValueError, match="low < high"):
        sbi_batch_calibrate(sir, {"beta": (0.3, 0.3)}, _sir_summary, obs, 40, 6)
    with pytest.raises(ValueError, match="finite"):
        sbi_batch_calibrate(sir, {"beta": (0.1, 0.5)}, _sir_summary, [np.nan] * 9, 40, 6)
    with pytest.raises(ValueError, match="finite"):
        sbi_batch_calibrate(sir, {"beta": (0.1, 0.5)}, _sir_summary, [np.inf] * 9, 40, 6)
    with pytest.raises(ValueError, match="expected 4"):
        sbi_batch_calibrate(
            sir,
            {"beta": (0.1, 0.5)},
            _sir_summary,
            np.zeros(4, dtype=np.float32),
            40,
            6,
            num_simulations=8,
            batch_size=8,
            fixed_params={"gamma": 0.1, "i0_frac": 0.02},
            training_kwargs={"max_num_epochs": 1},
        )
    for bad_val in (np.nan, np.inf):
        with pytest.raises(ValueError, match="non-finite"):
            sbi_batch_calibrate(
                sir,
                {"beta": (0.1, 0.5)},
                lambda tr, _v=bad_val: np.full((len(tr["I_frac"]), 9), _v, dtype=np.float32),
                obs,
                40,
                6,
                num_simulations=8,
                batch_size=8,
                fixed_params={"gamma": 0.1, "i0_frac": 0.02},
                training_kwargs={"max_num_epochs": 1},
            )

    obs_real = batch_simulate(
        sir, [0.30, 0.10], ["beta", "gamma"], _sir_summary,
        n_agents=120, steps=12, fixed_params={"i0_frac": 0.02}, seed=9,
    )
    for n_sim, bs in ((12, 1), (40, 17), (20, 64)):
        res = sbi_batch_calibrate(
            sir,
            {"beta": (0.10, 0.55), "gamma": (0.04, 0.25)},
            _sir_summary,
            obs_real,
            n_agents=120,
            steps=12,
            num_simulations=n_sim,
            batch_size=bs,
            fixed_params={"i0_frac": 0.02},
            num_posterior_samples=20,
            training_kwargs={"max_num_epochs": 2},
            seed=4,
        )
        assert res.theta.shape == (n_sim, 2) and res.x.shape == (n_sim, 9)


def test_sbi_dimensionality_determinism_and_estimator_configs():
    import warnings

    pytest.importorskip("torch")
    pytest.importorskip("sbi")
    from sbi.neural_nets import NSFConfig

    sir = BatchedWellMixedSIR()

    def _s1(traj):
        return am.to_host(traj["I_frac"]).max(axis=1).astype(np.float32)

    cases = [
        ({"beta": (0.10, 0.55)}, {"gamma": 0.10, "i0_frac": 0.02}, _sir_summary, [0.30], 9),
        ({"beta": (0.10, 0.55), "gamma": (0.04, 0.25)}, {"i0_frac": 0.02}, _s1, [0.30, 0.10], 1),
        ({"beta": (0.10, 0.55)}, {"gamma": 0.10, "i0_frac": 0.02}, _s1, [0.30], 1),
        ({"beta": (0.10, 0.55), "gamma": (0.04, 0.25), "i0_frac": (0.005, 0.05)}, {}, _sir_summary, [0.30, 0.10, 0.02], 9),
    ]
    for bounds, fixed, sfn, truth, k_exp in cases:
        obs = batch_simulate(sir, truth, list(bounds), sfn, 120, 12, fixed_params=fixed, seed=3)
        assert obs.shape == (k_exp,)
        res = sbi_batch_calibrate(
            sir, bounds, sfn, obs, 120, 12,
            num_simulations=32, batch_size=16, fixed_params=fixed,
            num_posterior_samples=20, training_kwargs={"max_num_epochs": 2}, seed=5,
        )
        assert res.samples_array.shape == (20, len(bounds))
        assert res.x.shape == (32, k_exp) and np.all(np.isfinite(res.samples_array))

    obs_det = batch_simulate(
        sir, [0.30, 0.10], ["beta", "gamma"], _sir_summary,
        120, 12, fixed_params={"i0_frac": 0.02}, seed=7,
    )
    r1 = sbi_batch_calibrate(
        sir, {"beta": (0.10, 0.55), "gamma": (0.04, 0.25)}, _sir_summary, obs_det,
        120, 12, num_simulations=32, batch_size=16, fixed_params={"i0_frac": 0.02},
        num_posterior_samples=20, training_kwargs={"max_num_epochs": 2}, seed=77,
    )
    r2 = sbi_batch_calibrate(
        sir, {"beta": (0.10, 0.55), "gamma": (0.04, 0.25)}, _sir_summary, obs_det,
        120, 12, num_simulations=32, batch_size=16, fixed_params={"i0_frac": 0.02},
        num_posterior_samples=20, training_kwargs={"max_num_epochs": 2}, seed=77,
    )
    assert np.array_equal(r1.theta, r2.theta)
    assert np.array_equal(r1.x, r2.x)

    for spec in ("nsf", "maf", "zuko_nsf", "zuko_maf", NSFConfig()):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = sbi_batch_calibrate(
                sir, {"beta": (0.10, 0.55), "gamma": (0.04, 0.25)}, _sir_summary, obs_det,
                120, 12, num_simulations=32, batch_size=16, fixed_params={"i0_frac": 0.02},
                num_posterior_samples=20, density_estimator=spec,
                training_kwargs={"max_num_epochs": 2}, seed=2,
            )
        assert out.samples_array.shape == (20, 2)
        assert not [
            w for w in caught
            if issubclass(w.category, FutureWarning) and "Passing a string" in str(w.message)
        ]


def test_sbi_cuda_device_coexistence():
    torch = pytest.importorskip("torch")
    pytest.importorskip("sbi")
    if not (am.GPU_AVAILABLE and torch.cuda.is_available()):
        pytest.skip("requires CUDA CuPy and CUDA PyTorch")

    sir = BatchedWellMixedSIR()
    obs = batch_simulate(
        sir, [0.30, 0.10], ["beta", "gamma"], _sir_summary,
        n_agents=200, steps=16, fixed_params={"i0_frac": 0.02}, seed=11,
    )
    for rounds in (1, 2):
        res = sbi_batch_calibrate(
            sir,
            {"beta": (0.10, 0.55), "gamma": (0.04, 0.25)},
            _sir_summary,
            obs,
            n_agents=200,
            steps=16,
            num_simulations=40,
            rounds=rounds,
            batch_size=20,
            fixed_params={"i0_frac": 0.02},
            num_posterior_samples=30,
            training_kwargs={"max_num_epochs": 2},
            seed=7,
            prefer_gpu=True,
            sbi_device="cuda",
        )
        assert res.device == "gpu" and res.samples_array.shape == (30, 2)
        s_cpu = res.posterior.sample((10,), x=torch.tensor(obs, dtype=torch.float32), show_progress_bars=False)
        s_cuda = res.posterior.sample((10,), x=torch.tensor(obs, dtype=torch.float32, device="cuda"), show_progress_bars=False)
        assert s_cpu.shape == (10, 2) and s_cuda.shape == (10, 2)


def test_sbi_custom_batched_seir_model():
    pytest.importorskip("torch")
    pytest.importorskip("sbi")

    class _BatchedSEIR:
        S, E, I, R = 0, 1, 2, 3

        def setup(self, B, N, params, rng):
            xp = np if getattr(type(params["beta"]), "__module__", "").split(".")[0] != "cupy" else __import__("cupy")
            idx = xp.arange(N, dtype=xp.float32).reshape(1, N)
            return {"status": xp.where(idx < (0.01 * N), xp.int8(self.I), xp.int8(self.S))}

        def step(self, state, params, rng):
            xp = np if getattr(type(state["status"]), "__module__", "").split(".")[0] != "cupy" else __import__("cupy")
            st = state["status"]
            i_frac = (st == self.I).mean(axis=1, keepdims=True)
            to_e = (st == self.S) & (rng.random(st.shape, dtype=xp.float32) < params["beta"] * i_frac)
            to_i = (st == self.E) & (rng.random(st.shape, dtype=xp.float32) < params["sigma"])
            to_r = (st == self.I) & (rng.random(st.shape, dtype=xp.float32) < params["gamma"])
            st = xp.where(to_e, xp.int8(self.E), st)
            st = xp.where(to_i, xp.int8(self.I), st)
            st = xp.where(to_r, xp.int8(self.R), st)
            return {"status": st}

        def record(self, state):
            return {"I_frac": (state["status"] == self.I).mean(axis=1)}

    seir = _BatchedSEIR()
    bounds = {"beta": (0.15, 0.60), "sigma": (0.10, 0.50), "gamma": (0.05, 0.25)}
    obs = batch_simulate(seir, [0.35, 0.25, 0.10], list(bounds), _sir_summary, 200, 20, seed=12)
    res = sbi_batch_calibrate(
        seir, bounds, _sir_summary, obs, 200, 20,
        num_simulations=48, batch_size=24, num_posterior_samples=40,
        training_kwargs={"max_num_epochs": 3}, seed=13,
    )
    assert res.samples_array.shape == (40, 3) and np.all(np.isfinite(res.samples_array))


class _TestSIRModel(am.Model):
    """Module-level am.Model subclass for picklable multiprocessing tests."""

    def setup(self):
        n = int(self.p.get("population", self.p.get("n", 60)))
        status = np.zeros(n, dtype=np.int8)
        status[: max(1, int(round(n * float(self.p.get("i0_frac", 0.1)))))] = 1
        self.add_agents(n, status=status)

    def step_vectorized(self):
        st = self.agents.numpy("status").copy()
        i_frac = float((st == 1).mean())
        p_inf = float(self.p["beta"]) * i_frac
        new_inf = (st == 0) & (self.rng.random(len(st)) < p_inf)
        new_rec = (st == 1) & (self.rng.random(len(st)) < float(self.p["gamma"]))
        st[new_inf] = 1
        st[new_rec] = 2
        self.agents.set(status=st)

    def update(self):
        st = self.agents.numpy("status")
        self.record_model("i_frac", float((st == 1).mean()))


def _model_sir_summary(results):
    vals = results.model["i_frac"].to_numpy()
    return np.array([vals.max(), vals.mean(), vals[-1]], dtype=np.float32)


def test_batch_simulate_ambr_model_subclass_and_workers():
    theta = np.array([[0.30, 0.10], [0.50, 0.08], [0.15, 0.20]], dtype=np.float32)
    out_serial = batch_simulate(
        _TestSIRModel,
        theta,
        ["beta", "gamma"],
        _model_sir_summary,
        n_agents=60,
        steps=10,
        fixed_params={"i0_frac": 0.1, "label": "smoke"},
        seed=5,
        n_workers=1,
    )
    out_parallel = batch_simulate(
        _TestSIRModel,
        theta,
        ["beta", "gamma"],
        _model_sir_summary,
        n_agents=60,
        steps=10,
        fixed_params={"i0_frac": 0.1, "label": "smoke"},
        seed=5,
        n_workers=2,
    )
    assert out_serial.shape == (3, 3) and out_serial.dtype == np.float32
    np.testing.assert_allclose(out_serial, out_parallel)

    # 1D theta + custom n_agents_param + n_agents=None
    out_1d = batch_simulate(
        _TestSIRModel,
        theta[0],
        ["beta", "gamma"],
        lambda res: float(res.model["i_frac"].max()),
        steps=10,
        fixed_params={"population": 40, "i0_frac": 0.1},
        seed=5,
    )
    assert out_1d.shape == (1,) and out_1d.dtype == np.float32

    out_custom_key = batch_simulate(
        _TestSIRModel,
        theta[:1],
        ["beta", "gamma"],
        lambda res: np.array([[float(res.model["i_frac"].max())]], dtype=np.float32),
        n_agents=40,
        steps=10,
        n_agents_param="population",
        seed=5,
    )
    assert out_custom_key.shape == (1, 1)

    with pytest.raises(TypeError, match="subclass itself"):
        batch_simulate(_TestSIRModel({"steps": 2}), theta[:1], ["beta", "gamma"], _model_sir_summary)
    with pytest.raises(ValueError, match="n_workers"):
        batch_simulate(_TestSIRModel, theta[:1], ["beta", "gamma"], _model_sir_summary, n_workers=0)
    with pytest.raises(ValueError, match="model_device"):
        batch_simulate(
            _TestSIRModel, theta[:1], ["beta", "gamma"], _model_sir_summary, model_device="tpu"
        )
    with pytest.raises(TypeError, match="picklable"):
        batch_simulate(
            _TestSIRModel,
            theta[:2],
            ["beta", "gamma"],
            lambda res: float(res.model["i_frac"].max()),
            n_agents=40,
            steps=6,
            n_workers=2,
        )


def test_sbi_batch_calibrate_ambr_model_mocked(monkeypatch):
    import types

    torch = pytest.importorskip("torch")

    class _FakeBoxUniform:
        def __init__(self, low, high):
            self.low = low
            self.high = high

        def sample(self, shape, **_kw):
            u = torch.rand(shape + self.low.shape, device=self.low.device)
            return self.low + u * (self.high - self.low)

    class _FakePosterior:
        def __init__(self, low, high):
            self.low = low
            self.high = high

        def sample(self, shape, x=None, **_kw):
            assert x is not None
            u = torch.rand(shape + self.low.shape, device=self.low.device)
            return self.low + u * (self.high - self.low)

        def set_default_x(self, _x):
            return self

    class _FakeNPE:
        def __init__(self, prior, density_estimator="nsf", device="cpu"):
            self.prior = prior
            self.recorded_shapes = []

        def append_simulations(self, theta, x, **_kw):
            self.recorded_shapes.append((tuple(theta.shape), tuple(x.shape)))
            return self

        def train(self, **_kw):
            return "fake-estimator"

        def build_posterior(self, _est):
            return _FakePosterior(self.prior.low, self.prior.high)

    fake_sbi = types.ModuleType("sbi")
    fake_utils = types.ModuleType("sbi.utils")
    fake_utils.BoxUniform = _FakeBoxUniform
    fake_inf = types.ModuleType("sbi.inference")
    fake_inf.NPE = _FakeNPE
    monkeypatch.setitem(sys.modules, "sbi", fake_sbi)
    monkeypatch.setitem(sys.modules, "sbi.utils", fake_utils)
    monkeypatch.setitem(sys.modules, "sbi.inference", fake_inf)

    obs = batch_simulate(
        _TestSIRModel,
        [0.35, 0.10],
        ["beta", "gamma"],
        _model_sir_summary,
        n_agents=40,
        steps=8,
        seed=1,
    )
    res = sbi_batch_calibrate(
        _TestSIRModel,
        {"beta": (0.10, 0.60), "gamma": (0.05, 0.25)},
        _model_sir_summary,
        obs,
        n_agents=40,
        steps=8,
        num_simulations=6,
        num_posterior_samples=12,
        n_workers=1,
        seed=2,
    )
    assert res.samples_array.shape == (12, 2)
    assert res.theta.shape == (6, 2) and res.x.shape == (6, 3)
    assert res.device == "cpu"


def test_sbi_batch_calibrate_ambr_model_real_sbi():
    pytest.importorskip("torch")
    pytest.importorskip("sbi")

    obs = batch_simulate(
        _TestSIRModel,
        [0.35, 0.10],
        ["beta", "gamma"],
        _model_sir_summary,
        n_agents=60,
        steps=10,
        seed=11,
    )
    res = sbi_batch_calibrate(
        _TestSIRModel,
        {"beta": (0.10, 0.60), "gamma": (0.05, 0.25)},
        _model_sir_summary,
        obs,
        n_agents=60,
        steps=10,
        num_simulations=24,
        num_posterior_samples=20,
        training_kwargs={"max_num_epochs": 2},
        seed=12,
    )
    assert res.samples_array.shape == (20, 2) and np.all(np.isfinite(res.samples_array))


def test_batched_network_sir_constructors_and_parity(monkeypatch):
    import networkx as nx

    # Verify all input representations construct cleanly.
    g = nx.erdos_renyi_graph(30, 0.15, seed=3)
    dg = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
    host = _TestSIRModel({"n": 5, "steps": 1, "seed": 0, "show_progress": False})
    host.setup()
    net = am.Network(host, [0, 1, 2], [1, 2, 3])
    net_env = am.NetworkEnvironment(host, nx.path_graph(5))

    for obj, expected_n in (
        (BatchedNetworkSIR(([0, 1], [1, 2]), n_nodes=4), 4),
        (BatchedNetworkSIR([(0, 1), (1, 2)], n_nodes=4), 4),
        (BatchedNetworkSIR(g), 30),
        (BatchedNetworkSIR(dg), 3),
        (BatchedNetworkSIR(net), 5),
        (BatchedNetworkSIR(net_env), 5),
        (BatchedNetworkSIR.erdos_renyi(25, 4.0, seed=1), 25),
        (BatchedNetworkSIR.watts_strogatz(25, 4, 0.2, seed=1), 25),
        (BatchedNetworkSIR.barabasi_albert(25, 2, seed=1), 25),
        (BatchedNetworkSIR([], n_nodes=6), 6),
    ):
        assert obj.n_nodes == expected_n

    # SciPy CSR path vs pure-NumPy bincount fallback must agree exactly.
    model_scipy = BatchedNetworkSIR.erdos_renyi(60, 6.0, seed=9)
    model_numpy = BatchedNetworkSIR.erdos_renyi(60, 6.0, seed=9)
    model_numpy._cpu_csr = False

    params = {
        "beta": np.array([0.0, 0.35], dtype=np.float32),
        "gamma": np.array([0.1, 0.1], dtype=np.float32),
        "i0_frac": np.array([0.1, 0.1], dtype=np.float32),
    }
    tr_sp = GPUEnsembleRunner(model_scipy).run(60, 15, params, seed=4, prefer_gpu=False)
    tr_np = GPUEnsembleRunner(model_numpy).run(60, 15, params, seed=4, prefer_gpu=False)
    for k in ("S_frac", "I_frac", "R_frac"):
        np.testing.assert_allclose(tr_sp[k], tr_np[k])
    np.testing.assert_allclose(tr_sp["S_frac"] + tr_sp["I_frac"] + tr_sp["R_frac"], 1.0, atol=1e-5)

    # beta=0 causes zero new infections; gamma=1 clears everyone in 1 step.
    clear = GPUEnsembleRunner(model_scipy).run(
        60,
        3,
        {
            "beta": np.array([0.0], dtype=np.float32),
            "gamma": np.array([1.0], dtype=np.float32),
            "i0_frac": np.array([0.1], dtype=np.float32),
        },
        seed=4,
        prefer_gpu=False,
    )
    assert float(clear["I_frac"][0, 0]) == 0.0
    assert float(clear["R_frac"][0, 0]) > 0.0

    # Higher beta produces a higher peak on average across a batch.
    hi_lo = batch_simulate(
        model_scipy,
        [[0.05, 0.1], [0.55, 0.1]],
        ["beta", "gamma"],
        lambda tr: tr["I_frac"].max(axis=1),
        n_agents=60,
        steps=20,
        fixed_params={"i0_frac": 0.1},
        seed=7,
        prefer_gpu=False,
    )
    assert float(hi_lo[1, 0]) > float(hi_lo[0, 0])

    with pytest.raises(ValueError, match="matching the graph"):
        GPUEnsembleRunner(model_scipy).run(10, 5, params, seed=0, prefer_gpu=False)


def test_batched_spatial_seir_conservation_and_controls():
    model = BatchedSpatialSEIR(world=40.0, cells=10, move_sigma=0.6, vax_rate=0.0)
    params = {
        "beta": np.array([0.0, 0.5, 0.5], dtype=np.float32),
        "sigma": np.array([0.3, 0.3, 0.3], dtype=np.float32),
        "gamma": np.array([0.1, 0.1, 0.1], dtype=np.float32),
        "i0_frac": np.array([0.05, 0.05, 0.05], dtype=np.float32),
        "vax_rate": np.array([0.0, 0.0, 0.7], dtype=np.float32),
        "move_sigma": np.array([0.4, 0.8, 0.8], dtype=np.float32),
    }
    tr_a = GPUEnsembleRunner(model).run(300, 20, params, seed=5, prefer_gpu=False)
    tr_b = GPUEnsembleRunner(model).run(300, 20, params, seed=5, prefer_gpu=False)
    for k in ("S_frac", "E_frac", "I_frac", "R_frac"):
        np.testing.assert_allclose(tr_a[k], tr_b[k])

    total = tr_a["S_frac"] + tr_a["E_frac"] + tr_a["I_frac"] + tr_a["R_frac"]
    np.testing.assert_allclose(total, 1.0, atol=1e-5)
    # beta=0 creates zero exposed agents.
    assert float(tr_a["E_frac"][0].max()) == 0.0
    # 70% vaccination lowers peak infected compared to 0% vaccination.
    assert float(tr_a["I_frac"][2].max()) < float(tr_a["I_frac"][1].max())

    x = batch_simulate(
        model,
        [[0.4, 0.25, 0.1], [0.2, 0.25, 0.1]],
        ["beta", "sigma", "gamma"],
        lambda tr: np.column_stack([tr["I_frac"].max(axis=1), tr["R_frac"][:, -1]]),
        n_agents=200,
        steps=15,
        fixed_params={"i0_frac": 0.05},
        seed=3,
        prefer_gpu=False,
    )
    assert x.shape == (2, 2) and x.dtype == np.float32


def test_batched_well_mixed_sir_exports_all_compartments():
    model = BatchedWellMixedSIR()
    runner = GPUEnsembleRunner(model)
    params = {
        "beta": np.array([0.2, 0.4], dtype=np.float32),
        "gamma": np.array([0.1, 0.1], dtype=np.float32),
        "i0_frac": np.array([0.05, 0.05], dtype=np.float32),
    }
    tr = runner.run(100, 10, params, seed=0, prefer_gpu=False)
    assert set(tr) == {"S_frac", "I_frac", "R_frac"}
    for key in ("S_frac", "I_frac", "R_frac"):
        assert tr[key].shape == (2, 10)
    total = tr["S_frac"] + tr["I_frac"] + tr["R_frac"]
    np.testing.assert_allclose(total, 1.0, atol=1e-5)
    # Final outbreak size works identically across all three batched SIR/SEIR templates.
    final_size = 1.0 - tr["S_frac"][:, -1]
    assert np.all((final_size >= 0.0) & (final_size <= 1.0))


def test_resolve_sbi_density_estimator_passthrough():
    from ambr.gpu_ensemble import _resolve_sbi_density_estimator

    custom_cfg = object()
    assert _resolve_sbi_density_estimator(custom_cfg) is custom_cfg


def test_batch_simulate_multichannel_timeseries():
    model = BatchedWellMixedSIR()

    def two_channel(tr):
        return np.stack([am.to_host(tr["I_frac"]), am.to_host(tr["R_frac"])], axis=1)

    theta = np.array(
        [
            [0.20, 0.10],
            [0.30, 0.10],
            [0.40, 0.12],
            [0.25, 0.08],
            [0.35, 0.15],
        ],
        dtype=np.float32,
    )
    out_bs3 = batch_simulate(
        model,
        theta,
        ["beta", "gamma"],
        two_channel,
        n_agents=60,
        steps=12,
        batch_size=3,
        fixed_params={"i0_frac": 0.05},
        seed=11,
        prefer_gpu=False,
    )
    out_bs5 = batch_simulate(
        model,
        theta,
        ["beta", "gamma"],
        two_channel,
        n_agents=60,
        steps=12,
        batch_size=5,
        fixed_params={"i0_frac": 0.05},
        seed=11,
        prefer_gpu=False,
    )
    assert out_bs3.shape == (5, 2, 12) and out_bs3.dtype == np.float32
    assert out_bs5.shape == (5, 2, 12)

    single = batch_simulate(
        model,
        theta[0],
        ["beta", "gamma"],
        two_channel,
        n_agents=60,
        steps=12,
        fixed_params={"i0_frac": 0.05},
        seed=11,
        prefer_gpu=False,
    )
    single_b = batch_simulate(
        model,
        theta[0],
        ["beta", "gamma"],
        two_channel,
        n_agents=60,
        steps=12,
        fixed_params={"i0_frac": 0.05},
        seed=11,
        prefer_gpu=False,
    )
    assert single.shape == (2, 12) and single.dtype == np.float32
    assert np.all(np.isfinite(single))
    np.testing.assert_allclose(single, single_b)

    out_bs5_b = batch_simulate(
        model,
        theta,
        ["beta", "gamma"],
        two_channel,
        n_agents=60,
        steps=12,
        batch_size=5,
        fixed_params={"i0_frac": 0.05},
        seed=11,
        prefer_gpu=False,
    )
    np.testing.assert_allclose(out_bs5, out_bs5_b)

    calls = {"n": 0}

    def mismatched_chunks(tr):
        calls["n"] += 1
        b = len(tr["I_frac"])
        t = tr["I_frac"].shape[1]
        return np.zeros((b, 2 if calls["n"] == 1 else 3, t), dtype=np.float32)

    with pytest.raises(ValueError, match="inconsistent feature shape"):
        batch_simulate(
            model,
            theta[:4],
            ["beta", "gamma"],
            mismatched_chunks,
            n_agents=40,
            steps=6,
            batch_size=2,
            fixed_params={"i0_frac": 0.05},
            prefer_gpu=False,
        )

    with pytest.raises(ValueError, match="empty"):
        batch_simulate(
            model,
            theta[:2],
            ["beta", "gamma"],
            lambda tr: np.zeros((len(tr["I_frac"]), 0), dtype=np.float32),
            n_agents=40,
            steps=6,
            fixed_params={"i0_frac": 0.05},
            prefer_gpu=False,
        )


def _model_two_channel_summary(results):
    vals = results.model["i_frac"].to_numpy()
    return np.stack([vals, 1.0 - vals], axis=0).astype(np.float32)


def test_batch_simulate_ambr_model_multichannel():
    theta = np.array([[0.30, 0.10], [0.45, 0.08], [0.20, 0.15]], dtype=np.float32)
    single = batch_simulate(
        _TestSIRModel,
        theta[0],
        ["beta", "gamma"],
        _model_two_channel_summary,
        n_agents=50,
        steps=10,
        fixed_params={"i0_frac": 0.1},
        seed=3,
        n_workers=1,
    )
    assert single.shape == (2, 10) and single.dtype == np.float32

    batched = batch_simulate(
        _TestSIRModel,
        theta,
        ["beta", "gamma"],
        _model_two_channel_summary,
        n_agents=50,
        steps=10,
        fixed_params={"i0_frac": 0.1},
        seed=3,
        n_workers=1,
    )
    assert batched.shape == (3, 2, 10) and batched.dtype == np.float32
    np.testing.assert_allclose(batched[0], single)


def test_sbi_batch_calibrate_multichannel_mocked(monkeypatch):
    import types

    torch = pytest.importorskip("torch")
    recorded = {"append_x": [], "default_x": [], "sample_x": []}

    class _FakeBoxUniform:
        def __init__(self, low, high):
            self.low = low
            self.high = high

        def sample(self, shape, **_kw):
            u = torch.rand(shape + self.low.shape, device=self.low.device)
            return self.low + u * (self.high - self.low)

    class _FakePosterior:
        def __init__(self, low, high):
            self.low = low
            self.high = high
            self._default_x = None

        def sample(self, shape, x=None, **_kw):
            eff_x = x if x is not None else self._default_x
            assert eff_x is not None
            if x is not None:
                recorded["sample_x"].append(tuple(x.shape))
            u = torch.rand(shape + self.low.shape, device=self.low.device)
            return self.low + u * (self.high - self.low)

        def set_default_x(self, x):
            self._default_x = x
            recorded["default_x"].append(tuple(x.shape))
            return self

    class _FakeNPE:
        def __init__(self, prior, density_estimator="nsf", device="cpu"):
            self.prior = prior

        def append_simulations(self, theta, x, **_kw):
            recorded["append_x"].append((tuple(theta.shape), tuple(x.shape)))
            return self

        def train(self, **_kw):
            return "fake-estimator"

        def build_posterior(self, _est):
            return _FakePosterior(self.prior.low, self.prior.high)

    fake_sbi = types.ModuleType("sbi")
    fake_utils = types.ModuleType("sbi.utils")
    fake_utils.BoxUniform = _FakeBoxUniform
    fake_inf = types.ModuleType("sbi.inference")
    fake_inf.NPE = _FakeNPE
    monkeypatch.setitem(sys.modules, "sbi", fake_sbi)
    monkeypatch.setitem(sys.modules, "sbi.utils", fake_utils)
    monkeypatch.setitem(sys.modules, "sbi.inference", fake_inf)

    model = BatchedWellMixedSIR()

    def two_channel(tr):
        return np.stack([am.to_host(tr["I_frac"]), am.to_host(tr["R_frac"])], axis=1)

    obs = np.zeros((2, 10), dtype=np.float32)
    res = sbi_batch_calibrate(
        model,
        {"beta": (0.1, 0.5), "gamma": (0.05, 0.2)},
        two_channel,
        obs,
        n_agents=40,
        steps=10,
        num_simulations=6,
        rounds=2,
        batch_size=3,
        fixed_params={"i0_frac": 0.05},
        num_posterior_samples=12,
        seed=0,
        prefer_gpu=False,
    )
    assert res.x.shape == (12, 2, 10)
    assert recorded["append_x"] == [((6, 2), (6, 2, 10)), ((6, 2), (6, 2, 10))]
    assert recorded["default_x"] == [(2, 10)]
    assert recorded["sample_x"] == [(2, 10)]

    # Length-1 batched observed (1, 2, 10) is squeezed to (2, 10).
    recorded["default_x"].clear()
    recorded["sample_x"].clear()
    res_batched_obs = sbi_batch_calibrate(
        model,
        {"beta": (0.1, 0.5), "gamma": (0.05, 0.2)},
        two_channel,
        np.zeros((1, 2, 10), dtype=np.float32),
        n_agents=40,
        steps=10,
        num_simulations=4,
        rounds=1,
        batch_size=4,
        fixed_params={"i0_frac": 0.05},
        num_posterior_samples=8,
        seed=0,
        prefer_gpu=False,
    )
    assert res_batched_obs.x.shape == (4, 2, 10)
    assert recorded["sample_x"] == [(2, 10)]

    for bad_obs in (np.zeros((10, 2), dtype=np.float32), np.zeros(20, dtype=np.float32)):
        with pytest.raises(ValueError, match="expected"):
            sbi_batch_calibrate(
                model,
                {"beta": (0.1, 0.5), "gamma": (0.05, 0.2)},
                two_channel,
                bad_obs,
                n_agents=40,
                steps=10,
                num_simulations=4,
                batch_size=4,
                fixed_params={"i0_frac": 0.05},
                prefer_gpu=False,
            )


def test_sbi_batch_calibrate_multichannel_causal_cnn():
    pytest.importorskip("sbi")
    from sbi.neural_nets import NSFConfig, embedding_nets

    model = BatchedNetworkSIR.erdos_renyi(120, avg_degree=4.0, seed=0)

    def two_channel(tr):
        return np.stack([am.to_host(tr["I_frac"]), am.to_host(tr["R_frac"])], axis=1)

    obs = batch_simulate(
        model,
        [0.08, 0.12],
        ["beta", "gamma"],
        two_channel,
        n_agents=120,
        steps=20,
        fixed_params={"i0_frac": 0.05},
        seed=2,
        prefer_gpu=False,
    )
    emb = embedding_nets.CausalCNNEmbedding(
        input_shape=(20,), in_channels=2, num_conv_layers=2, pool_kernel_size=2, output_dim=8
    )
    res = sbi_batch_calibrate(
        model,
        {"beta": (0.02, 0.12), "gamma": (0.05, 0.20)},
        two_channel,
        obs,
        n_agents=120,
        steps=20,
        num_simulations=24,
        batch_size=24,
        fixed_params={"i0_frac": 0.05},
        num_posterior_samples=20,
        density_estimator=NSFConfig(embedding_net=emb, z_score_condition="none"),
        training_kwargs={"max_num_epochs": 2},
        seed=0,
        prefer_gpu=False,
    )
    assert res.x.shape == (24, 2, 20)
    assert np.all(np.isfinite(res.samples_array))


def test_batched_wealth_conservation_and_saving_propensity():
    with pytest.raises(ValueError, match="initial_wealth"):
        BatchedWealth(initial_wealth=0.0)
    with pytest.raises(ValueError, match="saving_propensity"):
        BatchedWealth(saving_propensity=1.0)
    with pytest.raises(ValueError, match="transfer_fraction"):
        BatchedWealth(transfer_fraction=0.0)

    model = BatchedWealth(initial_wealth=2.0, transfer_fraction=0.25)
    params = {
        "saving_propensity": np.array([0.0, 0.8], dtype=np.float32),
    }
    tr_a = GPUEnsembleRunner(model).run(200, 30, params, seed=3, prefer_gpu=False)
    tr_b = GPUEnsembleRunner(model).run(200, 30, params, seed=3, prefer_gpu=False)
    for key in ("gini", "mean_wealth", "top10_share", "bottom50_share"):
        np.testing.assert_allclose(tr_a[key], tr_b[key])

    np.testing.assert_allclose(tr_a["mean_wealth"], 2.0, atol=1e-4)
    assert np.all((tr_a["gini"] >= 0.0) & (tr_a["gini"] <= 1.0))
    assert float(tr_a["gini"][1, -1]) < float(tr_a["gini"][0, -1])

    x = batch_simulate(
        model,
        [[0.0], [0.7]],
        ["saving_propensity"],
        lambda tr: np.column_stack([tr["gini"][:, -1], tr["top10_share"][:, -1]]),
        n_agents=120,
        steps=20,
        seed=5,
        prefer_gpu=False,
    )
    assert x.shape == (2, 2) and x.dtype == np.float32


def test_batched_opinion_conservation_and_bounded_confidence():
    with pytest.raises(ValueError, match="epsilon"):
        BatchedOpinion(epsilon=1.5)
    with pytest.raises(ValueError, match="mu"):
        BatchedOpinion(mu=0.8)
    with pytest.raises(ValueError, match="noise_sigma"):
        BatchedOpinion(noise_sigma=-0.1)

    model = BatchedOpinion(mu=0.5, noise_sigma=0.0)
    params = {"epsilon": np.array([0.10, 0.45], dtype=np.float32)}
    tr_a = GPUEnsembleRunner(model).run(200, 40, params, seed=7, prefer_gpu=False)
    tr_b = GPUEnsembleRunner(model).run(200, 40, params, seed=7, prefer_gpu=False)
    for key in ("opinion_std", "opinion_mean", "opinion_range", "n_clusters"):
        np.testing.assert_allclose(tr_a[key], tr_b[key])

    assert np.all((tr_a["opinion_mean"] >= 0.0) & (tr_a["opinion_mean"] <= 1.0))
    assert np.all(tr_a["opinion_range"] <= 1.0 + 1e-5)
    np.testing.assert_allclose(
        tr_a["opinion_mean"],
        np.broadcast_to(tr_a["opinion_mean"][:, :1], tr_a["opinion_mean"].shape),
        atol=1e-5,
    )
    assert float(tr_a["opinion_std"][1, -1]) < float(tr_a["opinion_std"][0, -1])
    assert float(tr_a["n_clusters"][1, -1]) < float(tr_a["n_clusters"][0, -1])

    x = batch_simulate(
        model,
        [[0.15], [0.40]],
        ["epsilon"],
        lambda tr: np.column_stack([tr["opinion_std"][:, -1], tr["n_clusters"][:, -1]]),
        n_agents=120,
        steps=20,
        seed=2,
        prefer_gpu=False,
    )
    assert x.shape == (2, 2) and x.dtype == np.float32


def test_batched_schelling_conservation_and_segregation():
    with pytest.raises(ValueError, match="grid_size"):
        BatchedSchelling(grid_size=2)
    with pytest.raises(ValueError, match="density"):
        BatchedSchelling(density=1.0)
    with pytest.raises(ValueError, match="threshold"):
        BatchedSchelling(threshold=1.2)
    with pytest.raises(ValueError, match="minority_frac"):
        BatchedSchelling(minority_frac=0.0)

    model = BatchedSchelling(grid_size=16, density=0.85, minority_frac=0.5)
    runner = GPUEnsembleRunner(model)
    with pytest.raises(ValueError, match="grid_size\\^2"):
        runner.run(100, 5, {"threshold": np.array([0.5], dtype=np.float32)}, prefer_gpu=False)

    params = {"threshold": np.array([0.0, 0.5], dtype=np.float32)}
    tr_a = runner.run(256, 30, params, seed=4, prefer_gpu=False)
    tr_b = runner.run(256, 30, params, seed=4, prefer_gpu=False)
    for key in ("similarity", "unsatisfied_frac"):
        np.testing.assert_allclose(tr_a[key], tr_b[key])

    assert float(tr_a["unsatisfied_frac"][0, -1]) == 0.0
    assert float(tr_a["similarity"][1, -1]) > 0.70

    # Verify exact Type 1, Type 2, and Empty cell count conservation across steps.
    rng = np.random.default_rng(11)
    pb = {"threshold": np.array([[0.0], [0.5]], dtype=np.float32)}
    st = model.setup(2, 256, pb, rng)
    counts_0 = [(st["grid"] == v).sum(axis=(1, 2)).copy() for v in (0, 1, 2)]
    for _ in range(15):
        st = model.step(st, pb, rng)
    counts_1 = [(st["grid"] == v).sum(axis=(1, 2)) for v in (0, 1, 2)]
    for c0, c1 in zip(counts_0, counts_1):
        np.testing.assert_array_equal(c0, c1)

    x = batch_simulate(
        model,
        [[0.25], [0.50]],
        ["threshold"],
        lambda tr: np.column_stack([tr["similarity"][:, -1], tr["unsatisfied_frac"][:, -1]]),
        n_agents=256,
        steps=15,
        seed=6,
        prefer_gpu=False,
    )
    assert x.shape == (2, 2) and x.dtype == np.float32


def test_sbi_network_extinction_example_helpers_and_notebook():
    import ast
    import importlib.util
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    script_path = root / "examples" / "sbi_network_extinction.py"
    spec = importlib.util.spec_from_file_location("sbi_network_extinction", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    net_model = am.BatchedNetworkSIR.erdos_renyi(100, avg_degree=4.0, seed=0)
    theta = np.array(
        [[0.03, 0.20], [0.08, 0.08], [0.05, 0.12], [0.09, 0.10],
         [0.04, 0.18], [0.07, 0.10], [0.06, 0.14], [0.10, 0.07]],
        dtype=np.float32,
    )
    sim = mod.simulate_regime(
        net_model, theta, n_agents=100, steps=20, i0_frac=0.02, batch_size=4, seed=7, prefer_gpu=False
    )
    reps = sim["reps"]
    assert reps["summaries_9"].shape == (8, 9) and reps["summaries_9"].dtype == np.float32
    assert reps["summaries_11"].shape == (8, 11) and reps["summaries_11"].dtype == np.float32
    assert reps["raw_i_frac"].shape == (8, 20) and reps["raw_i_frac"].dtype == np.float32
    assert reps["two_channel_ir"].shape == (8, 2, 20) and reps["two_channel_ir"].dtype == np.float32
    for arr in reps.values():
        assert np.all(np.isfinite(arr))

    stat, pval = mod.ks_uniform_pvalue(np.linspace(0.05, 0.95, 10))
    assert 0.0 <= stat <= 1.0 and 0.0 <= pval <= 1.0

    nb_path = root / "examples" / "sbi_network_extinction.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["metadata"]["colab"]["gpuType"] == "T4"
    full_text = "\n".join("".join(c["source"]) for c in nb["cells"])
    for token in (
        "colab-badge.svg",
        "sbi_network_extinction.ipynb",
        "final_outbreak_size",
        "is_extinct",
        "CausalCNNEmbedding",
        "NSF",
        "MAF",
    ):
        assert token in full_text, f"Missing {token!r} in {nb_path.name}"

    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        cleaned = "".join(
            line for line in cell["source"]
            if not line.lstrip().startswith(("%", "!"))
        )
        if cleaned.strip():
            ast.parse(cleaned, filename=f"{nb_path.name}:cell{idx}")

