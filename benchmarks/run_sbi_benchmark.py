#!/usr/bin/env python3
"""Repeatable benchmark and statistical calibration suite for AMBER + ``sbi``.

Runs six sections and writes structured JSON to ``--out``:

* B1 — Simulator throughput: serial ``B=1`` CPU loop vs CPU batched vs GPU batched
* B2 — GPU batch-size scaling and peak CuPy memory pool usage
* B3 — Density estimator and ``sbi_device`` (``"cpu"`` vs ``"cuda"``) timing
* B4 — Simulation-based calibration (SBC) & empirical 50/90/95% CI coverage
       across held-out prior draws
* B5 — Amortized NPE vs sequential SNPE on 3-parameter SIR at equal budget
* B6 — ``sbi_batch_calibrate`` (posterior) vs ``smac_batch_calibrate`` (point)

Usage::

    python benchmarks/run_sbi_benchmark.py --out benchmarks/results/sbi_calibration.json
    python benchmarks/run_sbi_benchmark.py --quick --out /tmp/sbi_quick.json
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

import ambr as am


def sir_summary(traj: dict) -> np.ndarray:
    """9 epidemiological summary features from each ``(B, steps)`` curve."""
    i_frac = am.to_host(traj["I_frac"])
    steps = i_frac.shape[1]
    peak = i_frac.max(axis=1)
    peak_t = i_frac.argmax(axis=1) / max(steps - 1, 1)
    auc = i_frac.mean(axis=1)
    idx = np.linspace(0, steps - 1, 6, dtype=int)
    return np.column_stack([peak, peak_t, auc, i_frac[:, idx]]).astype(np.float32)


def _median_time(fn, *, repeats: int = 3, sync_gpu: bool = False) -> tuple[float, list[float]]:
    if sync_gpu:
        am.synchronize()
    fn()  # warmup
    if sync_gpu:
        am.synchronize()
    times: list[float] = []
    for _ in range(repeats):
        if sync_gpu:
            am.synchronize()
        t0 = time.perf_counter()
        fn()
        if sync_gpu:
            am.synchronize()
        times.append(time.perf_counter() - t0)
    return float(np.median(times)), [round(t, 5) for t in times]


def _gpu_mem_peak_mb(fn) -> tuple[float, float]:
    import cupy as cp

    pool = cp.get_default_memory_pool()
    gc.collect()
    pool.free_all_blocks()
    am.synchronize()
    t0 = time.perf_counter()
    fn()
    am.synchronize()
    elapsed = time.perf_counter() - t0
    peak_mb = pool.total_bytes() / (1024 ** 2)
    return elapsed, float(peak_mb)


def _metadata() -> dict[str, Any]:
    meta: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "ambr_version": am.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "gpu_available": am.GPU_AVAILABLE,
    }
    if am.GPU_AVAILABLE:
        from ambr.gpu import device_name

        meta["gpu_device"] = device_name()
    for pkg in ("numpy", "polars", "cupy", "torch", "sbi", "scipy", "smac"):
        try:
            mod = __import__(pkg)
            meta[f"{pkg}_version"] = getattr(mod, "__version__", "unknown")
        except ImportError:
            meta[f"{pkg}_version"] = None
    return meta


def b1_throughput(quick: bool) -> list[dict[str, Any]]:
    print("\n=== B1: Simulator throughput ===", flush=True)
    sir = am.BatchedWellMixedSIR()
    runner = am.GPUEnsembleRunner(sir)
    steps = 30 if quick else 60
    configs = (
        [(1_000, 64, 16), (10_000, 64, 8)]
        if quick
        else [
            (1_000, 256, 64),
            (10_000, 256, 32),
            (100_000, 256, 16),
            (10_000, 2_000, 32),
        ]
    )
    repeats = 2 if quick else 3
    rng = np.random.default_rng(0)
    rows: list[dict[str, Any]] = []

    for n_agents, m_sims, m_serial in configs:
        theta = np.column_stack(
            [
                rng.uniform(0.10, 0.55, size=m_sims),
                rng.uniform(0.04, 0.25, size=m_sims),
            ]
        ).astype(np.float32)

        def run_serial():
            for i in range(m_serial):
                tr = runner.run(
                    n_agents,
                    steps,
                    {
                        "beta": theta[i : i + 1, 0],
                        "gamma": theta[i : i + 1, 1],
                        "i0_frac": np.array([0.01], dtype=np.float32),
                    },
                    seed=i,
                    prefer_gpu=False,
                )
                sir_summary(tr)

        def run_cpu_batch():
            am.batch_simulate(
                sir,
                theta,
                ["beta", "gamma"],
                sir_summary,
                n_agents,
                steps,
                batch_size=min(256, m_sims),
                fixed_params={"i0_frac": 0.01},
                seed=0,
                prefer_gpu=False,
            )

        t_serial, _ = _median_time(run_serial, repeats=repeats)
        t_cpu_batch, _ = _median_time(run_cpu_batch, repeats=repeats)
        serial_ms_per_sim = (t_serial / m_serial) * 1000.0
        cpu_ms_per_sim = (t_cpu_batch / m_sims) * 1000.0

        row: dict[str, Any] = {
            "n_agents": n_agents,
            "m_sims": m_sims,
            "steps": steps,
            "serial_sample_m": m_serial,
            "serial_cpu_ms_per_sim": round(serial_ms_per_sim, 4),
            "serial_cpu_est_seconds_for_m": round(serial_ms_per_sim * m_sims / 1000.0, 4),
            "batch_cpu_seconds": round(t_cpu_batch, 4),
            "batch_cpu_ms_per_sim": round(cpu_ms_per_sim, 4),
            "cpu_batch_vs_serial": round(serial_ms_per_sim / cpu_ms_per_sim, 2),
        }

        if am.GPU_AVAILABLE:
            def run_gpu_batch():
                am.batch_simulate(
                    sir,
                    theta,
                    ["beta", "gamma"],
                    sir_summary,
                    n_agents,
                    steps,
                    batch_size=min(256, m_sims),
                    fixed_params={"i0_frac": 0.01},
                    seed=0,
                    prefer_gpu=True,
                )

            t_gpu, raw_gpu = _median_time(run_gpu_batch, repeats=repeats, sync_gpu=True)
            _, peak_mb = _gpu_mem_peak_mb(run_gpu_batch)
            gpu_ms_per_sim = (t_gpu / m_sims) * 1000.0
            row.update(
                {
                    "batch_gpu_seconds": round(t_gpu, 4),
                    "batch_gpu_raw_seconds": raw_gpu,
                    "batch_gpu_ms_per_sim": round(gpu_ms_per_sim, 4),
                    "gpu_batch_vs_serial": round(serial_ms_per_sim / gpu_ms_per_sim, 2),
                    "gpu_batch_vs_cpu_batch": round(cpu_ms_per_sim / gpu_ms_per_sim, 2),
                    "gpu_peak_pool_mb": round(peak_mb, 2),
                }
            )
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def b2_batch_size_scaling(quick: bool) -> list[dict[str, Any]]:
    print("\n=== B2: Batch-size scaling (GPU) ===", flush=True)
    if not am.GPU_AVAILABLE:
        return []
    sir = am.BatchedWellMixedSIR()
    n_agents = 2_000 if quick else 10_000
    m_sims = 256 if quick else 2_048
    steps = 30 if quick else 60
    sizes = [32, 64, 128, 256] if quick else [32, 64, 128, 256, 512, 1024]
    repeats = 2 if quick else 3
    rng = np.random.default_rng(1)
    theta = np.column_stack(
        [
            rng.uniform(0.10, 0.55, size=m_sims),
            rng.uniform(0.04, 0.25, size=m_sims),
        ]
    ).astype(np.float32)

    rows: list[dict[str, Any]] = []
    for bs in sizes:
        def fn():
            am.batch_simulate(
                sir,
                theta,
                ["beta", "gamma"],
                sir_summary,
                n_agents,
                steps,
                batch_size=bs,
                fixed_params={"i0_frac": 0.01},
                seed=0,
                prefer_gpu=True,
            )

        t_med, raw = _median_time(fn, repeats=repeats, sync_gpu=True)
        _, peak_mb = _gpu_mem_peak_mb(fn)
        row = {
            "n_agents": n_agents,
            "m_sims": m_sims,
            "steps": steps,
            "batch_size": bs,
            "gpu_seconds": round(t_med, 4),
            "raw_seconds": raw,
            "sims_per_second": round(m_sims / t_med, 1),
            "gpu_peak_pool_mb": round(peak_mb, 2),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def b3_estimators_and_device(quick: bool) -> list[dict[str, Any]]:
    print("\n=== B3: Density estimators and sbi_device (CPU vs CUDA) ===", flush=True)
    import torch

    sir = am.BatchedWellMixedSIR()
    n_agents = 1_000 if quick else 10_000
    steps = 30 if quick else 60
    num_sims = 128 if quick else 2_000
    max_epochs = 10 if quick else None
    estimators = ["nsf", "maf"] if quick else ["nsf", "maf", "zuko_nsf", "zuko_maf"]
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    truth = {"beta": 0.30, "gamma": 0.10}
    bounds = {"beta": (0.10, 0.55), "gamma": (0.04, 0.25)}
    fixed = {"i0_frac": 0.01}

    obs = am.batch_simulate(
        sir, [truth["beta"], truth["gamma"]], ["beta", "gamma"],
        sir_summary, n_agents, steps, fixed_params=fixed, seed=100,
    )
    rows: list[dict[str, Any]] = []
    for est in estimators:
        for dev in devices:
            train_kw = {"max_num_epochs": max_epochs} if max_epochs is not None else {"stop_after_epochs": 20}
            res = am.sbi_batch_calibrate(
                sir,
                bounds,
                sir_summary,
                obs,
                n_agents=n_agents,
                steps=steps,
                num_simulations=num_sims,
                rounds=1,
                batch_size=256,
                fixed_params=fixed,
                num_posterior_samples=2_000 if not quick else 200,
                density_estimator=est,
                training_kwargs=train_kw,
                seed=42,
                prefer_gpu=am.GPU_AVAILABLE,
                sbi_device=dev,
            )
            x_q = torch.tensor(obs, dtype=torch.float32, device=dev)
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = res.posterior.sample((2_000 if not quick else 200,), x=x_q, show_progress_bars=False)
            if dev == "cuda":
                torch.cuda.synchronize()
            infer_ms = (time.perf_counter() - t0) * 1000.0
            row = {
                "estimator": est,
                "sbi_device": dev,
                "sim_seconds": round(res.simulation_seconds, 4),
                "train_seconds": round(res.training_seconds, 4),
                "infer_ms": round(infer_ms, 2),
                "beta_mean": round(res.posterior_mean["beta"], 4),
                "beta_abs_err": round(abs(res.posterior_mean["beta"] - truth["beta"]), 4),
                "beta_std": round(res.posterior_std["beta"], 4),
                "gamma_mean": round(res.posterior_mean["gamma"], 4),
                "gamma_abs_err": round(abs(res.posterior_mean["gamma"] - truth["gamma"]), 4),
                "gamma_std": round(res.posterior_std["gamma"], 4),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows


def b4_sbc_calibration(quick: bool) -> dict[str, Any]:
    print("\n=== B4: SBC & empirical coverage on held-out prior draws ===", flush=True)
    import torch
    from scipy.stats import kstest

    sir = am.BatchedWellMixedSIR()
    n_agents = 1_000 if quick else 10_000
    steps = 30 if quick else 60
    num_sims = 200 if quick else 4_000
    n_eval = 10 if quick else 100
    n_post = 200 if quick else 1_000
    bounds = {"beta": (0.10, 0.55), "gamma": (0.04, 0.25)}
    fixed = {"i0_frac": 0.01}

    rng = np.random.default_rng(2026)
    theta_eval = np.column_stack(
        [
            rng.uniform(bounds["beta"][0], bounds["beta"][1], size=n_eval),
            rng.uniform(bounds["gamma"][0], bounds["gamma"][1], size=n_eval),
        ]
    ).astype(np.float32)
    x_eval = am.batch_simulate(
        sir, theta_eval, ["beta", "gamma"], sir_summary,
        n_agents, steps, batch_size=256, fixed_params=fixed, seed=999_001,
    )

    sbi_dev = "cuda" if torch.cuda.is_available() else "cpu"
    train_kw = {"max_num_epochs": 15} if quick else {"stop_after_epochs": 20}
    res = am.sbi_batch_calibrate(
        sir, bounds, sir_summary, x_eval[0], n_agents=n_agents, steps=steps,
        num_simulations=num_sims, rounds=1, batch_size=256, fixed_params=fixed,
        num_posterior_samples=n_post, density_estimator="nsf",
        training_kwargs=train_kw, seed=42, prefer_gpu=am.GPU_AVAILABLE,
        sbi_device=sbi_dev,
    )

    prior_var = {
        nm: ((hi - lo) ** 2) / 12.0 for nm, (lo, hi) in bounds.items()
    }
    means = np.zeros((n_eval, 3), dtype=np.float64)
    post_vars = np.zeros((n_eval, 2), dtype=np.float64)
    ranks = np.zeros((n_eval, 2), dtype=np.float64)
    cov = {level: np.zeros((n_eval, 3), dtype=bool) for level in (0.50, 0.90, 0.95)}
    truth_all = np.column_stack([theta_eval, theta_eval[:, 0] / theta_eval[:, 1]])

    if sbi_dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(n_eval):
        x_t = torch.tensor(x_eval[i], dtype=torch.float32, device=sbi_dev)
        samp = res.posterior.sample((n_post,), x=x_t, show_progress_bars=False).detach().cpu().numpy()
        r0 = samp[:, 0] / samp[:, 1]
        all_s = np.column_stack([samp, r0])
        means[i] = all_s.mean(axis=0)
        post_vars[i] = samp.var(axis=0)
        ranks[i, 0] = np.mean(samp[:, 0] < theta_eval[i, 0])
        ranks[i, 1] = np.mean(samp[:, 1] < theta_eval[i, 1])
        for level in (0.50, 0.90, 0.95):
            alpha = 1.0 - level
            lo = np.quantile(all_s, alpha / 2.0, axis=0)
            hi = np.quantile(all_s, 1.0 - alpha / 2.0, axis=0)
            cov[level][i] = (truth_all[i] >= lo) & (truth_all[i] <= hi)
    if sbi_dev == "cuda":
        torch.cuda.synchronize()
    infer_total_s = time.perf_counter() - t0

    metrics: dict[str, Any] = {}
    for j, nm in enumerate(("beta", "gamma", "R0")):
        err = means[:, j] - truth_all[:, j]
        entry: dict[str, Any] = {
            "coverage_50": round(float(cov[0.50][:, j].mean()), 3),
            "coverage_90": round(float(cov[0.90][:, j].mean()), 3),
            "coverage_95": round(float(cov[0.95][:, j].mean()), 3),
            "rmse": round(float(np.sqrt(np.mean(err ** 2))), 5),
            "mae": round(float(np.mean(np.abs(err))), 5),
            "pearson_r": round(float(np.corrcoef(truth_all[:, j], means[:, j])[0, 1]), 4),
        }
        if j < 2:
            ks = kstest(ranks[:, j], "uniform")
            entry["contraction"] = round(float(1.0 - np.mean(post_vars[:, j]) / prior_var[nm]), 4)
            entry["sbc_ks_stat"] = round(float(ks.statistic), 4)
            entry["sbc_ks_pvalue"] = round(float(ks.pvalue), 4)
        metrics[nm] = entry

    out = {
        "n_agents": n_agents,
        "steps": steps,
        "num_simulations": num_sims,
        "n_eval": n_eval,
        "num_posterior_samples": n_post,
        "sbi_device": sbi_dev,
        "sim_seconds": round(res.simulation_seconds, 4),
        "train_seconds": round(res.training_seconds, 4),
        "infer_all_seconds": round(infer_total_s, 4),
        "infer_ms_per_outbreak": round((infer_total_s / n_eval) * 1000.0, 2),
        "metrics": metrics,
    }
    print(json.dumps(out, indent=2), flush=True)
    return out


def b5_amortized_vs_sequential_3p(quick: bool) -> dict[str, Any]:
    print("\n=== B5: Amortized NPE vs Sequential SNPE (3-param SIR) ===", flush=True)
    import torch

    sir = am.BatchedWellMixedSIR()
    n_agents = 1_000 if quick else 10_000
    steps = 30 if quick else 60
    bounds = {"beta": (0.10, 0.55), "gamma": (0.04, 0.25), "i0_frac": (0.005, 0.05)}
    truth = {"beta": 0.30, "gamma": 0.10, "i0_frac": 0.02}
    obs = am.batch_simulate(
        sir, [truth["beta"], truth["gamma"], truth["i0_frac"]], list(bounds),
        sir_summary, n_agents, steps, seed=303,
    )
    sbi_dev = "cuda" if torch.cuda.is_available() else "cpu"
    plans = [("amortized_1x150", 1, 150), ("sequential_3x50", 3, 50)] if quick else [
        ("amortized_1x1500", 1, 1500),
        ("sequential_3x500", 3, 500),
    ]
    train_kw = {"max_num_epochs": 10} if quick else {"stop_after_epochs": 20}
    out: dict[str, Any] = {"truth": truth, "sbi_device": sbi_dev, "runs": {}}
    for label, rounds, per_round in plans:
        t0 = time.perf_counter()
        res = am.sbi_batch_calibrate(
            sir, bounds, sir_summary, obs, n_agents=n_agents, steps=steps,
            num_simulations=per_round, rounds=rounds, batch_size=256,
            num_posterior_samples=1_000 if not quick else 200,
            density_estimator="nsf", training_kwargs=train_kw,
            seed=42, prefer_gpu=am.GPU_AVAILABLE, sbi_device=sbi_dev,
        )
        wall = time.perf_counter() - t0
        ci = res.credible_interval(0.05)
        out["runs"][label] = {
            "rounds": rounds,
            "num_simulations": res.num_simulations,
            "sim_seconds": round(res.simulation_seconds, 4),
            "train_seconds": round(res.training_seconds, 4),
            "wall_seconds": round(wall, 4),
            "params": {
                nm: {
                    "mean": round(res.posterior_mean[nm], 4),
                    "std": round(res.posterior_std[nm], 4),
                    "abs_err": round(abs(res.posterior_mean[nm] - truth[nm]), 4),
                    "ci95": [round(ci[nm][0], 4), round(ci[nm][1], 4)],
                    "in_ci95": bool(ci[nm][0] <= truth[nm] <= ci[nm][1]),
                }
                for nm in bounds
            },
        }
    print(json.dumps(out, indent=2), flush=True)
    return out


def b6_sbi_vs_smac(quick: bool) -> dict[str, Any]:
    print("\n=== B6: sbi_batch_calibrate vs smac_batch_calibrate ===", flush=True)
    import torch

    sir = am.BatchedWellMixedSIR()
    n_agents = 1_000 if quick else 10_000
    steps = 30 if quick else 60
    bounds = {"beta": (0.10, 0.55), "gamma": (0.04, 0.25)}
    fixed = {"i0_frac": 0.01}
    truth = {"beta": 0.30, "gamma": 0.10}
    obs = am.batch_simulate(
        sir, [truth["beta"], truth["gamma"]], ["beta", "gamma"],
        sir_summary, n_agents, steps, fixed_params=fixed, seed=100,
    )
    sbi_dev = "cuda" if torch.cuda.is_available() else "cpu"

    t0 = time.perf_counter()
    sbi_res = am.sbi_batch_calibrate(
        sir, bounds, sir_summary, obs, n_agents=n_agents, steps=steps,
        num_simulations=128 if quick else 2_000, rounds=1, batch_size=256,
        fixed_params=fixed, num_posterior_samples=1_000 if not quick else 200,
        training_kwargs={"max_num_epochs": 10} if quick else {"stop_after_epochs": 20},
        seed=42, prefer_gpu=am.GPU_AVAILABLE, sbi_device=sbi_dev,
    )
    sbi_wall = time.perf_counter() - t0
    sbi_ci = sbi_res.credible_interval(0.05)

    def loss_fn(traj):
        s = sir_summary(traj)
        return ((s - obs) ** 2).mean(axis=1)

    t1 = time.perf_counter()
    smac_rounds = 3 if quick else 8
    smac_bs = 16 if quick else 64
    best, history = am.smac_batch_calibrate(
        sir, bounds, loss_fn, n_agents=n_agents, steps=steps,
        rounds=smac_rounds, batch_size=smac_bs, fixed_params=fixed,
        seed=42, quiet=True,
    )
    smac_wall = time.perf_counter() - t1

    out = {
        "truth": truth,
        "sbi": {
            "num_simulations": sbi_res.num_simulations,
            "sim_seconds": round(sbi_res.simulation_seconds, 4),
            "train_seconds": round(sbi_res.training_seconds, 4),
            "wall_seconds": round(sbi_wall, 4),
            "beta_mean": round(sbi_res.posterior_mean["beta"], 4),
            "beta_err": round(abs(sbi_res.posterior_mean["beta"] - truth["beta"]), 4),
            "beta_ci95": [round(sbi_ci["beta"][0], 4), round(sbi_ci["beta"][1], 4)],
            "gamma_mean": round(sbi_res.posterior_mean["gamma"], 4),
            "gamma_err": round(abs(sbi_res.posterior_mean["gamma"] - truth["gamma"]), 4),
            "gamma_ci95": [round(sbi_ci["gamma"][0], 4), round(sbi_ci["gamma"][1], 4)],
            "amortized": True,
            "full_posterior": True,
        },
        "smac": {
            "num_simulations": smac_rounds * smac_bs,
            "rounds": smac_rounds,
            "batch_size": smac_bs,
            "wall_seconds": round(smac_wall, 4),
            "best": None if best is None else {k: round(float(v), 4) for k, v in best.items()},
            "beta_err": None if best is None else round(abs(float(best["beta"]) - truth["beta"]), 4),
            "gamma_err": None if best is None else round(abs(float(best["gamma"]) - truth["gamma"]), 4),
            "best_loss": round(float(min(history)), 8),
            "amortized": False,
            "full_posterior": False,
        },
    }
    print(json.dumps(out, indent=2), flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Run small budgets for smoke checks.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("benchmarks/results/sbi_calibration.json"),
    )
    args = parser.parse_args()

    payload = {
        "metadata": _metadata(),
        "quick": bool(args.quick),
        "b1_throughput": b1_throughput(args.quick),
        "b2_batch_size_scaling": b2_batch_size_scaling(args.quick),
        "b3_estimators_and_device": b3_estimators_and_device(args.quick),
        "b4_sbc_calibration": b4_sbc_calibration(args.quick),
        "b5_amortized_vs_sequential_3p": b5_amortized_vs_sequential_3p(args.quick),
        "b6_sbi_vs_smac": b6_sbi_vs_smac(args.quick),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
