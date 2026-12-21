#!/usr/bin/env python3
"""GPU-batched Simulation-Based Inference (NPE) for a well-mixed SIR model.

Install the optional extra first::

    pip install 'ambr[sbi]'
    # plus a CUDA-matched CuPy wheel for GPU execution, e.g. cupy-cuda13x

Run::

    python examples/sbi_epidemic_calibration.py          # full budget (10k agents, 2,000 sims)
    python examples/sbi_epidemic_calibration.py --small  # quick check (1k agents, 256 sims)
"""

from __future__ import annotations

import argparse
import time

import numpy as np

import ambr as am


def sir_summary(traj: dict) -> np.ndarray:
    """9 epidemiological summary features from each (B, steps) prevalence curve."""
    i_frac = am.to_host(traj["I_frac"])
    steps = i_frac.shape[1]
    peak = i_frac.max(axis=1)
    peak_time = i_frac.argmax(axis=1) / max(steps - 1, 1)
    auc = i_frac.mean(axis=1)
    snap_idx = np.linspace(0, steps - 1, 6, dtype=int)
    return np.column_stack([peak, peak_time, auc, i_frac[:, snap_idx]]).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", action="store_true", help="Use a small budget for quick runs.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch

    n_agents = 1_000 if args.small else 10_000
    steps = 40 if args.small else 60
    num_simulations = 256 if args.small else 2_000
    batch_size = 128 if args.small else 256
    num_posterior_samples = 500 if args.small else 2_000
    max_epochs = 25 if args.small else None
    fixed = {"i0_frac": 0.01}
    bounds = {"beta": (0.10, 0.55), "gamma": (0.04, 0.25)}
    true_a = {"beta": 0.30, "gamma": 0.10}
    true_b = {"beta": 0.22, "gamma": 0.12}

    model = am.BatchedWellMixedSIR()
    obs_a = am.batch_simulate(
        model,
        [true_a["beta"], true_a["gamma"]],
        ["beta", "gamma"],
        sir_summary,
        n_agents=n_agents,
        steps=steps,
        fixed_params=fixed,
        seed=100,
    )
    obs_b = am.batch_simulate(
        model,
        [true_b["beta"], true_b["gamma"]],
        ["beta", "gamma"],
        sir_summary,
        n_agents=n_agents,
        steps=steps,
        fixed_params=fixed,
        seed=200,
    )

    training_kwargs = {"max_num_epochs": max_epochs} if max_epochs is not None else None
    result = am.sbi_batch_calibrate(
        model,
        bounds,
        sir_summary,
        obs_a,
        n_agents=n_agents,
        steps=steps,
        num_simulations=num_simulations,
        rounds=1,
        batch_size=batch_size,
        fixed_params=fixed,
        num_posterior_samples=num_posterior_samples,
        training_kwargs=training_kwargs,
        seed=args.seed,
    )

    ci = result.credible_interval(0.05)
    r0_samples = result.samples["beta"] / result.samples["gamma"]
    r0_true = true_a["beta"] / true_a["gamma"]
    r0_lo, r0_hi = np.quantile(r0_samples, [0.025, 0.975])

    print(
        f"Device: {result.device} | Agents/run: {n_agents:,} | "
        f"Sims: {result.num_simulations:,} | "
        f"Sim time: {result.simulation_seconds:.2f}s | "
        f"Train time: {result.training_seconds:.2f}s"
    )
    print("\nOutbreak A (amortized NPE posterior):")
    for name in ("beta", "gamma"):
        lo, hi = ci[name]
        print(
            f"  {name:5s}: true={true_a[name]:.3f}  "
            f"mean={result.posterior_mean[name]:.3f}  "
            f"std={result.posterior_std[name]:.3f}  "
            f"95% CI=[{lo:.3f}, {hi:.3f}]"
        )
    print(
        f"  {'R0':5s}: true={r0_true:.3f}  "
        f"mean={float(r0_samples.mean()):.3f}  "
        f"std={float(r0_samples.std()):.3f}  "
        f"95% CI=[{float(r0_lo):.3f}, {float(r0_hi):.3f}]"
    )

    # 50-draw posterior predictive check via GPUEnsembleRunner.
    rng = np.random.default_rng(args.seed)
    pick = rng.choice(num_posterior_samples, size=50, replace=False)
    runner = am.GPUEnsembleRunner(model)
    ppc = runner.run(
        n_agents=n_agents,
        steps=steps,
        params={
            "beta": result.samples["beta"][pick],
            "gamma": result.samples["gamma"][pick],
            "i0_frac": np.full(50, fixed["i0_frac"], dtype=np.float32),
        },
        seed=300,
    )
    obs_curve = am.to_host(
        runner.run(
            n_agents=n_agents,
            steps=steps,
            params={
                "beta": np.array([true_a["beta"]], dtype=np.float32),
                "gamma": np.array([true_a["gamma"]], dtype=np.float32),
                "i0_frac": np.array([fixed["i0_frac"]], dtype=np.float32),
            },
            seed=100,
        )["I_frac"]
    )[0]
    ppc_i = am.to_host(ppc["I_frac"])
    ppc_lo, ppc_hi = np.quantile(ppc_i, [0.025, 0.975], axis=0)
    coverage = float(np.mean((obs_curve >= ppc_lo) & (obs_curve <= ppc_hi)))
    print(f"  PPC 95% pointwise coverage of observed curve: {coverage:.1%}")

    # Amortized inference on outbreak B with zero extra simulations.
    t0 = time.perf_counter()
    samples_b = am.to_host(
        result.posterior.sample(
            (num_posterior_samples,),
            x=torch.tensor(obs_b, dtype=torch.float32),
            show_progress_bars=False,
        ).numpy()
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"\nOutbreak B (amortized re-query, 0 extra sims, {elapsed_ms:.1f} ms):")
    for j, name in enumerate(("beta", "gamma")):
        lo, hi = np.quantile(samples_b[:, j], [0.025, 0.975])
        print(
            f"  {name:5s}: true={true_b[name]:.3f}  "
            f"mean={float(samples_b[:, j].mean()):.3f}  "
            f"95% CI=[{float(lo):.3f}, {float(hi):.3f}]"
        )


if __name__ == "__main__":
    main()
