#!/usr/bin/env python3
"""Stochastic-extinction SBI benchmark on ``BatchedNetworkSIR`` with ``sbi``.

Low-seed epidemics on contact networks can die out early even when ``R0 > 1``,
creating skewed or bimodal posteriors. This script compares three observation
representations across ``MAF`` and ``NSF`` normalizing flows:

1. ``summaries_9`` — peak, peak time, AUC, and 6 snapshots of ``I_frac``.
2. ``summaries_11`` — adds ``final_outbreak_size = 1 - S_frac[:, -1]`` and
   ``is_extinct = (final_outbreak_size < 0.01)``.
3. ``raw_i_frac`` — full ``I_frac`` curve encoded by ``CausalCNNEmbedding``.

It also demonstrates passing a 2-channel ``(B, 2, T)`` trajectory
(``[I_frac, R_frac]``) directly into :func:`ambr.sbi_batch_calibrate`.

Install the optional extra first::

    pip install 'ambr[sbi]'
    # plus a CUDA-matched CuPy wheel for GPU execution, e.g. cupy-cuda13x

Run::

    python examples/sbi_network_extinction.py          # full budget (5k nodes, 4,000 sims)
    python examples/sbi_network_extinction.py --small  # quick CPU run (500 nodes, 160 sims)
    python examples/sbi_network_extinction.py --small --include-2ch --save-plots /tmp/sbi_ext
"""

from __future__ import annotations

import argparse
import gc
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

import ambr as am

EXTINCT_THRESH = 0.01
EPIDEMIC_THRESH = 0.05
AVG_DEGREE = 6.0
NET_SEED = 0
BOUNDS: dict[str, tuple[float, float]] = {
    "beta": (0.02, 0.10),
    "gamma": (0.06, 0.24),
}


def sir_summary_9(traj: dict[str, Any]) -> np.ndarray:
    """9 epidemiological summary features from each ``(B, steps)`` prevalence curve."""
    i_frac = am.to_host(traj["I_frac"])
    steps = i_frac.shape[1]
    peak = i_frac.max(axis=1)
    peak_time = i_frac.argmax(axis=1) / max(steps - 1, 1)
    auc = i_frac.mean(axis=1)
    snap_idx = np.linspace(0, steps - 1, 6, dtype=int)
    return np.column_stack([peak, peak_time, auc, i_frac[:, snap_idx]]).astype(np.float32)


def sir_summary_11(
    traj: dict[str, Any],
    *,
    extinct_thresh: float = EXTINCT_THRESH,
) -> np.ndarray:
    """11 summaries: ``sir_summary_9`` plus ``final_outbreak_size`` and ``is_extinct``."""
    base = sir_summary_9(traj)
    s_frac = am.to_host(traj["S_frac"])
    final_size = (1.0 - s_frac[:, -1]).astype(np.float32)
    is_extinct = (final_size < extinct_thresh).astype(np.float32)
    return np.column_stack([base, final_size, is_extinct]).astype(np.float32)


def raw_i_frac(traj: dict[str, Any]) -> np.ndarray:
    """Raw ``(B, steps)`` infected fraction time series for embedding networks."""
    return am.to_host(traj["I_frac"]).astype(np.float32)


def two_channel_ir(traj: dict[str, Any]) -> np.ndarray:
    """Channel-first ``(B, 2, steps)`` tensor stacking ``I_frac`` and ``R_frac``."""
    i_frac = am.to_host(traj["I_frac"])
    r_frac = am.to_host(traj["R_frac"])
    return np.stack([i_frac, r_frac], axis=1).astype(np.float32)


def simulate_regime(
    model: am.BatchedNetworkSIR,
    theta: np.ndarray,
    *,
    n_agents: int,
    steps: int,
    i0_frac: float,
    batch_size: int = 256,
    seed: int = 42,
    prefer_gpu: bool | None = None,
) -> dict[str, Any]:
    """Simulate a parameter array ``theta`` in batches and build all representations."""
    theta_arr = np.asarray(theta, dtype=np.float32)
    if theta_arr.ndim != 2 or theta_arr.shape[1] != 2:
        raise ValueError(f"Expected theta of shape (M, 2), got {theta_arr.shape}")

    runner = am.GPUEnsembleRunner(model)
    n_sims = int(theta_arr.shape[0])
    s_chunks: list[np.ndarray] = []
    i_chunks: list[np.ndarray] = []
    r_chunks: list[np.ndarray] = []

    run_kwargs: dict[str, Any] = {} if prefer_gpu is None else {"prefer_gpu": prefer_gpu}
    t0 = time.perf_counter()
    for start in range(0, n_sims, batch_size):
        end = min(start + batch_size, n_sims)
        chunk_idx = start // batch_size
        params = {
            "beta": theta_arr[start:end, 0],
            "gamma": theta_arr[start:end, 1],
            "i0_frac": np.full(end - start, i0_frac, dtype=np.float32),
        }
        traj = runner.run(n_agents, steps, params, seed=seed + chunk_idx * 997, **run_kwargs)
        s_chunks.append(am.to_host(traj["S_frac"]).astype(np.float32))
        i_chunks.append(am.to_host(traj["I_frac"]).astype(np.float32))
        r_chunks.append(am.to_host(traj["R_frac"]).astype(np.float32))
    elapsed = time.perf_counter() - t0

    s_frac = np.concatenate(s_chunks, axis=0)
    i_frac = np.concatenate(i_chunks, axis=0)
    r_frac = np.concatenate(r_chunks, axis=0)
    full_traj = {"S_frac": s_frac, "I_frac": i_frac, "R_frac": r_frac}
    final_size = (1.0 - s_frac[:, -1]).astype(np.float32)

    return {
        "theta": theta_arr,
        "s_frac": s_frac,
        "i_frac": i_frac,
        "r_frac": r_frac,
        "final_size": final_size,
        "is_extinct": final_size < EXTINCT_THRESH,
        "is_epidemic": final_size >= EPIDEMIC_THRESH,
        "reps": {
            "summaries_9": sir_summary_9(full_traj),
            "summaries_11": sir_summary_11(full_traj),
            "raw_i_frac": raw_i_frac(full_traj),
            "two_channel_ir": two_channel_ir(full_traj),
        },
        "sim_seconds": elapsed,
    }


def ks_uniform_pvalue(ranks: np.ndarray) -> tuple[float, float]:
    """Compute one-sample KS statistic and p-value against Uniform(0, 1)."""
    samples = np.sort(np.asarray(ranks, dtype=np.float64).ravel())
    if samples.size == 0:
        raise ValueError("ranks must be non-empty")
    try:
        from scipy.stats import kstest

        res = kstest(samples, "uniform")
        return float(res.statistic), float(res.pvalue)
    except ImportError:
        n = float(samples.size)
        ecdf_upper = np.arange(1, samples.size + 1, dtype=np.float64) / n
        ecdf_lower = np.arange(0, samples.size, dtype=np.float64) / n
        d_plus = float(np.max(ecdf_upper - samples))
        d_minus = float(np.max(samples - ecdf_lower))
        stat = max(d_plus, d_minus)
        lam = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * stat
        if lam <= 0.0:
            return stat, 1.0
        terms = [((-1) ** (k - 1)) * math.exp(-2.0 * (k * lam) ** 2) for k in range(1, 101)]
        pval = max(0.0, min(1.0, 2.0 * sum(terms)))
        return stat, pval


def _subset_metrics(
    mask: np.ndarray,
    cov: dict[float, np.ndarray],
    means: np.ndarray,
    theta_eval: np.ndarray,
) -> dict[str, Any]:
    idx = np.where(mask)[0]
    if idx.size == 0:
        return {"count": 0}
    out: dict[str, Any] = {"count": int(idx.size)}
    for col, name in enumerate(("beta", "gamma")):
        err = means[idx, col] - theta_eval[idx, col]
        out[name] = {
            "cov_50": float(cov[0.50][idx, col].mean()),
            "cov_90": float(cov[0.90][idx, col].mean()),
            "cov_95": float(cov[0.95][idx, col].mean()),
            "rmse": float(np.sqrt(np.mean(err**2))),
        }
    return out


def _save_plots(
    out_dir: Path,
    eval_data: dict[str, Any],
    results: dict[tuple[str, str], dict[str, Any]],
    epi_idx: int,
    ext_idx: int,
    steps: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    t_grid = np.arange(steps)

    # 1. Sample trajectories colored by extinct vs epidemic.
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    epi_picks = np.where(eval_data["is_epidemic"])[0][:10]
    ext_picks = np.where(eval_data["is_extinct"])[0][:10]
    for i, idx in enumerate(epi_picks):
        ax.plot(
            t_grid,
            eval_data["i_frac"][idx],
            color="#0072B2",
            alpha=0.7,
            lw=1.5,
            label="Epidemic (final >= 5%)" if i == 0 else None,
        )
    for i, idx in enumerate(ext_picks):
        ax.plot(
            t_grid,
            eval_data["i_frac"][idx],
            color="#D55E00",
            alpha=0.8,
            lw=1.5,
            label="Extinct (final < 1%)" if i == 0 else None,
        )
    ax.set_xlabel("Step")
    ax.set_ylabel("Infected fraction (I_frac)")
    ax.set_title("Low-seed BatchedNetworkSIR trajectories")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "trajectories.png", dpi=150)
    plt.close(fig)

    # 2. Posterior scatter for epidemic vs supercritical extinct draw (11 summaries).
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    theta_eval = eval_data["theta"]
    for ax, idx, title in (
        (axes[0], epi_idx, "Epidemic draw"),
        (axes[1], ext_idx, "Supercritical extinct draw"),
    ):
        for flow, color in (("maf", "#E69F00"), ("nsf", "#0072B2")):
            samp = results[("summaries_11", flow)]["case_samples"][idx]
            ax.scatter(samp[:, 0], samp[:, 1], s=10, alpha=0.35, color=color, label=flow.upper())
        ax.axvline(theta_eval[idx, 0], color="black", ls="--", lw=1.2)
        ax.axhline(theta_eval[idx, 1], color="black", ls="--", lw=1.2, label="true")
        ax.set_xlabel("beta")
        ax.set_ylabel("gamma")
        ax.set_title(f"{title} (summaries_11)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "posteriors_case_study.png", dpi=150)
    plt.close(fig)

    # 3. 95% CI coverage split by epidemic vs extinct + SBC rank histogram.
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    labels = ["9s MAF", "9s NSF", "11s MAF", "11s NSF", "CNN MAF", "CNN NSF"]
    keys = [
        ("summaries_9", "maf"),
        ("summaries_9", "nsf"),
        ("summaries_11", "maf"),
        ("summaries_11", "nsf"),
        ("raw_i_frac", "maf"),
        ("raw_i_frac", "nsf"),
    ]
    x_pos = np.arange(len(labels))
    width = 0.36
    epi_cov = [results[k]["epidemic"]["beta"]["cov_95"] if "beta" in results[k]["epidemic"] else 0.0 for k in keys]
    ext_cov = [results[k]["extinct"]["beta"]["cov_95"] if "beta" in results[k]["extinct"] else 0.0 for k in keys]
    axes[0].bar(x_pos - width / 2, epi_cov, width, color="#0072B2", label="Epidemic")
    axes[0].bar(x_pos + width / 2, ext_cov, width, color="#D55E00", label="Extinct")
    axes[0].axhline(0.95, color="black", ls="--", lw=1.2, label="Nominal 95%")
    axes[0].set_xticks(x_pos, labels, rotation=20)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("beta 95% CI coverage")
    axes[0].set_title("Coverage split by outbreak outcome")
    axes[0].legend()

    ranks_11_nsf = results[("summaries_11", "nsf")]["ranks"][:, 0]
    ks_p = results[("summaries_11", "nsf")]["sbc_beta_p"]
    axes[1].hist(ranks_11_nsf, bins=10, range=(0.0, 1.0), color="#009E73", alpha=0.8, edgecolor="white")
    axes[1].set_xlabel("Posterior rank (beta)")
    axes[1].set_ylabel("Count")
    axes[1].set_title(f"SBC ranks: summaries_11 + NSF (KS p={ks_p:.3f})")
    fig.tight_layout()
    fig.savefig(out_dir / "calibration_diagnostics.png", dpi=150)
    plt.close(fig)


def run_experiment(
    *,
    small: bool = False,
    seed: int = 42,
    save_plots: Path | None = None,
    include_2ch: bool = False,
) -> dict[str, Any]:
    """Run the stochastic-extinction comparison across representations and flows."""
    try:
        import torch
        from sbi import diagnostics, neural_nets
        from sbi.inference import NPE
        from sbi.neural_nets import embedding_nets
        from sbi.utils import BoxUniform
    except ImportError as exc:
        raise ImportError(
            "This script requires the optional sbi extra. Install with: pip install 'ambr[sbi]'"
        ) from exc

    use_gpu = bool(am.GPU_AVAILABLE and torch.cuda.is_available() and not small)
    sbi_device = "cuda" if use_gpu else "cpu"
    prefer_gpu = use_gpu

    n_agents = 500 if small else 5_000
    steps = 40 if small else 80
    i0_frac = 0.004 if small else 0.0004  # 2 initial infected nodes in both regimes
    num_simulations = 160 if small else 4_000
    n_eval = 24 if small else 200
    batch_size = 64 if small else 256
    max_epochs = 12 if small else 150
    stop_after_epochs = 5 if small else 20
    num_posterior_samples = 200 if small else 1_000
    num_conv_layers = 2 if steps < 60 else 3

    model = am.BatchedNetworkSIR.erdos_renyi(n_agents, avg_degree=AVG_DEGREE, seed=NET_SEED)
    rng = np.random.default_rng(seed)
    theta_train = np.column_stack(
        [
            rng.uniform(*BOUNDS["beta"], size=num_simulations),
            rng.uniform(*BOUNDS["gamma"], size=num_simulations),
        ]
    ).astype(np.float32)
    theta_eval = np.column_stack(
        [
            rng.uniform(*BOUNDS["beta"], size=n_eval),
            rng.uniform(*BOUNDS["gamma"], size=n_eval),
        ]
    ).astype(np.float32)

    train_data = simulate_regime(
        model,
        theta_train,
        n_agents=n_agents,
        steps=steps,
        i0_frac=i0_frac,
        batch_size=batch_size,
        seed=seed,
        prefer_gpu=prefer_gpu,
    )
    eval_data = simulate_regime(
        model,
        theta_eval,
        n_agents=n_agents,
        steps=steps,
        i0_frac=i0_frac,
        batch_size=batch_size,
        seed=seed + 2024,
        prefer_gpu=prefer_gpu,
    )

    print(
        f"Device: sim={'gpu' if prefer_gpu else 'cpu'}, sbi={sbi_device} | "
        f"N={n_agents:,}, steps={steps}, i0_frac={i0_frac} | "
        f"train={num_simulations:,} ({train_data['sim_seconds']:.2f}s), "
        f"eval={n_eval} ({eval_data['sim_seconds']:.2f}s)"
    )
    print(
        f"Eval split: extinct={int(eval_data['is_extinct'].sum())}, "
        f"epidemic={int(eval_data['is_epidemic'].sum())}, "
        f"intermediate={int((~eval_data['is_extinct'] & ~eval_data['is_epidemic']).sum())}"
    )

    eval_r0 = AVG_DEGREE * theta_eval[:, 0] / theta_eval[:, 1]
    ext_indices = np.where(eval_data["is_extinct"])[0]
    epi_indices = np.where(eval_data["is_epidemic"])[0]
    ext_idx = int(ext_indices[np.argmax(eval_r0[ext_indices])]) if ext_indices.size else 0
    epi_idx = int(epi_indices[0]) if epi_indices.size else 0

    low_t = torch.tensor([BOUNDS["beta"][0], BOUNDS["gamma"][0]], dtype=torch.float32, device=sbi_device)
    high_t = torch.tensor([BOUNDS["beta"][1], BOUNDS["gamma"][1]], dtype=torch.float32, device=sbi_device)
    prior = BoxUniform(low=low_t, high=high_t)
    theta_train_t = torch.tensor(theta_train, dtype=torch.float32, device=sbi_device)
    theta_eval_t = torch.tensor(theta_eval, dtype=torch.float32, device=sbi_device)

    results: dict[tuple[str, str], dict[str, Any]] = {}
    for rep in ("summaries_9", "summaries_11", "raw_i_frac"):
        x_train_t = torch.tensor(train_data["reps"][rep], dtype=torch.float32, device=sbi_device)
        x_eval_t = torch.tensor(eval_data["reps"][rep], dtype=torch.float32, device=sbi_device)
        for flow in ("maf", "nsf"):
            gc.collect()
            torch.manual_seed(seed)
            if rep == "raw_i_frac":
                emb = embedding_nets.CausalCNNEmbedding(
                    input_shape=(steps,),
                    num_conv_layers=num_conv_layers,
                    pool_kernel_size=2,
                    output_dim=16,
                )
                cfg = (
                    neural_nets.MAFConfig(embedding_net=emb, z_score_condition="none")
                    if flow == "maf"
                    else neural_nets.NSFConfig(embedding_net=emb, z_score_condition="none")
                )
            else:
                cfg = neural_nets.MAFConfig() if flow == "maf" else neural_nets.NSFConfig()

            inference = NPE(prior=prior, density_estimator=cfg, device=sbi_device)
            inference = inference.append_simulations(theta_train_t, x_train_t)
            t0 = time.perf_counter()
            density_est = inference.train(
                stop_after_epochs=stop_after_epochs,
                max_num_epochs=max_epochs,
                show_train_summary=False,
            )
            train_sec = time.perf_counter() - t0
            posterior = inference.build_posterior(density_est)

            means = np.empty((n_eval, 2), dtype=np.float64)
            ranks = np.empty((n_eval, 2), dtype=np.float64)
            cov = {lv: np.zeros((n_eval, 2), dtype=bool) for lv in (0.50, 0.90, 0.95)}
            case_samples: dict[int, np.ndarray] = {}

            for i in range(n_eval):
                samp = (
                    posterior.sample(
                        (num_posterior_samples,),
                        x=x_eval_t[i],
                        show_progress_bars=False,
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )
                means[i] = samp.mean(axis=0)
                ranks[i, 0] = np.mean(samp[:, 0] < theta_eval[i, 0])
                ranks[i, 1] = np.mean(samp[:, 1] < theta_eval[i, 1])
                for lv in (0.50, 0.90, 0.95):
                    alpha = 1.0 - lv
                    lo = np.quantile(samp, alpha / 2.0, axis=0)
                    hi = np.quantile(samp, 1.0 - alpha / 2.0, axis=0)
                    cov[lv][i] = (theta_eval[i] >= lo) & (theta_eval[i] <= hi)
                if i in (epi_idx, ext_idx):
                    case_samples[i] = samp

            _, p_beta = ks_uniform_pvalue(ranks[:, 0])
            _, p_gamma = ks_uniform_pvalue(ranks[:, 1])
            tarp_atc: float | None = None
            try:
                ecp, alpha_grid = diagnostics.run_tarp(
                    theta_eval_t,
                    x_eval_t,
                    posterior,
                    num_posterior_samples=num_posterior_samples,
                    show_progress_bar=False,
                )
                try:
                    atc_val, _ = diagnostics.check_tarp(
                        ecp, alpha_grid, num_tarp_samples=n_eval
                    )
                except TypeError:
                    atc_val, _ = diagnostics.check_tarp(ecp, alpha_grid)
                tarp_atc = float(atc_val)
            except Exception:
                tarp_atc = None

            entry = {
                "train_seconds": train_sec,
                "sbc_beta_p": p_beta,
                "sbc_gamma_p": p_gamma,
                "tarp_atc": tarp_atc,
                "ranks": ranks,
                "case_samples": case_samples,
                "all": _subset_metrics(np.ones(n_eval, dtype=bool), cov, means, theta_eval),
                "epidemic": _subset_metrics(eval_data["is_epidemic"], cov, means, theta_eval),
                "extinct": _subset_metrics(eval_data["is_extinct"], cov, means, theta_eval),
            }
            results[(rep, flow)] = entry

            epi_rmse = entry["epidemic"].get("beta", {}).get("rmse")
            ext_cov = entry["extinct"].get("beta", {}).get("cov_95")
            epi_rmse_str = f"{epi_rmse:.5f}" if epi_rmse is not None else "n/a"
            ext_cov_str = f"{ext_cov:.3f}" if ext_cov is not None else "n/a"
            tarp_str = f"{tarp_atc:+.3f}" if tarp_atc is not None else "n/a"
            print(
                f"  {rep:12s} | {flow.upper():3s} | train={train_sec:5.2f}s | "
                f"epi_beta_RMSE={epi_rmse_str} | ext_beta_cov95={ext_cov_str} | "
                f"SBC_p=({p_beta:.2f}, {p_gamma:.2f}) | TARP_ATC={tarp_str}"
            )

    print(
        f"\nCase study — epidemic draw #{epi_idx} "
        f"(beta={theta_eval[epi_idx, 0]:.4f}, gamma={theta_eval[epi_idx, 1]:.4f}, R0={eval_r0[epi_idx]:.2f}):"
    )
    for flow in ("maf", "nsf"):
        s = results[("summaries_11", flow)]["case_samples"][epi_idx]
        lo, hi = np.quantile(s[:, 0], [0.025, 0.975])
        print(f"  summaries_11 + {flow.upper()}: beta mean={s[:, 0].mean():.4f} 95% CI=[{lo:.4f}, {hi:.4f}]")

    print(
        f"Case study — highest-R0 extinct draw #{ext_idx} "
        f"(beta={theta_eval[ext_idx, 0]:.4f}, gamma={theta_eval[ext_idx, 1]:.4f}, R0={eval_r0[ext_idx]:.2f}):"
    )
    for flow in ("maf", "nsf"):
        s = results[("summaries_11", flow)]["case_samples"][ext_idx]
        lo, hi = np.quantile(s[:, 0], [0.025, 0.975])
        print(f"  summaries_11 + {flow.upper()}: beta mean={s[:, 0].mean():.4f} 95% CI=[{lo:.4f}, {hi:.4f}]")

    two_ch_result: dict[str, Any] | None = None
    if include_2ch:
        print("\nPublic API demo: am.sbi_batch_calibrate on 2-channel [I_frac, R_frac] (B, 2, T)...")
        obs_2ch = am.batch_simulate(
            model,
            [float(theta_eval[epi_idx, 0]), float(theta_eval[epi_idx, 1])],
            ["beta", "gamma"],
            two_channel_ir,
            n_agents=n_agents,
            steps=steps,
            fixed_params={"i0_frac": i0_frac},
            seed=seed + 100,
            prefer_gpu=prefer_gpu,
        )
        emb_2ch = embedding_nets.CausalCNNEmbedding(
            input_shape=(steps,),
            in_channels=2,
            num_conv_layers=num_conv_layers,
            pool_kernel_size=2,
            output_dim=16,
        )
        res_2ch = am.sbi_batch_calibrate(
            model,
            BOUNDS,
            two_channel_ir,
            obs_2ch,
            n_agents=n_agents,
            steps=steps,
            num_simulations=min(num_simulations, 128 if small else 1_000),
            rounds=1,
            batch_size=batch_size,
            fixed_params={"i0_frac": i0_frac},
            num_posterior_samples=num_posterior_samples,
            density_estimator=neural_nets.NSFConfig(embedding_net=emb_2ch, z_score_condition="none"),
            training_kwargs={"max_num_epochs": min(max_epochs, 10 if small else 80)},
            seed=seed,
            prefer_gpu=prefer_gpu,
            sbi_device=sbi_device,
        )
        two_ch_result = {
            "obs_shape": list(obs_2ch.shape),
            "posterior_mean": res_2ch.posterior_mean,
            "train_seconds": res_2ch.training_seconds,
        }
        print(f"  obs_shape={obs_2ch.shape} | posterior_mean={res_2ch.posterior_mean}")

    if save_plots is not None:
        _save_plots(save_plots, eval_data, results, epi_idx, ext_idx, steps)
        print(f"\nSaved plots to {save_plots}")

    print(
        "\nNote: Choose the density estimator (MAF vs. NSF) separately from device placement "
        "(cpu vs. cuda). Spline flows (NSF) handle skewed/bimodal extinction posteriors better "
        "than MAF, while compact flows are often just as fast on CPU as on a GPU."
    )
    return {"eval_data": eval_data, "results": results, "two_ch_result": two_ch_result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", action="store_true", help="Quick CPU-friendly budget.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--save-plots",
        type=Path,
        default=None,
        help="Optional directory to save diagnostic PNG figures.",
    )
    parser.add_argument(
        "--include-2ch",
        action="store_true",
        help="Also run am.sbi_batch_calibrate with a 2-channel [I_frac, R_frac] CausalCNNEmbedding.",
    )
    args = parser.parse_args()
    run_experiment(
        small=args.small,
        seed=args.seed,
        save_plots=args.save_plots,
        include_2ch=args.include_2ch,
    )


if __name__ == "__main__":
    main()
