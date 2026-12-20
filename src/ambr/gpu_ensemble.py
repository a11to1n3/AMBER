"""GPU-batched ensemble runner for AMBER (CuPy, NumPy fallback).

Runs ``B`` independent simulations -- different parameter sets and/or seeds --
as a single ``(B, N)`` tensor batch. This is the natural GPU upgrade for
calibration / sensitivity analysis / parameter sweeps (``Experiment``,
``SMACOptimizer``, ``ParallelRunner``), where you evaluate thousands of small
replicate runs: batching collapses ``B*steps`` kernel launches into ``steps``,
saturates the device. Throughput gains vs serial looping are largest when each
individual run is small (the calibration regime); treat large "× vs loop"
figures as **exploratory / hardware-dependent**, not a guaranteed product claim.

A *batched model* implements three methods over ``(B, N)`` arrays from the
active array module (CuPy on GPU, else NumPy):

    setup(B, N, params, rng)  -> state   (dict of (B, N) arrays)
    step(state, params, rng)  -> state
    record(state)             -> dict of per-run metrics, each shape (B,)

where ``params`` maps ``name -> (B, 1)`` array (one value per run, broadcast
over the N agents). The runner stacks each recorded metric into a ``(B, steps)``
trajectory -- so a calibration loss against a target curve is one more batched
tensor op over all B candidates at once.
"""

from dataclasses import dataclass
import inspect
import time
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as _np

from .gpu import GPU_AVAILABLE, get_array_module, to_host


def _module_for(arr: Any):
    """Return CuPy if ``arr`` is a CuPy array, else NumPy."""
    if getattr(type(arr), "__module__", "").split(".")[0] == "cupy":
        import cupy as cp

        return cp
    return _np


def _to_numpy_float32(value: Any) -> _np.ndarray:
    """Convert a NumPy array, list, CuPy array, or PyTorch tensor to float32 ndarray."""
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        return _np.asarray(value.detach().cpu().numpy(), dtype=_np.float32)
    return _np.asarray(to_host(value), dtype=_np.float32)


class GPUEnsembleRunner:
    """Run a batched model's ``B`` simulations together as a ``(B, N)`` batch."""

    def __init__(self, model):
        self.model = model

    def run(
        self,
        n_agents: int,
        steps: int,
        params: Dict,
        seed: int = 0,
        *,
        prefer_gpu: bool = True,
    ) -> Dict:
        """Run ``B`` simulations (``B = len`` of each param array) for ``steps``.

        Returns a dict ``metric -> (B, steps)`` array of per-run trajectories.
        """
        if not params:
            raise ValueError("params must contain at least one parameter array")
        names = list(params)
        lengths = {k: len(params[k]) for k in names}
        B = lengths[names[0]]
        if B <= 0:
            raise ValueError("parameter arrays must be non-empty")
        if any(length != B for length in lengths.values()):
            raise ValueError(f"all parameter arrays must have equal length, got {lengths}")

        xp = get_array_module(prefer_gpu=prefer_gpu)
        pb = {k: xp.asarray(v, dtype=xp.float32).reshape(B, 1) for k, v in params.items()}
        rng = xp.random.default_rng(seed)

        state = self.model.setup(B, n_agents, pb, rng)
        traj: Dict[str, list] = {}
        for _ in range(steps):
            state = self.model.step(state, pb, rng)
            rec = self.model.record(state)
            if not traj:
                traj = {k: [] for k in rec}
            for k, v in rec.items():
                traj[k].append(v)
        return {k: xp.stack(v, axis=1) for k, v in traj.items()}


class BatchedWellMixedSIR:
    """Reference batched model: well-mixed (mean-field) SIR.

    Per agent, per run: a susceptible becomes infected with probability
    ``beta * I_fraction`` (force of infection), an infected recovers with
    probability ``gamma``. Per-run parameters ``beta``, ``gamma``,
    ``i0_frac`` are ``(B, 1)`` arrays. This is the canonical curve-fitting
    target in epidemiology and batches perfectly (O(B*N) per step).
    """

    S = 0
    INFECTED = 1
    R = 2

    def setup(self, B, N, params, rng):
        xp = _module_for(params["i0_frac"])
        idx = xp.arange(N, dtype=xp.float32).reshape(1, N)
        seeded = idx < (params["i0_frac"] * N)            # (B, N) bool
        return {
            "status": xp.where(seeded, self.INFECTED, self.S).astype(xp.int8),
            "N": N,
        }

    def step(self, state, params, rng):
        xp = _module_for(state["status"])
        status = state["status"]
        i_frac = (status == self.INFECTED).mean(axis=1, keepdims=True)  # (B, 1)
        p_inf = params["beta"] * i_frac
        d_inf = rng.random(status.shape, dtype=xp.float32)
        d_rec = rng.random(status.shape, dtype=xp.float32)
        new_inf = (status == self.S) & (d_inf < p_inf)
        new_rec = (status == self.INFECTED) & (d_rec < params["gamma"])
        status = xp.where(new_inf, xp.int8(self.INFECTED), status)
        status = xp.where(new_rec, xp.int8(self.R), status)
        return {"status": status, "N": state["N"]}

    def record(self, state):
        return {"I_frac": (state["status"] == self.INFECTED).mean(axis=1)}


def batch_simulate(
    model,
    theta: Any,
    param_names: Sequence[str],
    summary_fn: Callable[[Dict], Any],
    n_agents: int,
    steps: int,
    *,
    batch_size: int = 256,
    fixed_params: Optional[Dict[str, float]] = None,
    seed: int = 0,
    prefer_gpu: bool = True,
) -> _np.ndarray:
    """Evaluate a batched model on parameter matrix ``theta`` in GPU-sized chunks.

    Works with NumPy arrays, Python sequences, CuPy arrays, or PyTorch tensors
    without requiring ``torch`` or ``sbi`` to be installed.

    Args:
        model: a batched model implementing ``setup``, ``step``, and ``record``.
        theta: 1D ``(D,)`` or 2D ``(M, D)`` array-like of parameter vectors.
        param_names: names corresponding to the ``D`` columns of ``theta``.
        summary_fn: ``trajectories -> (B, K)`` (or ``(B,)``) summary statistics.
        n_agents: number of agents per simulation.
        steps: number of time steps per simulation.
        batch_size: maximum number of simulations per device pass.
        fixed_params: parameters held constant across all simulations.
        seed: base RNG seed; chunk ``i`` runs with ``seed + i``.
        prefer_gpu: use CuPy when available if ``True``, else force NumPy.

    Returns:
        ``float32`` NumPy array of shape ``(K,)`` for 1D ``theta`` or ``(M, K)``
        for 2D ``theta``.
    """
    names = list(param_names)
    if not names:
        raise ValueError("param_names must be non-empty")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    arr = _to_numpy_float32(theta)
    single = arr.ndim == 1
    if single:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"theta must be 1D or 2D, got shape {arr.shape}")
    if arr.shape[1] != len(names):
        raise ValueError(
            f"theta has {arr.shape[1]} columns, expected {len(names)} for {names}"
        )
    if arr.shape[0] == 0:
        raise ValueError("theta must contain at least one parameter vector")

    runner = GPUEnsembleRunner(model)
    fixed = fixed_params or {}
    chunks: list[_np.ndarray] = []
    n_features: Optional[int] = None

    for chunk_idx, start in enumerate(range(0, arr.shape[0], batch_size)):
        end = min(start + batch_size, arr.shape[0])
        size = end - start
        params = {nm: arr[start:end, j] for j, nm in enumerate(names)}
        for k, v in fixed.items():
            params[k] = _np.full(size, v, dtype=_np.float32)

        trajectories = runner.run(
            n_agents, steps, params, seed=seed + chunk_idx, prefer_gpu=prefer_gpu
        )
        summary = _to_numpy_float32(summary_fn(trajectories))
        if summary.ndim == 1:
            summary = summary.reshape(size, 1)
        if summary.ndim != 2 or summary.shape[0] != size:
            raise ValueError(
                f"summary_fn must return shape ({size}, K) or ({size},), got {summary.shape}"
            )
        if n_features is None:
            n_features = int(summary.shape[1])
        elif summary.shape[1] != n_features:
            raise ValueError(
                f"summary_fn returned inconsistent feature count: {summary.shape[1]} vs {n_features}"
            )
        chunks.append(summary)

    out = _np.concatenate(chunks, axis=0).astype(_np.float32, copy=False)
    return out[0] if single else out


@dataclass
class SBICalibrationResult:
    """Result from :func:`sbi_batch_calibrate`."""

    param_names: Tuple[str, ...]
    samples: Dict[str, _np.ndarray]
    samples_array: _np.ndarray
    posterior_mean: Dict[str, float]
    posterior_std: Dict[str, float]
    posterior_median: Dict[str, float]
    posterior: Any
    theta: _np.ndarray
    x: _np.ndarray
    num_simulations: int
    rounds: int
    simulation_seconds: float
    training_seconds: float
    device: str

    def credible_interval(self, alpha: float = 0.05) -> Dict[str, Tuple[float, float]]:
        """Return equal-tailed ``(1 - alpha)`` credible intervals per parameter."""
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
        lo = alpha / 2.0
        hi = 1.0 - lo
        return {
            name: (
                float(_np.quantile(vals, lo)),
                float(_np.quantile(vals, hi)),
            )
            for name, vals in self.samples.items()
        }


def _resolve_sbi_density_estimator(spec: Any) -> Any:
    """Map string shorthands to ``sbi.neural_nets`` config objects when available."""
    if not isinstance(spec, str):
        return spec
    config_names = {
        "nsf": "NSFConfig",
        "maf": "MAFConfig",
        "mdn": "MDNConfig",
        "made": "MADEConfig",
        "zuko_nsf": "ZukoNSFConfig",
        "zuko_maf": "ZukoMAFConfig",
    }
    cls_name = config_names.get(spec.lower())
    if cls_name is None:
        return spec
    try:
        from sbi import neural_nets

        cfg_cls = getattr(neural_nets, cls_name, None)
        return cfg_cls() if cfg_cls is not None else spec
    except Exception:
        return spec


def sbi_batch_calibrate(
    model,
    param_bounds: Dict[str, Tuple[float, float]],
    summary_fn: Callable[[Dict], Any],
    observed: Any,
    n_agents: int,
    steps: int,
    *,
    num_simulations: int = 2000,
    rounds: int = 1,
    batch_size: int = 256,
    fixed_params: Optional[Dict[str, float]] = None,
    num_posterior_samples: int = 2000,
    density_estimator: Any = "nsf",
    training_kwargs: Optional[Dict[str, Any]] = None,
    seed: int = 0,
    prefer_gpu: bool = True,
    sbi_device: str = "cpu",
    quiet: bool = True,
) -> SBICalibrationResult:
    """Calibrate a batched AMBER model using Simulation-Based Inference (NPE).

    Uses ``sbi``'s Neural Posterior Estimation (``NPE``) with AMBER's
    :class:`GPUEnsembleRunner` supplying batched ``(batch_size, n_agents)``
    simulations. With ``rounds=1``, the resulting posterior is amortized and can
    be re-queried on new observations with zero additional simulations via
    ``result.posterior.sample((n,), x=new_obs)``. With ``rounds > 1``, it runs
    sequential NPE focused around ``observed``.

    Requires the optional ``sbi`` extra: ``pip install 'ambr[sbi]'``.
    """
    try:
        import torch
        from sbi.utils import BoxUniform
        try:
            from sbi.inference import NPE as _NPE
        except ImportError:  # pragma: no cover - older sbi releases
            from sbi.inference import SNPE as _NPE
    except ImportError as e:
        raise ImportError(
            "sbi_batch_calibrate requires `sbi` and `torch`. "
            "Install with: pip install 'ambr[sbi]'"
        ) from e

    if not param_bounds:
        raise ValueError("param_bounds must contain at least one parameter")
    names = tuple(param_bounds)
    for name, bounds in param_bounds.items():
        if len(bounds) != 2 or not (float(bounds[0]) < float(bounds[1])):
            raise ValueError(
                f"bounds for {name!r} must be (low, high) with low < high, got {bounds}"
            )
    if num_simulations < 1:
        raise ValueError(f"num_simulations must be >= 1, got {num_simulations}")
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if num_posterior_samples < 1:
        raise ValueError(
            f"num_posterior_samples must be >= 1, got {num_posterior_samples}"
        )

    obs_np = _to_numpy_float32(observed).reshape(-1)
    if obs_np.size == 0 or not bool(_np.all(_np.isfinite(obs_np))):
        raise ValueError("observed must be a non-empty array of finite values")

    torch.manual_seed(seed)
    low_t = torch.tensor(
        [float(param_bounds[nm][0]) for nm in names], dtype=torch.float32, device=sbi_device
    )
    high_t = torch.tensor(
        [float(param_bounds[nm][1]) for nm in names], dtype=torch.float32, device=sbi_device
    )
    prior = BoxUniform(low=low_t, high=high_t)
    x_o = torch.tensor(obs_np, dtype=torch.float32, device=sbi_device)

    npe_params = inspect.signature(_NPE.__init__).parameters
    resolved_estimator = _resolve_sbi_density_estimator(density_estimator)
    npe_kwargs: Dict[str, Any] = {"prior": prior, "density_estimator": resolved_estimator}
    if "device" in npe_params:
        npe_kwargs["device"] = sbi_device
    inference = _NPE(**npe_kwargs)

    train_kw = dict(training_kwargs or {})
    if "show_train_summary" not in train_kw:
        train_params = inspect.signature(inference.train).parameters
        if "show_train_summary" in train_params:
            train_kw["show_train_summary"] = not quiet

    sample_kw: Dict[str, Any] = {}
    proposal = prior
    posterior = None
    all_theta: list[_np.ndarray] = []
    all_x: list[_np.ndarray] = []
    sim_seconds = 0.0
    train_seconds = 0.0

    for round_idx in range(rounds):
        if round_idx == 0:
            theta_t = proposal.sample((num_simulations,))
        else:
            assert posterior is not None
            sample_params = inspect.signature(proposal.sample).parameters
            if "show_progress_bars" in sample_params:
                sample_kw["show_progress_bars"] = not quiet
            theta_t = proposal.sample((num_simulations,), **sample_kw)

        t0 = time.perf_counter()
        x_np = batch_simulate(
            model,
            theta_t,
            names,
            summary_fn,
            n_agents,
            steps,
            batch_size=batch_size,
            fixed_params=fixed_params,
            seed=seed + round_idx * 1_000_003,
            prefer_gpu=prefer_gpu,
        )
        sim_seconds += time.perf_counter() - t0

        if not bool(_np.all(_np.isfinite(x_np))):
            raise ValueError(
                f"summary_fn produced non-finite values in round {round_idx}"
            )
        if x_np.shape[1] != obs_np.size:
            raise ValueError(
                f"summary_fn returned {x_np.shape[1]} features, "
                f"expected {obs_np.size} to match observed"
            )

        theta_np = _to_numpy_float32(theta_t)
        all_theta.append(theta_np)
        all_x.append(x_np)

        x_t = torch.tensor(x_np, dtype=torch.float32, device=sbi_device)
        theta_dev = theta_t.to(device=sbi_device, dtype=torch.float32)
        if rounds > 1:
            inference = inference.append_simulations(theta_dev, x_t, proposal=proposal)
        else:
            inference = inference.append_simulations(theta_dev, x_t)

        t1 = time.perf_counter()
        density_est = inference.train(**train_kw)
        train_seconds += time.perf_counter() - t1

        posterior = inference.build_posterior(density_est)
        if round_idx + 1 < rounds:
            proposal = posterior.set_default_x(x_o)

    assert posterior is not None
    post_params = inspect.signature(posterior.sample).parameters
    final_sample_kw: Dict[str, Any] = {"x": x_o}
    if "show_progress_bars" in post_params:
        final_sample_kw["show_progress_bars"] = not quiet
    samples_arr = _to_numpy_float32(
        posterior.sample((num_posterior_samples,), **final_sample_kw)
    )
    samples = {nm: samples_arr[:, j] for j, nm in enumerate(names)}
    theta_all = _np.concatenate(all_theta, axis=0)
    x_all = _np.concatenate(all_x, axis=0)

    return SBICalibrationResult(
        param_names=names,
        samples=samples,
        samples_array=samples_arr,
        posterior_mean={nm: float(_np.mean(samples[nm])) for nm in names},
        posterior_std={nm: float(_np.std(samples[nm])) for nm in names},
        posterior_median={nm: float(_np.median(samples[nm])) for nm in names},
        posterior=posterior,
        theta=theta_all,
        x=x_all,
        num_simulations=int(theta_all.shape[0]),
        rounds=rounds,
        simulation_seconds=sim_seconds,
        training_seconds=train_seconds,
        device="gpu" if (prefer_gpu and GPU_AVAILABLE) else "cpu",
    )


def smac_batch_calibrate(
    model,
    param_bounds: Dict[str, Tuple[float, float]],
    loss_fn: Callable[[Dict], Any],
    n_agents: int,
    steps: int,
    *,
    rounds: int = 8,
    batch_size: int = 64,
    fixed_params: Optional[Dict[str, float]] = None,
    seed: int = 0,
    quiet: bool = True,
) -> Tuple[Optional[Dict[str, float]], list]:
    """Batched Bayesian calibration: SMAC + the GPU ensemble.

    Each round, SMAC's ask/tell interface proposes ``batch_size`` distinct
    configurations; :class:`GPUEnsembleRunner` evaluates *all of them in one
    GPU pass* as a ``(batch_size, N)`` tensor; the per-run losses are told back
    so SMAC's surrogate improves for the next round. This combines SMAC's
    sample-efficient search with GPU batch throughput -- ``rounds * batch_size``
    evaluations in only ``rounds`` sequential model-update steps and ``rounds``
    GPU launches.

    Args:
        model: a batched model (see module docstring).
        param_bounds: ``name -> (low, high)`` for the calibrated parameters.
        loss_fn: ``trajectories -> (B,)`` per-run losses (e.g. SSE vs a target).
        fixed_params: parameters held constant across all runs.
        rounds, batch_size: search budget (total evals = rounds * batch_size).

    Returns ``(best_config, history)`` where history is the per-round best loss.
    """
    try:
        from ConfigSpace import ConfigurationSpace, Float
        from smac import HyperparameterOptimizationFacade, Scenario
        from smac.runhistory import TrialValue
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError(
            "smac_batch_calibrate requires `smac` and `ConfigSpace`. "
            "Install with: pip install smac"
        ) from e

    if quiet:
        import logging
        logging.getLogger("smac").setLevel(logging.ERROR)

    runner = GPUEnsembleRunner(model)
    names = list(param_bounds)
    fixed = fixed_params or {}

    cs = ConfigurationSpace(seed=seed)
    cs.add([Float(name, bounds) for name, bounds in param_bounds.items()])
    scenario = Scenario(cs, n_trials=rounds * batch_size, deterministic=True, seed=seed)
    smac = HyperparameterOptimizationFacade(
        scenario, lambda config, seed=0: 0.0, overwrite=True
    )

    history = []
    for _ in range(rounds):
        infos = [smac.ask() for _ in range(batch_size)]
        params = {nm: _np.array([info.config[nm] for info in infos], dtype=_np.float64)
                  for nm in names}
        for k, v in fixed.items():
            params[k] = _np.full(batch_size, v, dtype=_np.float64)

        trajectories = runner.run(n_agents, steps, params)
        losses = to_host(loss_fn(trajectories))
        for info, loss in zip(infos, losses):
            smac.tell(info, TrialValue(cost=float(loss)))
        history.append(float(min(losses)))

    incumbent = smac.intensifier.get_incumbent()
    best = dict(incumbent) if incumbent is not None else None
    return best, history
