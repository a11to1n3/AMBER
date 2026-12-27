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
import concurrent.futures
import inspect
import multiprocessing
import pickle
import time
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as _np

from .base import BaseModel
from .gpu import GPU_AVAILABLE, get_array_module, to_host


def _module_for(arr: Any):
    """Return CuPy if ``arr`` is a CuPy array, else NumPy."""
    if getattr(type(arr), "__module__", "").split(".")[0] == "cupy":
        import cupy as cp

        return cp
    return _np


def _first_param_array(params: Dict[str, Any]) -> Any:
    """Return the first parameter array so array-module detection works on any subset."""
    if not params:
        raise ValueError("params must contain at least one parameter array")
    return next(iter(params.values()))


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
        st = state["status"]
        return {
            "S_frac": (st == self.S).mean(axis=1),
            "I_frac": (st == self.INFECTED).mean(axis=1),
            "R_frac": (st == self.R).mean(axis=1),
        }


def _is_ambr_model_class(model: Any) -> bool:
    """Return True when ``model`` is an ``am.Model`` / ``BaseModel`` subclass."""
    return isinstance(model, type) and issubclass(model, BaseModel)


def _run_single_ambr_model(
    task: Tuple[type, Dict[str, Any], Callable[[Any], Any], str, Optional[Dict[str, Any]]],
) -> _np.ndarray:
    """Top-level picklable worker that evaluates one ``am.Model`` run."""
    model_cls, run_params, summary_fn, model_device, run_kwargs = task
    instance = model_cls(run_params)
    if model_device == "gpu":
        instance = instance.gpu()
    results = instance.run(**(run_kwargs or {}))
    summary = _to_numpy_float32(summary_fn(results))
    if summary.ndim == 0:
        return summary.reshape(1)
    if summary.size == 0:
        raise ValueError(
            f"summary_fn returned an empty array with shape {summary.shape}"
        )
    if summary.ndim == 1:
        return summary
    if summary.ndim == 2 and summary.shape[0] == 1:
        return summary[0]
    return summary


def _batch_simulate_ambr_model(
    model_cls: type,
    arr: _np.ndarray,
    names: list[str],
    summary_fn: Callable[[Any], Any],
    n_agents: Optional[int],
    steps: Optional[int],
    *,
    fixed_params: Optional[Dict[str, Any]],
    seed: int,
    n_workers: int,
    n_agents_param: str,
    model_device: str,
    run_kwargs: Optional[Dict[str, Any]],
    single: bool,
) -> _np.ndarray:
    """Evaluate an ordinary ``am.Model`` subclass over parameter matrix ``arr``."""
    if n_workers < 1:
        raise ValueError(f"n_workers must be >= 1, got {n_workers}")
    if model_device not in ("cpu", "gpu"):
        raise ValueError(f"model_device must be 'cpu' or 'gpu', got {model_device!r}")

    fixed = dict(fixed_params or {})
    tasks: list[Tuple[type, Dict[str, Any], Callable[[Any], Any], str, Optional[Dict[str, Any]]]] = []
    for i in range(arr.shape[0]):
        run_params: Dict[str, Any] = dict(fixed)
        if n_agents is not None and n_agents_param not in run_params and n_agents_param not in names:
            run_params[n_agents_param] = int(n_agents)
        if steps is not None and "steps" not in names:
            run_params["steps"] = int(steps)
        for j, nm in enumerate(names):
            run_params[nm] = float(arr[i, j])
        run_params["seed"] = int(seed) + i
        run_params.setdefault("show_progress", False)
        tasks.append((model_cls, run_params, summary_fn, model_device, run_kwargs))

    if n_workers == 1:
        rows = [_run_single_ambr_model(task) for task in tasks]
    else:
        try:
            pickle.dumps((model_cls, summary_fn, fixed, run_kwargs))
        except (pickle.PicklingError, AttributeError, TypeError) as exc:
            raise TypeError(
                "Parallel am.Model simulation (n_workers > 1) requires the model class, "
                "summary_fn, fixed_params, and run_kwargs to be picklable (defined at module "
                "top level). Define them at module scope or pass n_workers=1."
            ) from exc
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=n_workers, mp_context=ctx
        ) as pool:
            rows = list(pool.map(_run_single_ambr_model, tasks))

    feature_shape = rows[0].shape
    for row in rows[1:]:
        if row.shape != feature_shape:
            if len(feature_shape) == 1 and row.ndim == 1:
                raise ValueError(
                    f"summary_fn returned inconsistent feature count: {row.shape[0]} vs {feature_shape[0]}"
                )
            raise ValueError(
                f"summary_fn returned inconsistent feature shape: {row.shape} vs {feature_shape}"
            )
    out = _np.stack(rows, axis=0).astype(_np.float32, copy=False)
    return out[0] if single else out


def _normalize_network_edges(
    edges: Any,
    *,
    n_nodes: Optional[int] = None,
    directed: Optional[bool] = None,
) -> Tuple[int, bool, _np.ndarray, _np.ndarray]:
    """Normalize AMBER, NetworkX, or edge-list inputs into deduplicated ``int32`` CSR edges."""
    if hasattr(edges, "graph") and hasattr(edges.graph, "edges") and hasattr(edges.graph, "nodes"):
        edges = edges.graph

    if hasattr(edges, "_rows") and hasattr(edges, "_directed"):
        row_data = edges._rows("out")
        src = _np.asarray(row_data["rows"], dtype=_np.int64)
        dst = _np.asarray(row_data["indices"], dtype=_np.int64)
        inferred_n = len(row_data["ids"])
        is_dir = bool(edges._directed) if directed is None else bool(directed)
        resolved_n = inferred_n if n_nodes is None else int(n_nodes)
    elif hasattr(edges, "nodes") and hasattr(edges, "edges") and hasattr(edges, "is_directed"):
        nodes = list(edges.nodes())
        node_map = {node: idx for idx, node in enumerate(nodes)}
        raw_pairs = [(node_map[u], node_map[v]) for u, v in edges.edges()]
        if raw_pairs:
            pair_arr = _np.asarray(raw_pairs, dtype=_np.int64)
            src, dst = pair_arr[:, 0], pair_arr[:, 1]
        else:
            src = _np.empty(0, dtype=_np.int64)
            dst = _np.empty(0, dtype=_np.int64)
        is_dir = bool(edges.is_directed()) if directed is None else bool(directed)
        resolved_n = len(nodes) if n_nodes is None else int(n_nodes)
    elif isinstance(edges, tuple) and len(edges) == 2:
        src = _np.asarray(edges[0], dtype=_np.int64).reshape(-1)
        dst = _np.asarray(edges[1], dtype=_np.int64).reshape(-1)
        if src.shape != dst.shape:
            raise ValueError(
                f"edge source and target arrays must have the same length, got {src.shape} and {dst.shape}"
            )
        is_dir = False if directed is None else bool(directed)
        if n_nodes is not None:
            resolved_n = int(n_nodes)
        elif src.size:
            resolved_n = int(max(int(src.max()), int(dst.max()))) + 1
        else:
            raise ValueError("n_nodes must be provided when constructing from an empty edge list")
    else:
        pair_arr = _np.asarray(edges, dtype=_np.int64)
        if pair_arr.size == 0:
            src = _np.empty(0, dtype=_np.int64)
            dst = _np.empty(0, dtype=_np.int64)
        elif pair_arr.ndim == 2 and pair_arr.shape[1] == 2:
            src, dst = pair_arr[:, 0], pair_arr[:, 1]
        else:
            raise ValueError(
                "edges must be an am.Network, NetworkEnvironment, NetworkX graph, "
                "(src, dst) 2-tuple, or shape (E, 2) sequence of pairs"
            )
        is_dir = False if directed is None else bool(directed)
        if n_nodes is not None:
            resolved_n = int(n_nodes)
        elif src.size:
            resolved_n = int(max(int(src.max()), int(dst.max()))) + 1
        else:
            raise ValueError("n_nodes must be provided when constructing from an empty edge list")

    if resolved_n < 1:
        raise ValueError(f"n_nodes must be >= 1, got {resolved_n}")
    if src.size:
        if int(src.min()) < 0 or int(dst.min()) < 0:
            raise ValueError("edge endpoints must be non-negative")
        if int(src.max()) >= resolved_n or int(dst.max()) >= resolved_n:
            raise ValueError(f"edge endpoints must lie in [0, {resolved_n})")
        keep = src != dst
        src, dst = src[keep], dst[keep]
    if src.size and not is_dir:
        src, dst = _np.concatenate([src, dst]), _np.concatenate([dst, src])
    if src.size:
        keys = src * resolved_n + dst
        uniq = _np.unique(keys)
        src_i32 = (uniq // resolved_n).astype(_np.int32)
        dst_i32 = (uniq % resolved_n).astype(_np.int32)
    else:
        src_i32 = _np.empty(0, dtype=_np.int32)
        dst_i32 = _np.empty(0, dtype=_np.int32)
    return resolved_n, is_dir, src_i32, dst_i32


class BatchedNetworkSIR:
    """Reference batched model: SIR contagion on a static sparse network.

    Accepts an :class:`~ambr.Network`, :class:`~ambr.NetworkEnvironment`,
    NetworkX graph, ``(src, dst)`` tuple of 1D arrays, or ``(E, 2)`` edge list.
    Uses ``scipy.sparse`` on CPU (with pure-NumPy fallback when SciPy is absent)
    and ``cupyx.scipy.sparse`` on GPU to count infected neighbors across all
    ``B`` simulations in one sparse matrix multiply per step.
    """

    S = 0
    INFECTED = 1
    R = 2

    def __init__(
        self,
        edges: Any,
        *,
        n_nodes: Optional[int] = None,
        directed: Optional[bool] = None,
    ):
        self.n_nodes, self.directed, self._src, self._dst = _normalize_network_edges(
            edges, n_nodes=n_nodes, directed=directed
        )
        self._cpu_csr: Any = None
        self._gpu_csr: Any = None

    @classmethod
    def erdos_renyi(
        cls, n_nodes: int, avg_degree: float = 6.0, *, seed: int = 0
    ) -> "BatchedNetworkSIR":
        """Build a batched SIR model on an Erdos-Renyi random graph."""
        import networkx as nx

        p = min(max(float(avg_degree) / max(n_nodes - 1, 1), 0.0), 1.0)
        return cls(nx.erdos_renyi_graph(n_nodes, p, seed=seed), n_nodes=n_nodes)

    @classmethod
    def watts_strogatz(
        cls, n_nodes: int, k: int = 6, p: float = 0.1, *, seed: int = 0
    ) -> "BatchedNetworkSIR":
        """Build a batched SIR model on a Watts-Strogatz small-world graph."""
        import networkx as nx

        return cls(nx.watts_strogatz_graph(n_nodes, k, p, seed=seed), n_nodes=n_nodes)

    @classmethod
    def barabasi_albert(
        cls, n_nodes: int, m: int = 3, *, seed: int = 0
    ) -> "BatchedNetworkSIR":
        """Build a batched SIR model on a Barabasi-Albert preferential-attachment graph."""
        import networkx as nx

        return cls(nx.barabasi_albert_graph(n_nodes, m, seed=seed), n_nodes=n_nodes)

    def _infected_neighbor_counts(self, xp: Any, infected_mask: Any) -> Any:
        B, N = infected_mask.shape
        if self._src.size == 0:
            return xp.zeros((B, N), dtype=xp.float32)

        infected_f = infected_mask.astype(xp.float32)
        if getattr(xp, "__name__", "") == "cupy":
            import cupyx.scipy.sparse as cpsp

            if self._gpu_csr is None:
                ones = xp.ones(self._src.size, dtype=xp.float32)
                self._gpu_csr = cpsp.csr_matrix(
                    (ones, (xp.asarray(self._dst), xp.asarray(self._src))),
                    shape=(N, N),
                    dtype=xp.float32,
                )
            return (self._gpu_csr @ infected_f.T).T

        if self._cpu_csr is None:
            try:
                from scipy.sparse import csr_matrix

                ones_np = _np.ones(self._src.size, dtype=_np.float32)
                self._cpu_csr = csr_matrix(
                    (ones_np, (self._dst, self._src)),
                    shape=(N, N),
                    dtype=_np.float32,
                )
            except ImportError:
                self._cpu_csr = False

        if self._cpu_csr is not False:
            return _np.asarray((self._cpu_csr @ infected_f.T).T, dtype=_np.float32)

        counts = _np.empty((B, N), dtype=_np.float32)
        for b in range(B):
            counts[b] = _np.bincount(self._dst[infected_mask[b, self._src]], minlength=N)
        return counts

    def setup(self, B, N, params, rng):
        if int(N) != self.n_nodes:
            raise ValueError(
                f"BatchedNetworkSIR expects n_agents={self.n_nodes} matching the graph, got {N}"
            )
        xp = _module_for(params["i0_frac"])
        i0 = xp.clip(params["i0_frac"], xp.float32(0.0), xp.float32(1.0))
        seeded = rng.random((B, N), dtype=xp.float32) < i0
        empty = (i0.reshape(B) > 0) & (seeded.sum(axis=1) == 0)
        if bool(empty.any()):
            fallback_idx = rng.integers(0, N, size=B)
            rows = xp.arange(B)
            seeded = seeded.copy()
            seeded[rows[empty], fallback_idx[empty]] = True
        return {
            "status": xp.where(seeded, xp.int8(self.INFECTED), xp.int8(self.S)),
            "N": N,
        }

    def step(self, state, params, rng):
        xp = _module_for(state["status"])
        status = state["status"]
        counts = self._infected_neighbor_counts(xp, status == self.INFECTED)
        one = xp.float32(1.0)
        beta = xp.clip(params["beta"], xp.float32(0.0), one)
        p_inf = xp.where(counts > 0, one - xp.power(one - beta, counts), xp.float32(0.0))
        new_inf = (status == self.S) & (rng.random(status.shape, dtype=xp.float32) < p_inf)
        new_rec = (status == self.INFECTED) & (
            rng.random(status.shape, dtype=xp.float32) < params["gamma"]
        )
        status = xp.where(new_inf, xp.int8(self.INFECTED), status)
        status = xp.where(new_rec, xp.int8(self.R), status)
        return {"status": status, "N": state["N"]}

    def record(self, state):
        st = state["status"]
        return {
            "S_frac": (st == self.S).mean(axis=1),
            "I_frac": (st == self.INFECTED).mean(axis=1),
            "R_frac": (st == self.R).mean(axis=1),
        }


class BatchedSpatialSEIR:
    """Reference batched model: cell-binned 2D torus spatial SEIR with vaccination.

    Agents move with Gaussian steps on a periodic ``world × world`` square and
    face infection from all infected agents sharing the same grid cell. Per-run
    ``beta``, ``sigma``, ``gamma``, ``i0_frac`` are required; ``vax_rate`` and
    ``move_sigma`` may be supplied per run or set on the constructor.
    """

    S = 0
    EXPOSED = 1
    INFECTED = 2
    RECOVERED = 3

    def __init__(
        self,
        *,
        world: float = 100.0,
        cells: int = 50,
        move_sigma: float = 0.8,
        vax_rate: float = 0.0,
    ):
        if float(world) <= 0.0:
            raise ValueError(f"world must be > 0, got {world}")
        if int(cells) < 1:
            raise ValueError(f"cells must be >= 1, got {cells}")
        if float(move_sigma) < 0.0:
            raise ValueError(f"move_sigma must be >= 0, got {move_sigma}")
        if not (0.0 <= float(vax_rate) <= 1.0):
            raise ValueError(f"vax_rate must lie in [0, 1], got {vax_rate}")
        self.world = float(world)
        self.cells = int(cells)
        self.move_sigma = float(move_sigma)
        self.vax_rate = float(vax_rate)

    def setup(self, B, N, params, rng):
        xp = _module_for(params["i0_frac"])
        vax = (
            xp.clip(params["vax_rate"], xp.float32(0.0), xp.float32(1.0))
            if "vax_rate" in params
            else xp.full((B, 1), self.vax_rate, dtype=xp.float32)
        )
        i0 = xp.clip(params["i0_frac"], xp.float32(0.0), xp.float32(1.0))
        u = rng.random((B, N), dtype=xp.float32)
        is_vax = u < vax
        is_inf = (~is_vax) & (u < (vax + i0))
        need_seed = (i0.reshape(B) > 0) & (vax.reshape(B) < 1.0) & (is_inf.sum(axis=1) == 0)
        if bool(need_seed.any()):
            masked_u = xp.where(is_vax, xp.float32(2.0), u)
            best = xp.argmin(masked_u, axis=1)
            idx = xp.arange(N, dtype=xp.int64).reshape(1, N)
            is_inf = is_inf | (need_seed.reshape(B, 1) & (idx == best.reshape(B, 1)))
        status = xp.where(
            is_vax,
            xp.int8(self.RECOVERED),
            xp.where(is_inf, xp.int8(self.INFECTED), xp.int8(self.S)),
        )
        x = rng.random((B, N), dtype=xp.float32) * xp.float32(self.world)
        y = rng.random((B, N), dtype=xp.float32) * xp.float32(self.world)
        return {"status": status, "x": x, "y": y, "N": N}

    def step(self, state, params, rng):
        xp = _module_for(state["status"])
        status = state["status"]
        B, N = status.shape
        world = xp.float32(self.world)
        move_sigma = (
            params["move_sigma"] if "move_sigma" in params else xp.float32(self.move_sigma)
        )
        x = (state["x"] + rng.standard_normal((B, N), dtype=xp.float32) * move_sigma) % world
        y = (state["y"] + rng.standard_normal((B, N), dtype=xp.float32) * move_sigma) % world

        scale = xp.float32(self.cells / self.world)
        cx = xp.clip((x * scale).astype(xp.int32), 0, self.cells - 1)
        cy = xp.clip((y * scale).astype(xp.int32), 0, self.cells - 1)
        cell_idx = cx * self.cells + cy
        num_cells = self.cells * self.cells
        offsets = (xp.arange(B, dtype=xp.int32) * num_cells).reshape(B, 1)
        flat_cells = (cell_idx + offsets).ravel()
        inf_mask = (status == self.INFECTED).ravel()
        infected_per_cell = xp.bincount(flat_cells[inf_mask], minlength=B * num_cells)
        local_infected = infected_per_cell[flat_cells].reshape(B, N).astype(xp.float32)

        one = xp.float32(1.0)
        beta = xp.clip(params["beta"], xp.float32(0.0), one)
        p_inf = xp.where(
            local_infected > 0, one - xp.power(one - beta, local_infected), xp.float32(0.0)
        )
        d = rng.random((B, N), dtype=xp.float32)
        new_e = (status == self.S) & (d < p_inf)
        new_i = (status == self.EXPOSED) & (d < params["sigma"])
        new_r = (status == self.INFECTED) & (d < params["gamma"])
        next_status = xp.where(new_e, xp.int8(self.EXPOSED), status)
        next_status = xp.where(new_i, xp.int8(self.INFECTED), next_status)
        next_status = xp.where(new_r, xp.int8(self.RECOVERED), next_status)
        return {"status": next_status, "x": x, "y": y, "N": state["N"]}

    def record(self, state):
        st = state["status"]
        return {
            "S_frac": (st == self.S).mean(axis=1),
            "E_frac": (st == self.EXPOSED).mean(axis=1),
            "I_frac": (st == self.INFECTED).mean(axis=1),
            "R_frac": (st == self.RECOVERED).mean(axis=1),
        }


class BatchedWealth:
    """Reference batched model: wealth-conserving kinetic exchange (Boltzmann wealth).

    Each step, every agent transfers ``(1 - saving_propensity) * transfer_fraction * wealth``
    to a uniformly random partner simultaneously (staged exchange, exact total wealth
    conservation). Per-run ``saving_propensity``, ``transfer_fraction``, and
    ``initial_wealth`` may be supplied in ``params`` or set on the constructor.
    """

    def __init__(
        self,
        *,
        initial_wealth: float = 1.0,
        saving_propensity: float = 0.0,
        transfer_fraction: float = 0.25,
    ):
        if float(initial_wealth) <= 0.0:
            raise ValueError(f"initial_wealth must be > 0, got {initial_wealth}")
        if not (0.0 <= float(saving_propensity) < 1.0):
            raise ValueError(
                f"saving_propensity must lie in [0, 1), got {saving_propensity}"
            )
        if not (0.0 < float(transfer_fraction) <= 1.0):
            raise ValueError(
                f"transfer_fraction must lie in (0, 1], got {transfer_fraction}"
            )
        self.initial_wealth = float(initial_wealth)
        self.saving_propensity = float(saving_propensity)
        self.transfer_fraction = float(transfer_fraction)

    def setup(self, B, N, params, rng):
        xp = _module_for(_first_param_array(params))
        if "initial_wealth" in params:
            w0 = xp.clip(params["initial_wealth"], xp.float32(1e-6), xp.float32(1e12))
            wealth = xp.broadcast_to(xp.asarray(w0, dtype=xp.float32), (B, N)).copy()
        else:
            wealth = xp.full((B, N), self.initial_wealth, dtype=xp.float32)
        return {"wealth": wealth, "N": N}

    def step(self, state, params, rng):
        xp = _module_for(state["wealth"])
        wealth = state["wealth"]
        B, N = wealth.shape
        lam = (
            xp.clip(params["saving_propensity"], xp.float32(0.0), xp.float32(1.0))
            if "saving_propensity" in params
            else xp.float32(self.saving_propensity)
        )
        tf = (
            xp.clip(params["transfer_fraction"], xp.float32(0.0), xp.float32(1.0))
            if "transfer_fraction" in params
            else xp.float32(self.transfer_fraction)
        )
        give = (xp.float32(1.0) - lam) * tf * wealth
        partners = rng.integers(0, N, size=(B, N))
        offsets = (xp.arange(B, dtype=xp.int64) * N).reshape(B, 1)
        flat_partners = (partners + offsets).ravel()
        received = (
            xp.bincount(flat_partners, weights=give.ravel(), minlength=B * N)
            .astype(xp.float32)
            .reshape(B, N)
        )
        return {"wealth": wealth - give + received, "N": state["N"]}

    def record(self, state):
        xp = _module_for(state["wealth"])
        wealth = state["wealth"]
        _, N = wealth.shape
        w_sorted = xp.sort(wealth, axis=1)
        total = w_sorted.sum(axis=1)
        safe_total = xp.where(total > 0, total, xp.float32(1.0))
        ranks = xp.arange(1, N + 1, dtype=xp.float32).reshape(1, N)
        gini = (xp.float32(2.0) * (ranks * w_sorted).sum(axis=1)) / (
            xp.float32(N) * safe_total
        ) - xp.float32((N + 1) / N)
        gini = xp.where(
            total > 0, xp.clip(gini, xp.float32(0.0), xp.float32(1.0)), xp.float32(0.0)
        )
        k10 = max(1, N // 10)
        k50 = max(1, N // 2)
        top10 = xp.where(
            total > 0, w_sorted[:, -k10:].sum(axis=1) / safe_total, xp.float32(0.0)
        )
        bottom50 = xp.where(
            total > 0, w_sorted[:, :k50].sum(axis=1) / safe_total, xp.float32(0.0)
        )
        return {
            "gini": gini,
            "mean_wealth": wealth.mean(axis=1),
            "top10_share": top10,
            "bottom50_share": bottom50,
        }


class BatchedOpinion:
    """Reference batched model: Deffuant-Weisbuch bounded-confidence opinion dynamics.

    Each step randomly pairs agents into ``N // 2`` disjoint pairs; pairs whose
    opinions differ by less than ``epsilon`` move symmetrically toward each other
    by ``mu * (o_j - o_i)``, conserving mean opinion when ``noise_sigma == 0``.
    Per-run ``epsilon``, ``mu``, and ``noise_sigma`` may be supplied in ``params``
    or set on the constructor.
    """

    def __init__(
        self,
        *,
        epsilon: float = 0.25,
        mu: float = 0.5,
        noise_sigma: float = 0.0,
    ):
        if not (0.0 <= float(epsilon) <= 1.0):
            raise ValueError(f"epsilon must lie in [0, 1], got {epsilon}")
        if not (0.0 <= float(mu) <= 0.5):
            raise ValueError(f"mu must lie in [0, 0.5], got {mu}")
        if float(noise_sigma) < 0.0:
            raise ValueError(f"noise_sigma must be >= 0, got {noise_sigma}")
        self.epsilon = float(epsilon)
        self.mu = float(mu)
        self.noise_sigma = float(noise_sigma)

    def setup(self, B, N, params, rng):
        xp = _module_for(_first_param_array(params))
        opinion = rng.random((B, N), dtype=xp.float32)
        return {"opinion": opinion, "N": N}

    def step(self, state, params, rng):
        xp = _module_for(state["opinion"])
        op = state["opinion"]
        B, N = op.shape
        m_pairs = N // 2
        next_op = op.copy()
        if m_pairs > 0:
            eps = (
                xp.clip(params["epsilon"], xp.float32(0.0), xp.float32(1.0))
                if "epsilon" in params
                else xp.float32(self.epsilon)
            )
            mu = (
                xp.clip(params["mu"], xp.float32(0.0), xp.float32(0.5))
                if "mu" in params
                else xp.float32(self.mu)
            )
            perm = xp.argsort(rng.random((B, N), dtype=xp.float32), axis=1)
            i_idx = perm[:, :m_pairs]
            j_idx = perm[:, m_pairs : 2 * m_pairs]
            rows = xp.arange(B, dtype=xp.int64).reshape(B, 1)
            oi = op[rows, i_idx]
            oj = op[rows, j_idx]
            diff = oj - oi
            delta = xp.where(xp.abs(diff) < eps, mu * diff, xp.float32(0.0))
            next_op[rows, i_idx] = oi + delta
            next_op[rows, j_idx] = oj - delta

        noise_sigma = (
            params["noise_sigma"] if "noise_sigma" in params else xp.float32(self.noise_sigma)
        )
        if bool(xp.any(xp.asarray(noise_sigma) > 0)):
            sigma = xp.maximum(xp.asarray(noise_sigma, dtype=xp.float32), xp.float32(0.0))
            next_op = xp.clip(
                next_op + rng.standard_normal((B, N), dtype=xp.float32) * sigma,
                xp.float32(0.0),
                xp.float32(1.0),
            )
        return {"opinion": next_op, "N": state["N"]}

    def record(self, state):
        xp = _module_for(state["opinion"])
        op = state["opinion"]
        op_sorted = xp.sort(op, axis=1)
        n_clusters = xp.float32(1.0) + (
            xp.diff(op_sorted, axis=1) > xp.float32(0.05)
        ).sum(axis=1).astype(xp.float32)
        return {
            "opinion_std": op.std(axis=1),
            "opinion_mean": op.mean(axis=1),
            "opinion_range": op_sorted[:, -1] - op_sorted[:, 0],
            "n_clusters": n_clusters,
        }


class BatchedSchelling:
    """Reference batched model: 2D torus Schelling segregation on a ``grid_size × grid_size`` lattice.

    Requires ``n_agents == grid_size * grid_size``. Each step computes 8-neighbor
    Moore similarity and relocates ``min(n_unsatisfied, n_empty)`` unsatisfied
    agents into distinct randomly chosen empty cells, preserving group counts
    exactly. Per-run ``threshold``, ``density``, and ``minority_frac`` may be
    supplied in ``params`` or set on the constructor.
    """

    def __init__(
        self,
        *,
        grid_size: int = 32,
        density: float = 0.85,
        threshold: float = 0.5,
        minority_frac: float = 0.5,
    ):
        if int(grid_size) < 3:
            raise ValueError(f"grid_size must be >= 3, got {grid_size}")
        if not (0.0 < float(density) < 1.0):
            raise ValueError(f"density must lie in (0, 1), got {density}")
        if not (0.0 <= float(threshold) <= 1.0):
            raise ValueError(f"threshold must lie in [0, 1], got {threshold}")
        if not (0.0 < float(minority_frac) < 1.0):
            raise ValueError(f"minority_frac must lie in (0, 1), got {minority_frac}")
        self.grid_size = int(grid_size)
        self.n_cells = self.grid_size * self.grid_size
        self.density = float(density)
        self.threshold = float(threshold)
        self.minority_frac = float(minority_frac)

    @staticmethod
    def _neighborhood_stats(xp: Any, grid: Any, threshold: Any) -> Tuple[Any, Any, Any]:
        occ_nb = xp.zeros(grid.shape, dtype=xp.int8)
        same_nb = xp.zeros(grid.shape, dtype=xp.int8)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                nb = xp.roll(xp.roll(grid, dy, axis=1), dx, axis=2)
                occ_nb = occ_nb + (nb > 0).astype(xp.int8)
                same_nb = same_nb + ((nb == grid) & (grid > 0)).astype(xp.int8)
        safe_occ = xp.where(occ_nb > 0, occ_nb.astype(xp.float32), xp.float32(1.0))
        same_frac = xp.where(
            occ_nb > 0, same_nb.astype(xp.float32) / safe_occ, xp.float32(1.0)
        )
        unsatisfied = (grid > 0) & (same_frac < threshold)
        return occ_nb, same_frac, unsatisfied

    def setup(self, B, N, params, rng):
        if int(N) != self.n_cells:
            raise ValueError(
                f"BatchedSchelling expects n_agents={self.n_cells} (grid_size^2), got {N}"
            )
        xp = _module_for(_first_param_array(params))
        density = (
            xp.clip(params["density"], xp.float32(1e-4), xp.float32(1.0 - 1e-4))
            if "density" in params
            else xp.full((B, 1), self.density, dtype=xp.float32)
        )
        minority = (
            xp.clip(params["minority_frac"], xp.float32(1e-4), xp.float32(1.0 - 1e-4))
            if "minority_frac" in params
            else xp.full((B, 1), self.minority_frac, dtype=xp.float32)
        )
        threshold = (
            xp.clip(params["threshold"], xp.float32(0.0), xp.float32(1.0)).reshape(B, 1, 1)
            if "threshold" in params
            else xp.full((B, 1, 1), self.threshold, dtype=xp.float32)
        )
        u = rng.random((B, N), dtype=xp.float32)
        occ = u < density
        is_min = u < (density * minority)
        grid = xp.where(
            occ, xp.where(is_min, xp.int8(1), xp.int8(2)), xp.int8(0)
        ).reshape(B, self.grid_size, self.grid_size)
        return {"grid": grid, "threshold": threshold, "N": N}

    def step(self, state, params, rng):
        xp = _module_for(state["grid"])
        grid = state["grid"]
        B, H, W = grid.shape
        C = H * W
        threshold = (
            xp.clip(params["threshold"], xp.float32(0.0), xp.float32(1.0)).reshape(B, 1, 1)
            if "threshold" in params
            else state["threshold"]
        )
        _, _, unsat = self._neighborhood_stats(xp, grid, threshold)
        flat = grid.reshape(B, C).copy()
        unsat_flat = unsat.reshape(B, C)
        empty_flat = flat == 0

        src_key = xp.where(unsat_flat, rng.random((B, C), dtype=xp.float32), xp.float32(2.0))
        dst_key = xp.where(empty_flat, rng.random((B, C), dtype=xp.float32), xp.float32(2.0))
        src_order = xp.argsort(src_key, axis=1)
        dst_order = xp.argsort(dst_key, axis=1)
        k_per_row = xp.minimum(unsat_flat.sum(axis=1), empty_flat.sum(axis=1))
        k_max = int(k_per_row.max())
        if k_max > 0:
            src_sel = src_order[:, :k_max]
            dst_sel = dst_order[:, :k_max]
            active = xp.arange(k_max, dtype=xp.int64).reshape(1, k_max) < k_per_row.reshape(
                B, 1
            )
            rows = xp.arange(B, dtype=xp.int64).reshape(B, 1)
            moving_vals = flat[rows, src_sel]
            orig_dst_vals = flat[rows, dst_sel]
            flat[rows, dst_sel] = xp.where(active, moving_vals, orig_dst_vals)
            flat[rows, src_sel] = xp.where(active, xp.int8(0), moving_vals)
        return {"grid": flat.reshape(B, H, W), "threshold": threshold, "N": state["N"]}

    def record(self, state):
        xp = _module_for(state["grid"])
        grid = state["grid"]
        occ_nb, same_frac, unsat = self._neighborhood_stats(xp, grid, state["threshold"])
        occ = grid > 0
        has_nb = occ & (occ_nb > 0)
        occ_cnt = occ.sum(axis=(1, 2)).astype(xp.float32)
        nb_cnt = has_nb.sum(axis=(1, 2)).astype(xp.float32)
        sim_sum = xp.where(has_nb, same_frac, xp.float32(0.0)).sum(axis=(1, 2))
        similarity = xp.where(
            nb_cnt > 0,
            sim_sum / xp.where(nb_cnt > 0, nb_cnt, xp.float32(1.0)),
            xp.float32(1.0),
        )
        unsat_frac = xp.where(
            occ_cnt > 0,
            unsat.sum(axis=(1, 2)).astype(xp.float32)
            / xp.where(occ_cnt > 0, occ_cnt, xp.float32(1.0)),
            xp.float32(0.0),
        )
        return {"similarity": similarity, "unsatisfied_frac": unsat_frac}


def batch_simulate(
    model,
    theta: Any,
    param_names: Sequence[str],
    summary_fn: Callable[[Any], Any],
    n_agents: Optional[int] = None,
    steps: Optional[int] = None,
    *,
    batch_size: int = 256,
    fixed_params: Optional[Dict[str, Any]] = None,
    seed: int = 0,
    prefer_gpu: bool = True,
    n_workers: int = 1,
    n_agents_param: str = "n",
    model_device: str = "cpu",
    run_kwargs: Optional[Dict[str, Any]] = None,
) -> _np.ndarray:
    """Evaluate a batched model or an ``am.Model`` subclass on parameter matrix ``theta``.

    Works with NumPy arrays, Python sequences, CuPy arrays, or PyTorch tensors
    without requiring ``torch`` or ``sbi`` to be installed.

    Args:
        model: either a batched model implementing ``setup``, ``step``, and
            ``record`` (run via :class:`GPUEnsembleRunner`), or an
            :class:`~ambr.Model` subclass (run per parameter vector with
            optional multiprocessing via ``n_workers``).
        theta: 1D ``(D,)`` or 2D ``(M, D)`` array-like of parameter vectors.
        param_names: names corresponding to the ``D`` columns of ``theta``.
        summary_fn: for batched models, ``trajectories -> (B, K)`` (or ``(B,)``);
            for ``am.Model`` subclasses, ``results -> (K,)`` / scalar / ``(1, K)``.
        n_agents: number of agents per simulation (required for batched models;
            optional for ``am.Model`` subclasses).
        steps: number of time steps per simulation (required for batched models;
            optional for ``am.Model`` subclasses).
        batch_size: maximum number of simulations per device pass (batched models).
        fixed_params: parameters held constant across all simulations.
        seed: base RNG seed; chunk ``i`` (or run ``i``) uses ``seed + i``.
        prefer_gpu: use CuPy when available if ``True``, else force NumPy (batched models).
        n_workers: worker processes for ``am.Model`` subclasses (``1`` runs in-process).
        n_agents_param: parameter key receiving ``n_agents`` for ``am.Model`` subclasses.
        model_device: ``"cpu"`` or ``"gpu"`` for ``am.Model`` subclasses.
        run_kwargs: extra keyword arguments forwarded to ``model.run(...)``.

    Returns:
        ``float32`` NumPy array of shape ``(*feature_shape)`` for 1D ``theta`` or
        ``(M, *feature_shape)`` for 2D ``theta`` (e.g. ``(M, K)`` summary vectors
        or ``(M, C, T)`` multi-channel time series).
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

    if isinstance(model, BaseModel):
        raise TypeError(
            "Pass the am.Model subclass itself (e.g. MyModel), not an instance, "
            "to batch_simulate / sbi_batch_calibrate."
        )
    if _is_ambr_model_class(model):
        return _batch_simulate_ambr_model(
            model,
            arr,
            names,
            summary_fn,
            n_agents,
            steps,
            fixed_params=fixed_params,
            seed=seed,
            n_workers=n_workers,
            n_agents_param=n_agents_param,
            model_device=model_device,
            run_kwargs=run_kwargs,
            single=single,
        )

    if n_agents is None or int(n_agents) < 1:
        raise ValueError(f"n_agents must be >= 1 for batched models, got {n_agents}")
    if steps is None or int(steps) < 1:
        raise ValueError(f"steps must be >= 1 for batched models, got {steps}")

    runner = GPUEnsembleRunner(model)
    fixed = fixed_params or {}
    chunks: list[_np.ndarray] = []
    feature_shape: Optional[Tuple[int, ...]] = None

    for chunk_idx, start in enumerate(range(0, arr.shape[0], batch_size)):
        end = min(start + batch_size, arr.shape[0])
        size = end - start
        params = {nm: arr[start:end, j] for j, nm in enumerate(names)}
        for k, v in fixed.items():
            params[k] = _np.full(size, v, dtype=_np.float32)

        trajectories = runner.run(
            int(n_agents), int(steps), params, seed=seed + chunk_idx, prefer_gpu=prefer_gpu
        )
        summary = _to_numpy_float32(summary_fn(trajectories))
        if summary.ndim < 1 or summary.shape[0] != size:
            raise ValueError(
                f"summary_fn must return shape ({size}, ...) or ({size},), got {summary.shape}"
            )
        if summary.ndim == 1:
            summary = summary.reshape(size, 1)
        if summary.size == 0:
            raise ValueError(
                f"summary_fn returned an empty feature array with shape {summary.shape}"
            )
        chunk_shape = summary.shape[1:]
        if feature_shape is None:
            feature_shape = chunk_shape
        elif chunk_shape != feature_shape:
            if len(feature_shape) == 1 and len(chunk_shape) == 1:
                raise ValueError(
                    f"summary_fn returned inconsistent feature count: {chunk_shape[0]} vs {feature_shape[0]}"
                )
            raise ValueError(
                f"summary_fn returned inconsistent feature shape: {chunk_shape} vs {feature_shape}"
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
    summary_fn: Callable[[Any], Any],
    observed: Any,
    n_agents: Optional[int] = None,
    steps: Optional[int] = None,
    *,
    num_simulations: int = 2000,
    rounds: int = 1,
    batch_size: int = 256,
    fixed_params: Optional[Dict[str, Any]] = None,
    num_posterior_samples: int = 2000,
    density_estimator: Any = "nsf",
    training_kwargs: Optional[Dict[str, Any]] = None,
    seed: int = 0,
    prefer_gpu: bool = True,
    sbi_device: str = "cpu",
    quiet: bool = True,
    n_workers: int = 1,
    n_agents_param: str = "n",
    model_device: str = "cpu",
    run_kwargs: Optional[Dict[str, Any]] = None,
) -> SBICalibrationResult:
    """Calibrate a batched or ordinary AMBER model using Simulation-Based Inference (NPE).

    Uses ``sbi``'s Neural Posterior Estimation (``NPE``) with either AMBER's
    :class:`GPUEnsembleRunner` (for batched models such as
    :class:`BatchedWellMixedSIR`, :class:`BatchedNetworkSIR`, or
    :class:`BatchedSpatialSEIR`) or any :class:`~ambr.Model` subclass (run via
    ``n_workers`` processes). With ``rounds=1``, the resulting posterior is
    amortized and can be re-queried on new observations with zero additional
    simulations via ``result.posterior.sample((n,), x=new_obs)``. With
    ``rounds > 1``, it runs sequential NPE focused around ``observed``.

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

    obs_np = _to_numpy_float32(observed)
    if obs_np.ndim == 0:
        obs_np = obs_np.reshape(1)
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
    x_o: Any = None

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
            n_workers=n_workers,
            n_agents_param=n_agents_param,
            model_device=model_device,
            run_kwargs=run_kwargs,
        )
        sim_seconds += time.perf_counter() - t0

        if not bool(_np.all(_np.isfinite(x_np))):
            raise ValueError(
                f"summary_fn produced non-finite values in round {round_idx}"
            )
        if (
            round_idx == 0
            and obs_np.ndim == x_np.ndim
            and obs_np.shape[0] == 1
            and obs_np.shape[1:] == x_np.shape[1:]
        ):
            obs_np = obs_np[0]
        if x_np.shape[1:] != obs_np.shape:
            if x_np.ndim == 2 and obs_np.ndim == 1:
                raise ValueError(
                    f"summary_fn returned {x_np.shape[1]} features, "
                    f"expected {obs_np.shape[0]} to match observed"
                )
            raise ValueError(
                f"summary_fn returned feature shape {x_np.shape[1:]}, "
                f"expected {obs_np.shape} to match observed"
            )
        if x_o is None:
            x_o = torch.tensor(obs_np, dtype=torch.float32, device=sbi_device)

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
    assert x_o is not None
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

    sim_device = (
        ("gpu" if (model_device == "gpu" and GPU_AVAILABLE) else "cpu")
        if _is_ambr_model_class(model)
        else ("gpu" if (prefer_gpu and GPU_AVAILABLE) else "cpu")
    )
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
        device=sim_device,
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
