"""Run-time execution placement for :class:`~ambr.model.Model`.

Keras-style API on the model surface::

    model.cpu().run()
    model.cpu(mode="vectorized").run()
    model.cpu(mode="oop").run()
    model.vectorize().run()
    model.gpu().run()
    model.gpu(mode="vectorized").run()

Mode may also be passed to :meth:`~ambr.model.Model.run` (overrides fluent)::

    model.cpu().run(mode="vectorized")

This module owns the *active* execution state for a run (device-resident
columns, array module, device RNG). User intent lives on the model as
``_device`` / ``_execution_mode``; :func:`begin_execution` materialises that
into ``model._execution`` for the step loop and tears it down in
:func:`end_execution`.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Optional

import numpy as np
import polars as pl

from ._deprecation import warn_deprecated
from .base import binding_debts, instance_dict, settle_bindings
from .gpu import DeviceRNG, get_array_module, make_device_rng, require_gpu, synchronize, to_device, to_host

if TYPE_CHECKING:
    from .model import Model

EXECUTION_DEVICES = ("cpu", "gpu")
EXECUTION_MODES = ("vectorized", "oop")


@dataclass
class ExecutionConfig:
    """Resolved device + lane for one :meth:`~ambr.model.Model.run`."""

    device: str = "cpu"
    mode: str = "vectorized"

    def __post_init__(self) -> None:
        self.device = self.device.lower()
        self.mode = self.mode.lower()
        if self.device not in EXECUTION_DEVICES:
            raise ValueError(
                f"device must be one of {EXECUTION_DEVICES}, got {self.device!r}"
            )
        if self.mode not in EXECUTION_MODES:
            raise ValueError(
                f"mode must be one of {EXECUTION_MODES}, got {self.mode!r}"
            )


@dataclass
class ActiveExecution:
    """Live execution state for the current run (attached to ``model._execution``)."""

    config: ExecutionConfig
    xp: Any = np
    device_columns: Dict[str, Any] = field(default_factory=dict)
    # Columns mutated during the active run.  Keeping this separate from the
    # resident-column set lets GPU teardown flush only changed state; static
    # columns such as ``id`` do not need a PCIe round-trip every run.
    dirty_columns: set[str] = field(default_factory=set)
    device_rng: Any = None
    ids_are_arange: bool = False
    tracked_agents: bool = False
    # Device-side masks of assignments that must reach the Python bindings
    # as well as the frame. None means every row was assigned.
    agent_writes: Dict[str, Any] = field(default_factory=dict)
    borrowed_columns: set[str] = field(default_factory=set)
    exposed_frame: Optional[tuple[pl.DataFrame, pl.DataFrame]] = None
    # Device columns moved to the host because they hold nulls. A later host
    # write that leaves them numeric and null-free puts them back.
    released_columns: set[str] = field(default_factory=set)
    # Agent memories (ambr.Memory) held on the device: ``(values, valid)``
    # arrays of shape (agents, window). A memory listed in dirty_columns is
    # newer on the device than in the host frame.
    memory_columns: Dict[str, Any] = field(default_factory=dict)
    # Device-resident dynamic population state (spawn_agents / remove_agents).
    # When ``device_rows_dirty`` is True, ``device_columns`` and ``device_step``
    # hold the authoritative row set and are materialized into ``population.data``
    # only on host access or teardown.
    device_rows_dirty: bool = False
    next_id: int = 0
    ids_are_sorted: bool = False
    device_step: Any = None
    host_schema: Optional[Dict[str, Any]] = None


def resolve_config(
    model: "Model",
    *,
    device: Optional[str] = None,
    backend: Optional[str] = None,
    mode: Optional[str] = None,
) -> ExecutionConfig:
    """Merge fluent placement, ``run()`` kwargs, and ``model.p`` defaults."""
    if backend is not None and device is None:
        warn_deprecated(
            "run(backend=...)",
            "model.cpu()/model.gpu() or run(device=...)",
        )
    resolved_device = (
        device
        or backend
        or getattr(model, "_device", None)
        or model.p.get("device")
        or model.p.get("backend")
        or "cpu"
    ).lower()
    resolved_mode = (
        mode
        or getattr(model, "_execution_mode", None)
        or model.p.get("mode")
        or "vectorized"
    ).lower()
    return ExecutionConfig(device=resolved_device, mode=resolved_mode)


def active_execution(model: "Model") -> Optional[ActiveExecution]:
    return getattr(model, "_execution", None)


def is_gpu_active(model: "Model") -> bool:
    ex = active_execution(model)
    return ex is not None and ex.config.device == "gpu" and bool(ex.device_columns)


def device_column_names(model: "Model") -> frozenset[str]:
    ex = active_execution(model)
    if ex is None:
        return frozenset()
    if ex.tracked_agents:
        # Automatic conditions use resident Boolean columns internally.
        # The view API still exposes Boolean columns as Polars masks.
        return frozenset(
            name for name, array in ex.device_columns.items() if array.dtype != np.bool_
        )
    return frozenset(ex.device_columns)


def get_device_column(model: "Model", name: str) -> Any:
    ex = active_execution(model)
    if ex is None:
        raise KeyError(name)
    return ex.device_columns[name]


def active_xp(model: "Model"):
    ex = active_execution(model)
    return ex.xp if ex is not None else np


def active_rng(model: "Model"):
    ex = active_execution(model)
    if ex is not None and ex.config.device == "gpu" and ex.device_rng is not None:
        return ex.device_rng
    return model._host_rng


_HOST_ONLY_DTYPES = tuple(
    dtype for dtype in (getattr(pl, "Int128", None), getattr(pl, "UInt128", None)) if dtype is not None
)


def _numeric_host_array(series: pl.Series, *, allow_boolean: bool = False) -> np.ndarray | None:
    if series.dtype in _HOST_ONLY_DTYPES:
        # NumPy has no 128-bit integers; some Polars versions panic here.
        return None
    try:
        arr = series.to_numpy()
        if allow_boolean and series.dtype == pl.Boolean and not series.null_count():
            # Older Polars versions export Boolean series as object arrays.
            return arr.astype(np.bool_, copy=False)
    except Exception:
        return None
    # NumPy counts a duration (kind "m") as a number, but CuPy has no such type.
    if arr.dtype.kind == "m" or not np.issubdtype(arr.dtype, np.number):
        return None
    return arr


def _ids_are_strictly_sorted(arr: np.ndarray) -> bool:
    """True when ``arr`` is empty or strictly ascending integers."""
    if arr.size == 0:
        return True
    if arr.dtype.kind not in "iu":
        return False
    return arr.size < 2 or bool(np.all(arr[:-1] < arr[1:]))


def _validate_mode(model: "Model", config: ExecutionConfig) -> None:
    if config.device == "gpu" and config.mode == "oop":
        raise ValueError(
            "GPU execution supports mode='vectorized' only; "
            "use gpu().run() to batch eligible Agent methods automatically."
        )
    if config.mode != "oop":
        return
    agents = getattr(model, "agents", None)
    tracked = getattr(agents, "_agent_objects", None) if agents is not None else None
    if not tracked:
        import warnings

        warnings.warn(
            "run(mode='oop') but no Agent objects are tracked; "
            "use add_agents(..., agent_class=...) or the vectorized view API.",
            UserWarning,
            stacklevel=3,
        )


def _has_agent_objects(model: "Model") -> bool:
    from .sequences import AgentList

    return type(model.agents) is AgentList and bool(model.agents._agent_objects)


def begin_execution(model: "Model", config: ExecutionConfig) -> None:
    """Start a run under ``config`` (upload GPU columns when ``device='gpu'``)."""
    if active_execution(model) is not None:
        raise RuntimeError("begin_execution called while a run is already active")
    _validate_mode(model, config)
    ex = ActiveExecution(config=config, xp=np)
    if config.device == "gpu":
        require_gpu()
        ex.xp = get_array_module(True)
        ex.tracked_agents = _has_agent_objects(model)
        exposed = getattr(model, "_exposed_agents_frame_id", None)
        df = model.agents_df
        if exposed == id(df):
            ex.exposed_frame = (df, df.clone())
        memories = _memory_names(model)
        for name in df.columns:
            if name == "step" or name in memories or df[name].dtype == pl.Null:
                continue
            arr = _numeric_host_array(df[name], allow_boolean=ex.tracked_agents)
            if arr is not None and (not ex.tracked_agents or not df[name].null_count()):
                ex.device_columns[name] = to_device(arr)
        from ._id_index import ids_are_arange

        ex.next_id = int(model.population._next_id())
        if "id" in df.columns and df.height:
            id_np = df["id"].to_numpy()
            ex.ids_are_arange = ids_are_arange(model, id_np)
            ex.ids_are_sorted = _ids_are_strictly_sorted(id_np)
        elif "id" in df.columns:
            ex.ids_are_sorted = True
        ex.device_rng = make_device_rng(model.p.get("seed"))
        if isinstance(ex.device_rng, DeviceRNG):
            ex.device_rng._run = weakref.ref(ex)
    model._execution = ex


def begin_fast_execution(
    model: "Model",
    config: ExecutionConfig,
    device_columns: Dict[str, Any],
    *,
    device_rng: Any = None,
) -> None:
    """Start a device-first run supplied by a private model fast path.

    Unlike :func:`begin_execution`, this does not upload a pre-existing
    Polars frame.  It is used only by built-in optimized models that create
    their initial numeric columns directly on the selected device; the public
    ``model.gpu().run()`` contract and normal teardown remain the same.
    """
    if active_execution(model) is not None:
        raise RuntimeError("begin_fast_execution called while a run is already active")
    _validate_mode(model, config)
    require_gpu()
    ex = ActiveExecution(
        config=config,
        xp=get_array_module(True),
        device_columns=device_columns,
        # Fast setup starts from an id-only placeholder frame, so every
        # device-created column must be materialized at teardown even for a
        # zero-step run.
        dirty_columns=set(device_columns),
        device_rng=device_rng or make_device_rng(model.p.get("seed")),
        ids_are_arange=("id" in device_columns),
        ids_are_sorted=("id" in device_columns),
        next_id=int(device_columns["id"].size) if "id" in device_columns else 0,
    )
    model._execution = ex


def _memory_names(model: "Model"):
    return getattr(model, "__dict__", {}).get("_memories") or {}


def _sync_memory_to_frame(model: "Model", ex: ActiveExecution, name: str) -> None:
    """Write a memory changed on the device into the host frame."""
    if name not in ex.dirty_columns:
        return
    values, valid = ex.memory_columns[name]
    memory = _memory_names(model)[name]
    series = memory._encode(to_host(values), to_host(valid))
    model.population.replace_frame(model.population.data.with_columns(series), [series.name])
    ex.dirty_columns.discard(name)


def sync_device_memories(model: "Model") -> None:
    """Write every memory changed on the device into the host frame."""
    ex = active_execution(model)
    if ex is None or not ex.memory_columns:
        return
    for name in list(ex.memory_columns):
        _sync_memory_to_frame(model, ex, name)


def _drop_device_memories(ex: ActiveExecution, columns=None) -> None:
    """Forget device memories whose host column was written or replaced."""
    if not ex.memory_columns:
        return
    names = list(ex.memory_columns) if columns is None else [
        name for name in columns if name in ex.memory_columns
    ]
    for name in names:
        del ex.memory_columns[name]
        ex.dirty_columns.discard(name)


def sync_device_column_to_frame(model: "Model", name: str, *, bindings: bool = True) -> None:
    """Copy a device column into the host frame.

    ``bindings=False`` leaves the agent objects out: the column stays marked
    as changed, and they take its values when one of them is read.
    """
    ex = active_execution(model)
    if ex is not None and getattr(ex, "device_rows_dirty", False):
        sync_all_device_columns(model, dirty_only=True)
        return
    if ex is not None and ex.exposed_frame is not None:
        reconcile_host_frame(model, ex)
    if ex is not None and name in ex.memory_columns:
        _sync_memory_to_frame(model, ex, name)
        return
    if ex is None or name not in ex.device_columns:
        return
    host = to_host(ex.device_columns[name])
    df = model.population.data
    if name in ex.agent_writes and not bindings:
        model.population.replace_frame(df.with_columns(pl.Series(name, host)), [name])
        return
    if name in ex.agent_writes:
        if binding_debts:
            settle_bindings()
        mask = ex.agent_writes[name]
        selected = range(len(host)) if mask is None else to_host(mask).nonzero()[0]
        bindings = model.agents._agents_by_id
        pending = model._pending_writes.get(name, {})
        ids = df["id"].to_list()
        values = host.tolist()
        added = False
        for position in selected:
            aid = ids[position]
            if aid in bindings and aid not in pending:
                attrs = instance_dict(bindings[aid])
                added = added or name not in attrs
                attrs[name] = values[position]
        if added:
            # Values from the device are numbers; only a new instance
            # attribute can change what a batched sweep checked.
            from .agent import note_instance_change

            note_instance_change()
        del ex.agent_writes[name]
    model.population.replace_frame(df.with_columns(pl.Series(name, host)), [name])
    if name not in ex.borrowed_columns:
        ex.dirty_columns.discard(name)


def reconcile_host_frame(model: "Model", ex: ActiveExecution) -> None:
    """Upload in-place edits to a live frame returned by agents_df."""
    exposed = ex.exposed_frame
    if exposed is None:
        return
    frame = model.population.data
    original, snapshot = exposed
    if frame is not original:
        ex.exposed_frame = None
        return

    changed = set(frame.columns) ^ set(snapshot.columns)
    for name in set(frame.columns) & set(snapshot.columns):
        if name not in ex.device_columns and name not in ex.memory_columns:
            continue
        before, after = snapshot[name], frame[name]
        if before.dtype != after.dtype or not before.equals(after):
            changed.add(name)
    if not changed:
        return

    if "id" in changed:
        from ._id_index import ids_are_arange

        model._bump_id_version()
        ex.ids_are_arange = "id" in frame.columns and ids_are_arange(model, frame["id"].to_numpy())
    for name in changed:
        ex.agent_writes.pop(name, None)
    refresh_tracked_device_columns(model, changed)
    ex.exposed_frame = (frame, frame.clone())


def sync_agent_writes(model: "Model") -> None:
    """Materialize pending GPU assignments before inspecting Python bindings."""
    ex = getattr(model, "__dict__", {}).get("_execution")
    if ex is not None:
        if ex.exposed_frame is not None:
            reconcile_host_frame(model, ex)
        for name in tuple(ex.agent_writes):
            sync_device_column_to_frame(model, name)


def refresh_tracked_device_columns(model: "Model", columns=None) -> None:
    """Refresh device mirrors after host updates of ``columns``.

    Without ``columns``, the rows of the table may have changed too. The host
    frame then has to hold the newest values: the device copies are dropped
    and made again from it.
    """
    ex = active_execution(model)
    if ex is None or ex.config.device != "gpu":
        return
    _drop_device_memories(ex, columns)
    memories = _memory_names(model)
    frame = model.population.data
    if columns is None:
        # The first agent objects of a run can be made during the run.
        ex.tracked_agents = ex.tracked_agents or _has_agent_objects(model)
    if not ex.tracked_agents:
        resident = ex.device_columns.keys() | ex.released_columns
        written = frame.columns if columns is None else columns
        resident_columns = [name for name in dict.fromkeys(written) if name in resident]
    if columns is None:
        ex.device_columns.clear()
        ex.dirty_columns.clear()
        ex.borrowed_columns.clear()
        ex.agent_writes.clear()
        ex.device_rows_dirty = False
        ex.device_step = None
        ex.host_schema = None
        ex.next_id = max(ex.next_id, int(model.population._next_id()))
        if "id" in frame.columns:
            id_np = frame["id"].to_numpy()
            ex.ids_are_arange = bool(
                frame.height > 0 and np.array_equal(id_np, np.arange(frame.height))
            )
            ex.ids_are_sorted = _ids_are_strictly_sorted(id_np)
        else:
            ex.ids_are_arange = False
            ex.ids_are_sorted = False
        columns = frame.columns
    for name in columns if ex.tracked_agents else resident_columns:
        if name in memories:
            continue
        arr = _numeric_host_array(frame[name], allow_boolean=True) if name in frame.columns else None
        current = ex.device_columns.get(name)
        # A column without any value yet has no type that the device could keep.
        nulls = name in frame.columns and (
            frame[name].null_count() > 0 or frame[name].dtype == pl.Null
        )
        if name == "step" or arr is None or nulls:
            if ex.device_columns.pop(name, None) is not None and nulls:
                ex.released_columns.add(name)
            elif not nulls:
                ex.released_columns.discard(name)
        elif (name in ex.borrowed_columns and current is not None
              and current.shape == arr.shape and current.dtype == arr.dtype):
            current[:] = to_device(arr)
            continue
        else:
            ex.device_columns[name] = to_device(arr)
            ex.released_columns.discard(name)
        ex.dirty_columns.discard(name)
        ex.borrowed_columns.discard(name)


def _spawn_value_fits_dtype(value: Any, device_dtype: np.dtype, xp: Any) -> bool:
    """True when ``value`` holds no nulls and converts exactly to ``device_dtype``."""
    from ._dtypes import array_exact

    if value is None:
        return False
    if isinstance(value, pl.Series):
        if value.null_count() > 0 or value.dtype == pl.Null:
            return False
        arr = _numeric_host_array(value)
        return arr is not None and array_exact(np, arr, device_dtype)
    if isinstance(value, (list, tuple)):
        if any(item is None for item in value):
            return False
        try:
            arr = np.asarray(value)
        except (TypeError, ValueError):
            return False
        return arr.dtype.kind in "biuf" and array_exact(np, arr, device_dtype)
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        mod = xp if getattr(type(value), "__module__", "").startswith("cupy") else np
        try:
            dt = np.dtype(value.dtype)
        except TypeError:
            return False
        if dt.kind not in "biuf":
            return False
        return array_exact(mod, value, device_dtype)
    if isinstance(value, (bool, int, float, np.generic)):
        arr = np.asarray(value).reshape(1)
        return arr.dtype.kind in "biuf" and array_exact(np, arr, device_dtype)
    return False


def can_apply_population_on_device(
    model: "Model",
    staged_removals: list[tuple[str, Any]],
    staged_spawns: list[tuple[int, Any, Dict[str, Any]]],
) -> bool:
    """True when staged removals and spawns can stay 100% resident on device."""
    ex = active_execution(model)
    if ex is None or ex.config.device != "gpu":
        return False
    if ex.exposed_frame is not None:
        reconcile_host_frame(model, ex)
    if ex.tracked_agents or ex.memory_columns or "id" not in ex.device_columns:
        return False
    if any(agent_class is not None for _, agent_class, _ in staged_spawns):
        return False
    schema = (
        ex.host_schema
        if ex.device_rows_dirty and ex.host_schema is not None
        else model.population.data.schema
    )
    non_step_cols = set(schema) - {"step"}
    dev_cols = set(ex.device_columns)
    if non_step_cols != dev_cols:
        return False
    required_spawn_cols = dev_cols - {"id"}
    for kind, payload in staged_removals:
        if kind == "ids":
            if isinstance(payload, (list, tuple)):
                if not all(
                    type(x) is int or isinstance(x, np.integer) for x in payload
                ):
                    return False
            elif hasattr(payload, "dtype"):
                dt = np.dtype(payload.dtype)
                if dt.kind not in "iu":
                    return False
                if dt.kind == "u" and int(payload.size) > 0:
                    if int(to_host(payload.max()).item()) >= 2**63:
                        return False
    xp = ex.xp
    for n, _, cols in staged_spawns:
        if "id" in cols or "step" in cols:
            return False
        if set(cols) != required_spawn_cols:
            return False
        if n == 0:
            continue
        for col_name, value in cols.items():
            target_dtype = np.dtype(ex.device_columns[col_name].dtype)
            if not _spawn_value_fits_dtype(value, target_dtype, xp):
                return False
    return True


def _device_spawn_chunk(value: Any, n: int, dtype: Any, xp: Any) -> Any:
    """Convert a validated spawn column value into a length-``n`` device array."""
    if isinstance(value, pl.Series):
        return xp.asarray(value.to_numpy(), dtype=dtype)
    if isinstance(value, (list, tuple)):
        return xp.asarray(value, dtype=dtype)
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        if len(value.shape) == 0:
            return xp.full(n, value, dtype=dtype)
        return xp.asarray(value, dtype=dtype)
    return xp.full(n, value, dtype=dtype)


def apply_population_on_device(
    model: "Model",
    staged_removals: list[tuple[str, Any]],
    staged_spawns: list[tuple[int, Any, Dict[str, Any]]],
) -> tuple[int, int, Optional[int]]:
    """Apply staged removals (first) and spawns (second) directly on device."""
    ex = active_execution(model)
    if ex is None:
        raise RuntimeError("apply_population_on_device requires an active GPU run")
    if not staged_removals and not staged_spawns:
        return 0, 0, None
    xp = ex.xp
    if ex.exposed_frame is not None:
        reconcile_host_frame(model, ex)
        ex.exposed_frame = None
    was_dirty = ex.device_rows_dirty
    if not was_dirty:
        df = model.population.data
        ex.host_schema = dict(df.schema)
        if "step" in df.columns:
            step_np = df["step"].to_numpy().astype(np.int64, copy=False)
            ex.device_step = to_device(step_np)
        else:
            ex.device_step = xp.zeros(int(ex.device_columns["id"].size), dtype=xp.int64)

    n_removed = 0
    dev_ids = ex.device_columns["id"]
    n_cur = int(dev_ids.size)
    if staged_removals and n_cur > 0:
        dead_mask = xp.zeros(n_cur, dtype=xp.bool_)
        for kind, payload in staged_removals:
            if kind == "mask":
                if isinstance(payload, pl.Series):
                    mask_arr = xp.asarray(payload.to_numpy(), dtype=xp.bool_)
                elif getattr(type(payload), "__module__", "").split(".")[0] == xp.__name__:
                    mask_arr = payload.astype(xp.bool_, copy=False)
                else:
                    mask_arr = xp.asarray(payload, dtype=xp.bool_)
                dead_mask |= mask_arr.ravel()
            else:
                id_arr = xp.asarray(payload, dtype=xp.int64).ravel()
                if int(id_arr.size) == 0:
                    continue
                if ex.ids_are_sorted:
                    pos = xp.searchsorted(dev_ids, id_arr)
                    clipped = xp.minimum(pos, n_cur - 1)
                    found = (pos < n_cur) & (dev_ids[clipped] == id_arr)
                    dead_mask[clipped[found]] = True
                else:
                    dead_mask |= xp.isin(dev_ids, id_arr)
        keep = ~dead_mask
        has_envs = bool(model.__dict__.get("_environments"))
        removed_host: Optional[list] = None
        if model._contract.active or has_envs:
            removed_host = to_host(dev_ids[dead_mask]).tolist()
            if removed_host and model._contract.active:
                model._contract.record_staged_removal(removed_host)
        n_removed = int(to_host(dead_mask.sum()).item())
        if n_removed > 0:
            model.population._id_floor = max(model.population._id_floor, ex.next_id)
            for col_name in list(ex.device_columns):
                ex.device_columns[col_name] = ex.device_columns[col_name][keep]
            ex.device_step = ex.device_step[keep]
            ex.ids_are_arange = False
            ex.device_rows_dirty = True
            ex.dirty_columns.update(ex.device_columns)
            ex.borrowed_columns.clear()
            if removed_host and has_envs:
                model._notify_environments_removed(removed_host)

    total_new = sum(n for n, _, _ in staged_spawns if n > 0)
    first_id: Optional[int] = None
    if total_new > 0:
        old_n = int(ex.device_columns["id"].size)
        start_id = max(ex.next_id, int(model.population._id_floor))
        first_id = start_id
        new_ids = xp.arange(start_id, start_id + total_new, dtype=xp.int64)
        ex.next_id = start_id + total_new
        model.population._id_floor = max(model.population._id_floor, ex.next_id)
        ex.device_columns["id"] = xp.concatenate([ex.device_columns["id"], new_ids])
        ex.device_step = xp.concatenate(
            [ex.device_step, xp.full(total_new, int(model.t), dtype=xp.int64)]
        )
        for col_name in list(ex.device_columns):
            if col_name == "id":
                continue
            existing = ex.device_columns[col_name]
            dtype = existing.dtype
            chunks = [existing]
            for n_batch, _, cols in staged_spawns:
                if n_batch > 0:
                    chunks.append(_device_spawn_chunk(cols[col_name], n_batch, dtype, xp))
            ex.device_columns[col_name] = xp.concatenate(chunks)
        if ex.ids_are_arange and start_id != old_n:
            ex.ids_are_arange = False
        ex.device_rows_dirty = True
        ex.dirty_columns.update(ex.device_columns)
        ex.borrowed_columns.clear()
        if model._contract.active:
            model._contract.record_staged_spawn(range(start_id, start_id + total_new))

    if not was_dirty and not ex.device_rows_dirty:
        ex.host_schema = None
        ex.device_step = None
    return n_removed, total_new, first_id


def _materialize_device_rows(model: "Model", ex: ActiveExecution) -> None:
    """Rebuild host ``population.data`` once from device-resident columns."""
    n = int(ex.device_columns["id"].size) if "id" in ex.device_columns else 0
    schema = ex.host_schema
    col_order = list(schema) if schema is not None else list(ex.device_columns)
    if "step" not in col_order and ex.device_step is not None:
        idx = 1 if col_order and col_order[0] == "id" else len(col_order)
        col_order.insert(idx, "step")
    series_list: list[pl.Series] = []
    for name in col_order:
        if name == "step":
            if ex.device_step is not None:
                host_step = np.asarray(to_host(ex.device_step), dtype=np.int64)
            else:
                host_step = np.zeros(n, dtype=np.int64)
            series_list.append(pl.Series("step", host_step, dtype=pl.Int64))
        else:
            host = to_host(ex.device_columns[name])
            series = pl.Series(name, host)
            if n == 0 and schema is not None and name in schema and series.dtype != schema[name]:
                series = pl.Series(name, [], dtype=schema[name])
            series_list.append(series)
    new_df = pl.DataFrame(series_list)
    model.population.replace_frame(new_df)
    model._bump_id_version()
    ex.device_rows_dirty = False
    ex.dirty_columns.difference_update(ex.device_columns)
    ex.device_step = None
    ex.host_schema = None
    ex.exposed_frame = None
    ex.borrowed_columns.clear()


def sync_all_device_columns(model: "Model", *, dirty_only: bool = False) -> None:
    ex = active_execution(model)
    if ex is None or ex.config.device != "gpu":
        return
    if getattr(ex, "device_rows_dirty", False):
        _materialize_device_rows(model, ex)
        if ex.memory_columns:
            sync_device_memories(model)
        return
    names = ex.dirty_columns if dirty_only else (ex.device_columns.keys() | ex.memory_columns.keys())
    for name in list(names):
        sync_device_column_to_frame(model, name)


def prepare_end_hook(model: "Model") -> None:
    """Publish completed state while the device context is still active."""
    model._flush_pending_writes()
    ex = active_execution(model)
    if ex is not None and ex.config.device == "gpu":
        sync_all_device_columns(model, dirty_only=True)
        synchronize()


def end_execution(model: "Model") -> None:
    """Flush device columns (if any) and clear active execution state.

    ``model._execution`` is always cleared, even when host sync / device
    synchronize fails, so a failed teardown cannot leave a stale active
    execution behind. Sync errors are re-raised after the clear.
    """
    ex = active_execution(model)
    if ex is None:
        return
    sync_error: Optional[BaseException] = None
    try:
        if ex.config.device == "gpu":
            # Device columns are the canonical state during the run.  Only flush
            # columns that the model actually wrote; unchanged columns remain in
            # the original Polars frame and need no host transfer.
            try:
                sync_all_device_columns(model, dirty_only=True)
                synchronize()
            except Exception as exc:
                sync_error = exc
    finally:
        # Always clear — never leave _execution active after teardown.
        model._execution = None
    if sync_error is not None:
        raise sync_error
