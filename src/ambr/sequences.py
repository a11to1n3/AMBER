"""AgentList and view-based subset types (vectorized / OOP agent API).

Architecture
------------
* ``model.agents`` is an :class:`AgentList` — the full population view.
* Filtered / scatter views come from ``agents.where(...)``, ``agents[mask]``,
  and ``agents.at[ids]``.
* All column reads/writes go through ``model._agents_frame()`` /
  ``model._set_frame`` so Polars remains the single source of truth. Views
  record the reads and writes they expose to the contract monitor.

Write path (DRY)
----------------
Columnar writes share helpers in this module plus:

* :mod:`ambr._id_index` — id → row position (cached per id-version)
* :mod:`ambr.performance` — ``apply_scatter_write`` / ``apply_scatter_add``
"""

from __future__ import annotations

from operator import index as _operator_index, methodcaller
from types import MethodType
from typing import Any, Callable, Dict, List, Optional, Type, Union

import numpy as np
import polars as pl

from ._deprecation import warn_deprecated
from ._id_index import resolve_positions
from .agent import REMOVED, Agent, class_assignments, id_assignments
from .base import (
    BaseAgent, Calls, SkippedAgent, end_active_sweep, instance_dict, roster_added,
    roster_removed, running_calls,
)
from . import _sweep
from . import base as _base
from .model import Model
from ._auto_batch import _CALL_ARGUMENTS, note_unbatched, try_batch
from .performance import apply_scatter_add, apply_scatter_write
from .gpu import host_value
from ._dtypes import (
    array_exact,
    exact_cast,
    expression_write_dtype,
    kept_type,
    null_elements,
    numpy_dtype,
    partial_write_dtype,
    written_series,
)


# Names that must live on the Python instance, not as DataFrame columns.
_INTERNAL_ATTRS = frozenset({
    "model",
    "agent_type",
    "_agent_objects",
    "_agents_by_id",
    "_ids",
    "_parent",
})


# =============================================================================
# Shared value / frame helpers (used by _write_column, set, scatter_add)
# =============================================================================


def _require_length(name: str, length: int, n: int) -> None:
    """Raise if a value's length does not match the view length ``n``."""
    if length != n:
        raise ValueError(
            f"length {length} for {name!r} does not match view length {n}"
        )


def _normalize_delta(name: str, value: Any, n: int, xp=np) -> Any:
    """Coerce a scatter_add value into a length-``n`` array (NumPy or CuPy)."""
    if isinstance(value, pl.Series):
        _require_length(name, value.len(), n)
        data = value.to_numpy()
        return xp.asarray(data) if xp is not np else data
    if isinstance(value, list):
        _require_length(name, len(value), n)
        data = np.asarray(value)
        return xp.asarray(data) if xp is not np else data
    if hasattr(value, "shape") or (
        hasattr(value, "__len__") and not isinstance(value, (str, bytes))
    ):
        if getattr(type(value), "__module__", "").split(".")[0] == xp.__name__:
            _require_length(name, len(value), n)
            return value
        from .gpu import to_host

        host = np.asarray(to_host(value))
        _require_length(name, len(host), n)
        return xp.asarray(host) if xp is not np else host
    # Scalar broadcast.
    return xp.full(n, value) if xp is not np else np.full(n, value)


def _value_to_series(name: str, value: Any, n: int) -> pl.Series:
    """Coerce assignment value to a Polars Series of length ``n``."""
    value = host_value(value)
    if isinstance(value, pl.Series):
        series = value
    elif isinstance(value, list):
        # A list of values (agents' or the caller's) holds each one exactly.
        series = written_series(name, value)
    else:
        data = value if isinstance(value, np.ndarray) else [value] * n
        series = pl.Series(name, data, strict=False)
    if series.len() != n:
        raise ValueError(
            f"Cannot assign Series of length {series.len()} to view of length {n}"
            + (f" for column {name!r}" if name else "")
        )
    return series


def _value_items(value: Any, n: int) -> List[Any]:
    """Return length-``n`` Python values for writing into an Object column."""
    value = host_value(value)
    if isinstance(value, pl.Series):
        items = value.to_list()
    elif isinstance(value, list):
        items = value
    elif isinstance(value, np.ndarray):
        items = value.tolist()
    else:
        items = [value] * n
    if len(items) != n:
        raise ValueError(
            f"Cannot assign values of length {len(items)} to view of length {n}"
        )
    return items


def _replace_object_cells(
    column: pl.Series, positions: Optional[np.ndarray], value: Any, n: int
) -> pl.Series:
    """Return an Object Series with ``positions`` replaced by ``value``."""
    if n == 0 or positions is None:
        return column
    items = _value_items(value, n)
    base = column.to_list()
    for pos, item in zip(positions, items):
        base[int(pos)] = item
    return pl.Series(column.name, base, dtype=pl.Object)


def _contains_nulls(value: Any) -> bool:
    """True when an assigned value holds ``None`` or a Polars null."""
    if value is None:
        return True
    if isinstance(value, pl.Series):
        return value.null_count() > 0
    if isinstance(value, list):
        return any(item is None for item in value)
    if isinstance(value, np.ndarray) and value.dtype.kind == "O":
        return any(item is None for item in value.ravel())
    return False


def _kept_type(values: pl.Series, df: pl.DataFrame, name: str) -> pl.Series:
    """``values`` in the existing column's dtype when they convert exactly."""
    return kept_type(values, df.schema[name]) if name in df.columns else values


def _widened(df: pl.DataFrame, values: pl.Series, name: str):
    """Give a partial write and its column a dtype that holds both exactly.

    Returns the frame, with the column cast when it widens, and the values in
    that dtype. Raises TypeError when no dtype holds both (see
    :func:`ambr._dtypes.partial_write_dtype`).
    """
    if name not in df.columns or values.dtype == df.schema[name]:
        return df, values
    target = partial_write_dtype(df[name], values, name)
    if target is None:
        # Strings, structs, objects, lists of these: the update join chooses the type.
        return df, values
    if df.schema[name] != target:
        df = df.with_columns(df[name].cast(target))
    return df, values.cast(target)


def _device_value(xp: Any, value: Any) -> Any:
    """``value`` as a NumPy or CuPy array or scalar for an exactness check, or None."""
    if isinstance(value, pl.Series):
        return value.to_numpy()
    if isinstance(value, (list, tuple, dict, set, str, bytes)) or value is None:
        return None
    if getattr(value, "shape", None) is not None and len(value.shape) >= 1:
        return value
    array = np.asarray(host_value(value))
    return array.reshape(1) if array.dtype.kind in "biuf" else None


def _ensure_columns(df: pl.DataFrame, names: List[str]) -> pl.DataFrame:
    """Add missing columns as null-filled so updates can target them."""
    missing = [c for c in names if c not in df.columns]
    if not missing:
        return df
    return df.with_columns(
        [pl.Series(c, [None] * df.height, strict=False) for c in missing]
    )


def _same_buffer(a: pl.Series, b: pl.Series) -> bool:
    """True when both hold the same memory, so that their values are equal.

    Polars copies a shared buffer before it changes a value in place, so this
    stays true for as long as both exist, unless code changes a NumPy array
    from which a Series was made. False does not mean that they differ.
    """
    if a.len() != b.len() or a.dtype != b.dtype:
        return False
    try:
        first, second = a.to_numpy(allow_copy=False), b.to_numpy(allow_copy=False)
    except Exception:  # several chunks, nulls, or a type that NumPy cannot view
        return False
    return first.ctypes.data == second.ctypes.data


def _is_full_population(ids: pl.Series, df: pl.DataFrame) -> bool:
    """True when ``ids`` is exactly the full agent table order (fast path)."""
    if ids.len() != df.height:
        return False
    table_ids = df["id"]
    return _same_buffer(ids, table_ids) or ids.equals(table_ids)


def _commit_with_columns(
    model: Model,
    df: pl.DataFrame,
    series_list: List[pl.Series],
    *,
    written_columns: Optional[List[str]] = None,
    target_ids=None,
) -> None:
    """Single seam: ``with_columns`` + optional contract commit."""
    model._set_frame(
        df.with_columns(series_list),
        written_columns=written_columns,
        target_ids=target_ids,
    )


def _row_positions(model: Model, df: pl.DataFrame, ids: pl.Series) -> np.ndarray:
    """The row of each of ``ids`` in the agent table ``df``.

    KeyError names the first id that has no row.
    """
    try:
        return resolve_positions(model, df, ids.to_numpy())
    except KeyError:
        rows = set(df["id"].to_list()) if "id" in df.columns else set()
        for agent_id in ids.to_list():
            if agent_id not in rows:
                raise KeyError(
                    f"agent id {agent_id!r} has no row in the agent table; "
                    "model.add_agents(...), model.add_agent(agent) and "
                    "AgentList(model, n, AgentClass) give agents their rows"
                ) from None
        raise


def _ordinary_targets(model: Model, ids: pl.Series, df: pl.DataFrame):
    """Validate ordinary assignment targets before writing any columns."""
    full = _is_full_population(ids, df)
    if len(ids) < 2:
        unique = True
    elif full:
        # Most populations have increasing integer IDs. Avoid a hash pass for
        # them and check actual values even after a direct frame replacement.
        # The ids of the last check are kept, so their buffer is not reused.
        checked = model.__dict__.get("_increasing_ids")
        unique = checked is not None and _same_buffer(ids, checked)
        if not unique:
            values = ids.to_numpy()
            unique = bool(values.dtype.kind in "iu" and np.all(values[:-1] < values[1:]))
            model.__dict__["_increasing_ids"] = ids if unique else None
    else:
        unique = False
    if not unique and ids.n_unique() != ids.len():
        raise ValueError(
            "Ordinary writes require unique target IDs. Use a scatter reduction for repeated targets."
        )
    positions = _row_positions(model, df, ids) if len(ids) and not full else None
    return full, positions


def _is_root_gpu_view(view: "_BaseView", model: Model) -> bool:
    """True for a non-tracked root ``model.agents`` view during a GPU run."""
    from .execution import active_execution, is_gpu_active

    if type(view) is not AgentList or view._agent_objects or view._emptied:
        return False
    if not is_gpu_active(model):
        return False
    ex = active_execution(model)
    return ex is not None and not ex.tracked_agents


def _try_prepare_device_full_write(
    ex: Any, model: Model, name: str, value: Any
) -> Any | None:
    """Validate and convert a whole-column value for device-resident assignment.

    Returns the converted device array (length ``n``) when the write can stay
    entirely on device without altering the column dtype, else ``None``.
    Raises ``ValueError`` when the array length does not match ``n``.
    """
    from .execution import get_device_column

    if isinstance(value, pl.Expr) or _contains_nulls(value):
        return None
    xp = ex.xp
    dev_col = get_device_column(model, name)
    n = int(dev_col.shape[0])
    checked = _device_value(xp, value)
    if checked is None:
        return None
    module = xp if getattr(type(checked), "__module__", "").startswith("cupy") else np
    device_dtype = np.dtype(dev_col.dtype)
    schema = (
        ex.host_schema if ex.host_schema is not None else model.population.data.schema
    )
    if numpy_dtype(schema.get(name)) != device_dtype:
        return None
    if not array_exact(module, checked, device_dtype):
        return None
    if isinstance(value, pl.Series):
        vals = xp.asarray(checked, dtype=device_dtype)
    elif getattr(value, "shape", None) is not None and len(value.shape) >= 1:
        vals = xp.asarray(value, dtype=device_dtype)
    else:
        vals = xp.full(n, checked[0], dtype=device_dtype)
    if int(vals.shape[0]) != n:
        raise ValueError(
            f"Cannot assign array of length {vals.shape[0]} "
            f"to view of length {n} for column {name!r}"
        )
    return vals


def _record_expression_reads(model: Model, df: pl.DataFrame, expression: pl.Expr) -> None:
    if model._contract.active:
        columns = df.columns if expression.meta.has_multiple_outputs() else expression.meta.root_names()
        for name in columns:
            model._contract_record_borrow(name)


def _model_has_column_no_sync(model: Any, name: str) -> bool:
    """True when ``model`` currently has a column named ``name``, without GPU sync."""
    state = getattr(model, "__dict__", None)
    if state is None:
        return False
    ex = state.get("_execution")
    if ex is not None:
        if name in (getattr(ex, "device_columns", None) or ()) or name in (
            getattr(ex, "memory_columns", None) or ()
        ):
            return True
        if getattr(ex, "device_rows_dirty", False):
            host_schema = getattr(ex, "host_schema", None)
            if host_schema is not None and name in host_schema:
                return True
        exposed = getattr(ex, "exposed_frame", None)
        if exposed is not None:
            frame = exposed[0] if isinstance(exposed, tuple) and exposed else exposed
            cols = getattr(frame, "columns", None)
            if cols is not None and name in cols:
                return True
    pending = state.get("_pending_writes")
    if pending and name in pending:
        return True
    pop = state.get("population")
    data = getattr(pop, "_data", None)
    cols = getattr(data, "columns", None)
    return cols is not None and name in cols


class _ViewDrawDescriptor:
    """Expose ``view.draw(event, index=0)`` unless agents have a ``draw`` column."""

    def __init__(self, func: Callable[..., Any]) -> None:
        self._func = func
        self.__doc__ = func.__doc__

    def __get__(self, obj: Optional["_BaseView"], objtype: Any = None) -> Any:
        if obj is None:
            return self._func
        model = obj.__dict__.get("model")
        if model is not None and _model_has_column_no_sync(model, "draw"):
            return obj._get_view_attribute("draw", broadcast=False)
        return MethodType(self._func, obj)


class _BaseView:
    """Attribute/assignment protocol shared by every view type.

    Subclasses implement :meth:`_ids_series` (the agents this view covers).
    Reads join against the model's agent frame; writes go through
    :meth:`_write_column` / :meth:`set` / :meth:`scatter_add`.
    """

    # Subclasses override.
    def _ids_series(self) -> pl.Series:
        raise NotImplementedError

    # --- attribute protocol -------------------------------------------------

    def __getattr__(self, name: str):
        return self._get_view_attribute(name)

    def _get_view_attribute(self, name: str, *, broadcast: bool = True):
        if name.startswith("_") or name in _INTERNAL_ATTRS:
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}"
            )
        model = self.__dict__.get("model")
        if model is None:
            raise AttributeError(name)
        if not (broadcast and name == "step") and _is_root_gpu_view(self, model):
            from .device_columns import DeviceColumn
            from .execution import device_column_names

            if name in device_column_names(model):
                model._contract_record_borrow(name)
                return DeviceColumn(model, name)
        df = model._frame_for_columns()
        execution = model.__dict__.get("_execution")
        if execution is not None and (
            name in execution.memory_columns or name in execution.dirty_columns
        ):
            from .execution import device_column_names, sync_device_column_to_frame

            if name not in device_column_names(model):
                # Memories and Boolean columns are read from the host table,
                # so the values that the device changed are copied there.
                sync_device_column_to_frame(model, name, bindings=False)
                df = model.population.data
        has_column = name in df.columns
        # Tracked agents may define step() alongside the creation-step column.
        if broadcast and (name == "step" or not has_column):
            root = self._root()
            agents = getattr(root, "_agent_objects", None)
            if agents:
                # A view of a list with several classes calls the methods of
                # its own agents, which the list's first agent may lack.
                head = agents[0] if self is root else self._head(agents[0])
                method = getattr(head, name, None)
                if callable(method):
                    def _dispatch(*args, **kwargs):
                        if args or kwargs:
                            note_unbatched(self, name, _CALL_ARGUMENTS)
                        elif count := try_batch(self, name):
                            return np.full(count, None, dtype=object)
                        results = self._call_agents(name, args, kwargs, optional=False)
                        if results and results.count(None) == len(results):
                            # What np.array returns for these, without
                            # inspecting each result.
                            return np.full(len(results), None, dtype=object)
                        try:
                            return np.array(results)
                        except (ValueError, TypeError):
                            return results
                    return _dispatch
            elif agents is not None and callable(
                getattr(self._head(getattr(root, "agent_type", None)), name, None)
            ):
                # A tracked population with no agents left (or none added):
                # a method call reaches no agent, rather than reading the
                # ``step`` column or failing.
                def _dispatch_none(*args, **kwargs):
                    return np.array([], dtype=object)
                return _dispatch_none
        if not has_column:
            raise AttributeError(
                f"{type(self).__name__!r} has no column {name!r}; "
                f"available columns: {df.columns}"
            )
        model._contract_record_borrow(name)
        ids = self._ids_series()
        from .device_columns import DeviceColumn
        from .execution import device_column_names, get_device_column

        resident = name in device_column_names(model)
        # Full population: return the column without a join.
        if _is_full_population(ids, df):
            if type(self) is AgentList:
                return DeviceColumn(model, name) if resident else df[name]
        # Align Series with the view's id order (scatter views may repeat ids).
        # When name is "id", skip the join to avoid a duplicate-column error.
        if name == "id":
            return ids
        if resident:
            from .gpu import to_host

            positions = _row_positions(model, df, ids)
            host = to_host(get_device_column(model, name)[positions])
            return pl.Series(name, host)
        ids_df = pl.DataFrame([ids.rename("id")])
        return ids_df.join(df.select("id", name), on="id", how="left")[name]

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_") or name in _INTERNAL_ATTRS:
            object.__setattr__(self, name, value)
            return
        self._write_column(name, value)

    # --- columnar writes ----------------------------------------------------

    def _write_column(self, name: str, value: Any) -> None:
        """Assign ``value`` to column ``name`` over this view's agents.

        Accepts scalars, ``pl.Series`` / ``np.ndarray`` / list matching
        ``len(view)``, and ``pl.Expr`` evaluated over the view's rows.

        Path selection (fast → slow):

        1. Polars expression → ``with_columns`` over the whole table, or
           filter + join for a view of fewer rows or another order
        2. Full population → single ``with_columns``
        3. Unique subset + numeric column → Numba/NumPy scatter-write
        4. Fallback → ``df.update(on='id')``
        """
        model = self.__dict__["model"]
        from .device_columns import DeviceColumn

        if isinstance(value, DeviceColumn):
            # ``agents.a = agents.b`` on GPU: write the column's values. This
            # is a read of the source column, not a mutable borrow.
            value = value._array()
        if (
            _is_root_gpu_view(self, model)
            and not model._pending_writes
            and not model._pending_removals
        ):
            from .execution import (
                active_execution,
                device_column_names,
                get_device_column,
                reconcile_host_frame,
            )

            if name in device_column_names(model):
                ex = active_execution(model)
                if ex is not None and ex.exposed_frame is not None:
                    reconcile_host_frame(model, ex)
                if ex is not None and name in device_column_names(model):
                    vals = _try_prepare_device_full_write(ex, model, name, value)
                    if vals is not None:
                        dev_col = get_device_column(model, name)
                        if int(dev_col.shape[0]) > 0:
                            if (
                                name in ex.borrowed_columns
                                and dev_col.shape == vals.shape
                                and dev_col.dtype == vals.dtype
                            ):
                                dev_col[:] = vals
                            else:
                                ex.device_columns[name] = vals
                        ex.dirty_columns.add(name)
                        monitor = model._contract
                        target_ids = (
                            self._ids_series()
                            if monitor.active and monitor._current_activation is not None
                            else None
                        )
                        monitor.record_commit([name], target_ids)
                        return
        ids = self._ids_series()
        n = ids.len()
        df = model._frame_for_columns()
        full, positions = _ordinary_targets(model, ids, df)

        # --- expression path ------------------------------------------------
        if isinstance(value, pl.Expr):
            df = model._agents_frame()
            _record_expression_reads(model, df, value)
            if (
                _is_full_population(ids, df)
                and not df["id"].null_count()
                and "__new__" not in df.columns
            ):
                # The view is every row in table order, which the filter
                # below keeps and the join matches row by row.
                computed = df.with_columns(value.alias("__new__"))
            else:
                sub = df.filter(pl.col("id").is_in(ids.to_list())).select(
                    pl.col("id"), value.alias("__new__")
                )
                computed = _ensure_columns(df, [name]).join(sub, on="id", how="left")
            computed = _ensure_columns(computed, [name])
            joined = computed.with_columns(
                pl.when(pl.col("__new__").is_not_null())
                .then(pl.col("__new__"))
                .otherwise(pl.col(name))
                .alias(name)
            ).drop("__new__")
            # Polars gives the column the supertype of its values and the
            # expression's. When that type would change a kept or a new
            # value, the column takes the type a partial write of the new
            # values gives it, or the write raises TypeError.
            new = computed["__new__"]
            dtype = expression_write_dtype(computed[name], new, joined.schema[name], name)
            if dtype is not None:
                joined = computed.with_columns(
                    new.cast(dtype, strict=False)
                    .zip_with(new.is_not_null(), computed[name].cast(dtype, strict=False))
                    .alias(name)
                ).drop("__new__")
            model._set_frame(joined, written_columns=[name], target_ids=ids)
            return

        has_nulls = _contains_nulls(value)

        # --- GPU whole-population: accept device/host arrays without Polars ---
        # A device column cannot hold nulls, so the device path is used only
        # when every value converts to the column's dtype exactly; the column
        # then keeps its dtype, as on CPU. Other values take the host path
        # below, which gives the column the values' dtype and refreshes or
        # releases the device copy.
        if full and type(self) is AgentList:
            from .device_columns import device_scatter_write, model_uses_device_columns
            from .execution import active_xp, device_column_names, get_device_column

            if (
                model_uses_device_columns(model)
                and name in device_column_names(model)
                and not has_nulls
            ):
                xp = active_xp(model)
                checked = _device_value(xp, value)
                module = (
                    xp if getattr(type(checked), "__module__", "").startswith("cupy") else np
                )
                device_dtype = np.dtype(get_device_column(model, name).dtype)
                if (
                    checked is not None
                    and numpy_dtype(df.schema.get(name)) == device_dtype
                    and array_exact(module, checked, device_dtype)
                ):
                    pos = xp.arange(n, dtype=xp.int64)
                    if isinstance(value, pl.Series):
                        vals = xp.asarray(checked)
                    elif getattr(value, "shape", None) is not None and len(value.shape) >= 1:
                        vals = xp.asarray(value)
                    else:
                        vals = xp.full(n, checked[0])
                    if int(vals.shape[0]) != n:
                        raise ValueError(
                            f"Cannot assign array of length {vals.shape[0]} "
                            f"to view of length {n} for column {name!r}"
                        )
                    device_scatter_write(
                        model, name, pos, vals, positions_on_device=True, target_ids=ids
                    )
                    return

        # The column keeps its dtype when every value converts exactly (None
        # stores nulls in any dtype); otherwise it takes the values' dtype.
        values = _kept_type(_value_to_series(name, value, n), df, name)

        # --- whole-population fast path (root AgentList only) ---------------
        if full and type(self) is AgentList:
            _commit_with_columns(
                model, df, [values.alias(name)], written_columns=[name], target_ids=ids
            )
            return

        # --- subset scatter-write (unique ids, existing numeric column) -----
        # Only for values that keep the column dtype exactly, without nulls in
        # the values or the column: NumPy and device arrays hold no nulls.
        # Anything else takes the update join below, which widens the column.
        if (
            n > 0
            and name in df.columns
            and not has_nulls
            and values.dtype == df.schema[name]
            and numpy_dtype(values.dtype) is not None
            and not df[name].null_count()
            # An Array with a null element becomes NaN or 0 in NumPy.
            and not null_elements(values)
            and not null_elements(df[name])
        ):
            try:
                if positions is None:  # a subview in full table order
                    positions = np.arange(n, dtype=np.int64)
                vals = values.to_numpy()
                from .device_columns import (
                    device_scatter_write,
                    model_uses_device_columns,
                )
                from .execution import active_xp, device_column_names

                if (
                    model_uses_device_columns(model)
                    and name in device_column_names(model)
                    and vals.dtype.kind != "O"
                ):
                    xp = active_xp(model)
                    device_scatter_write(
                        model,
                        name,
                        xp.asarray(positions, dtype=xp.int64),
                        xp.asarray(vals),
                        positions_on_device=True,
                        target_ids=ids,
                    )
                    return
                df = model._agents_frame()
                base = df[name].to_numpy()
                # Object / mixed columns fall through to the join path.
                if base.dtype.kind != "O" and vals.dtype.kind != "O":
                    out = apply_scatter_write(base.copy(), positions, vals)
                    _commit_with_columns(
                        model,
                        df,
                        [pl.Series(name, out, strict=False)],
                        written_columns=[name],
                        target_ids=ids,
                    )
                    return
            except (TypeError, ValueError):
                pass

        # --- general update join --------------------------------------------
        # Values that keep the column dtype are written as they are; others
        # widen the column to a dtype that holds the old and new values.
        df = model._agents_frame()
        df = _ensure_columns(df, [name])
        if df.schema[name] == pl.Object:
            # Polars update-by-join fails on Object vs List/scalar supertypes;
            # rebuild the Object column directly to preserve Python objects.
            if full and n > 0:
                updated = pl.Series(name, _value_items(value, n), dtype=pl.Object)
            else:
                updated = _replace_object_cells(df[name], positions, value, n)
            _commit_with_columns(
                model, df, [updated], written_columns=[name], target_ids=ids
            )
            return
        df, values = _widened(df, _kept_type(values, df, name), name)
        update_df = pl.DataFrame([ids.rename("id"), values.rename(name)])
        # include_nulls: a None written to a row is stored as null there.
        model._set_frame(
            df.update(update_df, on="id", how="left", include_nulls=True),
            written_columns=[name],
            target_ids=ids,
        )

    @property
    def ids(self) -> pl.Series:
        return self._ids_series()

    # --- filtering ----------------------------------------------------------

    def where(self, predicate) -> "FilteredAgentList":
        """Return a view of agents matching a boolean Series or Polars expression."""
        model = self.__dict__["model"]
        base_ids = self._ids_series()
        if isinstance(predicate, pl.Series):
            if predicate.dtype != pl.Boolean:
                raise TypeError("Series predicate must be boolean")
            if predicate.len() != base_ids.len():
                raise ValueError(
                    f"Boolean mask length {predicate.len()} does not match "
                    f"view length {base_ids.len()}"
                )
            new_ids = base_ids.filter(predicate)
        elif isinstance(predicate, pl.Expr):
            df = model._agents_frame()
            sub = df.filter(pl.col("id").is_in(base_ids.to_list())).filter(predicate)
            _record_expression_reads(model, df, predicate)
            new_ids = sub["id"]
        elif hasattr(predicate, "dtype") and getattr(predicate.dtype, "kind", "") in (
            "b",
            "?",
        ):
            from .gpu import to_host

            mask = np.asarray(to_host(predicate), dtype=bool).ravel()
            if mask.size != base_ids.len():
                raise ValueError(
                    f"Boolean mask length {mask.size} does not match "
                    f"view length {base_ids.len()}"
                )
            new_ids = base_ids.filter(pl.Series("mask", mask))
        else:
            raise TypeError("predicate must be a polars Series (boolean) or Expr")
        return self._narrowed(new_ids)

    def _narrowed(self, ids: pl.Series) -> "FilteredAgentList":
        """A view of some of this view's agents; it keeps the agent class of a view that has one."""
        view = FilteredAgentList(self.__dict__["model"], ids, parent=self._root())
        kind = self.__dict__.get("agent_type") if "_parent" in self.__dict__ else None
        if kind is not None:
            object.__setattr__(view, "agent_type", kind)
        return view

    def select(self, selection) -> "_BaseView":
        """Deprecated AgentPy filter; use ``where(expr)`` / ``at[ids]`` / ``[mask]``."""
        warn_deprecated(
            "AgentList.select(...)",
            "agents.where(expr) / agents.at[ids] / agents[mask]",
        )
        return self._select_impl(selection)

    def _select_impl(self, selection) -> "_BaseView":
        """AgentPy-compatible filter.

        Accepts bool masks (list/ndarray/Series), Polars expressions,
        and id lists. Returns a FilteredAgentList or ScatterAgentList.
        """
        model = self.__dict__["model"]
        root = self._root()
        if isinstance(selection, pl.Expr):
            return self.where(selection)
        if isinstance(selection, pl.Series):
            if selection.dtype == pl.Boolean:
                return self.where(selection)
            return FilteredAgentList(model, selection.rename("id"), parent=root)
        if isinstance(selection, (list, np.ndarray)):
            arr = np.asarray(selection)
            if arr.dtype == bool:
                ids = self._ids_series()
                if len(arr) != ids.len():
                    raise ValueError(
                        f"Boolean mask length ({len(arr)}) does not match "
                        f"view length ({ids.len()})"
                    )
                picked = ids.filter(pl.Series("mask", arr))
                return self._narrowed(picked)
            # List of ids
            return FilteredAgentList(model, pl.Series("id", arr.tolist()), parent=root)
        raise TypeError(f"select() unsupported type: {type(selection)}")

    def _root(self) -> "AgentList":
        return self.__dict__.get("_parent") or self  # type: ignore[return-value]

    def _head(self, default: Any) -> Any:
        """What a method name is looked up on: this view's first agent.

        An empty view of one agent class (from ``of_type``, from
        ``add_agents`` with a class, or a selection of either) answers with
        that class, and any other view without a first agent object with
        ``default``.
        """
        ids = self._ids_series()
        if len(ids):
            agent = (getattr(self._root(), "_agents_by_id", None) or {}).get(ids[0])
            return default if agent is None else agent
        kind = self.__dict__.get("agent_type")
        return default if kind is None else kind

    def of_type(self, agent_class: type) -> "FilteredAgentList":
        """Return a view of the agents that are instances of ``agent_class``.

        The view lists them in this view's order and includes the agents of
        subclasses::

            wolves = self.agents.of_type(Wolf)
            wolves.step()
            hungry = wolves.where(wolves.energy < 2)

        It is a view like the one :meth:`where` returns: its columns can be
        read and written, and it can be iterated, counted and filtered
        again. It holds the agents the list has when it is made; agents
        added later are in the view of a later call, and an agent removed
        with :meth:`ambr.Agent.remove` leaves the view. Rows without an
        agent object, which ``add_agents(n)`` without ``agent_class``
        makes, belong to no class.

        The list keeps the classes of its agents between calls, so a call
        reads the agents only after the list has changed.
        """
        if not isinstance(agent_class, type):
            raise TypeError(
                f"of_type takes an agent class, not {type(agent_class).__name__}"
            )
        root = self._root()
        ids = root._ids_of_type(agent_class)
        if self is not root:
            own = self._ids_series()
            ids = own.filter(own.is_in(ids.to_list()))
        view = FilteredAgentList(self.__dict__["model"], ids, parent=root)
        object.__setattr__(view, "agent_type", agent_class)
        return view

    # --- length / iteration -------------------------------------------------

    def __len__(self) -> int:
        return self._ids_series().len()

    def __iter__(self):
        lookup = getattr(self._root(), "_agents_by_id", None) or {}
        for aid in self._ids_series().to_list():
            agent = lookup.get(aid)
            if agent is not None:
                yield agent

    @property
    def at(self) -> "_AtIndexer":
        return _AtIndexer(self)

    # --- method dispatch ----------------------------------------------------

    def call(self, method_name: str, *args, **kwargs):
        """Invoke ``method_name`` on each Python Agent in this view."""
        if args or kwargs:
            note_unbatched(self, method_name, _CALL_ARGUMENTS)
        elif count := try_batch(self, method_name):
            return np.full(count, None, dtype=object)
        results = self._call_agents(method_name, args, kwargs, optional=True)
        try:
            return np.array(results)
        except ValueError:
            return results

    def _call_agents(self, method_name, args, kwargs, *, optional):
        model = self.__dict__["model"]
        end_active_sweep(model)
        monitor = model._contract
        ordered = self
        if monitor.active:
            monitor.begin_sweep(self, method_name, single_phase=not args and not kwargs)
        if monitor._in_replay:
            from .scheduling import _replay_order

            override = model._activation_override_order
            if override is None:
                raise ValueError("replay requires one activation sweep")
            ordered = _replay_order(list(self), model, override)
        traced = monitor.active or monitor._in_replay
        # Hold the columns the method names in dicts keyed by agent while it
        # runs (ambr._sweep), so reads and writes skip the column descriptors
        # and the write queue.
        sweep = None if traced else _sweep.begin(model, method_name, len(self))
        # The calls go through a copy of the agents, in their order when the
        # sweep starts. An agent taken out of the list during the sweep is
        # replaced there by a stand-in: it is not called if its turn had not
        # come, and no other agent loses its turn. Put back before its turn,
        # it gets the turn back. An agent new to the list is called from the
        # next sweep on.
        root = self._root()
        calls = Calls(list(ordered), getattr(root, "__dict__", {}).get("_agent_objects"))
        ordered = calls.start()
        running_calls.append(calls)
        results = []
        try:
            with model._watch_sweep_rng():
                if not traced and not optional:
                    results = calls.results(
                        list(map(methodcaller(method_name, *args, **kwargs), ordered))
                    )
                    return results
                for agent in ordered:
                    if type(agent) is SkippedAgent:
                        continue
                    aid = getattr(agent, "id", None) if traced else None
                    if aid is not None:
                        if monitor._in_replay:
                            monitor._current_activation = aid
                        else:
                            monitor.begin_activation(aid)
                    try:
                        if optional:
                            method = getattr(agent, method_name, None)
                            if callable(method):
                                results.append(method(*args, **kwargs))
                        else:
                            results.append(getattr(agent, method_name)(*args, **kwargs))
                    finally:
                        if aid is not None:
                            if monitor._in_replay:
                                monitor._current_activation = None
                            else:
                                monitor.end_activation()
        finally:
            running_calls.remove(calls)
            if sweep is not None:
                sweep.end()
        return results

    def random(self, n: int = 1, replace: bool = False):
        """Sample agent id(s) from this view (AgentPy-style helper).

        Returns a single id when ``n == 1``, otherwise a list of ids.
        Uses ``model.rng`` when available. :meth:`random_agent` returns the
        agent itself.
        """
        # Only an AgentList has a roster of agent objects.
        roster = self.__dict__.get("_agent_objects")
        if roster and n == 1 and not replace:
            rng = getattr(self.__dict__["model"], "rng", None)
            if type(rng) is np.random.Generator:
                # Same draw and stream position as rng.choice(ids), without
                # building the ids.
                return int(roster[rng.integers(0, len(roster))].id)
        series = self._ids_series()
        if not len(series):
            raise ValueError("cannot sample from an empty agent view")
        n = int(n)
        if n < 1:
            raise ValueError("n must be >= 1")
        model = self.__dict__["model"]
        rng = getattr(model, "rng", None)
        if rng is None:
            rng = np.random.default_rng()
        if n == 1 and not replace:
            if type(rng) is np.random.Generator:
                # Same draw and stream position as rng.choice(ids), without
                # building the list of ids on every call.
                return int(series[int(rng.integers(0, len(series)))])
            return int(rng.choice(series.to_list()))
        ids = series.to_list()
        if not replace and n > len(ids):
            raise ValueError(
                f"cannot sample {n} unique agents from a view of size {len(ids)}"
            )
        picked = rng.choice(ids, size=n, replace=replace)
        return [int(x) for x in np.atleast_1d(picked)]

    def random_agent(self) -> Agent:
        """Pick one agent of this view at random, with ``model.rng``.

        Returns the :class:`~ambr.Agent` itself, so a rule can use it at once::

            other = self.model.agents.random_agent()
            other.wealth += 1

        Every agent of the view is equally likely, including the agent whose
        rule makes the call. The view needs agent objects, which
        ``add_agents(n, agent_class=...)`` creates; without them, and for an
        empty view, ValueError is raised.
        """
        agent_id = self.random()
        agent = (getattr(self._root(), "_agents_by_id", None) or {}).get(agent_id)
        if agent is None:
            raise ValueError(
                f"agent {agent_id} has no agent object; add_agents(n, agent_class=...) "
                "creates them, and random() picks an id"
            )
        return agent

    def apply(self, func: Callable[[Agent], Any]) -> pl.Series:
        return pl.Series([func(a) for a in self])

    # --- legacy aliases -----------------------------------------------------

    def record(self, name: str, value: Any) -> None:
        """Deprecated alias for ``view.<name> = value`` (or ``view.set(...)``)."""
        warn_deprecated("AgentList.record(name, value)", "view.<name> = value (or view.set(...))")
        self._write_column(name, value)

    def update_data(self, data: Dict[str, Any]) -> None:
        """Deprecated alias for a multi-column write (``view.set(**cols)``)."""
        warn_deprecated("AgentList.update_data(data)", "view.set(**cols)")
        self.set(**data)

    # --- ergonomic read / write --------------------------------------------

    def _named_column(self, name: str):
        if name == "step":
            return self._get_view_attribute(name, broadcast=False)
        return getattr(self, name)

    def _column_array(self, name: str):
        """Column as ndarray — zero-copy on GPU via :class:`~ambr.device_columns.DeviceColumn`."""
        col = self._named_column(name)
        if hasattr(col, "array"):
            return col.array
        model = self.__dict__["model"]
        if (type(self) is AgentList and model.xp is not np
                and _is_full_population(self._ids_series(), model._frame_for_columns())):
            # Boolean columns stay in Polars, as masks, and so do columns that
            # hold nulls or were added during the run. Their array goes to the
            # device like those of the resident columns it is used with.
            from .execution import _numeric_host_array

            host = _numeric_host_array(col, allow_boolean=True)
            if host is not None:
                return model.xp.asarray(host)
        model._contract_record_mutable_borrow(name)
        return col.to_numpy()

    def array(self, *columns: str):
        """Return columns as NumPy/CuPy arrays aligned to this view.

        On ``model.gpu().run()``, the numeric columns of ``model.agents`` are
        device-resident and returned without a host round-trip: the array is
        the column, and a change in place changes the agents. Boolean
        columns, numeric columns with nulls (as NaN) and columns added during
        the run are copied to the device at each call, so write a changed copy
        back to the column. A Boolean column with nulls stays a NumPy array of
        objects, because the device has no such type; give every agent a value
        first, for example in ``setup()``. The arrays of some of the agents
        are host arrays. Use :meth:`numpy` when you need host ``ndarray``
        outputs.
        """
        arrays = tuple(self._column_array(c) for c in columns)
        return arrays[0] if len(columns) == 1 else arrays

    def numpy(self, *columns: str):
        """Return the named columns as host numpy arrays, aligned to this view.

        ``x = agents.numpy('x')`` returns one array; ``x, y = agents.numpy('x',
        'y')`` returns a tuple -- a one-call replacement for the repeated
        ``agents.x.to_numpy()`` idiom.
        """
        arrays = tuple(self._named_column(c).to_numpy() for c in columns)
        return arrays[0] if len(columns) == 1 else arrays

    @_ViewDrawDescriptor
    def draw(self, event: str, index: int = 0):
        """Return deterministic order-independent uniform draws in ``[0, 1)``.

        Aligned to this view's agent IDs and bit-for-bit identical to
        :meth:`ambr.Agent.draw` at ``(model._keyed_seed, model.t, id, event, index)``.
        Returns a ``float64`` NumPy array on CPU and a ``float64`` CuPy array
        during ``model.gpu().run()``.
        """
        from ._keyed_rng import keyed_uniform_array

        if type(event) is not str or not event:
            raise ValueError("event must be a non-empty string")
        if type(index) is bool:
            raise TypeError("draw index must be an integer, not bool")
        idx = _operator_index(index)
        if idx < 0:
            raise ValueError("draw index must be non-negative")

        model = self.__dict__["model"]
        seed, step = model._keyed_seed, model.t
        monitor = model._contract
        record_draws = monitor.active and monitor._current_activation is not None

        if _is_root_gpu_view(self, model):
            from .execution import (
                active_execution,
                device_column_names,
                get_device_column,
                reconcile_host_frame,
            )

            ex = active_execution(model)
            if ex is not None and ex.exposed_frame is not None:
                reconcile_host_frame(model, ex)
            if ex is not None and "id" in device_column_names(model):
                dev_ids = get_device_column(model, "id")
                if int(dev_ids.size) == 0:
                    return ex.xp.empty(0, dtype=ex.xp.float64)
                from .gpu import to_host

                host_ids = to_host(dev_ids).tolist()
                draws_host = keyed_uniform_array(seed, step, host_ids, event, idx)
                if record_draws:
                    for aid, val in zip(host_ids, draws_host.tolist()):
                        monitor.record_keyed_draw(seed, step, aid, event, idx, val)
                return ex.xp.asarray(draws_host, dtype=ex.xp.float64)

        from .device_columns import model_uses_device_columns

        device_ids = self._device_ids_array()
        if model_uses_device_columns(model) and device_ids is not None:
            from .execution import active_xp
            from .gpu import to_host

            xp = active_xp(model)
            if int(device_ids.size) == 0:
                return xp.empty(0, dtype=xp.float64)
            host_ids = to_host(device_ids).tolist()
            draws_host = keyed_uniform_array(seed, step, host_ids, event, idx)
            if record_draws:
                for aid, val in zip(host_ids, draws_host.tolist()):
                    monitor.record_keyed_draw(seed, step, aid, event, idx, val)
            return xp.asarray(draws_host, dtype=xp.float64)

        ids = self._ids_series()
        if ids.len() == 0:
            return model.xp.empty(0, dtype=model.xp.float64) if model.xp is not np else np.empty(0, dtype=np.float64)
        id_list = ids.to_list()
        draws_host = keyed_uniform_array(seed, step, id_list, event, idx)
        if record_draws:
            for aid, val in zip(id_list, draws_host.tolist()):
                monitor.record_keyed_draw(seed, step, aid, event, idx, val)
        return model.xp.asarray(draws_host, dtype=model.xp.float64) if model.xp is not np else draws_host

    def set(self, **columns: Any) -> None:
        """Write one or more whole columns over this view's agents atomically.

        ``agents.set(x=nx, y=ny)`` is a single ``with_columns`` / update (one
        contract commit per column), not a loop of independent assignments.
        Expression values (``pl.Expr``) fall back to per-column writes.
        """
        if not columns:
            return
        # Expressions need the per-column path (filter + eval).
        if any(isinstance(v, pl.Expr) for v in columns.values()):
            for name, value in columns.items():
                self._write_column(name, value)
            return

        model = self.__dict__["model"]
        if (
            _is_root_gpu_view(self, model)
            and not model._pending_writes
            and not model._pending_removals
        ):
            from .device_columns import DeviceColumn
            from .execution import (
                active_execution,
                device_column_names,
                get_device_column,
                reconcile_host_frame,
            )

            ex = active_execution(model)
            if ex is not None and ex.exposed_frame is not None:
                reconcile_host_frame(model, ex)
            dev_names = device_column_names(model)
            if ex is not None and all(name in dev_names for name in columns):
                prepared: Dict[str, Any] = {}
                all_ready = True
                for name, raw_val in columns.items():
                    unwrapped = raw_val._array() if isinstance(raw_val, DeviceColumn) else raw_val
                    vals = _try_prepare_device_full_write(ex, model, name, unwrapped)
                    if vals is None:
                        all_ready = False
                        break
                    prepared[name] = vals
                if all_ready:
                    for name, vals in prepared.items():
                        dev_col = get_device_column(model, name)
                        if int(dev_col.shape[0]) > 0:
                            if (
                                name in ex.borrowed_columns
                                and dev_col.shape == vals.shape
                                and dev_col.dtype == vals.dtype
                            ):
                                dev_col[:] = vals
                            else:
                                ex.device_columns[name] = vals
                        ex.dirty_columns.add(name)
                    monitor = model._contract
                    target_ids = (
                        self._ids_series()
                        if monitor.active and monitor._current_activation is not None
                        else None
                    )
                    monitor.record_commit(list(prepared), target_ids)
                    return
        model._flush_pending_writes()
        ids = self._ids_series()
        n = ids.len()
        df = model._agents_frame()
        full, positions = _ordinary_targets(model, ids, df)

        from .device_columns import DeviceColumn

        # Values keep the existing column's dtype when they convert exactly
        # (None stores nulls); others give a whole column their dtype and
        # widen a partial one. A copied device column is written as values.
        series_by_name: Dict[str, pl.Series] = {
            name: _kept_type(
                _value_to_series(
                    name, value._array() if isinstance(value, DeviceColumn) else value, n
                ),
                df,
                name,
            )
            for name, value in columns.items()
        }
        names = list(series_by_name)

        # Whole-population: one with_columns for all columns.
        if full:
            _commit_with_columns(
                model,
                df,
                [s.alias(name) for name, s in series_by_name.items()],
                written_columns=names,
                target_ids=ids,
            )
        else:
            # Subset: ensure columns exist, rebuild Object columns directly,
            # widen typed columns where needed, then update the rest.
            df = _ensure_columns(df, names)
            object_cols: List[pl.Series] = []
            join_names: List[str] = []
            for name in names:
                if df.schema[name] == pl.Object:
                    raw = columns[name]
                    if isinstance(raw, DeviceColumn):
                        raw = raw._array()
                    object_cols.append(_replace_object_cells(df[name], positions, raw, n))
                else:
                    df, series_by_name[name] = _widened(df, series_by_name[name], name)
                    join_names.append(name)
            if object_cols:
                df = df.with_columns(object_cols)
            if join_names:
                update_df = pl.DataFrame(
                    [ids.rename("id")]
                    + [series_by_name[name].rename(name) for name in join_names]
                )
                df = df.update(update_df, on="id", how="left", include_nulls=True)
            model._set_frame(df, written_columns=names, target_ids=ids)
        monitor = model._contract
        if monitor.active and monitor._current_activation is not None and n <= 64:
            # Lets the race check choose replays by the written values.
            monitor._record_commit_values(
                {name: host_value(value) for name, value in columns.items()}, ids.to_list()
            )

    def update_where(self, predicate, **columns: Any) -> None:
        """Filter then write — one-liner sugar for the vectorized lane.

        Equivalent to ``self.where(predicate).set(**columns)``::

            agents.update_where(agents.wealth > 0, wealth=agents.wealth - 1)
        """
        self.where(predicate).set(**columns)

    # --- scatter-add --------------------------------------------------------

    def _device_ids_array(self) -> Any | None:
        """Device-resident id list for a scatter view (GPU fast path), if any."""
        return getattr(self, "_device_ids", None)

    def scatter_add(self, **increments: Any) -> None:
        """Accumulate per-id deltas into columns, summing across duplicate ids.

        ``view.at[[1, 1, 3]].scatter_add(wealth=1)`` gives agent ``1`` a +2
        and agent ``3`` a +1. Accepts the same value shapes as column
        assignment.

        Uses :func:`ambr._id_index.resolve_positions` and
        :func:`ambr.performance.apply_scatter_add` (Numba on CPU when installed).
        Deliberately omits ``written_columns`` so the contract treats scatter
        as the sanctioned multi-write reducer (not a partial-map conflict).
        """
        self._scatter_reduce(increments, "+")

    def scatter_max(self, **values: Any) -> None:
        """Reduce each target by maximum, starting new columns at zero."""
        self._scatter_reduce(values, "max")

    def _record_scatter_targets(self, columns, operator: str) -> None:
        monitor = self.__dict__["model"]._contract
        if not monitor.active or (monitor._current_activation is None and self.model.mode != "oop"):
            return
        device_ids = self._device_ids_array()
        if device_ids is not None:
            from .gpu import to_host

            ids = to_host(device_ids).tolist()
        else:
            ids = self._ids_series().to_list()
        monitor.record_activation_reductions(columns, ids, operator)

    def _scatter_reduce(self, values, operator: str) -> None:
        if not values:
            return
        model = self.__dict__["model"]
        model._flush_pending_writes()

        from .device_columns import (
            device_resolve_positions,
            device_scatter_reduce,
            model_uses_device_columns,
        )

        device_ids = self._device_ids_array()
        from .execution import active_xp, device_column_names

        if (
            model_uses_device_columns(model)
            and device_ids is not None
            and all(col in device_column_names(model) for col in values)
        ):
            n = int(device_ids.size)
            if n == 0:
                return
            positions = device_resolve_positions(model, device_ids)
            xp = active_xp(model)
            for col_name, val in values.items():
                delta = _normalize_delta(col_name, val, n, xp=xp)
                device_scatter_reduce(
                    model,
                    col_name,
                    positions,
                    delta,
                    operator,
                    positions_on_device=True,
                )
            self._record_scatter_targets(values, operator)
            return

        if device_ids is None:
            ids = self._ids_series()
        else:
            from .gpu import to_host

            ids = pl.Series("id", to_host(device_ids))
        n = ids.len()
        df = model._frame_for_columns()
        if n == 0:
            missing = [name for name in values if name not in df.columns]
            if missing:
                from .execution import sync_all_device_columns

                sync_all_device_columns(model, dirty_only=True)
                model._set_frame(_ensure_columns(model.population.data, missing))
            return

        positions = _row_positions(model, df, ids)

        if model_uses_device_columns(model) and all(
            col in device_column_names(model) for col in values
        ):
            xp = active_xp(model)
            for col_name, val in values.items():
                delta = _normalize_delta(col_name, val, n, xp=xp)
                device_scatter_reduce(model, col_name, positions, delta, operator)
            self._record_scatter_targets(values, operator)
            return

        df = model._agents_frame()
        delta_np: Dict[str, np.ndarray] = {
            col: _normalize_delta(col, val, n) for col, val in values.items()
        }

        new_columns: List[pl.Series] = []
        domains: Dict[str, str] = {}
        null_masks: Dict[str, np.ndarray] = {}
        for col_name, delta in delta_np.items():
            existing = df[col_name] if col_name in df.columns else None
            if existing is not None and existing.dtype == pl.Null:
                # An all-null column stays null: null combined with x is null.
                null_masks[col_name] = np.ones(df.height, dtype=bool)
                base = np.zeros(df.height, dtype=delta.dtype)
            elif existing is not None:
                column = existing
                if column.null_count():
                    # A null cell stays null, as null + x is null in Polars.
                    # Folding into zeros keeps the dtype instead of NaN.
                    null_masks[col_name] = column.is_null().to_numpy()
                    column = column.fill_null(strategy="zero")
                # Copy so we never mutate Polars' backing buffer in place.
                base = column.to_numpy().copy()
            else:
                base = np.zeros(df.height, dtype=delta.dtype)
            if base.dtype.kind in "biuf" and getattr(delta, "dtype", np.dtype(object)).kind in "biuf":
                # Widen as needed, but only to a type that holds the existing
                # values exactly (an Int64 column beyond 2**53 cannot become
                # Float64).
                result_dtype = np.result_type(base.dtype, delta.dtype)
                if result_dtype != base.dtype:
                    if not array_exact(np, base, result_dtype):
                        raise TypeError(
                            f"Cannot reduce {delta.dtype} values into the {existing.dtype if existing is not None else base.dtype} "
                            f"column {col_name!r}: {result_dtype} cannot hold its existing values exactly."
                        )
                    base = base.astype(result_dtype)
            if operator == "+":
                out = apply_scatter_add(base, positions, delta)
            else:
                np.maximum.at(base, positions, delta)
                out = base
            domains[col_name] = str(getattr(out, "dtype", delta.dtype))
            folded = pl.Series(col_name, out, strict=False)
            if col_name in null_masks:
                folded = pl.select(
                    pl.when(pl.Series(null_masks[col_name])).then(None).otherwise(folded).alias(col_name)
                ).to_series()
            if existing is not None and existing.dtype not in (pl.Null, folded.dtype):
                # Keep the column type when every result fits it exactly
                # (an Int32 column after += 1 stays Int32).
                kept = exact_cast(folded, existing.dtype)
                if kept is not None:
                    folded = kept
            new_columns.append(folded)

        # Reductions may commit repeatedly within a step.
        model._set_frame(
            df.with_columns(new_columns),
            changed_columns=[column.name for column in new_columns],
        )
        if model._listed_agents:
            model._written_columns.update(values)
        model._contract_record_reduction(values, domains=domains, operator=operator)
        self._record_scatter_targets(values, operator)


def _scatter_view_from_key(model: Model, view: "_BaseView", key) -> "ScatterAgentList":
    """Build a :class:`ScatterAgentList`, keeping device id buffers on GPU when active."""
    from .device_columns import DeviceColumn, model_uses_device_columns

    from .execution import active_xp

    if isinstance(key, DeviceColumn):
        key = key._array()
    if model_uses_device_columns(model):
        xp = active_xp(model)
        ids = None
        if isinstance(key, pl.Series):
            key = key.to_numpy()
        if isinstance(key, (int, np.integer, list, np.ndarray)):
            key = np.asarray(key, dtype=np.int64).ravel()
            ids = pl.Series("id", key)
        device_ids = xp.asarray(key, dtype=xp.int64).ravel()
        scatter = ScatterAgentList(model, ids, parent=view._root())
        object.__setattr__(scatter, "_device_ids", device_ids)
        return scatter

    if isinstance(key, (int, np.integer)):
        ids = pl.Series("id", [int(key)])
    elif isinstance(key, pl.Series):
        ids = key.rename("id")
    elif isinstance(key, list):
        ids = pl.Series("id", list(key))
    elif isinstance(key, np.ndarray):
        ids = pl.Series("id", key.tolist())
    else:
        from .gpu import to_host

        try:
            arr = np.asarray(to_host(key)).ravel()
        except (TypeError, ValueError):
            raise TypeError(
                f"at[...] accepts int, list, ndarray, or Series "
                f"(got {type(key).__name__})"
            ) from None
        ids = pl.Series("id", arr.tolist())
    return ScatterAgentList(model, ids, parent=view._root())


class _AtIndexer:
    """``view.at[ids]`` -> ScatterAgentList keyed by those ids."""

    def __init__(self, view: "_BaseView"):
        object.__setattr__(self, "_view", view)

    def __getitem__(self, key) -> "ScatterAgentList":
        view: _BaseView = self._view
        model = view.__dict__["model"]
        return _scatter_view_from_key(model, view, key)


class _Roster(list):
    """The agent objects an :class:`AgentList` tracks, with a count of changes.

    Each list method that changes the list adds one to ``changes``, also on
    the list that ``AgentList.agents`` returns, so ``AgentList`` rebuilds the
    ids of its agents only after a change.

    While a method call on the list's agents runs, such as
    ``agents.step()``, an agent taken out of the list is passed over, and
    one put back before its turn keeps that turn; an agent new to the list
    is called from the next call on (``ambr.base.Calls``). A new order of
    the list, from ``sort`` or ``reverse``, is that of the next call.
    """

    changes = 0

    def append(self, item):
        list.append(self, item)
        self.changes += 1
        if running_calls:
            roster_added(self, (item,))

    def insert(self, index, item):
        list.insert(self, index, item)
        self.changes += 1
        if running_calls:
            roster_added(self, (item,))

    def extend(self, items):
        before = len(self)
        try:
            list.extend(self, items)
        finally:
            self.changes += 1
            if running_calls:
                roster_added(self, self[before:])

    def remove(self, item):
        list.remove(self, item)
        self.changes += 1
        if running_calls:
            roster_removed(self, (item,))

    def pop(self, index=-1):
        item = list.pop(self, index)
        self.changes += 1
        if running_calls:
            roster_removed(self, (item,))
        return item

    def clear(self):
        items = list(self) if running_calls else ()
        list.clear(self)
        self.changes += 1
        if items:
            roster_removed(self, items)

    def sort(self, *, key=None, reverse=False):
        try:
            list.sort(self, key=key, reverse=reverse)
        finally:
            self.changes += 1

    def reverse(self):
        list.reverse(self)
        self.changes += 1

    def __setitem__(self, index, value):
        before = tuple(self) if running_calls else None
        list.__setitem__(self, index, value)
        self.changes += 1
        if before is not None:
            kept = {id(item) for item in self}
            known = {id(item) for item in before}
            roster_removed(self, [item for item in before if id(item) not in kept])
            roster_added(self, [item for item in self if id(item) not in known])

    def __delitem__(self, index):
        items = ()
        if running_calls:
            items = self[index] if isinstance(index, slice) else (self[index],)
        list.__delitem__(self, index)
        self.changes += 1
        if items:
            roster_removed(self, items)

    def __iadd__(self, items):
        before = len(self)
        try:
            return list.__iadd__(self, items)
        finally:
            self.changes += 1
            if running_calls:
                roster_added(self, self[before:])

    def __imul__(self, times):
        result = list.__imul__(self, times)
        self.changes += 1
        return result


class AgentList(_BaseView):
    """Full view over a model's population. Lives at ``model.agents``.

    ``AgentList(model, n, AgentClass)`` makes ``n`` new agents of the model:
    it calls ``setup()`` on each and gives each a row in the agent table and
    the next free id, as ``model.add_agents(n, agent_class=AgentClass)``
    does, so the whole columns of the new list can be read and written at
    once, and an agent reads the values written that way, also when the list
    is not ``model.agents``. ``AgentClass`` can be a function of the model and
    an id that makes an agent. ``AgentList(model, agents)`` lists agents that
    exist already and adds no rows.

    A list whose agents have all left it is empty. One that never held an
    agent object, such as ``model.agents`` of a model whose agents are rows
    only, stands for every row of the agent table, and so does
    ``model.agents`` after ``pop`` or ``clear`` took its last agent object.
    """

    # Whether the agents of the list have all left it (_note_departure).
    _emptied = False

    def __init__(
        self,
        model: Model,
        agents_or_n: Union[List[Agent], int] = None,
        agent_type: Optional[Type[Agent]] = None,
    ):
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "_agent_objects", _Roster())
        object.__setattr__(self, "_agents_by_id", {})
        # Agent.remove takes the agent out of every list of its model.
        lists = getattr(model, "__dict__", {}).get("_agent_lists")
        if lists is not None:
            lists.add(self)

        if agents_or_n is None:
            agents_or_n = []

        resolved_type: Optional[Type[Agent]] = agent_type
        if isinstance(agents_or_n, list):
            objs = list(agents_or_n)
            if resolved_type is None and objs:
                resolved_type = type(objs[0])
            for a in objs:
                self._track_agent(a)
        else:
            if agent_type is None:
                raise ValueError("agent_type is required when creating new agents")
            resolved_type = agent_type
            is_class = isinstance(agent_type, type)
            if (
                isinstance(model, Model) and agents_or_n > 0
                and (not is_class or issubclass(agent_type, BaseAgent))
            ):
                # New agents of the model: each gets its row in the agent
                # table and the next free id, as add_agents gives them.
                object.__setattr__(self, "agent_type", agent_type)
                model._add_agents(agents_or_n, agent_type, {}, self)
                if not is_class:
                    resolved_type = type(self._agent_objects[0])
            else:
                for i in range(agents_or_n):
                    a = agent_type(model, i)
                    a.setup()
                    self._track_agent(a)

        object.__setattr__(self, "agent_type", resolved_type)

    # --- internal tracking ---------------------------------------------------

    def _end_own_sweep(self) -> None:
        """End a running sweep (ambr._sweep) whose agents this list holds."""
        sweep = _base._active_sweep
        if sweep is not None and sweep.root is self:
            sweep.end(self)

    def _track_agent(self, agent: Agent) -> None:
        if _base._active_sweep is not None:
            self._end_own_sweep()
        if self._emptied:
            object.__setattr__(self, "_emptied", False)
        self._agent_objects.append(agent)
        aid = getattr(agent, "id", None)
        if aid is not None:
            self._agents_by_id[aid] = agent

    def _untrack_agent(self, agent: Agent) -> None:
        self._end_own_sweep()
        aid = getattr(agent, "id", None)
        if aid is not None:
            self._agents_by_id.pop(aid, None)

    def _forget(self, agent: Agent, agent_id: Any) -> None:
        """Take the agent tracked under ``agent_id`` out of this list (``Agent.remove``)."""
        self._end_own_sweep()
        roster = self._agent_objects
        repeated = len(roster) != len(self._agents_by_id)
        try:
            index = roster.index(agent)
        except ValueError:
            index = -1
        if index >= 0 and roster[index] is not agent:
            # The class compares its agents by value: find this very agent.
            index = next((i for i, item in enumerate(roster) if item is agent), -1)
        if index >= 0:
            del roster[index]
            if repeated:
                roster[:] = [item for item in roster if item is not agent]
        if self._agents_by_id.get(agent_id) is agent:
            del self._agents_by_id[agent_id]
        self._note_departure(agent)

    def _take_back(self, agent: Agent) -> None:
        """Give a removed agent that is put into ``model.agents`` its row back."""
        model = self.__dict__.get("model")
        if (
            isinstance(agent, BaseAgent)
            and REMOVED in instance_dict(agent)
            and self._is_model_list()
            and agent.model is model
        ):
            model._add_row(agent)

    def _note_departure(self, agent: Agent) -> None:
        """``agent`` left the list: with no other agent left, the list is empty."""
        if not self._agent_objects:
            object.__setattr__(self, "_emptied", True)
            if self.__dict__.get("agent_type") is None:
                # A method call on the empty list calls no agent.
                object.__setattr__(self, "agent_type", type(agent))

    def _is_model_list(self) -> bool:
        """Whether this list is ``model.agents``."""
        return getattr(self.__dict__.get("model"), "__dict__", {}).get("agents") is self

    def _ids_of_type(self, agent_class: type) -> pl.Series:
        """The ids of this list's agents that are instances of ``agent_class``, in list order.

        The classes of the agents are read once and kept until the list, an
        agent's id or an agent's class changes; each class asked for then
        costs one pass over the kept classes.
        """
        roster = self._agent_objects
        if not roster:
            return pl.Series("id", [], dtype=pl.Int64)
        changes = getattr(roster, "changes", None)
        stamp = (changes, id_assignments(), class_assignments())
        cache = self.__dict__.get("_type_cache")
        if changes is None or cache is None or cache[0] is not roster or cache[1] != stamp:
            cache = (roster, stamp, self._ids_series(), list(map(type, roster)), {})
            if changes is not None:
                object.__setattr__(self, "_type_cache", cache)
        ids = cache[4].get(agent_class)
        if ids is None:
            classes = cache[3]
            kinds = set(classes)
            matching = {kind for kind in kinds if issubclass(kind, agent_class)}
            if len(matching) == len(kinds):
                ids = cache[2]
            elif not matching:
                ids = pl.Series("id", [], dtype=pl.Int64)
            else:
                mask = pl.Series("mask", list(map(matching.__contains__, classes)), dtype=pl.Boolean)
                ids = cache[2].filter(mask)
            cache[4][agent_class] = ids
        return ids.clone()

    # --- view hooks ----------------------------------------------------------

    def _ids_series(self) -> pl.Series:
        # When Agent objects are tracked, return only their IDs — not
        # the entire population. This keeps each AgentList isolated.
        roster = self._agent_objects
        if roster:
            # Reading every agent's id costs a Python attribute access per
            # agent, so keep the ids until the roster or an id changes.
            changes = getattr(roster, "changes", None)
            stamp = (changes, id_assignments())
            cached = self.__dict__.get("_ids_cache")
            if changes is None or cached is None or cached[0] is not roster or cached[1] != stamp:
                ids = pl.Series("id", [a.id for a in roster], dtype=pl.Int64)
                if changes is None:
                    return ids
                cached = (roster, stamp, ids)
                object.__setattr__(self, "_ids_cache", cached)
            # A clone shares the data but not later in-place changes.
            return cached[2].clone()
        if self._emptied:
            return pl.Series("id", [], dtype=pl.Int64)
        # Fall back to the full DataFrame for view-only or vectorized usage.
        df = self.model._frame_for_columns()
        return df["id"] if "id" in df.columns else pl.Series("id", [], dtype=pl.Int64)

    @property
    def frame(self) -> pl.DataFrame:
        """Read-only snapshot of the full agent table (alias for ``model.agents_df``)."""
        return self.model.agents_df

    @property
    def agents(self) -> List[Agent]:
        """Deprecated: iterate ``model.agents`` directly, or use ``by_id`` / ``ids``."""
        warn_deprecated("AgentList.agents", "iterating model.agents (or agents.by_id / agents.ids)")
        return self._agent_objects

    def __iter__(self):
        return iter(self._agent_objects)

    def __len__(self) -> int:
        # Prefer the Python-side tracking list (OOP-style models) and fall
        # back to agents_df.height for fully vectorized models that never
        # materialise Agent instances.
        if self._agent_objects:
            return len(self._agent_objects)
        model = self.__dict__.get("model")
        if model is None or self._emptied:
            return 0
        from .execution import ActiveExecution, active_execution

        ex = active_execution(model)
        if isinstance(ex, ActiveExecution) and ex.device_rows_dirty and "id" in ex.device_columns:
            return int(ex.device_columns["id"].size)
        try:
            df = model._frame_for_columns()
        except Exception:
            return 0
        if not isinstance(df, pl.DataFrame) or "id" not in df.columns:
            return 0
        return df.height

    def __contains__(self, agent) -> bool:
        return agent in self._agent_objects

    def __repr__(self) -> str:
        return f"AgentList({len(self)} agents)"

    def __getitem__(self, idx):
        """Index by position (int/slice), id list, boolean mask, or ``pl.Expr``."""
        if isinstance(idx, (int, np.integer)):
            return self._agent_objects[int(idx)]
        if isinstance(idx, slice):
            return self._agent_objects[idx]
        if isinstance(idx, pl.Expr):
            return self.where(idx)
        if isinstance(idx, pl.Series):
            if idx.dtype == pl.Boolean:
                return self.where(idx)
            return FilteredAgentList(self.model, idx.rename("id"), parent=self)
        if isinstance(idx, (list, np.ndarray)):
            arr = np.asarray(idx)
            if arr.dtype == bool:
                if len(arr) != len(self._agent_objects):
                    raise ValueError(
                        f"Boolean mask length ({len(arr)}) does not match "
                        f"AgentList length ({len(self._agent_objects)})"
                    )
                picked = [
                    getattr(a, "id", None)
                    for a, keep in zip(self._agent_objects, arr)
                    if keep
                ]
                return FilteredAgentList(
                    self.model, pl.Series("id", picked), parent=self
                )
            # list of positions → pick those agents by index
            picked_ids = [
                getattr(self._agent_objects[int(i)], "id", None) for i in arr
            ]
            return FilteredAgentList(
                self.model, pl.Series("id", picked_ids), parent=self
            )
        raise TypeError(f"Invalid index type: {type(idx)}")

    def __setitem__(self, idx, agent) -> None:
        self._take_back(agent)
        old = self._agent_objects[idx]
        self._untrack_agent(old)
        self._agent_objects[idx] = agent
        aid = getattr(agent, "id", None)
        if aid is not None:
            self._agents_by_id[aid] = agent

    def __add__(self, other):
        if isinstance(other, AgentList):
            combined = self._agent_objects + other._agent_objects
        elif isinstance(other, list):
            combined = self._agent_objects + other
        else:
            raise TypeError(f"Cannot add {type(other)} to AgentList")
        new_list = AgentList(self.model, combined, agent_type=self.agent_type)
        if self._emptied or getattr(other, "_emptied", False):
            new_list._emptied = True
        return new_list

    # --- list-like mutation --------------------------------------------------

    def append(self, agent: Agent) -> None:
        """Put ``agent`` at the end of this list.

        On ``model.agents``, an agent that was removed
        (:meth:`ambr.Agent.remove`) is an agent of the model again, as with
        ``model.add_agent(agent)``. The same holds for :meth:`extend`,
        :meth:`insert` and an assignment to a place of the list.
        """
        self._take_back(agent)
        self._track_agent(agent)

    def extend(self, agents: List[Agent]) -> None:
        for a in agents:
            self.append(a)

    def remove(self, agent: Agent) -> None:
        """Take ``agent`` out of this list.

        On a model's own list, ``model.agents``, this is ``agent.remove()``
        (:meth:`ambr.Agent.remove`): the agent also leaves the agent table
        and every other list of the model. On any other list the agent only
        leaves that list. ValueError is raised when the list does not hold
        the agent.
        """
        own = self._is_model_list()
        if own and self._agents_by_id.get(getattr(agent, "id", None)) is agent:
            remove = getattr(self.model, "_remove_agent", None)
            if remove is not None and remove(agent):
                return
        self._agent_objects.remove(agent)
        self._untrack_agent(agent)
        if not own:
            self._note_departure(agent)

    def clear(self) -> None:
        self._end_own_sweep()
        last = self._agent_objects[-1:]
        self._agent_objects.clear()
        self._agents_by_id.clear()
        if last and not self._is_model_list():
            self._note_departure(last[0])

    def copy(self) -> "AgentList":
        new_list = AgentList(self.model, list(self._agent_objects))
        new_list.agent_type = self.agent_type
        new_list._emptied = self._emptied
        return new_list

    def index(self, agent: Agent) -> int:
        return self._agent_objects.index(agent)

    def count(self, agent: Agent) -> int:
        return self._agent_objects.count(agent)

    def pop(self, idx: int = -1) -> Agent:
        a = self._agent_objects.pop(idx)
        self._untrack_agent(a)
        if not self._is_model_list():
            self._note_departure(a)
        return a

    def insert(self, idx: int, agent: Agent) -> None:
        self._take_back(agent)
        self._end_own_sweep()
        self._agent_objects.insert(idx, agent)
        aid = getattr(agent, "id", None)
        if aid is not None:
            self._agents_by_id[aid] = agent

    def reverse(self) -> None:
        self._agent_objects.reverse()

    def sort(self, key=None, reverse: bool = False) -> None:
        self._agent_objects.sort(key=key, reverse=reverse)

    # --- legacy property ----------------------------------------------------

    @property
    def agent_ids(self):
        """Deprecated alias for :attr:`ids`."""
        warn_deprecated("AgentList.agent_ids", "agents.ids")
        return [getattr(agent, "id", i) for i, agent in enumerate(self._agent_objects)]

    # --- legacy APIs (kept as thin wrappers around the column protocol) ----

    def get_data(self) -> pl.DataFrame:
        if hasattr(self.model, "agents_df"):
            return self.model.agents_df
        return pl.DataFrame()

    def random_agent(self) -> Agent:
        roster = self._agent_objects
        if roster:
            rng = self.model.rng
            if type(rng) is np.random.Generator:
                # random() is below 1, so the index is below len(roster).
                return roster[int(rng.random() * len(roster))]
        return super().random_agent()

    def by_id(self, agent_id) -> Agent:
        """Return the tracked Agent object with this id (the per-agent / OOP lane).

        Lets per-agent code reach another agent without a hand-rolled id->object
        dict (``add_agents(n, agent_class=...)`` tracks the objects for you).
        """
        agent = self._agents_by_id.get(agent_id)
        if agent is None:
            raise KeyError(f"no tracked agent with id {agent_id!r}")
        return agent

    def borrow(self, column: str):
        """Zero-copy, read-only borrow of a numeric column for tensor kernels.

        Returns ``(array, is_view)``; pair with :meth:`commit`. See
        ``ambr.tensor_lane`` for the snapshot-view contract on borrow/commit.
        """
        from .tensor_lane import borrow_numeric
        return borrow_numeric(self.model, column)

    def commit(self, **columns: Any) -> None:
        """Atomically write back derived columns (the tensor-lane commit path).

        ``agents.commit(x=nx, y=ny)``. Routes through ``commit_columns`` so the
        snapshot-view contract observes the writes. Each value is an array,
        list or Series with one value per agent, or a scalar or 0-d value that
        is repeated for every agent. Values written to an existing column are
        cast to that column's dtype.
        """
        from .tensor_lane import commit_columns
        commit_columns(self.model, **columns)

    def group_by(self, by: str) -> Dict[Any, "FilteredAgentList"]:
        groups: Dict[Any, FilteredAgentList] = {}
        if not hasattr(self.model, "agents_df"):
            return groups
        df = self.model.agents_df
        if by not in df.columns:
            return groups
        for group_value, group_df in df.group_by(by):
            groups[group_value[0] if isinstance(group_value, tuple) else group_value] = (
                FilteredAgentList(self.model, group_df["id"], parent=self)
            )
        return groups


class _SubView(_BaseView):
    """Base for views backed by an explicit id list."""

    def __init__(self, model: Model, ids: Optional[pl.Series], parent: AgentList):
        object.__setattr__(self, "model", model)
        if ids is not None and ids.name != "id":
            ids = ids.rename("id")
        object.__setattr__(self, "_ids", ids)
        object.__setattr__(self, "_parent", parent)

    def _ids_series(self) -> pl.Series:
        return self._ids

    def _root(self) -> AgentList:
        return self._parent

    def __getitem__(self, idx):
        """Index by position (int/slice/list/ndarray) within this view."""
        if isinstance(idx, (int, np.integer)):
            id_list = self._ids_series().to_list()
            aid = id_list[int(idx)]
            lookup = getattr(self._root(), "_agents_by_id", None) or {}
            agent = lookup.get(aid)
            if agent is not None:
                return agent
            raise IndexError(f"Agent id={aid} not found in AgentList")
        if isinstance(idx, slice):
            id_list = self._ids_series().to_list()[idx]
            lookup = getattr(self._root(), "_agents_by_id", None) or {}
            return [lookup.get(aid) for aid in id_list]
        if isinstance(idx, (list, np.ndarray)):
            arr = np.asarray(idx)
            id_list = self._ids_series().to_list()
            if arr.dtype == bool:
                return self._select_impl(arr)
            # List of positions → return a FilteredAgentList view
            picked_ids = [id_list[int(i)] for i in arr]
            return FilteredAgentList(
                self.__dict__["model"],
                pl.Series("id", picked_ids),
                parent=self._root(),
            )
        if isinstance(idx, pl.Expr):
            return self.where(idx)
        if isinstance(idx, pl.Series):
            if idx.dtype == pl.Boolean:
                return self.where(idx)
            return FilteredAgentList(self.__dict__["model"], idx.rename("id"), parent=self._root())
        raise TypeError(f"{type(self).__name__} indices must be int, slice, list, or ndarray")

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._ids_series().len()} agents)"


class FilteredAgentList(_SubView):
    """Subset view produced by ``agents.where(...)``, ``agents[mask]``,
    ``agents.of_type(AgentClass)`` and ``model.add_agents(...)``.

    The view holds the ids of its agents. An agent removed from the model
    (:meth:`ambr.Agent.remove`) after the view was made leaves the view.
    """

    def __init__(self, model: Model, ids: Optional[pl.Series], parent: AgentList):
        super().__init__(model, ids, parent)
        removed = getattr(model, "__dict__", {}).get("_removed_ids")
        object.__setattr__(self, "_removals_seen", len(removed) if removed else 0)

    def _ids_series(self) -> pl.Series:
        state = self.__dict__
        removed = getattr(state["model"], "__dict__", {}).get("_removed_ids")
        if removed:
            seen = state.get("_removals_seen", 0)
            if len(removed) != seen:
                # Drop the agents removed since the view was made or last read.
                gone = removed[seen:]
                object.__setattr__(self, "_removals_seen", len(removed))
                ids = self._ids
                if gone and ids is not None:
                    object.__setattr__(self, "_ids", ids.filter(~ids.is_in(gone)))
        return self._ids

    def _whole_list(self) -> bool:
        """Whether the view lists every agent of its list, in the list's order."""
        root = self._parent
        roster = getattr(root, "_agent_objects", None)
        ids = self._ids_series()
        return bool(roster) and len(roster) == len(ids) and ids.equals(root._ids_series())


class ScatterAgentList(_SubView):
    """Id-indexed view produced by ``agents.at[ids]`` (ids may repeat)."""

    def _ids_series(self) -> pl.Series:
        if self._ids is None:
            from .gpu import to_host

            object.__setattr__(self, "_ids", pl.Series("id", to_host(self._device_ids)))
        return self._ids


# Save the implementations before users can replace a reducer or its indexer.
_SCATTER_SEAMS = (
    (AgentList, "at", AgentList.at),
    (_AtIndexer, "__getitem__", _AtIndexer.__getitem__),
    (ScatterAgentList, "scatter_add", ScatterAgentList.scatter_add),
    (ScatterAgentList, "scatter_max", ScatterAgentList.scatter_max),
    (ScatterAgentList, "_scatter_reduce", ScatterAgentList._scatter_reduce),
)
