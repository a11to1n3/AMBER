"""Core simulation model: population store, write flush, and run loop.

Write architecture (single source of truth = Polars ``agents_df``)
------------------------------------------------------------------
* **OOP path** — ``Agent.__setattr__`` queues into ``_pending_writes``;
  :meth:`_flush_pending_writes` applies them (uses :mod:`ambr._id_index`).
* **Vectorized path** — view API in :mod:`ambr.sequences` calls
  :meth:`_set_frame` directly (scatter / set / column assign).
* **Tensor path** — :mod:`ambr.tensor_lane` borrow/commit also uses
  :meth:`_set_frame`.

Id-position caches (``_id_pos_cache``, ``_ids_arange_cache``) are owned here
but filled by :mod:`ambr._id_index`; :meth:`_bump_id_version` invalidates them.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, NamedTuple, Sequence, Type, Optional, Tuple, TYPE_CHECKING
from collections import Counter, OrderedDict, defaultdict, deque
from contextlib import contextmanager
import abc
import copy
import datetime as _datetime
import decimal
import enum
import fractions
import functools
import gc
import logging
import math
import numbers
import operator
import pathlib
import random
import sys
import threading
import types
import weakref
from secrets import randbits
import polars as pl
import warnings
import numpy as np
import time
from datetime import timedelta
from .base import (
    AttrDict, BaseAgent, BaseModel, Calls, SkippedAgent, binding_debts, end_active_sweep,
    instance_dict, kept_out_writes, raw_dict, running_calls, settle_bindings, state_lock,
    take_sweep_rewrites,
)
from .population import Population
from ._deprecation import warn_deprecated
from ._id_index import resolve_position, resolve_positions
from ._dtypes import written_series
from ._table_io import coerce_agent_table
from .gpu import DeviceRNG, _is_cupy_array, host_value, to_host
from .contract import (
    ContractCertificate,
    ContractMonitor,
    ContractViolationError,
)
from .results import RunResults
from .provenance import build_run_info
from .execution import (
    active_execution,
    active_rng,
    active_xp,
    apply_population_on_device,
    begin_execution,
    begin_fast_execution,
    can_apply_population_on_device,
    end_execution,
    prepare_end_hook,
    reconcile_host_frame,
    refresh_tracked_device_columns,
    resolve_config,
    sync_agent_writes,
    sync_all_device_columns,
    sync_device_column_to_frame,
    sync_device_memories,
)
from .memory import ensure_memory_columns, memories
from .agent import (
    REMOVED, _MISSING, Agent as _Agent, _Column, _SweepColumn,
    _read_container_cell as read_container_cell, ensure_column, ensure_columns,
    note_id_change, note_instance_change, queue_agent_write,
)

if TYPE_CHECKING:
    from .agent import Agent
    from .sequences import AgentList


class _AgentsAttribute:
    """What an assignment to ``model.agents`` does.

    The value is an ordinary entry of the model's ``__dict__``, where it is
    read. The view that ``add_agents`` returns lists agents that are in
    ``model.agents`` already, so assigning it leaves the list in place.
    """

    def __set__(self, model: Any, agents: Any) -> None:
        state = model.__dict__
        attrs = getattr(agents, "__dict__", {})
        added_to = attrs.get("_added_to")
        if added_to is not None and state.get("agents") is added_to:
            return
        state["agents"] = agents
        if state.get("_removed_ids") and "_agent_objects" in attrs:
            for agent in agents:
                agents._take_back(agent)


class _AgentLists:
    """The agent lists made for a model, held weakly.

    ``Agent.remove`` takes the agent out of each one. A list that nothing
    else refers to leaves the set. A pickle or a deep copy of the model
    holds the lists that are alive then.
    """

    __slots__ = ("_lists",)

    def __init__(self, lists: Iterable[Any] = ()) -> None:
        self._lists = weakref.WeakSet(lists)

    def add(self, agents: Any) -> None:
        self._lists.add(agents)

    def __iter__(self) -> Any:
        return iter(tuple(self._lists))

    def __bool__(self) -> bool:
        return bool(self._lists)

    def __reduce__(self) -> Any:
        return (_AgentLists, (list(self._lists),))


class _WeakRegistry:
    """Weak references to model-attached objects, keyed by identity.

    Unlike ``weakref.WeakSet``, this does not hash stored objects so
    unhashable subclasses (such as a :class:`~ambr.GridEnvironment`
    defining ``__hash__ = None``) can still be registered. A pickle or
    deep copy of the model preserves the live objects.
    """

    __slots__ = ("_refs",)

    def __init__(self, items: Iterable[Any] = ()) -> None:
        self._refs: Dict[int, weakref.ReferenceType[Any]] = {}
        for item in items:
            self.add(item)

    def add(self, item: Any) -> None:
        key = id(item)
        existing = self._refs.get(key)
        if existing is not None and existing() is item:
            return
        refs = self._refs

        def _cleanup(ref: weakref.ReferenceType[Any], k: int = key) -> None:
            if refs.get(k) is ref:
                refs.pop(k, None)

        refs[key] = weakref.ref(item, _cleanup)

    def _live(self) -> List[Any]:
        live: List[Any] = []
        for key, ref in list(self._refs.items()):
            obj = ref()
            if obj is None:
                if self._refs.get(key) is ref:
                    self._refs.pop(key, None)
            else:
                live.append(obj)
        return live

    def __iter__(self) -> Any:
        return iter(self._live())

    def __bool__(self) -> bool:
        for key, ref in list(self._refs.items()):
            if ref() is not None:
                return True
            if self._refs.get(key) is ref:
                self._refs.pop(key, None)
        return False

    def __reduce__(self) -> Any:
        return (_WeakRegistry, (self._live(),))


class _RngSnapshot(NamedTuple):
    """Live stream objects, their states, and the attributes that point at them."""

    streams: Tuple[Tuple[str, int, Any, Any], ...]
    bindings: Tuple[Tuple[str, str, int], ...]


class _ReplayOutcome(NamedTuple):
    """Witness value plus an optional reason when the swap was inconclusive."""

    value: Optional[bool]
    reason: Optional[str] = None


class _ReplayAliasMismatch(Exception):
    """The two state graphs do not have a one-to-one node mapping."""


class _ReplayUnsupported(Exception):
    """A reachable value cannot be restored, so the swap cannot be isolated."""


def _scattered(column: pl.Series, positions: Any, values: pl.Series) -> pl.Series:
    """``column`` with ``values`` at ``positions`` (unique), in the column's type.

    Polars scatters only flat types; a List or Array column takes the values
    by a gather and a mask instead.
    """
    if _nested(column.dtype):
        index = np.full(column.len(), -1, dtype=np.int64)
        index[np.asarray(positions, dtype=np.int64)] = np.arange(len(positions), dtype=np.int64)
        mask = pl.Series(index >= 0)
        return values.gather(np.maximum(index, 0)).zip_with(mask, column).alias(column.name)
    positions = np.asarray(positions, dtype=np.int64)
    if positions.size > 1 and bool(np.any(positions[1:] < positions[:-1])):
        # Polars 1.18 scatters only at ascending positions.
        order = np.argsort(positions, kind="stable")
        positions = positions[order]
        values = values.gather(order)
    return column.clone().scatter(positions, values)


def _nested(dtype: Any) -> bool:
    return isinstance(dtype, (pl.List, pl.Array))


class _ColumnWrites(dict):
    """Pending agent writes of a column, with the whole column as one Series.

    Readers see the usual ``{agent_id: value}`` dict of ``_pending_writes``.
    A batch or a Python-loop sweep also keeps the column's values as one
    Series (``column``) in the order of the table's id column at that time
    (``ids``), so the flush can write the column at once instead of entry by
    entry. Any change through the dict methods marks it ``changed``, and the
    flush then applies it entry by entry like any other pending writes.

    When the entries cover only some rows, ``base`` is the table that
    ``column`` holds the other rows' values of, and the flush writes the
    column at once only while the table is still that one.

    :meth:`deferred` makes the dict entries only when code first reads or
    changes them as a dict (see :class:`_DeferredColumnWrites`).
    """

    # ``fresh`` and ``replaced`` are set only while the writes are noted
    # (see _NotedWrites).
    __slots__ = ("column", "ids", "changed", "agent_ids", "base", "fresh", "replaced")

    def __init__(self, pairs: Iterable[Tuple[Any, Any]], column: pl.Series, ids: pl.Series,
                 base: Optional[pl.DataFrame] = None) -> None:
        super().__init__(pairs)
        self.column = column
        self.ids = ids
        self.changed = False
        self.agent_ids = None
        self.base = base

    @staticmethod
    def deferred(agent_ids: List[Any], column: pl.Series, ids: pl.Series) -> "_ColumnWrites":
        """The writes ``zip(agent_ids, column)``, made into dict entries when first used.

        ``agent_ids`` are unique and in the order of ``ids``, the table's id
        column, so ``column`` already holds the values in row order; nothing
        may change the list afterwards.
        """
        writes = dict.__new__(_DeferredColumnWrites)
        writes.column = column
        writes.ids = ids
        writes.changed = False
        writes.agent_ids = agent_ids
        writes.base = None
        return writes

    def whole_column(self, frame: pl.DataFrame) -> Optional[pl.Series]:
        """The values in ``frame`` row order, or None if they cannot be written at once."""
        if (self.changed or len(self.column) != frame.height
                or "id" not in frame.columns or not frame["id"].equals(self.ids)):
            return None
        if len(self) != frame.height and (self.base is None or self.base is not frame):
            return None
        return self.column

    def applied(self) -> None:
        """Called by the flush once the table holds the Series ``whole_column`` gave it."""

    def parts(self, frame: pl.DataFrame) -> Optional[Tuple[pl.Series, Dict[Any, Any]]]:
        """None; or a column for the flush to write first, and the entries to apply to it one by one."""
        return None

    def kept(self) -> Optional[Tuple[Dict[Any, Any], Dict[Any, Any]]]:
        """None; or the writes that a flush that raises keeps, and those it may drop."""
        return None

    def __setitem__(self, key: Any, value: Any) -> None:
        self.changed = True
        if getattr(self, "fresh", None) is not None:
            _keep_replaced(self, key)
        super().__setitem__(key, value)

    def __delitem__(self, key: Any) -> None:
        self.changed = True
        super().__delitem__(key)

    def __ior__(self, other: Any) -> "_ColumnWrites":
        self.changed = True
        return super().__ior__(other)

    def pop(self, *args: Any) -> Any:
        self.changed = True
        return super().pop(*args)

    def popitem(self) -> Tuple[Any, Any]:
        self.changed = True
        return super().popitem()

    def setdefault(self, key: Any, default: Any = None) -> Any:
        self.changed = True
        return super().setdefault(key, default)

    def update(self, *args: Any, **kwargs: Any) -> None:
        self.changed = True
        pairs = dict(*args, **kwargs)
        if getattr(self, "fresh", None) is not None:
            for key in pairs:
                _keep_replaced(self, key)
        super().update(pairs)

    def clear(self) -> None:
        self.changed = True
        super().clear()


class _DeferredColumnWrites(_ColumnWrites):
    """:class:`_ColumnWrites` whose dict entries are not made yet.

    A batch replaces most of its pending writes before any code reads them
    one by one: the next batch and the flush read ``column`` at once. Every
    dict method first makes the entries from ``agent_ids`` and ``column`` and
    turns the object into a plain :class:`_ColumnWrites`, so later reads are
    the usual dict reads. Its length and truth need no entries.
    """

    __slots__ = ()

    # A method bound before the entries were made, such as ``writes.get``,
    # still runs these functions afterwards, so each checks the class.

    def _fill(self) -> None:
        if type(self) is _DeferredColumnWrites:
            dict.update(self, zip(self.agent_ids, self.column.to_list()))
            self.__class__ = _ColumnWrites

    def __len__(self) -> int:
        if type(self) is _DeferredColumnWrites:
            return len(self.agent_ids)
        return dict.__len__(self)

    def __bool__(self) -> bool:
        return _DeferredColumnWrites.__len__(self) > 0


class _NotedWrites(dict):
    """Pending agent writes of a column that a call of a grid's helper left waiting.

    The usual ``{agent_id: value}`` dict, which also keeps the values that
    waited at the last such call, in case the table refuses one that is
    written later (see :meth:`Model._apply_kept_writes`): ``fresh`` holds
    the ids written since that call, and ``replaced`` the values that waited
    at a call before another was written, as ``(agent_id, value)``, oldest
    first. A :class:`_ColumnWrites` that waits keeps them too.
    """

    __slots__ = ("fresh", "replaced")

    def __setitem__(self, key: Any, value: Any) -> None:
        fresh = self.fresh
        if key not in fresh:
            fresh.add(key)
            if key in self:
                self.replaced.append((key, self[key]))
        dict.__setitem__(self, key, value)

    def update(self, *args: Any, **kwargs: Any) -> None:
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def __reduce__(self) -> Any:
        return dict, (dict(self),)


def _noted(writes: Dict[Any, Any]) -> Any:
    """A column's pending writes, noted as waiting at this call of a grid's helper."""
    if type(writes) is dict:
        writes = _NotedWrites(writes)
    writes.fresh = set()
    writes.replaced = []
    return writes


def _keep_replaced(writes: Any, key: Any) -> None:
    """Keep the value of ``key`` that waited at the last call, before it is written again."""
    if key not in writes.fresh:
        writes.fresh.add(key)
        if key in writes:
            writes.replaced.append((key, writes[key]))


def _kept_values(writes: Any) -> Tuple[List[Dict[Any, Any]], Dict[Any, Any]]:
    """The values of noted writes that waited at a call, and the later ones.

    The former are a list of ``{agent_id: value}``: each agent's first
    value, then the second ones, and so on.
    """
    values: Dict[Any, List[Any]] = {agent_id: [] for agent_id in writes}
    for agent_id, value in writes.replaced:
        if agent_id in values:
            values[agent_id].append(value)
    last = {}
    for agent_id, value in writes.items():
        if agent_id in writes.fresh:
            last[agent_id] = value
        else:
            values[agent_id].append(value)
    kept: List[Dict[Any, Any]] = []
    for agent_id, made in values.items():
        for number, value in enumerate(made):
            if number == len(kept):
                kept.append({})
            kept[number][agent_id] = value
    return kept, last


def _halves(pending: Dict[str, Dict[Any, Any]]) -> List[Dict[str, Dict[Any, Any]]]:
    """Pending writes (column -> {agent id: value}) in two halves; [] for a single write."""
    names = list(pending)
    if len(names) > 1:
        middle = len(names) // 2
        return [{name: pending[name] for name in half} for half in (names[:middle], names[middle:])]
    name = names[0]
    entries = list(pending[name].items())
    if len(entries) < 2:
        return []
    middle = len(entries) // 2
    return [{name: dict(entries[:middle])}, {name: dict(entries[middle:])}]


def _filled(name: str) -> Any:
    base = getattr(_ColumnWrites, name)

    def method(self: _ColumnWrites, *args: Any, **kwargs: Any) -> Any:
        if type(self) is _DeferredColumnWrites:
            _DeferredColumnWrites._fill(self)
        return base(self, *args, **kwargs)

    method.__name__ = method.__qualname__ = name
    return method


for _name in (
    "__contains__", "__getitem__", "__iter__", "__reversed__", "__eq__", "__ne__",
    "__repr__", "__or__", "__ror__", "__ior__", "__reduce__", "__reduce_ex__",
    "__sizeof__", "get", "keys", "values", "items", "copy", "__setitem__",
    "__delitem__", "pop", "popitem", "setdefault", "update", "clear",
):
    setattr(_DeferredColumnWrites, _name, _filled(_name))
del _name


# Type flags (CPython ``Py_TPFLAGS_*``). A static type, or a heap type marked
# immutable, rejects attribute assignment, so it holds no state a step can
# change.
_TPFLAGS_IMMUTABLETYPE = 1 << 8
_TPFLAGS_HEAPTYPE = 1 << 9

# Scalar types whose == is exact for snapshot comparison (no NaN).
_REPLAY_EXACT_EQUAL = frozenset({type(None), bool, int, str, bytes})


def _replay_failure_reason(exc: BaseException) -> str:
    text = f"swapped execution raised {type(exc).__name__}: {exc}"
    if len(text) > 240:
        return text[:237] + "..."
    return text


try:  # Python 3.9+
    from zoneinfo import ZoneInfo as _ZoneInfo
except ImportError:  # pragma: no cover
    _ZoneInfo = None

# Time zones whose comparison runs no user code.
_REPLAY_TZ_TYPES = tuple(t for t in (_datetime.timezone, _ZoneInfo) if t is not None)


def _replay_tz_ok(value: Any) -> bool:
    tz = value.tzinfo
    return tz is None or type(tz) in _REPLAY_TZ_TYPES


# Immutable standard-library value types, matched by exact type. Each maps to
# a function giving an exact, comparable key that runs no user code. They
# need no restore: the snapshot rebinds the same object.
_REPLAY_VALUE_KEYS = {
    _datetime.date: lambda v: v.__reduce__()[1],
    _datetime.datetime: lambda v: v.__reduce__()[1],
    _datetime.time: lambda v: v.__reduce__()[1],
    _datetime.timedelta: lambda v: (v.days, v.seconds, v.microseconds),
    _datetime.timezone: lambda v: v.__reduce__()[1],
    decimal.Decimal: lambda v: v.as_tuple(),
    fractions.Fraction: lambda v: (v.numerator, v.denominator),
    range: lambda v: (v.start, v.stop, v.step),
    pathlib.PurePosixPath: str,
    pathlib.PureWindowsPath: str,
    pathlib.PosixPath: str,
    pathlib.WindowsPath: str,
}

# Objects kept by identity only. Logging objects reach process-wide logging
# state, so their attributes are not snapshotted either.
_REPLAY_OPAQUE_TYPES = (
    logging.Logger,
    logging.LoggerAdapter,
    logging.Handler,
    logging.Manager,
    logging.PlaceHolder,
)

try:
    # The object that owns the memory of ``Series.to_numpy()`` arrays.
    _POLARS_SERIES_BACKING: Optional[type] = type(pl.Series("_", [0])._s)
except Exception:  # pragma: no cover - a Polars without ``Series._s``
    _POLARS_SERIES_BACKING = None

# Objects kept by identity that hold no model state, so a swapped replay can
# run while the state reaches them: logging objects and locks.
_REPLAY_STATELESS_TYPES = _REPLAY_OPAQUE_TYPES + (
    type(threading.Lock()),
    type(threading.RLock()),
)

# Attributes every enum member has; the member's own state is the rest.
_ENUM_MEMBER_INTERNALS = frozenset({"_name_", "__objclass__", "_sort_order_"})

# Slot descriptors of enum classes, by class ID, with a weak reference that
# drops the entry when the class goes away. Members are checked often, and
# a class's slots are fixed when it is created.
_ENUM_SLOTS: Dict[int, Tuple[Any, Tuple[Tuple[str, Any], ...]]] = {}

try:
    # Polars data type classes (``pl.Float64``) have a Python metaclass that
    # only adds class-level behaviour; an instance's state is its ``__dict__``.
    _POLARS_DTYPE_META: Optional[type] = type(pl.Float64)
except Exception:  # pragma: no cover - a Polars without data type classes
    _POLARS_DTYPE_META = None

# Metaclasses whose instances the snapshot treats as plain objects.
_REPLAY_PLAIN_METACLASSES = tuple(
    meta for meta in (type, abc.ABCMeta, _POLARS_DTYPE_META) if isinstance(meta, type)
)

# The Polars classes whose instances are snapshotted field by field, like
# dataclasses: data types and struct fields.
_POLARS_RECORD_BASES = tuple(
    cls for cls in (getattr(pl, "DataType", None), getattr(pl, "Field", None))
    if isinstance(cls, type)
)

# Immutable callables from ``operator``, compared by their arguments.
_REPLAY_GETTER_TYPES = (operator.itemgetter, operator.attrgetter)

# NumPy's public functions (``np.sum``) are dispatcher objects in NumPy 2.
_NUMPY_FUNCTION_TYPE: Optional[type] = (
    type(np.sum) if type(np.sum) is not types.FunctionType else None
)


def _replay_float_same(left: float, right: float) -> bool:
    """Exact float identity: NaN matches NaN, and ``-0.0`` differs from ``0.0``."""
    if left != left:
        return right != right
    return left == right and math.copysign(1.0, left) == math.copysign(1.0, right)


def _replay_numpy_scalar_same(left: Any, right: Any) -> bool:
    """Compare two NumPy scalars of the same type.

    NaN matches NaN in each real and imaginary part, ``-0.0`` differs from
    ``0.0``, and NaT matches NaT.
    """
    if left.dtype != right.dtype:
        return False
    kind = left.dtype.kind
    if kind == "c":
        return (
            _replay_numpy_scalar_same(left.real, right.real)
            and _replay_numpy_scalar_same(left.imag, right.imag)
        )
    if kind == "f":
        if np.isnan(left):
            return bool(np.isnan(right))
        return bool(left == right) and bool(np.signbit(left) == np.signbit(right))
    if kind in "mM":
        if np.isnat(left) or np.isnat(right):
            return bool(np.isnat(left) and np.isnat(right))
        return bool(left == right)
    return bool(left == right)


def _replay_typed_set(items: Any) -> set:
    """Set items paired with their types, so ``{1}`` and ``{True}`` differ."""
    return {(type(item), item) for item in items}


def _column_bookkeeping(name: str, item: Any) -> bool:
    """Whether entry ``name`` of a class is column bookkeeping of an agent class.

    The registry ``_ambr_columns`` and each column descriptor without a
    class default (``ambr.agent``) only say that agents of the class read
    and write a name through the agent table. Every model and every thread
    with agents of the class shares them, another thread may add to them
    while a step runs, and an entry added reads and writes what the step
    would read and write without it. A replay snapshot holds the class's
    descriptors apart from its other entries (``_replay_class_items``):
    a later state has each of them, and may have more.
    """
    kind = type(item)
    if kind is _Column or kind is _SweepColumn:
        return item.default is _MISSING
    return name == "_ambr_columns" and kind is tuple


def _replay_class_items(
    cls: type,
) -> Tuple[List[Tuple[str, Any]], Tuple[Tuple[str, Any], ...]]:
    """The entries of the namespace of ``cls`` that a replay snapshot holds.

    Returns the entries other than column bookkeeping, and the column
    descriptors among the bookkeeping, which the snapshot holds by identity.
    """
    items = []
    columns = []
    for name, item in list(cls.__dict__.items()):
        if not _column_bookkeeping(name, item):
            items.append((name, item))
        elif name != "_ambr_columns":
            columns.append((name, item))
    return items, tuple(columns)


def _columns_kept(earlier: Tuple[Tuple[str, Any], ...], later: Dict[str, Any]) -> bool:
    """Whether ``later``, a class namespace, holds each column descriptor of ``earlier``."""
    return all(later.get(name) is column for name, column in earlier)


def _restore_class_namespace(
    cls: type, namespace: Dict[str, Any], columns: Tuple[Tuple[str, Any], ...]
) -> None:
    """Make the entries of ``cls`` that a replay snapshot holds those it recorded.

    ``namespace`` holds the recorded entries other than column bookkeeping
    and ``columns`` the recorded column descriptors (``_replay_class_items``).
    Bookkeeping that the class has now stays, and each recorded descriptor
    that the class no longer has, or holds a class value in place of, is
    put back. A column descriptor whose default is the recorded value
    stands for that value: a first write of the name made it from the
    value. Where a restored value takes the place of a column descriptor,
    the class's registry takes it too, or forgets the name. Runs under
    ``state_lock``, which threads hold while they give a class a descriptor.
    """
    with state_lock:
        current = cls.__dict__
        for key, value in list(current.items()):
            if key not in namespace and not _column_bookkeeping(key, value):
                type.__delattr__(cls, key)
        entry = current.get("_ambr_columns")
        registry = entry[1] if type(entry) is tuple and entry[0] is cls else None
        for key, value in namespace.items():
            live = current.get(key, _MISSING)
            if live is value:
                continue
            column = type(live) is _Column or type(live) is _SweepColumn
            if column and live.default is value:
                continue
            type.__setattr__(cls, key, value)
            if column and registry is not None and registry.get(key) is live:
                if type(value) is _Column or type(value) is _SweepColumn:
                    registry[key] = value
                else:
                    del registry[key]
        for key, column in columns:
            if key not in current:
                type.__setattr__(cls, key, column)


def _replay_frames_same(left: Any, right: Any) -> bool:
    """Exact equality of two Polars frames or series (null and NaN match)."""
    if type(left) is not type(right):
        return False
    if type(left) is pl.DataFrame:
        return left.schema == right.schema and bool(left.equals(right))
    return (
        left.name == right.name
        and left.dtype == right.dtype
        and bool(left.equals(right, check_dtypes=True, check_names=True))
    )


def _replay_arrays_same(left: np.ndarray, right: np.ndarray) -> bool:
    """Element-wise equality with NaN matching NaN and NaT matching NaT."""
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    kind = left.dtype.kind
    if kind in "fc":
        return bool(np.array_equal(left, right, equal_nan=True))
    if kind in "mM":
        # NaT is one bit pattern, so equal bits are equal values.
        return bool(np.array_equal(left.view(np.int64), right.view(np.int64)))
    return bool(np.array_equal(left, right))


class _AgentsBefore:
    """What ``add_agents`` changes before the agent table takes the new rows.

    The agents it creates join the model's agent list, and their ``setup()``
    can queue writes for their ids. ``restore()`` puts both back, for a call
    that raises before the table has the new agents.
    """

    def __init__(self, model: Any, agents: Any, ids: range) -> None:
        self.model = model
        self.agents = agents
        self.ids = ids
        if agents is not None:
            self.listed = len(agents._agent_objects)
            self.agent_type = agents.agent_type
        # Writes already queued for these ids (none, unless the table lacks
        # agents that hold them).
        self.writes = {
            column: kept
            for column, writes in model._pending_writes.items()
            if (kept := {aid: writes[aid] for aid in ids if aid in writes})
        }

    def drop_rows(self) -> None:
        """Drop the rows that reading an empty agent table in a ``setup()`` gave new agents.

        The table then takes the writes that are queued, in rows of their
        agents' ids. ``add_agents`` gives the same agents their rows.
        """
        population = self.model.population
        frame = population.data
        if not frame.is_empty():
            early = frame["id"].is_in(list(self.ids))
            if early.any():
                population.replace_frame(frame.filter(~early))
                self.model._bump_id_version()

    def restore(self) -> None:
        agents = self.agents
        if agents is not None:
            roster = agents._agent_objects
            created = roster[self.listed:]
            del roster[self.listed:]
            by_id = agents._agents_by_id
            for agent in created:
                by_id.pop(agent.id, None)
            agents.agent_type = self.agent_type
        pending = self.model._pending_writes
        for column in list(pending):
            writes = pending[column]
            for aid in self.ids:
                if aid in writes:
                    del writes[aid]
            if column in self.writes:
                writes.update(self.writes[column])
            if not writes:
                del pending[column]


# Instance attributes of an agent that add_agents does not turn into columns,
# besides ``_``-prefixed names.
_AGENT_INTERNAL_NAMES = frozenset({"model", "id", "p"})
_AGENT_DICT_PROPERTY = _Agent.__dict__["__dict__"]


def _reads_instance_dict(cls: Any) -> bool:
    """Whether ``vars()`` of a ``cls`` instance returns its instance dict unchanged.

    True when the first ``__dict__`` along the MRO is the plain slot or the
    ``ambr.Agent`` property, which only first syncs pending GPU writes.
    """
    if not isinstance(cls, type) or not issubclass(cls, BaseAgent):
        return False
    for klass in cls.__mro__:
        descriptor = klass.__dict__.get("__dict__")
        if descriptor is not None:
            return descriptor is _AGENT_DICT_PROPERTY or type(descriptor) is types.GetSetDescriptorType
    return False


@contextmanager
def _collector_paused():
    """Turn off automatic cyclic garbage collection for the block.

    Creating agents allocates many objects that the collector tracks, and
    each automatic collection would walk them again while more are created.
    """
    if not gc.isenabled():
        yield
        return
    gc.disable()
    try:
        yield
    finally:
        gc.enable()


class Model(BaseModel):
    """Base class for all simulation models (Polars-backed agent table)."""

    #: Declarative model-level metrics, evaluated once per step into the
    #: ``'model'`` results frame. Maps a column name to a ``callable(model)``,
    #: the name of a model attribute/method, or a constant. Override on the
    #: *subclass* (do not mutate this class attribute -- default is ``None``
    #: to avoid shared mutable state). Complements imperative ``record_model``.
    model_reporters: Optional[Dict[str, Any]] = None
    #: Declarative per-agent columns to snapshot each step into the (opt-in)
    #: ``'agent_vars'`` long-format results frame. Empty / ``None`` = no cost.
    #: Override on the subclass; do not mutate the base attribute.
    agent_reporters: Optional[List[str]] = None
    #: When True, capture a ``t=0`` row of the reporters before the first step.
    record_initial: bool = False
    #: Optional typed parameter schema ``{'name': (type, default)}``. When set
    #: on the subclass, ``self.p.name`` is pre-coerced to ``type`` at init
    #: (missing -> default). A declared default ``seed`` seeds the run when
    #: the caller gives none. Default ``None`` avoids shared mutable state.
    params: Optional[Dict[str, Any]] = None
    #: The agents of the model, an :class:`~ambr.AgentList`.
    agents: "AgentList" = _AgentsAttribute()  # type: ignore[assignment]

    def __init__(self, parameters: Dict[str, Any]):
        """Initialize a new model.

        Args:
            parameters: Dictionary of model parameters
        """
        # Population must exist before super().__init__ (which triggers the
        # agents_df setter).
        self.population = Population(schema={})

        # {column: {agent_id: value}} buffer flushed on the next agents_df read.
        self._pending_writes: Dict[str, Dict[Any, Any]] = {}
        # Monotonic counter bumped whenever the id column changes. Views use
        # it to invalidate cached id→row-position lookups.
        self._id_version: int = 0
        # The agent lists made for this model. ``Agent.remove`` takes the
        # agent out of each list that holds it.
        self._agent_lists = _AgentLists()
        # Weak references to attached environments / CSR networks so
        # ``Model.remove_agents()`` can clean up spatial/edge indices.
        self._environments = _WeakRegistry()
        # Ids of removed agents whose rows the next flush drops, and the ids
        # of all agents removed so far, in order: a view drops from its ids
        # those removed after it was made.
        self._pending_removals: Dict[Any, None] = {}
        self._removed_ids: List[Any] = []
        # Step-boundary staging queues for spawn_agents() / remove_agents().
        self._in_step: bool = False
        self._staged_removals: List[Tuple[str, Any]] = []
        self._staged_spawns: List[Tuple[int, Optional[Type], Dict[str, Any]]] = []
        # While an activation replay runs: the agents it removed, with the
        # instance attributes each had before.
        self._replay_undo: Optional[List[Tuple[Any, Dict[str, Any]]]] = None
        # The agents that ``AgentList(model, n, AgentClass)`` made, by id, and
        # the columns that a write of a whole column has changed since. Such
        # an agent reads these columns from the agent table also when its
        # list is not ``model.agents`` (see ambr.agent._read).
        self._listed_agents: Dict[Any, Any] = {}
        self._written_columns: set = set()

        # Snapshot-view contract monitor (see contract.py). Mode 'off' adds
        # zero per-write overhead.
        self._contract = ContractMonitor()
        self._auto_batch_enabled = False
        self._auto_batches = 0
        self._auto_batched_agent_calls = 0
        # Callables that run() calls with the model once before the first step
        # and after each completed step (used by :func:`ambr.compare.compare_modes`
        # to read the agent table). run() reads the list once per run, not once
        # per step.
        self._step_observers: list = []
        # Set by stop(). The activation replay treats it as model state, so a
        # run whose end depends on the order of the agents is found.
        self._stop_requested = False
        # Methods that ran in the Python loop, keyed by class, method and reason.
        self._auto_batch_fallbacks = {}
        # Pre-step agent frame used by activation replay, and the order a
        # replay asks stage_agents / activate to follow.
        self._pre_step_state = None
        self._pre_step_rng = None
        self._pre_step_world = None
        self._pre_step_world_reason = None
        self._pre_step_roster = None
        self._pre_step_globals = None
        self._activation_override_order = None

        super().__init__(parameters)  # sets self.random / self.rng / self.nprandom
        seed = self.p.get("seed")
        self._keyed_seed = randbits(128) if seed is None else int(seed)
        self.t = 0
        self._start_time = None
        self._last_progress_time = None
        # Quiet by default (library-friendly); set show_progress=True for CLI demos.
        self._show_progress = parameters.get('show_progress', False)
        self._model_data = []
        self._agent_vars = []  # per-step agent snapshots when agent_reporters is set
        # User placement (``cpu()`` / ``gpu()``) vs active runtime during :meth:`run`.
        self._device: str = (
            parameters.get("device") or parameters.get("backend") or "cpu"
        ).lower()
        self._execution_mode: str = (parameters.get("mode") or "vectorized").lower()
        self._execution = None
        # Optional OOP activation policy (see :mod:`ambr.scheduling`). ``None``
        # means "caller manages order" — default :meth:`step_oop` still falls
        # back to :meth:`step` and does not auto-activate agents.
        raw_act = parameters.get("activation")
        self._activation: Optional[str] = (
            None if raw_act in (None, "") else str(raw_act).lower().strip()
        )
        # Private model-specific GPU loops are opt-in per model instance.
        # This is an explicit deployment declaration, not a claim that AMBER
        # has independently verified the supplied evidence label.
        self._fast_path_approval: Optional[str] = None

        from .sequences import AgentList
        self.agents = AgentList(self, [])

    def _note_shared_rng(self) -> None:
        """Tell the contract monitor that an activation read a shared stream."""
        monitor = self.__dict__.get("_contract")
        if monitor is not None and monitor._current_activation is not None:
            if monitor._in_replay:
                monitor._replay_used_shared_rng = True
            elif monitor.active:
                monitor._used_shared_rng = True
                monitor._shared_rng_activations.add(monitor._current_activation)

    # The shared streams keep their values under the same instance keys, so
    # code that reads ``model.__dict__["random"]`` is unchanged. A read tells
    # the contract monitor only while it records an activation; agents read
    # ``model.random`` once per call, so the check stays inline.
    @property
    def random(self):
        attrs = self.__dict__
        monitor = attrs.get("_contract")
        if monitor is not None and monitor._current_activation is not None:
            self._note_shared_rng()
        try:
            return attrs["random"]
        except KeyError:
            raise AttributeError("random") from None

    @random.setter
    def random(self, value) -> None:
        self.__dict__["random"] = value

    @property
    def nprandom(self):
        attrs = self.__dict__
        monitor = attrs.get("_contract")
        if monitor is not None and monitor._current_activation is not None:
            self._note_shared_rng()
        try:
            return attrs["nprandom"]
        except KeyError:
            raise AttributeError("nprandom") from None

    @nprandom.setter
    def nprandom(self, value) -> None:
        self.__dict__["nprandom"] = value

    def cpu(self, mode: Optional[str] = None) -> "Model":
        """Place the next :meth:`run` on CPU. Returns ``self`` for chaining.

        Args:
            mode: optional execution style — ``'vectorized'`` (view API, default
                when omitted on the model) or ``'oop'`` (per-agent objects).
                Same as ``model.cpu().run(mode=...)`` when passed here.

        Examples::

            model.cpu().run()
            model.cpu(mode="vectorized").run()
            model.cpu(mode="oop").run()
        """
        self._device = "cpu"
        if mode is not None:
            self._set_execution_mode(mode)
        return self

    def vectorize(self) -> "Model":
        """Select vectorized execution on the current device. Returns ``self``.

        A model defined with ordinary ``setup()`` and ``step()`` methods can
        use this selector. AMBER batches eligible agent calls automatically.
        Models can also provide an explicit ``step_vectorized()`` hook.
        """
        self._set_execution_mode("vectorized")
        return self

    def gpu(self, mode: Optional[str] = None) -> "Model":
        """Place the next :meth:`run` on GPU (device-resident columns). Returns ``self``.

        Args:
            mode: defaults to ``'vectorized'`` for ordinary agent methods and
                the vectorized view API, including after CPU OOP placement.

        Examples::

            model.gpu().run()
            model.gpu(mode="vectorized").run()
        """
        self._set_execution_mode("vectorized" if mode is None else mode)
        self._device = "gpu"
        return self

    def approve_fast_path(self, evidence: str) -> "Model":
        """Allow this instance to use a private optimized GPU loop.

        ``evidence`` must be a non-empty provenance label chosen by the caller
        (for example, a test report or experiment identifier).  AMBER records
        only the explicit declaration; it does not validate the evidence.
        Without approval, :meth:`run` uses the general native runner even when
        private ``_setup_gpu_fast`` / ``_run_gpu_fast`` hooks are present.
        """
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError("fast-path approval requires a non-empty evidence label")
        self._fast_path_approval = evidence.strip()
        return self

    def revoke_fast_path_approval(self) -> "Model":
        """Remove this instance's private-fast-path deployment approval."""
        self._fast_path_approval = None
        return self

    @property
    def fast_path_approval(self) -> Optional[str]:
        """Caller-supplied evidence label, or ``None`` when not approved."""
        return self._fast_path_approval

    def _set_execution_mode(self, mode: str) -> None:
        from .execution import EXECUTION_MODES

        resolved = mode.lower()
        if resolved not in EXECUTION_MODES:
            raise ValueError(
                f"mode must be one of {EXECUTION_MODES}, got {mode!r}"
            )
        self._execution_mode = resolved

    @property
    def device(self) -> str:
        """Selected execution device for the next :meth:`run` — ``'cpu'`` or ``'gpu'``."""
        return self._device

    @property
    def mode(self) -> str:
        """Execution style — ``'vectorized'`` (view API) or ``'oop'`` (agent objects)."""
        return self._execution_mode

    # --- public contract surface (stable for tests / callers) ---------------

    @property
    def _contract_mode(self) -> str:
        return self._contract.mode

    @_contract_mode.setter
    def _contract_mode(self, value: str) -> None:
        self._contract.mode = value

    @property
    def contract_certificates(self) -> List[ContractCertificate]:
        return self._contract.certificates

    @contract_certificates.setter
    def contract_certificates(self, value: List[ContractCertificate]) -> None:
        self._contract.certificates = value

    @property
    def _contract_active(self) -> bool:
        return self._contract.active

    @property
    def xp(self):
        """NumPy or CuPy array module for the active run (CPU when idle)."""
        return active_xp(self)

    @property
    def rng(self):
        """Step RNG — device RNG during ``gpu()`` runs, NumPy otherwise."""
        attrs = self.__dict__
        monitor = attrs.get("_contract")
        if monitor is not None and monitor._current_activation is not None:
            self._note_shared_rng()
        if attrs.get("_execution") is None:
            return self._host_rng
        return active_rng(self)

    @rng.setter
    def rng(self, value) -> None:
        self._host_rng = value

    @property
    def agents_df(self) -> pl.DataFrame:
        """The current agent table, with pending writes applied.

        Under contract checking, a read inside an activation counts as a
        whole-column read of every column, as with a column view.
        """
        frame = self._agents_frame()
        self._hand_out_frame(frame)
        monitor = self._contract
        if monitor.active:
            monitor.record_frame_read(frame.columns)
        return frame

    def _hand_out_frame(self, frame: pl.DataFrame) -> None:
        """Note that code outside AMBER holds ``frame`` and may edit it in place.

        Agent attribute reads then read this frame cell by cell instead of
        from cached columns, until the model replaces its frame.
        """
        state = self.__dict__
        state["_ambr_handed_out_frame_id"] = id(frame)
        # How many times a frame was handed out: an index of a column checks
        # the column again after each (see ambr.environments).
        state["_ambr_hand_outs"] = state.get("_ambr_hand_outs", 0) + 1
        state.pop("_ambr_read_cache", None)
        pop = state.get("population")
        if isinstance(pop, Population):
            pop._table_id_max = None
            pop._handed_out_frame = frame

    def _agents_frame(self) -> pl.DataFrame:
        """Return :attr:`agents_df` without recording a contract read.

        Library paths that report their own reads, writes, or reductions use
        this accessor.
        """
        self._frame_for_columns()
        sync_all_device_columns(self, dirty_only=True)
        frame = self.population.data
        self._exposed_agents_frame_id = id(frame)
        execution = self._execution
        if execution is not None and execution.config.device == "gpu":
            exposed = execution.exposed_frame
            if exposed is None or exposed[0] is not frame:
                execution.exposed_frame = (frame, frame.clone())
        return frame

    def _frame_for_columns(self) -> pl.DataFrame:
        """Read host schema and buffered state for backend-aware view operations."""
        self._flush_pending_writes()
        ex = self.__dict__.get("_execution")
        if ex is not None and getattr(ex, "device_rows_dirty", False):
            sync_all_device_columns(self, dirty_only=True)
        return self.population.data

    @agents_df.setter
    def agents_df(self, value):
        end_active_sweep(self)
        sync_agent_writes(self)
        self._pending_writes = {}
        # The new table holds the rows the caller gives it.
        self._pending_removals = {}
        self._list_whole_table()
        self._set_frame(value)
        if isinstance(self.population, Population):
            self.population._handed_out_frame = value
            self.population._table_id_max = None
        self._bump_id_version()
        self._contract.record_frame_replacement()

    def _set_frame(
        self,
        df: pl.DataFrame,
        *,
        written_columns: Optional[List[str]] = None,
        target_ids: Optional[Iterable[Any]] = None,
        changed_columns: Optional[Iterable[str]] = None,
    ) -> None:
        """Internal single write seam for the agent table.

        All columnar writes (the view API in ``sequences.py`` and the tensor
        lane) route here instead of assigning ``population.data`` directly, so
        the backing store stays encapsulated. Does not bump the id-version
        (column-value writes keep the id set stable); callers that change the
        id set (e.g. the ``agents_df`` setter, ``add_agents``) bump explicitly.

        When ``written_columns`` is provided and the contract is active, those
        columns are recorded as lane/view commits (``scatter_add`` deliberately
        omits this -- it is the sanctioned multi-write reducer).

        A call that names ``written_columns``, or ``changed_columns`` when it
        records no commit, keeps the rows and their order and changes the
        values of those columns only; ``Population._change_count`` counts the
        change for them alone. With neither, any column may have changed.
        """
        self.population.replace_frame(
            df, changed=written_columns if changed_columns is None else changed_columns
        )
        refresh_tracked_device_columns(
            self, changed_columns if written_columns is None else written_columns
        )
        if written_columns is not None:
            if self._listed_agents:
                self._written_columns.update(written_columns)
            if self._contract.active:
                self._contract.record_commit(written_columns, target_ids)

    _queue_write = queue_agent_write

    def _bump_id_version(self, *, appended: bool = False) -> None:
        """Invalidate id→row caches after the agent id set changes.

        ``appended`` says that the change added rows after the ones the
        table had, which keep their place: the population's change counts
        then stay as they are (see ``Population._change_count``).
        """
        self._id_version += 1
        # Caches filled by ambr._id_index.resolve_positions / ids_are_arange.
        self._id_pos_cache = None
        self._ids_arange_cache = None
        if not appended:
            # Other rows, or rows in another order: so for every column that
            # an index is kept of.
            population = self.__dict__.get("population")
            if getattr(population, "_change_counts", None):
                population._count_change()

    def _flush_pending_writes(self, *, columns=None) -> None:
        """Apply queued ``Agent`` writes, optionally for selected columns.

        Fast path: map ids → rows once via :func:`~ambr._id_index.resolve_positions`
        and scatter into Python lists (preserves ``None``; cheaper than a wide
        Polars update). Fallback: ``df.update(on='id')`` hash join.
        """
        end_active_sweep(self)
        population = self.__dict__.get("population")
        removals = self.__dict__.get("_pending_removals")
        if removals:
            # The rows of removed agents leave the table after every queued
            # write has reached it, so that the queue names no missing row.
            columns = None
        # The writes sweeps kept out of the queue for these columns (see
        # ambr.base): after this flush, they no longer matter.
        records = getattr(population, "_sweep_rewrites", None)
        rewrites = take_sweep_rewrites(records, columns) if records else None
        execution = getattr(self, "_execution", None)
        if execution is not None and execution.exposed_frame is not None:
            reconcile_host_frame(self, execution)
        pending = self._pending_writes
        selected = pending if columns is None else {
            name: pending[name] for name in columns if name in pending
        }
        if not selected:
            if removals:
                self._drop_removed_rows()
            return
        # The writes, by column, that the last call of a grid's helper left
        # waiting (see Population._waiting_writes).
        noted: Dict[str, Any] = {}
        waiting = getattr(population, "_waiting_writes", None)
        if waiting is not None:
            # The reads of the table below leave those of other columns.
            population._waiting_writes = None
            if waiting[0] is pending:
                noted = {name: waiting[1].pop(name) for name in list(waiting[1]) if name in selected}
        try:
            self._flush_selected_writes(population, pending, selected, noted, rewrites)
        finally:
            if columns is not None and waiting is not None and waiting[1]:
                population._waiting_writes = waiting
        if removals:
            self._drop_removed_rows()

    def _flush_selected_writes(self, population, pending, selected, noted, rewrites) -> None:
        """Take the ``selected`` columns' writes out of ``pending`` and apply them."""
        execution = getattr(self, "_execution", None)
        if execution is not None and execution.tracked_agents:
            for name in selected.keys() & execution.dirty_columns:
                sync_device_column_to_frame(self, name)
        # Clear before the write so an exception can't leave a stale buffer
        # that would double-apply on the next flush.
        if selected is pending:
            self._pending_writes = {}
        else:
            for name in selected:
                del pending[name]
        try:
            written_whole = self._apply_pending_writes(selected, rewrites)
        except (Exception, pl.exceptions.PanicException):
            if not self._apply_kept_writes(selected, noted, rewrites):
                raise
            written_whole = ()
        except BaseException:
            self._apply_kept_writes(selected, noted, rewrites)
            raise
        for name in written_whole:
            selected[name].applied()
        if selected.keys() & memories(self).keys():
            ensure_memory_columns(self)
        if execution is not None and execution.tracked_agents:
            refresh_tracked_device_columns(self, selected)

    def _drop_removed_rows(self) -> None:
        """Take the rows of the agents removed since the last flush out of the agent table."""
        removed = self._pending_removals
        self._pending_removals = {}
        execution = self.__dict__.get("_execution")
        on_gpu = execution is not None and execution.config.device == "gpu"
        if on_gpu:
            # The device holds the newest values of the columns it changed.
            sync_all_device_columns(self, dirty_only=True)
            sync_device_memories(self)
        frame = self.population.data
        if frame.is_empty() or "id" not in frame.columns:
            return
        gone = frame["id"].is_in(list(removed))
        if not gone.any():
            return
        self.population.replace_frame(frame.filter(~gone))
        self._bump_id_version()
        refresh_tracked_device_columns(self)

    def _remove_agent(self, agent: Any) -> bool:
        """:meth:`ambr.Agent.remove`: take ``agent`` out of this model.

        Returns False, and changes nothing, when no agent list of the model
        holds ``agent``. Otherwise the agent leaves every list that holds
        it and every sweep that is running, its id is queued for
        :meth:`_drop_removed_rows`, and the instance keeps the values of its
        row (see :meth:`_keep_row_values`).
        """
        attrs = raw_dict(agent)
        if REMOVED in attrs:
            return False
        agent_id = attrs["id"] if "id" in attrs else getattr(agent, "id", None)
        lists = [
            agents for agents in self.__dict__.get("_agent_lists") or ()
            if agents._agents_by_id.get(agent_id) is agent
        ]
        if not lists:
            return False
        end_active_sweep(self)
        undo = self.__dict__.get("_replay_undo")
        if undo is not None:
            undo.append((agent, dict(attrs)))
        self._keep_row_values(agent, attrs, agent_id)
        if undo is None and self._listed_agents.get(agent_id) is agent:
            del self._listed_agents[agent_id]
        for agents in lists:
            agents._forget(agent, agent_id)
        for calls in tuple(running_calls):
            calls.drop(agent)
        self._pending_removals[agent_id] = None
        self._removed_ids.append(agent_id)
        population = self.population
        if type(agent_id) is int and agent_id >= population.__dict__.get("_id_floor", 0):
            # No later agent gets this id.
            population._id_floor = agent_id + 1
        attrs.pop("id", None)
        attrs[REMOVED] = agent_id
        note_id_change()
        return True

    def _keep_row_values(self, agent: Any, attrs: Dict[str, Any], agent_id: Any) -> None:
        """Store on a leaving agent's instance the values its row holds.

        A queued write of the agent counts as the row's value. A name that
        the class defines itself, such as a method or a property, and a
        callable that the instance holds under a name stay as they are. The
        ``step`` column, the step in which the row was added, is the
        table's own: ``add_agent`` writes it for an agent that comes back.
        An agent that is not in ``model.agents`` has its own values already,
        except of the columns it reads from the table.
        """
        if binding_debts:
            settle_bindings()
        execution = self.__dict__.get("_execution")
        if execution is not None and execution.config.device == "gpu":
            sync_all_device_columns(self, dirty_only=True)
            sync_device_memories(self)
        frame = self.population.data
        pending = self._pending_writes
        columns = set(frame.columns)
        cls = type(agent)
        position: Optional[int] = None
        listed = getattr(self.__dict__.get("agents"), "_agents_by_id", None) or {}
        names = dict.fromkeys((*frame.columns, *pending))
        if listed.get(agent_id) is not agent:
            own = self._written_columns if self._listed_agents.get(agent_id) is agent else ()
            names = {name: None for name in names if name in own}
        for name in names:
            # None for ``id``, ``model`` and ``p``, for a private name and for
            # a name that the class defines itself.
            if type(name) is not str or name == "step" or ensure_column(cls, name) is None:
                continue
            held = attrs.get(name)
            if held is not None and callable(held):
                continue
            writes = pending.get(name)
            if writes is not None and agent_id in writes:
                attrs[name] = writes[agent_id]
                continue
            if name not in columns:
                continue
            if position is None:
                try:
                    position = resolve_position(self, frame, agent_id)
                except (KeyError, IndexError, TypeError, ValueError):
                    position = -1
            if position < 0:
                continue
            value = frame.item(position, name)
            if isinstance(value, (pl.Series, dict)):
                column = frame[name]
                if column.dtype.base_type() in (pl.List, pl.Array, pl.Struct):
                    # The instance's own list or dict while the cell equals it.
                    read_container_cell(attrs, name, column, position, value)
                    continue
            attrs[name] = value
        attrs.pop("_ambr_container_cells", None)

    def _flush_waiting_writes(self) -> None:
        """Apply the agent writes that the last call of a grid's helper left waiting.

        The writes made after that call stay queued. Code that reads or
        changes the table through the population runs this first (see
        ``Population._store_waiting``).
        """
        end_active_sweep(self)
        population = self.population
        waiting = population._waiting_writes
        pending = self._pending_writes
        population._waiting_writes = None
        if waiting is None or waiting[0] is not pending:
            return
        noted: Dict[str, Any] = {}
        later: Dict[str, Dict[Any, Any]] = {}
        for name, writes in waiting[1].items():
            current = pending.get(name)
            if current is None:
                continue
            if current is not writes or writes.fresh:
                kept, last = _kept_values(writes)
                later[name] = last if current is writes else current
                values: Dict[Any, Any] = {}
                replaced = []
                for part in kept:
                    replaced.extend((key, values[key]) for key in part if key in values)
                    values.update(part)
                pending[name] = writes = _noted(values)
                writes.replaced = replaced
            noted[name] = writes
        population._waiting_writes = (pending, noted, waiting[2])
        try:
            self._flush_pending_writes(columns=list(noted))
        finally:
            pending.update(later)

    def _apply_kept_writes(self, pending, noted, rewrites=None) -> bool:
        """After a flush that raised, apply those of its writes that must stay.

        A flush that raises drops its writes (``pending``). When a grid's
        helpers read the agent table at each call, the call first applies
        every pending write, so a later flush that raises drops neither a
        placement nor a write made before the call. Those stay here too:
        the placements, and the values that waited at each call (``noted``,
        by column; see :class:`_NotedWrites`), apart from the ones that the
        table cannot take. The writes made after the last call are dropped,
        unless the write that raised is an earlier one.

        Returns True if the table took every write after all, as it can when
        a value that waited at a call makes room for a later one.
        """
        # An agent's first value of a column is in the first group, its
        # second one in the next, and so on.
        groups: List[Dict[str, Dict[Any, Any]]] = []
        later: Dict[str, Dict[Any, Any]] = {}
        for name, writes in pending.items():
            parts = writes.kept() if isinstance(writes, _ColumnWrites) else None
            if parts is None and name not in noted:
                later[name] = writes
                continue
            if parts is not None:
                kept = [parts[0]]
                last = parts[1]
            else:
                kept, last = _kept_values(noted[name])
                if writes is not noted[name]:  # a batch wrote the column after the call
                    last.update(writes)
            for number, values in enumerate(kept):
                if number == len(groups):
                    groups.append({})
                groups[number][name] = values
            if last:
                later[name] = last
        if not groups:
            return False
        errors = (Exception, pl.exceptions.PanicException)
        every = True
        splits = 100  # bounds the time when the table takes none of many
        for group in groups:
            queue = [group]
            while queue:
                # Halve the writes, the earlier ones first, until the refused
                # ones are alone.
                part = queue.pop()
                try:
                    self._apply_pending_writes(part, rewrites)
                except errors:
                    every = False
                    if splits:
                        splits -= 1
                        queue.extend(reversed(_halves(part)))
        if later:
            try:
                self._apply_pending_writes(later, rewrites)
            except errors:
                return False
        return every

    def _apply_pending_writes(self, pending, rewrites=None) -> Iterable[str]:
        """Write ``pending`` (column -> {agent id: value}) into the agent table.

        ``rewrites`` holds, by column, the records of writes that sweeps kept
        out of the queue (see ambr.base); they take part when a column's
        type widens, as they do when every write is queued.

        Returns the names of the columns written at once, each from the
        Series that its :class:`_ColumnWrites` gave.
        """
        df = self.population.data
        written_columns = list(pending)

        # Empty / missing id: build the frame entirely from the buffer.
        if df.is_empty() or "id" not in df.columns:
            touched_ids = list({aid for col_map in pending.values() for aid in col_map})
            data_cols: Dict[str, list] = {"id": touched_ids}
            for col, id_to_val in pending.items():
                data_cols[col] = [id_to_val.get(aid, None) for aid in touched_ids]
            self.population.replace_frame(pl.DataFrame(
                [written_series(k, v) for k, v in data_cols.items()]
            ), written_columns)
            self._bump_id_version()
            return ()

        # Pending writes that come in two parts (see _ColumnWrites.parts):
        # the table takes the first part before any entry is applied.
        for col, id_to_val in list(pending.items()):
            parts = id_to_val.parts(df) if isinstance(id_to_val, _ColumnWrites) else None
            if parts is not None:
                first, rest = parts
                df = df.with_columns(first.alias(col))
                self.population.replace_frame(df, [col])
                pending = {
                    name: rest if name == col else writes
                    for name, writes in pending.items()
                    if name != col or rest
                }
        if not pending:
            return ()

        # Polars update requires matching join-key types.
        if df["id"].dtype == pl.Null:
            df = df.with_columns(pl.col("id").cast(pl.Int64))

        missing = [c for c in pending if c not in df.columns]
        if missing:
            df = df.with_columns(
                [pl.Series(c, [None] * df.height, strict=False) for c in missing]
            )

        # Each existing column keeps its type when the written values convert
        # exactly, and otherwise widens to a type that holds the existing and
        # new values. This runs before the fast path, so a write no type can
        # hold raises TypeError here instead of falling back.
        from ._dtypes import partial_write_dtype

        declared = memories(self)
        # A batch that wrote every row of a column left its values as one
        # Series: write those columns at once, with the same type rules.
        whole = []
        done: Any = ()
        for col, id_to_val in pending.items():
            if not isinstance(id_to_val, _ColumnWrites) or col in declared or col in missing:
                continue
            column = id_to_val.whole_column(df)
            target = None if column is None else partial_write_dtype(df[col], column, col)
            if target is not None:
                whole.append(column.alias(col) if column.dtype == target else column.cast(target).alias(col))
        if whole:
            df = df.with_columns(whole)
            done = {column.name for column in whole}
            pending = {col: id_to_val for col, id_to_val in pending.items() if col not in done}
            if not pending:
                self.population.replace_frame(df, written_columns)
                return done

        # The values of each column as one Series that holds each exactly
        # (agents write them one by one), with the ids they belong to.
        targets: Dict[str, Any] = {}
        written_by_col: Dict[str, Tuple[List[Any], pl.Series]] = {}
        for col, id_to_val in list(pending.items()):
            if col in declared:
                continue  # A memory keeps its array type; pushes check each value.
            if col in df.columns:
                written = written_series(col, list(id_to_val.values()))
                target = partial_write_dtype(df[col], written, col)
                if rewrites and col in rewrites and target != df.schema[col]:
                    # The type widens: the values chosen from include the
                    # writes sweeps kept out of the queue.
                    added = dict(id_to_val)
                    for record in rewrites[col]:
                        for agent_id, value in kept_out_writes(record):
                            added.setdefault(agent_id, value)
                    if len(added) != len(id_to_val):
                        pending[col] = id_to_val = added
                        written = written_series(col, list(id_to_val.values()))
                        target = partial_write_dtype(df[col], written, col)
                written_by_col[col] = (list(id_to_val), written)
                targets[col] = target

        # Fast path, for each column on its own: shared id→row index + list
        # scatter (keeps None, not nan).
        new_cols = []
        joined: Dict[str, Dict[Any, Any]] = {}
        for col, id_to_val in pending.items():
            keys, written = written_by_col.get(col, (list(id_to_val), None))
            target = targets.get(col)
            try:
                where = resolve_positions(self, df, np.asarray(keys))
                if col in declared and col in df.columns:
                    rows = [(int(pos), id_to_val[aid]) for aid, pos in zip(keys, where)]
                    new_cols.append(declared[col]._with_cells(df[col], rows))
                    continue
                if target is not None and target != pl.Object:
                    # Cast the column and the written values to the chosen
                    # type (both convert exactly), then scatter, so no value
                    # passes through an inferred type that could round it.
                    column = df[col] if df.schema[col] == target else df[col].cast(target)
                    new_cols.append(_scattered(column, where, written.cast(target)))
                    continue
                base = (
                    df[col].to_list()
                    if col in df.columns
                    else [None] * df.height
                )
                for aid, pos in zip(keys, where):
                    base[int(pos)] = id_to_val[aid]
                # Polars cannot scatter into an Object column, and its
                # update-by-join fallback can fail on one; rebuild it instead.
                new_cols.append(
                    pl.Series(col, base, dtype=pl.Object)
                    if target == pl.Object
                    else pl.Series(col, base, strict=False)
                )
            except Exception:
                joined[col] = id_to_val
        if new_cols:
            df = df.with_columns(new_cols)
        if not joined:
            self.population.replace_frame(df, written_columns)
            return done

        # Fallback for the other columns: one df.update(on='id') hash join
        # per column, with the ids that wrote the column, so that a written
        # None reaches the table. Written values and their columns take the
        # chosen type (both convert exactly), so the join does not choose
        # another.
        chosen = {col: t for col, t in targets.items()
                  if col in joined and t is not None and t != pl.Object}
        df = df.with_columns([df[c].cast(t) for c, t in chosen.items() if df.schema[c] != t])
        for col, id_to_val in joined.items():
            values = written_series(col, list(id_to_val.values()))
            if col in chosen:
                values = values.cast(chosen[col])
            update = pl.DataFrame([written_series("id", list(id_to_val)), values])
            df = df.update(update, on="id", how="left", include_nulls=True)
        self.population.replace_frame(df, written_columns)
        return done

    # --- snapshot-view contract seams ---------------------------------------

    def _contract_snapshot(self) -> Tuple[Dict[str, str], Counter[Any]]:
        """Return column types and ID multiplicities of the committed population.

        The schema carries dtypes (not just names) so that a mid-step dtype
        change -- e.g. an ``Int64`` attribute silently rewritten as ``Float64``
        -- surfaces as a schema mutation rather than passing unnoticed.
        """
        df = self._agents_frame()  # flushes pending writes
        schema = {name: str(dt) for name, dt in zip(df.columns, df.dtypes)}
        return schema, Counter(df["id"]) if "id" in df.columns else Counter()

    def _contract_record_borrow(self, column: str) -> None:
        """Record a lane borrow of ``column``; flag it if already committed.

        Commits go through :meth:`_set_frame` (``written_columns=``); only
        borrows need this separate seam.
        """
        self._contract.record_borrow(column)

    def _contract_record_mutable_borrow(self, column: str) -> None:
        """Record exposure of a mutable NumPy/CuPy column buffer."""
        self._contract.record_mutable_borrow(column)

    def _contract_record_reduction(
        self,
        columns: Iterable[str],
        domains: Optional[Dict[str, str]] = None,
        operator: str = "+",
    ) -> None:
        """Record columns written through a commutative reduction.

        ``domains`` maps each column to the dtype of the executed fold.
        """
        self._contract.record_reduction(columns, domains=domains, operator=operator)

    def setup(self): pass
    def step(self): pass

    def step_vectorized(self):
        """Execute one vectorized step.

        Models with a distinct vectorized implementation can override this
        hook. The default runs ``step()``, or ``step_oop()`` if that is the
        model's only step implementation.
        """
        step = self.step
        if getattr(step, "__func__", None) is Model.step:
            return self.step_oop()
        return step()

    def step_oop(self):
        """Execute one object-oriented step.

        Models with tracked :class:`~ambr.agent.Agent` objects can override
        this hook. The default preserves backwards compatibility for models
        that have only a single ``step()`` implementation.

        If ``parameters['activation']`` is set and this method is **not**
        overridden, the default still calls :meth:`step` (not auto-activate),
        so existing models keep working. Call :meth:`activate_agents` explicitly
        inside ``step`` / ``step_oop`` to use activation helpers.
        """
        return self.step()

    def activate_agents(
        self,
        mode: Optional[str] = None,
        method: str = "step",
    ) -> None:
        """Run OOP agents under a thin activation policy (Mesa-inspired).

        Args:
            mode: ``'sequential'``, ``'random'``, or ``'simultaneous'``.
                Defaults to ``parameters['activation']`` or ``'sequential'``.
            method: Per-agent method name (default ``'step'``).

        Notes:
            * Vectorized models should encode order inside
              :meth:`step_vectorized` (see :func:`~ambr.scheduling.shuffled_ids`).
            * Under contract checking, AMBER can certify order independence
              for supported sequential and shuffled single-phase sweeps.
        """
        from .scheduling import activate, normalize_activation

        chosen = mode if mode is not None else self._activation
        execution = self._execution
        rng = self.rng
        if execution is not None and execution.tracked_agents and rng is execution.device_rng:
            rng = self._host_rng
        activate(
            self.agents,
            mode=normalize_activation(chosen),
            method=method,
            rng=rng,
        )

    def stage_agents(self, stage: str = "stage0") -> Iterable[Any]:
        """Yield each agent inside one monitored stage.

        Conflicts found before the stage closes are reported with an
        inconclusive witness. A swap replay, when one runs, is started from
        :meth:`run_step` only after the whole step has finished.
        """
        mon = self._contract
        active = bool(getattr(mon, "active", False)) and not getattr(
            mon, "_in_replay", False
        )
        if active:
            mon.begin_stage(stage)
        ordered = list(self.agents)
        # An agent removed before its turn is not yielded.
        calls = Calls(ordered)
        running_calls.append(calls)
        try:
            for agent in ordered:
                if type(agent) is SkippedAgent:
                    continue
                aid = getattr(agent, "id", None)
                if active and aid is not None:
                    mon.begin_activation(aid)
                try:
                    yield agent
                finally:
                    if active and aid is not None:
                        mon.end_activation()
        finally:
            running_calls.remove(calls)
            self._flush_pending_writes()
            if active:
                mon.end_stage(model=self)

    def update(self):
        """Per-step hook, called after :meth:`step` with ``t`` already advanced.

        Override to record model metrics imperatively (``self.record_model(...)``)
        or for any post-step bookkeeping. This is a *pure hook*: overriding it no
        longer requires ``super().update()`` -- the step counter and step-data
        lifecycle are owned by :meth:`run_step`. Calling ``super().update()``
        remains legal (it is a no-op) so existing models keep working.
        """
        pass

    def record_model(self, key: str, value: Any):
        """Record a model-level variable for the current step."""
        if not hasattr(self, '_current_step_data'):
            self._current_step_data = {'t': self.t}
        self._current_step_data[key] = value

    def record(self, key: str, value: Any):
        """Deprecated AgentPy alias for :meth:`record_model` / ``model_reporters``."""
        warn_deprecated("Model.record(key, value)", "record_model(key, value) or model_reporters")
        self.record_model(key, value)

    def _collect_model_reporters(self) -> None:
        """Evaluate declarative ``model_reporters`` into the current step row.

        Each spec is a ``callable(model)``, a model attribute/method name, or a
        constant. Runs after :meth:`step` and before :meth:`update`. On
        duplicate keys the later stage wins::

            step() record_model  <  model_reporters  <  update() record_model
        """
        reporters = type(self).model_reporters
        if not reporters:
            return
        for name, spec in reporters.items():
            if callable(spec):
                value = spec(self)
            elif isinstance(spec, str):
                value = getattr(self, spec)
                if callable(value):
                    value = value()
            else:
                value = spec
            self._current_step_data[name] = value

    def _snapshot_agent_reporters(self) -> None:
        """Append a per-agent snapshot of ``agent_reporters`` columns (opt-in)."""
        cols = type(self).agent_reporters
        if not cols:
            return
        df = self._agents_frame()
        have = [c for c in cols if c in df.columns]
        if not have:
            return
        self._agent_vars.append(
            df.select(['id', *have]).with_columns(pl.lit(self.t).alias('t'))
        )

    def _finalize_step_data(self):
        data = getattr(self, '_current_step_data', None)
        if data:
            self._model_data.append(data.copy())

    def _append_fast_step(self, **data: Any) -> None:
        """Append a model-data row for a private optimized execution loop.

        This is an internal seam for backends that keep state on an accelerator
        and must avoid routing every step through the general AgentList view
        machinery.  It does not change the public run/result contract.
        """
        self.t += 1
        row = {'t': self.t}
        row.update(data)
        self._model_data.append(row)

    def _begin_step_data(self) -> None:
        """Allocate the step row *before* :meth:`step` so recordings are kept.

        The row's ``t`` is the post-step time (``self.t + 1``). Call sites must
        not finalize this row if the step body fails.
        """
        self._current_step_data = {'t': self.t + 1}

    def _advance_and_record(self) -> None:
        """Advance ``t`` and finalize the current step row.

        Owns the step-counter increment and step-data lifecycle so :meth:`update`
        can be a pure hook. Values already present in ``_current_step_data``
        (e.g. from :meth:`record_model` during :meth:`step`) are preserved.
        Declarative reporters are evaluated next, then the imperative
        :meth:`update` hook (which wins on duplicate keys), then the row is
        finalized.

        When called without a prior :meth:`_begin_step_data` (tests / legacy),
        starts a fresh row for the new ``t``.
        """
        self.t += 1
        row = getattr(self, '_current_step_data', None)
        if not row or row.get('t') != self.t:
            self._current_step_data = {'t': self.t}
        else:
            self._current_step_data['t'] = self.t
        self._collect_model_reporters()
        self._snapshot_agent_reporters()
        self.update()
        self._finalize_step_data()

    def compare_modes(self, against: Any = ("vectorized",), **options: Any):
        """Compare this model's execution modes step by step.

        Builds fresh models from this model's class and parameters (this
        instance is not run), runs the reference mode (by default ``'oop'``,
        every agent method in Python) and each mode in ``against``, and
        compares their agent tables after setup and after every step. See
        :func:`ambr.compare.compare_modes` for the options and the report.

        Example::

            report = PopulationModel({"n": 1_000, "seed": 7}).compare_modes(
                against=["vectorized", "gpu"], steps=20)
            print(report)
        """
        if getattr(self, "_setup_done", False) or self.t:
            raise RuntimeError("compare_modes needs a model that has not been set up or run")
        from .compare import compare_modes
        return compare_modes(type(self), dict(self.p), against, **options)

    def _record_initial_state(self) -> None:
        """Capture a ``t=0`` row of the declarative reporters (record_initial)."""
        self._current_step_data = {'t': self.t}
        self._collect_model_reporters()
        self._snapshot_agent_reporters()
        self._finalize_step_data()

    def end(self): pass

    def stop(self) -> None:
        """End the current :meth:`run` once this step is finished.

        Call it from :meth:`step`, :meth:`update` or an agent method when
        nothing more can happen, for example when no agent is infected. The
        rest of the step still runs and is recorded, then :meth:`end` is
        called and ``run()`` returns its results. Called from :meth:`setup`,
        the run takes no step. ``results.info["steps"]`` gives the steps
        taken and ``results.info["steps_requested"]`` the limit.

        A later ``run()`` of the same model continues from its current step.
        :meth:`run_step` does not read the request, and neither does an
        approved private GPU loop (see :meth:`approve_fast_path`).

        Example::

            def update(self):
                self.record_model("infected", int(self.agents.infected.sum()))
                if self.agents.infected.sum() == 0:
                    self.stop()
        """
        self._stop_requested = True

    def _ensure_setup(self) -> None:
        """Run model setup once before simulation steps execute."""
        if not getattr(self, "_setup_done", False):
            self.setup()
            self._setup_done = True

    def run_step(self) -> None:
        """Execute one simulation step. The first call also runs ``setup``.

        When a contract mode other than ``'off'`` is active (set via
        :meth:`run`), the step body is bracketed by the snapshot-view
        conformance checker and a :class:`~ambr.contract.ContractCertificate`
        is appended to ``self.contract_certificates``.

        The step-data row is allocated before :meth:`step` so values recorded
        inside ``step()`` survive into the model frame. A failed step discards
        the partial row and does not append it to ``_model_data``.
        """
        self._ensure_setup()
        execution = getattr(self, "_execution", None)
        mode = execution.config.mode if execution is not None else self._execution_mode
        step_fn = self.step_oop if mode == "oop" else self.step_vectorized
        mon = self._contract
        self._begin_step_data()
        try:
            if mon.mode == "off":
                self._in_step = True
                try:
                    step_fn()
                finally:
                    self._in_step = False
                self._flush_staged_population()
            else:
                mon.begin_step(self._contract_snapshot())
                step_finished = False
                try:
                    self._pre_step_state = self._agents_frame().clone()
                    self._pre_step_rng = self._capture_rng_state()
                    entry_reasons: List[str] = []
                    # Enum members in the agent frame's Object columns are
                    # recorded with the rest of the step-entry state.
                    entry_members: Dict[int, Any] = {}
                    try:
                        self._replay_mutable_object_cell(self._pre_step_state, entry_members)
                    except Exception:
                        # The swap-time scan of the same cells fails too, so
                        # no swap runs on this partial record.
                        pass
                    self._pre_step_world = self._capture_replay_world(
                        None, entry_reasons, frame_members=entry_members.values()
                    )
                    self._pre_step_world_reason = entry_reasons[0] if entry_reasons else None
                    self._pre_step_roster = self._snapshot_replay_roster()
                    self._pre_step_globals = self._capture_global_random()
                    self._in_step = True
                    try:
                        step_fn()
                    finally:
                        self._in_step = False
                    self._flush_staged_population()
                    step_finished = True
                finally:
                    cert = mon.end_step(
                        self.t, self._contract_snapshot(),
                        model=self if step_finished else None,
                    )
                    self._pre_step_state = None
                    self._pre_step_rng = None
                    self._pre_step_world = None
                    self._pre_step_world_reason = None
                    self._pre_step_roster = None
                    self._pre_step_globals = None

                if mon.mode == "warn":
                    for v in cert.violations:
                        warnings.warn(
                            f"[step {cert.step}] {v.kind}: {v.detail}",
                            UserWarning,
                            stacklevel=2,
                        )
                elif mon.mode == "raise" and not cert.ok:
                    raise ContractViolationError(cert)

            self._advance_and_record()
        except Exception:
            self._in_step = False
            self._staged_removals.clear()
            self._staged_spawns.clear()
            self._current_step_data = {}
            self._pre_step_state = None
            self._pre_step_rng = None
            self._pre_step_world = None
            self._pre_step_world_reason = None
            self._pre_step_roster = None
            self._pre_step_globals = None
            raise

    def replay_activation_swap(self, a: Any, b: Any) -> _ReplayOutcome:
        """Rerun this step with activations ``a`` and ``b`` swapped.

        ``value`` is True when the agent frame or restored model state
        diverges, False when both match, and None when the swap is not a
        sound witness. ``reason`` explains an inconclusive result. The replay
        restores the step-entry random streams and the supported graph of
        model attributes and private agent attributes, then puts the forward
        objects back. When that graph reaches a value the replay cannot
        restore, the swap is not run and the witness is None, so monitoring
        cannot change the forward run. Stream restoration and model-state
        restoration are attempted separately, so one failure does not skip the
        other. An exception from the swapped execution is caught here. The
        forward frame, pending writes, per-agent attribute cache, activation
        override, and monitor mode are restored either way.
        """
        mon = self._contract
        if getattr(mon, "_in_replay", False) or getattr(mon, "_stage_open", False):
            return _ReplayOutcome(None, None)
        pre = getattr(self, "_pre_step_state", None)
        if pre is None:
            return _ReplayOutcome(None, None)
        if mon._activation_sweeps != 1:
            return _ReplayOutcome(None, "replay requires a single recorded activation sweep")
        order = list(getattr(mon, "_activation_order", []))
        if a not in order or b not in order:
            return _ReplayOutcome(None, None)
        if mon._sweep_rng_reason is not None:
            return _ReplayOutcome(None, mon._sweep_rng_reason)
        if mon._used_shared_rng:
            return _ReplayOutcome(None, "shared random draws were accessed during activation")
        if mon._staged_spawn_ids or mon._staged_removal_ids:
            return _ReplayOutcome(None, "population or agent roster changed during the step")
        forward_roster = self._snapshot_replay_roster()
        if forward_roster is None or not self._replay_roster_matches(self._pre_step_roster):
            return _ReplayOutcome(None, "population or agent roster changed during the step")
        entry_rng = getattr(self, "_pre_step_rng", None)
        post_rng = self._capture_rng_state()
        if (
            entry_rng is None
            or post_rng is None
            or not self._rng_same_stream_ids(entry_rng, post_rng)
        ):
            return _ReplayOutcome(None, None)
        entry_world = getattr(self, "_pre_step_world", None)
        reasons: List[str] = []
        post_world = self._capture_replay_world(
            self._replay_world_objects(entry_world), reasons, entry_world
        )
        if entry_world is None:
            reasons.insert(0, getattr(self, "_pre_step_world_reason", None))
        if entry_world is None or post_world is None:
            reason = next((text for text in reasons if text), None)
            return _ReplayOutcome(None, (
                reason or "step-entry model or agent state could not be captured"
            ) + "; the swap was not run")
        # An object kept by identity whose state is not recorded cannot be
        # put back after the swapped run, so the swap would change the
        # forward run there. Skip it instead.
        inexact = next(
            (world[4][0] for world in (entry_world, post_world) if len(world) > 4 and world[4]),
            None,
        )
        if inexact is not None:
            return _ReplayOutcome(None, inexact + "; the swap was not run")
        # Public agent attributes that hold mutable objects live in Object
        # columns; the frame restore puts back the references, not the state
        # inside the objects. The same scan finds the enum members there,
        # whose own state the snapshot records.
        frame_members: Dict[int, Any] = {}
        for frame in (pre, self._agents_frame()):
            cell = self._replay_mutable_object_cell(frame, frame_members)
            if cell is not None:
                return _ReplayOutcome(None, (
                    f"agent column {cell[0]!r} holds a {cell[1]} object whose state "
                    "the replay cannot restore; the swap was not run"
                ))
        if any(oid not in post_world[1] for oid in frame_members):
            # A member the snapshot did not reach: take it again with them.
            post_world = self._capture_replay_world(
                self._replay_world_objects(entry_world), reasons, entry_world,
                frame_members.values(),
            )
            if post_world is None or post_world[4]:
                reason = next(
                    (text for text in (*reasons, *(post_world[4] if post_world else ())) if text),
                    None,
                )
                return _ReplayOutcome(None, (
                    reason or "forward model or agent state could not be captured"
                ) + "; the swap was not run")
        entry_globals = getattr(self, "_pre_step_globals", None)
        forward_globals = self._capture_global_random()

        original_post = self._agents_frame().clone()
        saved_attrs = self._snapshot_agent_attrs()
        # What a removal in the swapped run changes besides the roster.
        forward_lists = [
            (agents, tuple(agents._agent_objects), dict(agents._agents_by_id))
            for agents in self._agent_lists if agents is not forward_roster[0]
        ]
        forward_emptied = [(agents, agents._emptied) for agents in self._agent_lists]
        forward_id_floor = self.population._id_floor
        undo: List[Tuple[Any, Dict[str, Any]]] = []
        forward_step_data = self._current_step_data
        try:
            recorded = copy.deepcopy(forward_step_data)
        except Exception:
            recorded = None
        swapped = list(order)
        index_a = swapped.index(a)
        index_b = swapped.index(b)
        swapped[index_a], swapped[index_b] = swapped[index_b], swapped[index_a]

        saved_mode = mon.mode
        saved_active = mon.active
        saved_current = mon._current_activation
        saved_order = list(mon._activation_order)
        saved_reads = {key: set(value) for key, value in mon._activation_reads.items()}
        saved_writes = {
            key: set(value) for key, value in mon._activation_writes.items()
        }
        saved_stage_open = mon._stage_open
        saved_stage = mon._current_stage
        saved_stage_violations = list(mon._stage_violations)
        saved_staged_removals = list(self._staged_removals)
        saved_staged_spawns = list(self._staged_spawns)
        self._staged_removals = []
        self._staged_spawns = []
        mon._in_replay = True
        mon._replay_used_shared_rng = False
        mon._replay_sweep_rng_reason = None
        mon.mode = "off"
        mon.active = False
        witness: Optional[bool] = None
        reason: Optional[str] = None
        try:
            entry_rng_ok = self._restore_rng_state(entry_rng)
            failures: List[str] = []
            entry_world_ok = self._restore_replay_world(entry_world, failures)
            # The global ``random`` and legacy ``numpy.random`` streams are
            # not model state, but agent code often draws from them.
            entry_globals_ok = self._restore_global_random(entry_globals)
            if not entry_rng_ok:
                reason = "step-entry random streams could not be restored"
            elif not entry_world_ok:
                reason = "step-entry model or agent state could not be restored" + (
                    f" ({failures[0]})" if failures else ""
                )
            elif not entry_globals_ok:
                reason = "the step-entry global random states could not be restored"
            else:
                self._set_frame(pre.clone())
                self._pending_writes = {}
                self._pending_removals = {}
                self._replay_undo = undo
                self._refresh_agent_cache(pre)
                self._activation_override_order = swapped
                self._begin_step_data()
                execution = getattr(self, "_execution", None)
                mode = (
                    execution.config.mode
                    if execution is not None
                    else self._execution_mode
                )
                step_fn = self.step_oop if mode == "oop" else self.step_vectorized
                try:
                    step_fn()
                    self._flush_pending_writes()
                except Exception as exc:
                    reason = _replay_failure_reason(exc)
                else:
                    if mon._replay_used_shared_rng:
                        reason = "shared random draws were accessed during replay activation"
                    elif mon._replay_sweep_rng_reason is not None:
                        reason = mon._replay_sweep_rng_reason
                    elif self._activation_override_order is not None:
                        reason = "the recorded activation sweep did not run during replay"
                    elif not self._replay_roster_matches(forward_roster):
                        reason = "replay changed the population or agent roster"
                    else:
                        witness, reason = self._replay_compare(
                            original_post, post_world, entry_world, recorded,
                            frame_members.values(),
                        )
        finally:
            self._current_step_data = forward_step_data
            post_rng_ok = self._restore_rng_state(post_rng)
            post_failures: List[str] = []
            post_world_ok = self._restore_replay_world(post_world, post_failures)
            post_globals_ok = self._restore_global_random(forward_globals)
            if not post_rng_ok:
                witness = None
                reason = "forward random streams could not be restored"
            elif not post_world_ok:
                witness = None
                reason = "forward model state could not be restored" + (
                    f" ({post_failures[0]})" if post_failures else ""
                )
            elif not post_globals_ok:
                witness = None
                reason = "the forward global random states could not be restored"
            root, objects, bindings, agent_type, removed = forward_roster
            self.agents = root
            root._agent_objects[:] = objects
            root._agents_by_id.clear()
            root._agents_by_id.update(bindings)
            root.agent_type = agent_type
            # Agents that the swapped run removed are agents of the model again.
            self._replay_undo = None
            for agent, attrs in reversed(undo):
                live = raw_dict(agent)
                live.clear()
                live.update(attrs)
            for agents, listed, tracked in forward_lists:
                current = agents._agent_objects
                if len(current) != len(listed) or any(map(operator.is_not, current, listed)):
                    current[:] = listed
                    agents._agents_by_id.clear()
                    agents._agents_by_id.update(tracked)
            for agents, emptied in forward_emptied:
                agents._emptied = emptied
            del self._removed_ids[removed:]
            self._pending_removals = {}
            self.population._id_floor = forward_id_floor
            self._set_frame(original_post.clone())
            self._bump_id_version()
            self._pending_writes = {}
            self._staged_removals = saved_staged_removals
            self._staged_spawns = saved_staged_spawns
            self._activation_override_order = None
            if not self._restore_agent_attrs(saved_attrs):
                witness = None
                reason = "forward agent state could not be restored"
            mon.mode = saved_mode
            mon.active = saved_active
            mon._in_replay = False
            mon._replay_used_shared_rng = False
            mon._replay_sweep_rng_reason = None
            mon._current_activation = saved_current
            mon._activation_order = saved_order
            mon._activation_reads = saved_reads
            mon._activation_writes = saved_writes
            mon._stage_open = saved_stage_open
            mon._current_stage = saved_stage
            mon._stage_violations = saved_stage_violations
        return _ReplayOutcome(witness, reason)

    @staticmethod
    def _capture_global_random() -> Optional[Tuple[Any, Any]]:
        """The states of the global ``random`` and legacy ``numpy.random`` streams."""
        try:
            return random.getstate(), np.random.get_state()
        except Exception:
            return None

    @staticmethod
    def _restore_global_random(saved: Optional[Tuple[Any, Any]]) -> bool:
        if saved is None:
            return False
        try:
            random.setstate(saved[0])
            np.random.set_state(saved[1])
            return True
        except Exception:
            return False

    def _step_changed_replay_state(self) -> Optional[bool]:
        """Whether model or private agent state differs from step entry.

        None when either state cannot be captured or compared.
        """
        status, _where = self._step_replay_state_check()
        if status == "unknown":
            return None
        return status == "changed"

    def _step_replay_state_check(self) -> Tuple[str, Optional[str]]:
        """Compare model and private agent state with its step-entry snapshot.

        Returns ``("same", None)``, ``("changed", where)``, or
        ``("unknown", where)``. ``where`` names the attribute that differs or
        could not be represented, when one is known.
        """
        entry = getattr(self, "_pre_step_world", None)
        if entry is None:
            return "unknown", getattr(self, "_pre_step_world_reason", None)
        if self._replay_world_matches_live(entry):
            return "same", None
        reasons: List[str] = []
        current = self._capture_replay_world(self._replay_world_objects(entry), reasons, entry)
        if current is None:
            return "unknown", reasons[0] if reasons else None
        differs: List[str] = []
        try:
            same = self._replay_worlds_equal(entry, current, differs)
        except _ReplayAliasMismatch as exc:
            return "changed", str(exc) or None
        if same is None:
            return "unknown", differs[0] if differs else None
        if same:
            return "same", None
        return "changed", differs[0] if differs else None

    def _replay_identity_notes(self) -> Tuple[str, ...]:
        """Describe step-entry state that is compared by identity only.

        These objects do not withhold the certificate; their notes are added
        to its assumptions.
        """
        world = getattr(self, "_pre_step_world", None)
        if world is None or len(world) < 4 or not world[3]:
            return ()
        owners = world[2]
        notes: List[str] = []
        items = list(world[3].items())
        for (on_model, name, type_name, mode), (count, index) in items[:8]:
            if on_model:
                where = f"Model attribute {name!r}"
            else:
                where = f"Private attribute {name!r} of agent {self._replay_owner_id(owners, index)!r}"
                if count > 1:
                    where += f" (and {count - 1} other agent(s))"
            if mode == "attributes":
                notes.append(
                    f"{where} holds a {type_name} kept by identity: its own attributes "
                    f"are compared with step entry and restored for replay, but the "
                    f"objects it refers to are compared by identity only."
                )
            else:
                notes.append(
                    f"{where} holds a {type_name} kept by identity: its internal state "
                    f"is not compared with step entry or restored for replay."
                )
        if len(items) > 8:
            notes.append(f"{len(items) - 8} more attribute(s) hold objects kept by identity.")
        return tuple(notes)

    @staticmethod
    def _replay_owner_id(owners: Tuple[Any, ...], index: int) -> Any:
        try:
            return raw_dict(owners[index]).get("id")
        except Exception:
            return index

    def _replay_binding_label(self, world: Any, key: Tuple[int, str, str]) -> str:
        index, _where, name = key
        if index < 0:
            return f"model attribute {name!r}"
        return f"attribute {name!r} of agent {self._replay_owner_id(world[2], index)!r}"

    @staticmethod
    def _replay_children(node: Tuple[str, Any, Any]) -> List[Tuple[str, Any]]:
        """The references held by one snapshot node."""
        kind, _obj, payload = node
        if kind in ("list", "tuple", "function", "method", "wrapper", "partial", "callable"):
            return list(payload)
        if kind == "dict":
            pairs, factory = payload
            refs = [ref for _key, ref in pairs]
            if factory is not None:
                refs.append(factory)
            return refs
        if kind == "view":
            return [payload[0]]
        if kind == "cell":
            return [] if payload is None else [payload]
        if kind == "class":
            namespace, bases = payload[0], payload[1]
            return [ref for _name, ref in namespace] + [bases]
        if kind == "object" or kind == "value":
            return [ref for _key, ref in payload[0]]
        return []

    def _replay_node_label(self, world: Any, oid: int) -> Optional[str]:
        """Name the attribute through which ``world`` reaches node ``oid``."""
        try:
            bindings, nodes = world[0], world[1]
            for key, ref in bindings:
                stack = [ref]
                seen = set()
                while stack:
                    kind, payload = stack.pop()
                    if kind == "leaf":
                        # An enum member is referenced as a leaf.
                        if id(payload) == oid:
                            return self._replay_binding_label(world, key)
                        continue
                    if kind != "node" or payload in seen:
                        continue
                    if payload == oid:
                        return self._replay_binding_label(world, key)
                    seen.add(payload)
                    stack.extend(self._replay_children(nodes[payload]))
        except Exception:
            return None
        return None

    def _replay_world_matches_live(self, world: Any) -> bool:
        """True when the live state still matches ``world`` exactly.

        Checks that every binding and every snapshotted container holds the
        same objects, and scalars of the same type and value, as recorded.
        This proves the state unchanged in one pass, without building a
        second snapshot. False means "not proven": the caller then compares
        a fresh snapshot, which also accepts an equal state built from new
        objects.
        """
        try:
            bindings, nodes, owners = world[0], world[1], world[2]
            live_owners = self._agent_objects()
            if len(live_owners) != len(owners) or any(
                a is not b for a, b in zip(live_owners, owners)
            ):
                return False
            exact = _REPLAY_EXACT_EQUAL
            values_equal = self._replay_values_equal

            def matches(value: Any, ref: Tuple[str, Any]) -> bool:
                kind = ref[0]
                if kind == "node":
                    return value is nodes[ref[1]][1]
                if kind == "anchor" or kind == "external":
                    return value is ref[1]
                recorded = ref[1]
                if type(value) is not type(recorded):
                    return False
                if type(value) in exact:
                    return value == recorded
                return values_equal(value, recorded)

            refs = dict(bindings)
            found = 0
            slots_cache: Dict[int, Tuple[Tuple[str, Any], ...]] = {}
            for index, owner in enumerate((self, *owners), start=-1):
                attrs = raw_dict(owner)
                owned = self._is_replay_model_attr if index < 0 else Model._is_replay_agent_attr
                for name, value in attrs.items():
                    if owned(name):
                        ref = refs.get((index, "dict", name))
                        if ref is None or not matches(value, ref):
                            return False
                        found += 1
                for name, descriptor in Model._replay_slots(type(owner), slots_cache):
                    if owned(name):
                        try:
                            value = descriptor.__get__(owner, type(owner))
                        except AttributeError:
                            continue
                        ref = refs.get((index, "slot", name))
                        if ref is None or not matches(value, ref):
                            return False
                        found += 1
            if found != len(refs):
                return False
            for kind, obj, payload in nodes.values():
                if kind == "list":
                    if len(obj) != len(payload) or not all(
                        map(matches, obj, payload)
                    ):
                        return False
                elif kind == "dict":
                    pairs, factory = payload
                    if len(obj) != len(pairs):
                        return False
                    for (key, value), (recorded, ref) in zip(obj.items(), pairs):
                        if type(key) is not type(recorded) or not values_equal(key, recorded):
                            return False
                        if not matches(value, ref):
                            return False
                    if factory is not None and not matches(obj.default_factory, factory):
                        return False
                elif kind == "set":
                    if len(obj) != len(payload) or _replay_typed_set(obj) != _replay_typed_set(payload):
                        return False
                elif kind == "ndarray":
                    if (
                        obj.flags.writeable != payload.flags.writeable
                        or not values_equal(obj, payload)
                    ):
                        return False
                elif kind == "view":
                    if (
                        obj.flags.writeable != payload[1]
                        or obj.shape != payload[2]
                        or obj.strides != payload[3]
                    ):
                        return False
                elif kind == "function":
                    if not all(
                        matches(getattr(obj, name), ref)
                        for name, ref in zip(self._REPLAY_FUNCTION_FIELDS, payload)
                    ):
                        return False
                elif kind == "cell":
                    try:
                        contents = obj.cell_contents
                    except ValueError:
                        if payload is not None:
                            return False
                    else:
                        if payload is None or not matches(contents, payload):
                            return False
                elif kind == "class":
                    namespace, bases, name, qualname, columns = payload
                    current, _columns = _replay_class_items(obj)
                    if (
                        not _columns_kept(columns, obj.__dict__)
                        or obj.__name__ != name
                        or obj.__qualname__ != qualname
                        or not matches(obj.__bases__, bases)
                        or len(current) != len(namespace)
                        or any(
                            key != recorded or not matches(value, ref)
                            for (key, value), (recorded, ref) in zip(current, namespace)
                        )
                    ):
                        return False
                elif kind == "object" or kind == "value":
                    attrs, _external = payload
                    live = self._replay_instance_items(obj)
                    if live is None or len(live) != len(attrs) or any(
                        key != recorded or not matches(value, ref)
                        for (key, value), (recorded, ref) in zip(live, attrs)
                    ):
                        return False
                elif kind == "stream":
                    if not self._replay_values_equal(
                        self._replay_stream_state(obj, payload[0]), payload[1]
                    ):
                        return False
                elif kind == "frame":
                    if not _replay_frames_same(obj, payload):
                        return False
                elif kind == "partial":
                    if not all(map(matches, functools.partial.__reduce__(obj)[2], payload)):
                        return False
                elif kind == "member":
                    if not self._replay_member_same(self._replay_member_items(obj), payload):
                        return False
                # Tuples, methods, descriptor wrappers, and NumPy callables
                # cannot change; their mutable children are nodes of their own.
            return True
        except Exception:
            return False

    def _snapshot_replay_roster(self):
        from .sequences import AgentList

        root = self.agents
        if type(root) is not AgentList:
            return None
        return (root, tuple(root._agent_objects), dict(root._agents_by_id), root.agent_type,
                len(self._removed_ids))

    def _replay_roster_matches(self, snapshot) -> bool:
        if snapshot is None:
            return False
        root, objects, bindings, agent_type, removed = snapshot
        return (
            self.agents is root
            and len(self._removed_ids) == removed
            and root.agent_type is agent_type
            and len(root._agent_objects) == len(objects)
            and all(a is b for a, b in zip(root._agent_objects, objects))
            and root._agents_by_id.keys() == bindings.keys()
            and all(root._agents_by_id[aid] is agent and agent.id == aid for aid, agent in bindings.items())
        )

    # Public model attributes owned by the framework, not by the user's step.
    _REPLAY_FRAMEWORK_ATTRS = frozenset({
        "population",
        "t",
        "agents",
        "random",
        "rng",
        "nprandom",
        "model_df",
        "agents_df",
    })

    # Private model attributes owned by the framework. Every other private
    # model attribute is user state, which a replay snapshots like public
    # state.
    _REPLAY_FRAMEWORK_PRIVATE = frozenset({
        "_activation",
        "_activation_override_order",
        "_agent_lists",
        "_agent_vars",
        "_ambr_hand_outs",
        "_ambr_handed_out_frame_id",
        "_ambr_read_cache",
        "_auto_batch_enabled",
        "_auto_batch_fallbacks",
        "_auto_batched_agent_calls",
        "_auto_batches",
        "_contract",
        "_current_step_data",
        "_device",
        "_environments",
        "_execution",
        "_execution_mode",
        "_exposed_agents_frame_id",
        "_fast_path_approval",
        "_host_rng",
        "_id_pos_cache",
        "_id_version",
        "_ids_arange_cache",
        "_in_step",
        "_increasing_ids",
        "_keyed_seed",
        "_last_progress_time",
        "_listed_agents",
        "_memories",
        "_model_data",
        "_pending_removals",
        "_pending_writes",
        "_pre_step_globals",
        "_pre_step_rng",
        "_pre_step_roster",
        "_pre_step_state",
        "_pre_step_world",
        "_pre_step_world_reason",
        "_removed_ids",
        "_replay_undo",
        "_setup_done",
        "_show_progress",
        "_staged_removals",
        "_staged_spawns",
        "_start_time",
        "_step_observers",
        "_written_columns",
    })

    def _is_replay_model_attr(self, name: str) -> bool:
        """True for a model attribute that holds user state."""
        return (
            name not in self._REPLAY_FRAMEWORK_ATTRS
            and name not in self._REPLAY_FRAMEWORK_PRIVATE
        )

    @staticmethod
    def _is_replay_agent_attr(name: str) -> bool:
        """True for a private agent attribute. Public ones live in the frame."""
        return name.startswith("_") and name != "_ambr_container_cells"

    def _replay_anchors(self) -> Dict[int, Any]:
        """Objects the replay snapshot keeps by identity and does not copy.

        The model and its agents are restored through their attribute
        bindings and the agent frame, and the random streams through
        :meth:`_capture_rng_state`.
        """
        objects = [self, self.__dict__.get("agents"), self.__dict__.get("population")]
        objects.extend(self._agent_objects())
        execution = self.__dict__.get("_execution")
        for stream in (
            self.__dict__.get("random"),
            self.__dict__.get("_host_rng"),
            self.__dict__.get("nprandom"),
            getattr(execution, "device_rng", None) if execution is not None else None,
        ):
            objects.append(stream)
            objects.append(getattr(stream, "_rng", None))
        return {id(obj): obj for obj in objects if obj is not None}

    # Built-in descriptors found in class dicts. They cannot be modified.
    _REPLAY_FIXED_DESCRIPTORS = (
        types.GetSetDescriptorType,
        types.MemberDescriptorType,
        types.WrapperDescriptorType,
        types.MethodDescriptorType,
        types.ClassMethodDescriptorType,
    )

    @staticmethod
    def _is_replay_code(value: Any) -> bool:
        """True for code that holds no state a step can change.

        Built-in types such as ``int`` or ``list`` and built-in descriptors
        cannot be modified, a built-in function bound to no object or to a
        module keeps no state of its own, and AMBER's own classes and
        Polars's data type classes (``pl.Float64``, ``pl.List``) are library
        code, not user state. Python functions and other classes are
        snapshotted with their own state; modules are not supported.
        """
        if isinstance(value, type):
            flags = value.__flags__
            if not flags & _TPFLAGS_HEAPTYPE or flags & _TPFLAGS_IMMUTABLETYPE:
                return True
            module = value.__dict__.get("__module__")
            if not isinstance(module, str):
                return False
            root = module.split(".")[0]
            return root == "ambr" or (
                root == "polars" and type(value) is _POLARS_DTYPE_META
            )
        if isinstance(value, (types.CodeType, *Model._REPLAY_FIXED_DESCRIPTORS)):
            return True
        if isinstance(value, types.BuiltinFunctionType):
            owner = value.__self__
            return owner is None or isinstance(owner, types.ModuleType)
        return False

    # Function attributes a step can rebind or mutate.
    _REPLAY_FUNCTION_FIELDS = (
        "__code__", "__defaults__", "__kwdefaults__", "__dict__", "__closure__",
        "__name__", "__qualname__", "__module__", "__doc__",
    )

    @staticmethod
    def _replay_slots(
        cls: type, cache: Optional[Dict[int, Tuple[Tuple[str, Any], ...]]] = None
    ) -> Tuple[Tuple[str, Any], ...]:
        """``(name, member descriptor)`` for each ``__slots__`` entry of ``cls``.

        Slot values are not in the instance ``__dict__``, so the snapshot
        reads and writes them through their descriptors. ``cache`` holds the
        results of one snapshot pass, keyed by class ID; no global cache
        keeps classes alive.
        """
        if cache is not None:
            found_before = cache.get(id(cls))
            if found_before is not None:
                return found_before
        found: List[Tuple[str, Any]] = []
        seen = set()
        for klass in cls.__mro__:
            slots = klass.__dict__.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for slot in slots:
                if slot in ("__dict__", "__weakref__"):
                    continue
                name = slot
                if slot.startswith("__") and not slot.endswith("__"):
                    name = f"_{klass.__name__.lstrip('_')}{slot}"
                descriptor = klass.__dict__.get(name)
                if isinstance(descriptor, types.MemberDescriptorType) and name not in seen:
                    seen.add(name)
                    found.append((name, descriptor))
        result = tuple(found)
        if cache is not None:
            cache[id(cls)] = result
        return result

    # Immutable built-in scalars. Only these exact types are restored by
    # rebinding: a subclass can carry instance state or override comparison.
    _REPLAY_SCALAR_TYPES = frozenset({
        type(None), bool, int, float, complex, str, bytes,
    })

    # Dicts whose whole state is their items (plus a defaultdict's
    # default_factory). Exact types only, so restoring them runs no user code.
    _REPLAY_DICT_TYPES = frozenset({dict, OrderedDict, Counter, defaultdict, AttrDict})

    # Mutable built-in containers whose contents the snapshot cannot restore
    # without running a subclass's methods, or at all. State that reaches one
    # (other than the exact types handled above) is not snapshotted.
    _REPLAY_UNSUPPORTED_CONTAINERS = (
        list, dict, set, frozenset, deque, bytearray, memoryview, np.ndarray,
    )

    @staticmethod
    def _is_numpy_scalar(value: Any) -> bool:
        return (
            isinstance(value, np.generic)
            and type(value).__module__ == "numpy"
            and not isinstance(value, (np.void, np.object_))
        )

    @staticmethod
    def _is_replay_leaf(value: Any, members: Optional[Dict[int, Any]] = None) -> bool:
        """True when ``value`` is immutable and compared by value.

        Covers exact built-in scalars, NumPy scalars other than void and
        object scalars, enum members, the immutable standard-library values
        in ``_REPLAY_VALUE_KEYS`` (dates and times with a standard time
        zone, ``Decimal``, ``Fraction``, ``range``, and paths), NumPy data
        types accepted by :meth:`_is_replay_dtype`, and slices, tuples and
        frozensets made only of such values. Leaves need no restore, and
        their hashing and ``==`` compare by value without running user code,
        so they can also be set items and dict keys. Enum members found on
        the way are added to ``members``, by ID, when it is given.
        """
        kind = type(value)
        scalar_types = Model._REPLAY_SCALAR_TYPES
        if kind in scalar_types:
            return True
        if kind is tuple or kind is frozenset:
            for item in value:
                if type(item) not in scalar_types and not Model._is_replay_leaf(item, members):
                    return False
            return True
        if Model._is_numpy_scalar(value):
            return True
        if kind in _REPLAY_VALUE_KEYS:
            return kind not in (_datetime.datetime, _datetime.time) or _replay_tz_ok(value)
        if isinstance(kind, enum.EnumMeta):
            if not Model._is_replay_enum_leaf(value):
                return False
            if members is not None:
                members[id(value)] = value
            return True
        if kind is slice:
            return (
                Model._is_replay_leaf(value.start, members)
                and Model._is_replay_leaf(value.stop, members)
                and Model._is_replay_leaf(value.step, members)
            )
        if isinstance(value, np.dtype):
            return Model._is_replay_dtype(value)
        return False

    @staticmethod
    def _is_replay_dtype(value: np.dtype) -> bool:
        """A NumPy data type with no fields, subarray shape, or metadata.

        These are NumPy's own types for booleans, numbers, dates and times,
        fixed-width strings and bytes, unstructured void, and Python objects;
        no public attribute of one can be changed. Excluded: structured types
        (their field names can be reassigned), types with metadata (a mapping
        that can hold mutable values), ``StringDType`` (its missing-value
        object can be any object), and data types defined outside NumPy.
        """
        module = type(value).__module__
        return (
            isinstance(module, str)
            and module.split(".")[0] == "numpy"
            and value.kind in "biufcmMSUVO"
            and value.fields is None
            and value.subdtype is None
            and value.metadata is None
        )

    @staticmethod
    def _is_replay_value(value: Any, members: Optional[Dict[int, Any]] = None) -> bool:
        """True for an immutable value compared by value that is not a leaf.

        Covers ``operator.itemgetter`` and ``operator.attrgetter`` objects
        whose arguments are leaves, compared by type and arguments. Their
        hashing and ``==`` do not compare by value, so they are not accepted
        as set items or dict keys.
        """
        kind = type(value)
        if kind in _REPLAY_GETTER_TYPES:
            return all(Model._is_replay_leaf(arg, members) for arg in kind.__reduce__(value)[1])
        return False

    @staticmethod
    def _replay_mutable_object_cell(
        frame: Any, members: Optional[Dict[int, Any]] = None
    ) -> Optional[Tuple[str, str]]:
        """The first Object column cell of ``frame`` that holds a mutable object.

        ``frame`` is a Polars DataFrame or Series. Returns the column name and
        the type name of the object, or None when every Object cell holds an
        immutable value or None. A frame clone shares these objects, so a
        restore cannot undo a change made inside one. Enum members in the
        cells read before that are added to ``members``, by ID, when it is
        given.
        """
        columns = [frame] if isinstance(frame, pl.Series) else frame.get_columns()
        is_leaf = Model._is_replay_leaf
        is_value = Model._is_replay_value
        for column in columns:
            if column.dtype != pl.Object:
                continue
            for value in column.to_list():
                if value is None or is_leaf(value, members) or is_value(value, members):
                    continue
                return column.name, type(value).__name__
        return None

    @staticmethod
    def _is_replay_enum_leaf(member: Any) -> bool:
        """An enum member whose value and own attributes are immutable values.

        A member is a singleton shared by every run, so a mutable value or
        attribute on it (for example a list set in ``__init__``) is state a
        replay can change and a restore would not put back.
        """
        for _key, item in Model._replay_member_items(member):
            if type(item) in Model._REPLAY_SCALAR_TYPES:
                continue
            if isinstance(type(item), enum.EnumMeta):
                # Another member: compared by identity, its state checked
                # where it is reached on its own.
                continue
            if not Model._is_replay_leaf(item):
                return False
        return True

    @staticmethod
    def _replay_member_slots(cls: type) -> Tuple[Tuple[str, Any], ...]:
        """``(name, member descriptor)`` for each slot of an enum class."""
        key = id(cls)
        entry = _ENUM_SLOTS.get(key)
        if entry is not None and entry[0]() is cls:
            return entry[1]

        def forget(ref: Any, key: int = key) -> None:
            if _ENUM_SLOTS.get(key, (None,))[0] is ref:
                del _ENUM_SLOTS[key]

        slots = Model._replay_slots(cls)
        _ENUM_SLOTS[key] = (weakref.ref(cls, forget), slots)
        return slots

    @staticmethod
    def _replay_member_items(member: Any) -> Tuple[Tuple[Tuple[str, str], Any], ...]:
        """An enum member's state: ``((place, name), value)`` for its value
        (``_value_``), the other attributes in its ``__dict__`` except the
        ones enum sets (``_name_``, ``__objclass__``, ``_sort_order_``), and
        the slots its class declares.
        """
        kind = type(member)
        items: List[Tuple[Tuple[str, str], Any]] = []
        try:
            attrs = raw_dict(member)
        except AttributeError:
            attrs = None
        if attrs is not None:
            items.extend(
                (("dict", name), item) for name, item in attrs.items()
                if name not in _ENUM_MEMBER_INTERNALS
            )
        for name, descriptor in Model._replay_member_slots(kind):
            try:
                item = descriptor.__get__(member, kind)
            except AttributeError:
                continue
            items.append((("slot", name), item))
        return tuple(items)

    def _replay_member_same(self, live: Any, recorded: Any) -> bool:
        """Whether two records of a member's state hold the same values."""
        if len(live) != len(recorded):
            return False
        current = dict(live)
        for key, value in recorded:
            if key not in current:
                return False
            item = current[key]
            if type(item) is not type(value) or not self._replay_values_equal(item, value):
                return False
        return True

    @staticmethod
    def _restore_member_items(member: Any, recorded: Any) -> None:
        """Put back the state :meth:`_replay_member_items` recorded.

        Attributes are written in place through the member's ``__dict__``
        and its slot descriptors, so no ``__setattr__`` runs.
        """
        wanted = dict(recorded)
        kind = type(member)
        for key, item in Model._replay_member_items(member):
            place, name = key
            if key in wanted:
                if item is wanted[key]:
                    del wanted[key]
                continue
            if place == "dict":
                dict.__delitem__(raw_dict(member), name)
            else:
                dict(Model._replay_member_slots(kind))[name].__delete__(member)
        for (place, name), value in wanted.items():
            if place == "dict":
                dict.__setitem__(raw_dict(member), name, value)
            else:
                dict(Model._replay_member_slots(kind))[name].__set__(member, value)

    @staticmethod
    def _is_replay_tuple(value: Any) -> bool:
        """A tuple or a named tuple without per-instance attributes."""
        kind = type(value)
        if kind is tuple:
            return True
        return (
            isinstance(value, tuple)
            and hasattr(kind, "_fields")
            and getattr(value, "__dict__", None) is None
        )

    @staticmethod
    def _ndarray_replay_supported(value: np.ndarray) -> bool:
        dtype = value.dtype
        return not dtype.hasobject and dtype.kind in "biufcmMUS"

    @classmethod
    def _is_replay_frozen_array(cls, value: np.ndarray) -> bool:
        """A read-only array whose memory a Polars series or ``bytes`` owns.

        The array cannot be written through NumPy, so the snapshot compares
        it by value and a restore never writes it. Its memory can still be
        shared with a writable array (a series built from a NumPy array
        without a copy); that array is restored first, and a frozen array
        whose contents still differ is reported as not restored. Arrays from
        ``Series.to_numpy()`` and ``agents.numpy(...)`` are of this kind.
        """
        if type(value) is not np.ndarray or value.flags.writeable:
            return False
        owner = value.base
        while isinstance(owner, np.ndarray):
            if owner.flags.writeable:
                return False
            owner = owner.base
        if owner is None:
            return False
        owner_type = type(owner)
        if owner_type is not bytes and (
            _POLARS_SERIES_BACKING is None or owner_type is not _POLARS_SERIES_BACKING
        ):
            return False
        return cls._ndarray_replay_supported(value)

    @classmethod
    def _replay_array_root(cls, value: np.ndarray) -> np.ndarray:
        """Return the array that owns ``value``'s memory.

        A view is restored through the array that owns its memory, because
        a write through another view of the same memory changes it too.
        Raises :class:`_ReplayUnsupported` when the owner is not a plain
        numeric array that owns its data.
        """
        if type(value) is not np.ndarray:
            raise _ReplayUnsupported(f"a {type(value).__name__} array subclass")
        root = value
        while isinstance(root.base, np.ndarray):
            root = root.base
        if type(root) is not np.ndarray or root.base is not None or not root.flags.owndata:
            raise _ReplayUnsupported("a NumPy array whose memory is owned by another object")
        if not cls._ndarray_replay_supported(root):
            raise _ReplayUnsupported(f"a {root.dtype} array")
        return root

    @staticmethod
    def _replay_callable_parts(value: Any) -> Optional[Tuple[Any, ...]]:
        """The state of a NumPy ufunc or public NumPy function, or None.

        A ufunc holds an attribute dict that cannot be rebound; one made by
        ``np.frompyfunc`` also holds a Python function the snapshot cannot
        see, so a ufunc that refers to anything other than its dict and
        immutable values is not supported. A NumPy function (``np.sum``)
        holds an attribute dict and a read-only Python implementation; only
        NumPy's own, found under its name in its NumPy module, are supported.
        """
        try:
            attrs = raw_dict(value)
        except AttributeError:
            attrs = None  # a ufunc before NumPy 2 has no attribute dict
        if attrs is not None and type(attrs) is not dict:
            return None
        if type(value) is np.ufunc:
            if any(
                ref is not attrs and not Model._is_replay_leaf(ref)
                for ref in gc.get_referents(value)
            ):
                return None
            return () if attrs is None else (attrs,)
        if attrs is None:
            return None
        module, name = attrs.get("__module__"), attrs.get("__name__")
        if not isinstance(module, str) or module.split(".")[0] != "numpy":
            return None
        owner = sys.modules.get(module)
        if owner is None or vars(owner).get(name) is not value:
            return None
        try:
            implementation = value._implementation
        except AttributeError:
            return None
        return (attrs, implementation)

    @staticmethod
    def _is_replay_record(kind: type) -> bool:
        """The type of a value snapshotted field by field.

        ``SimpleNamespace``, dataclasses, and Polars data type instances
        (``pl.Float64()``, ``pl.List(pl.Int64)``) and struct fields.
        """
        if kind is types.SimpleNamespace:
            return True
        if issubclass(kind, _POLARS_RECORD_BASES):
            return True
        return any("__dataclass_fields__" in klass.__dict__ for klass in kind.__mro__)

    @staticmethod
    def _is_replay_value_record(kind: type) -> bool:
        """A record type whose instances are values: a frozen dataclass or a
        Polars data type or struct field.

        When every field holds a value, such a record is compared by its
        fields and not by identity. Its fields are still recorded and put
        back in place like any record's.
        """
        if issubclass(kind, _POLARS_RECORD_BASES):
            return True
        for klass in kind.__mro__:
            params = klass.__dict__.get("__dataclass_params__")
            if params is not None:
                return bool(getattr(params, "frozen", False))
        return False

    @staticmethod
    def _replay_instance_state(
        value: Any, cache: Optional[Dict[int, Any]] = None
    ) -> Optional[Tuple[Optional[Dict[str, Any]], Tuple[Tuple[str, Any], ...]]]:
        """The instance ``__dict__`` and slots of a plain Python object.

        A plain object is a ``SimpleNamespace`` or an instance of a class
        whose bases are all Python classes (no built-in base other than
        ``object``) with an ordinary metaclass, so its whole state is its
        ``__dict__`` and slots. Reads them through the built-in descriptors
        only, so no user code runs. None for any other object.

        An agent class's column descriptor (``ambr.agent._Column``) counts as
        plain, with its name and its default as its state: ``property`` is
        its base only for what a Python-loop sweep gives it, which may be a
        sweep that another thread runs, and is not part of the state.
        """
        kind = type(value)
        if kind is types.SimpleNamespace:
            return raw_dict(value), ()
        if kind is _Column or kind is _SweepColumn:
            return None, tuple(
                slot for slot in Model._replay_slots(_Column, cache) if slot[0] != "__doc__"
            )
        if type(kind) not in _REPLAY_PLAIN_METACLASSES:
            return None
        mro = kind.__mro__
        if mro[-1] is not object:
            return None
        for klass in mro[:-1]:
            if not Model._is_python_class(klass, cache):
                return None
        instance_dict = None
        for klass in mro:
            descriptor = klass.__dict__.get("__dict__")
            if descriptor is not None:
                if type(descriptor) is not types.GetSetDescriptorType:
                    return None
                instance_dict = descriptor.__get__(value, kind)
                if type(instance_dict) is not dict:
                    return None
                break
        return instance_dict, Model._replay_slots(kind, cache)

    # Class-dict entries that only a class implemented in C has.
    _REPLAY_C_CLASS_ENTRIES = (
        types.WrapperDescriptorType,
        types.MethodDescriptorType,
        types.ClassMethodDescriptorType,
        types.BuiltinFunctionType,
    )

    @staticmethod
    def _is_python_class(klass: type, cache: Optional[Dict[Any, Any]] = None) -> bool:
        """Whether ``klass`` was written in Python, so it adds no C-level state.

        Extension types can be heap types too, so the class dict is checked:
        C methods, C slots, and C members exist only on extension types.
        """
        key = ("python", id(klass))
        if cache is not None and key in cache:
            return cache[key]
        found = bool(klass.__flags__ & _TPFLAGS_HEAPTYPE)
        if found:
            slots = klass.__dict__.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            try:
                declared = set(slots)
            except TypeError:
                declared = set()
            for name, entry in klass.__dict__.items():
                kind = type(entry)
                if issubclass(kind, Model._REPLAY_C_CLASS_ENTRIES):
                    found = False
                elif kind is types.GetSetDescriptorType:
                    found = name in ("__dict__", "__weakref__")
                elif kind is types.MemberDescriptorType:
                    found = name in declared or any(
                        name.endswith(slot) for slot in declared if slot.startswith("__")
                    )
                if not found:
                    break
        if cache is not None:
            cache[key] = found
        return found

    @staticmethod
    def _replay_instance_items(
        value: Any, cache: Optional[Dict[int, Any]] = None
    ) -> Optional[List[Tuple[Tuple[str, str], Any]]]:
        """``((place, name), value)`` for each attribute of a plain object."""
        state = Model._replay_instance_state(value, cache)
        if state is None:
            return None
        instance_dict, slots = state
        items: List[Tuple[Tuple[str, str], Any]] = []
        if instance_dict is not None:
            for name, item in instance_dict.items():
                if type(name) is not str:
                    return None
                items.append((("dict", name), item))
        kind = type(value)
        for name, descriptor in slots:
            try:
                item = descriptor.__get__(value, kind)
            except AttributeError:
                continue
            items.append((("slot", name), item))
        return items

    @staticmethod
    def _restore_instance_items(
        obj: Any, items: List[Tuple[Tuple[str, str], Any]], cache: Dict[int, Any]
    ) -> None:
        """Put back the attributes :meth:`_replay_instance_items` returned."""
        state = Model._replay_instance_state(obj, cache)
        if state is None:
            raise ValueError("the object is no longer a plain object")
        instance_dict, slots = state
        desired = [(name, value) for (place, name), value in items if place == "dict"]
        if instance_dict is None:
            if desired:
                raise ValueError("the object lost its __dict__")
        else:
            current = list(instance_dict.items())
            if len(current) != len(desired) or any(
                key != name or value is not wanted
                for (key, value), (name, wanted) in zip(current, desired)
            ):
                dict.clear(instance_dict)
                dict.update(instance_dict, desired)
        wanted_slots = {name: value for (place, name), value in items if place == "slot"}
        kind = type(obj)
        for name, descriptor in slots:
            if name in wanted_slots:
                try:
                    present = descriptor.__get__(obj, kind) is wanted_slots[name]
                except AttributeError:
                    present = False
                if not present:
                    descriptor.__set__(obj, wanted_slots[name])
            else:
                try:
                    descriptor.__delete__(obj)
                except AttributeError:
                    pass

    @staticmethod
    def _replay_stream_kind(value: Any) -> Optional[str]:
        """The kind of a random stream whose state can be saved, or None."""
        kind = type(value)
        if kind is random.Random:
            return "random"
        if kind is np.random.RandomState:
            return "randomstate"
        if kind is np.random.Generator and type(value.bit_generator).__module__.startswith("numpy.random"):
            return "generator"
        return None

    @staticmethod
    def _replay_stream_state(obj: Any, kind: str) -> Any:
        if kind == "random":
            return obj.getstate()
        if kind == "generator":
            return copy.deepcopy(obj.bit_generator.state)
        return obj.get_state()

    def _replay_stream_same(self, kind: str, left: Any, right: Any) -> bool:
        if kind == "random":
            return left == right
        return self._replay_values_equal(left, right)

    @staticmethod
    def _replay_set_stream_state(obj: Any, kind: str, state: Any) -> None:
        if kind == "random":
            obj.setstate(state)
        elif kind == "generator":
            obj.bit_generator.state = copy.deepcopy(state)
        else:
            obj.set_state(state)

    def _capture_replay_world(
        self,
        remembered: Optional[Dict[int, Any]] = None,
        reasons: Optional[List[str]] = None,
        remembered_from: Any = None,
        frame_members: Iterable[Any] = (),
    ) -> Optional[
        Tuple[Any, Dict[int, Any], Tuple[Any, ...], Dict[Any, List[int]], Tuple[str, ...]]
    ]:
        """Snapshot the user state a swapped replay can change.

        The snapshot covers the model's public and user-owned private
        attributes and the private attributes of every tracked agent (public
        agent attributes live in the frame), with the objects they reach.
        Containers, dataclass instances, namespaces, Polars data types,
        ``functools.partial`` objects, NumPy ufuncs and
        functions, random streams, and Polars frames are recorded as the live
        objects plus their state, so a later restore can update them in place
        and keep aliases. Immutable values are kept as they are. The model,
        its agents, and its random streams are kept by identity.

        Any other object is kept by identity too. When it is a plain Python
        object, its own attributes are recorded one level deep (containers
        and records it holds are followed, other objects it refers to are
        kept by identity, except objects with no attributes, which are
        recorded as having none); otherwise its internal state is not
        recorded. These
        objects are listed in the fourth item of the result, so the
        certificate can name them. The fifth item names every attribute
        that reaches an object whose state is not recorded (logging objects
        and locks excepted); a swapped replay is not run while it is non-empty,
        because the restore could not undo the replay's changes there.

        Returns None when the state reaches a mutable container the replay
        cannot restore (a container or array subclass, a ``bytearray``, an
        array that does not own its memory, a set or dict key that is not an
        immutable value) or a module, and appends the cause, naming the
        attribute, to ``reasons``. ``remembered`` holds the objects of an
        earlier snapshot ``remembered_from``, which are captured even when
        no attribute reaches them any more.

        Enum members are compared by identity, but a step can set attributes
        on one. Every member the state reaches, also inside an immutable
        value, a dict key, a set, or an Object column of a Polars frame, and
        every member in ``frame_members`` (found in the agent frame's Object
        columns by the caller), gets a ``"member"`` node recording its value,
        attributes, and slots, so a restore puts them back and a comparison
        sees them.
        """
        from .sequences import _SubView as view_types

        nodes: Dict[int, Any] = {}
        anchors = self._replay_anchors()
        # Locals, not attribute lookups: this runs for every private value of
        # every agent.
        scalar_types = Model._REPLAY_SCALAR_TYPES
        dict_types = Model._REPLAY_DICT_TYPES
        is_leaf = Model._is_replay_leaf
        is_code = Model._is_replay_code
        is_value = Model._is_replay_value
        slots_cache: Dict[int, Any] = {}
        # (on the model, attribute, type name, mode) -> [count, first owner].
        identity_notes: Dict[Tuple[bool, str, str, str], List[int]] = {}
        # Objects whose state a restore cannot put back, naming the attribute
        # that reaches each; a swapped replay is not run while there are any.
        inexact: List[str] = []
        current: List[Any] = [None]

        def note(value: Any, mode: str) -> None:
            key = current[0]
            if key is None:
                return
            index, _place, name = key
            entry = identity_notes.setdefault(
                (index < 0, name, type(value).__name__, mode), [0, index]
            )
            entry[0] += 1

        def external(value: Any) -> Tuple[str, Any]:
            """Keep ``value`` by identity and record that its state is not restored."""
            if len(inexact) < 8 and not isinstance(value, _REPLAY_STATELESS_TYPES):
                key = current[0]
                where = label(key) if key is not None else "model or agent state"
                inexact.append(
                    f"{where} reaches a {type(value).__name__} object whose state "
                    f"the replay cannot restore"
                )
            return ("external", value)

        def capture_child(child: Any) -> Tuple[str, Any]:
            """Capture an attribute of an object kept by identity."""
            mark = len(nodes)
            try:
                return capture(child, True)
            except (_ReplayUnsupported, RecursionError):
                if len(nodes) > mark:
                    for oid in list(nodes)[mark:]:
                        del nodes[oid]
                return external(child)

        def register_members(value: Any) -> None:
            """Record the enum members in an immutable value (see above)."""
            kind = type(value)
            if kind in scalar_types:
                return
            if isinstance(kind, enum.EnumMeta):
                oid = id(value)
                if oid in nodes:
                    return
                if not Model._is_replay_enum_leaf(value):
                    # Reached through another member's attribute: its
                    # mutable state cannot be put back.
                    external(value)
                    return
                items = Model._replay_member_items(value)
                nodes[oid] = ("member", value, items)
                for _name, item in items:
                    register_members(item)
            elif kind is tuple or kind is frozenset:
                for item in value:
                    register_members(item)
            elif kind is slice:
                register_members(value.start)
                register_members(value.stop)
                register_members(value.step)
            elif kind in _REPLAY_GETTER_TYPES:
                for item in kind.__reduce__(value)[1]:
                    register_members(item)

        def capture(value: Any, opaque: bool = False) -> Tuple[str, Any]:
            kind = type(value)
            if kind in scalar_types:
                return ("leaf", value)
            oid = id(value)
            if oid in nodes:
                # An enum member is a leaf; its node records its attributes.
                return ("leaf", value) if nodes[oid][0] == "member" else ("node", oid)
            if oid in anchors:
                return ("anchor", value)
            # Containers are matched by exact type: a subclass can hold state
            # outside its items or override the methods a restore would call.
            if kind is list or kind is deque:
                nodes[oid] = ("list", value, ())
                nodes[oid] = ("list", value, tuple([
                    ("leaf", item) if type(item) in scalar_types else capture(item, opaque)
                    for item in value
                ]))
            elif kind in dict_types:
                if kind is AttrDict or kind is Counter or kind is OrderedDict:
                    if raw_dict(value):
                        raise _ReplayUnsupported(f"a {kind.__name__} with instance attributes")
                nodes[oid] = ("dict", value, ((), None))
                pairs = []
                for key, item in value.items():
                    if not is_leaf(key):
                        raise _ReplayUnsupported("a dict key that is not an immutable value")
                    if type(key) not in scalar_types:
                        register_members(key)
                    pairs.append((key, capture(item, opaque)))
                factory = None
                if kind is defaultdict:
                    try:
                        factory = capture(value.default_factory, opaque)
                    except _ReplayUnsupported as exc:
                        raise _ReplayUnsupported(
                            f"a defaultdict whose default_factory is {exc}"
                        ) from None
                nodes[oid] = ("dict", value, (tuple(pairs), factory))
            elif kind is set:
                if not all(is_leaf(item) for item in value):
                    raise _ReplayUnsupported("a set with an item that is not an immutable value")
                nodes[oid] = ("set", value, frozenset(value))
                for item in value:
                    register_members(item)
            elif is_leaf(value) or is_value(value):
                register_members(value)
                return ("leaf", value)
            elif is_code(value):
                return ("leaf", value)
            elif Model._is_replay_tuple(value):
                nodes[oid] = ("tuple", value, ())
                nodes[oid] = ("tuple", value, tuple(capture(item, opaque) for item in value))
            elif isinstance(value, np.ndarray):
                if Model._is_replay_frozen_array(value):
                    # Read-only memory owned by a Polars series or a bytes
                    # object cannot change, so the array is a value: its
                    # contents are compared, and a restore only rebinds it.
                    nodes[oid] = ("ndarray", value, self._array_snapshot(value))
                    return ("node", oid)
                root = self._replay_array_root(value)
                if root is value:
                    nodes[oid] = ("ndarray", value, self._array_snapshot(value))
                else:
                    nodes[oid] = ("view", value, (
                        capture(root, opaque), value.flags.writeable, value.shape, value.strides
                    ))
            elif kind is types.FunctionType:
                # A function's own state: code, defaults, attributes, closure
                # cells, and names. The module globals it reaches are not
                # part of the snapshot.
                nodes[oid] = ("function", value, ())
                nodes[oid] = ("function", value, tuple(
                    capture(getattr(value, name), opaque)
                    for name in self._REPLAY_FUNCTION_FIELDS
                ))
            elif kind is types.CellType:
                nodes[oid] = ("cell", value, None)
                try:
                    contents = value.cell_contents
                except ValueError:
                    nodes[oid] = ("cell", value, None)
                else:
                    nodes[oid] = ("cell", value, capture(contents, opaque))
            elif kind is types.MethodType or kind is types.BuiltinMethodType:
                owner = value.__self__
                func = value.__func__ if kind is types.MethodType else ("leaf", value.__name__)
                nodes[oid] = ("method", value, ())
                nodes[oid] = ("method", value, (
                    capture(owner, opaque),
                    capture(func, opaque) if kind is types.MethodType else func,
                ))
            elif kind is staticmethod or kind is classmethod:
                nodes[oid] = ("wrapper", value, ())
                nodes[oid] = ("wrapper", value, (
                    capture(value.__func__, opaque),
                    capture(raw_dict(value), opaque),
                ))
            elif kind is property:
                nodes[oid] = ("wrapper", value, ())
                nodes[oid] = ("wrapper", value, (
                    capture(value.fget, opaque),
                    capture(value.fset, opaque),
                    capture(value.fdel, opaque),
                ))
            elif kind is functools.partial:
                # A partial's whole state: its function, arguments, keywords
                # dict, and attribute dict (None until one is made). They
                # are read through the C type, so no user code runs, and a
                # restore puts them back with partial.__setstate__.
                fn, args, keywords, attrs = functools.partial.__reduce__(value)[2]
                nodes[oid] = ("partial", value, ())
                nodes[oid] = ("partial", value, (
                    capture(fn, opaque),
                    capture(args, opaque),
                    capture(keywords, opaque),
                    capture(attrs, opaque),
                ))
            elif kind is np.ufunc or kind is _NUMPY_FUNCTION_TYPE:
                # NumPy's ufuncs and public functions: an attribute dict that
                # cannot be rebound and, for a function, the read-only Python
                # function that implements it.
                parts = Model._replay_callable_parts(value)
                if parts is None:
                    if not opaque:
                        note(value, "identity")
                    return external(value)
                nodes[oid] = ("callable", value, ())
                nodes[oid] = ("callable", value, tuple(capture(part, opaque) for part in parts))
            elif isinstance(value, type):
                # A class's own state: its namespace less the column
                # bookkeeping of an agent class (_column_bookkeeping), bases,
                # and names. Only plain classes: a metaclass can keep state
                # elsewhere or intercept the restore, so such a class is kept
                # by identity.
                if type(value) is not type:
                    if not opaque:
                        note(value, "identity")
                    return external(value)
                nodes[oid] = ("class", value, ((), ("leaf", ()), "", "", ()))
                items, columns = _replay_class_items(value)
                namespace = tuple((name, capture(item, opaque)) for name, item in items)
                nodes[oid] = ("class", value, (
                    namespace, capture(value.__bases__, opaque), value.__name__,
                    value.__qualname__, columns,
                ))
            elif isinstance(value, types.ModuleType):
                raise _ReplayUnsupported("a module")
            elif issubclass(kind, Model._REPLAY_UNSUPPORTED_CONTAINERS):
                raise _ReplayUnsupported(f"a {kind.__name__} object")
            else:
                stream = Model._replay_stream_kind(value)
                if stream is not None:
                    nodes[oid] = ("stream", value, (stream, Model._replay_stream_state(value, stream)))
                elif kind is pl.DataFrame or kind is pl.Series:
                    found: Dict[int, Any] = {}
                    if Model._replay_mutable_object_cell(value, found) is not None:
                        # A clone shares the objects in Object columns, so a
                        # restore could not undo changes made inside them.
                        if not opaque:
                            note(value, "identity")
                        return external(value)
                    nodes[oid] = ("frame", value, value.clone())
                    for member in found.values():
                        register_members(member)
                else:
                    items = (
                        None if issubclass(kind, _REPLAY_OPAQUE_TYPES)
                        else Model._replay_instance_items(value, slots_cache)
                    )
                    if items is None:
                        if not opaque:
                            note(value, "identity")
                        return external(value)
                    if Model._is_replay_record(kind):
                        # Dataclasses, namespaces, and Polars data types are
                        # values: their fields are
                        # snapshotted like the fields of any container, also
                        # below a plain object, where objects other than
                        # containers and records stay kept by identity.
                        nodes[oid] = ("object", value, ((), False))
                        fields = tuple((key, capture(item, opaque)) for key, item in items)
                        # An immutable record whose fields are all values is
                        # itself a value: compared by its fields, not by
                        # identity, so an equal new one is not a change.
                        value_record = Model._is_replay_value_record(kind) and all(
                            ref[0] == "leaf" or (ref[0] == "node" and nodes[ref[1]][0] == "value")
                            for _key, ref in fields
                        )
                        nodes[oid] = ("value" if value_record else "object", value, (fields, False))
                    elif opaque:
                        # Below a plain object, an object is kept by identity
                        # and its attributes are not recorded; one with no
                        # attributes is recorded as having none.
                        if items:
                            return external(value)
                        nodes[oid] = ("object", value, ((), True))
                    else:
                        note(value, "attributes")
                        nodes[oid] = ("object", value, ((), True))
                        # A view of agents names its agent class, which is
                        # kept by identity, as the agents are.
                        typed = ("dict", "agent_type") if isinstance(value, view_types) else None
                        nodes[oid] = ("object", value, (
                            tuple(
                                (key, ("anchor", item) if key == typed and isinstance(item, type)
                                 else capture_child(item))
                                for key, item in items
                            ), True
                        ))
            return ("node", oid)

        bindings: List[Tuple[Tuple[int, str, str], Tuple[str, Any]]] = []
        owners = tuple(self._agent_objects())

        def label(key: Tuple[int, str, str]) -> str:
            index, _place, name = key
            if index < 0:
                return f"model attribute {name!r}"
            return f"agent {self._replay_owner_id(owners, index)!r} attribute {name!r}"

        def bind(key: Tuple[int, str, str], value: Any) -> None:
            if type(value) in scalar_types:
                bindings.append((key, ("leaf", value)))
                return
            current[0] = key
            try:
                bindings.append((key, capture(value)))
            except _ReplayUnsupported as exc:
                raise _ReplayUnsupported(f"{label(key)} holds {exc}") from None
            except RecursionError:
                raise _ReplayUnsupported(
                    f"{label(key)} is nested too deeply to snapshot"
                ) from None
            except Exception as exc:
                raise _ReplayUnsupported(
                    f"{label(key)} could not be snapshotted ({type(exc).__name__})"
                ) from None

        try:
            for index, owner in enumerate((self, *owners), start=-1):
                attrs = raw_dict(owner)
                owned = self._is_replay_model_attr if index < 0 else Model._is_replay_agent_attr
                for name, value in list(attrs.items()):
                    if owned(name):
                        bind((index, "dict", name), value)
                for name, descriptor in Model._replay_slots(type(owner), slots_cache):
                    if owned(name):
                        try:
                            value = descriptor.__get__(owner, type(owner))
                        except AttributeError:
                            continue
                        bind((index, "slot", name), value)
            current[0] = None
            for member in frame_members:
                register_members(member)
            if remembered:
                for oid, obj in remembered.items():
                    if oid not in nodes:
                        try:
                            capture(obj)
                        except (_ReplayUnsupported, RecursionError) as exc:
                            where = (
                                self._replay_node_label(remembered_from, oid)
                                if remembered_from is not None else None
                            )
                            raise _ReplayUnsupported(
                                f"{where or 'model or agent state'} held an object at "
                                f"step entry that now holds {exc or 'state nested too deeply'}"
                            ) from None
            return (
                tuple(sorted(bindings, key=lambda item: item[0])), nodes, owners, identity_notes,
                tuple(inexact),
            )
        except _ReplayUnsupported as exc:
            if reasons is not None:
                reasons.append(f"{exc}, which the replay snapshot cannot represent")
            return None
        except RecursionError:
            if reasons is not None:
                reasons.append("model or agent state is nested too deeply to snapshot")
            return None
        except Exception as exc:
            if reasons is not None:
                reasons.append(f"model or agent state could not be snapshotted ({type(exc).__name__})")
            return None

    @staticmethod
    def _replay_world_objects(world: Any) -> Dict[int, Any]:
        if world is None:
            return {}
        return {oid: node[1] for oid, node in world[1].items()}

    @staticmethod
    def _replay_resolve(ref: Tuple[str, Any], nodes: Dict[int, Any]) -> Any:
        kind, payload = ref
        if kind in ("leaf", "anchor", "external"):
            return payload
        return nodes[payload][1]

    def _restore_replay_world(self, world: Any, failures: Optional[List[str]] = None) -> bool:
        """Rebind attributes and update supported objects in place.

        In-place updates keep aliases, including objects stored in tuples.
        Objects kept by identity are rebound, not restored, except for the
        own attributes of a plain object. On failure, the first attribute
        that could not be restored is appended to ``failures``.
        """
        if world is None:
            return False
        bindings, nodes, owners = world[0], world[1], world[2]

        def fail(oid: Optional[int]) -> None:
            if failures is not None and not failures:
                found = self._replay_node_label(world, oid) if oid is not None else None
                failures.append(found or "model or agent attribute bindings")

        resolved: Dict[int, Any] = {}
        try:
            for oid, node in nodes.items():
                kind, _obj, payload = node
                if kind == "list":
                    resolved[oid] = [
                        self._replay_resolve(ref, nodes) for ref in payload
                    ]
                elif kind == "dict":
                    pairs, factory = payload
                    resolved[oid] = (
                        [(key, self._replay_resolve(ref, nodes)) for key, ref in pairs],
                        None if factory is None else self._replay_resolve(factory, nodes),
                    )
                elif kind == "function":
                    resolved[oid] = [self._replay_resolve(ref, nodes) for ref in payload]
                elif kind == "cell" and payload is not None:
                    resolved[oid] = self._replay_resolve(payload, nodes)
                elif kind == "class":
                    namespace, bases = payload[0], payload[1]
                    resolved[oid] = (
                        {name: self._replay_resolve(ref, nodes) for name, ref in namespace},
                        self._replay_resolve(bases, nodes),
                    )
                elif kind == "object" or kind == "value":
                    resolved[oid] = [
                        (key, self._replay_resolve(ref, nodes)) for key, ref in payload[0]
                    ]
                elif kind == "partial":
                    resolved[oid] = tuple(self._replay_resolve(ref, nodes) for ref in payload)
        except Exception:
            fail(None)
            return False

        ok = True
        slots_cache: Dict[int, Any] = {}
        # Views go last: their contents come back with the owning array, and
        # a view's write flag can only be set once its owner is writable.
        # Arrays whose memory a Polars series owns go last too: they are only
        # checked, and a writable array that shares their memory is restored
        # before them.
        ordered = sorted(nodes.items(), key=lambda item: item[1][0] == "view" or (
            item[1][0] == "ndarray" and Model._is_replay_frozen_array(item[1][1])
        ))
        for oid, node in ordered:
            kind, obj, payload = node
            try:
                # Every container here has an exact built-in type, so these
                # calls run no user code.
                if kind == "list":
                    obj.clear()
                    obj.extend(resolved[oid])
                elif kind == "dict":
                    items, factory = resolved[oid]
                    if type(obj) is OrderedDict:
                        obj.clear()
                        obj.update(items)
                    else:
                        # Counter.update would add counts instead of replacing them.
                        dict.clear(obj)
                        dict.update(obj, items)
                    if payload[1] is not None:
                        obj.default_factory = factory
                elif kind == "set":
                    obj.clear()
                    obj.update(payload)
                elif kind == "ndarray":
                    if Model._is_replay_frozen_array(obj):
                        if not self._replay_values_equal(obj, payload):
                            ok = False
                            fail(oid)
                    elif not self._restore_array_in_place(obj, payload):
                        ok = False
                        fail(oid)
                elif kind == "view":
                    _root, writeable, shape, strides = payload
                    if obj.shape != shape:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", DeprecationWarning)
                            obj.shape = shape
                    if obj.strides != strides:
                        raise ValueError("a view's strides cannot be restored")
                    if obj.flags.writeable != writeable:
                        obj.setflags(write=writeable)
                elif kind == "function":
                    for name, value in zip(self._REPLAY_FUNCTION_FIELDS, resolved[oid]):
                        if name != "__closure__" and getattr(obj, name) is not value:
                            setattr(obj, name, value)
                elif kind == "cell":
                    if payload is not None:
                        obj.cell_contents = resolved[oid]
                    else:
                        try:
                            del obj.cell_contents
                        except ValueError:
                            pass
                elif kind == "class":
                    namespace, bases = resolved[oid]
                    name, qualname, columns = payload[2], payload[3], payload[4]
                    _restore_class_namespace(obj, namespace, columns)
                    if obj.__bases__ != bases:
                        obj.__bases__ = bases
                    if obj.__name__ != name:
                        obj.__name__ = name
                    if obj.__qualname__ != qualname:
                        obj.__qualname__ = qualname
                elif kind == "object" or kind == "value":
                    self._restore_instance_items(obj, resolved[oid], slots_cache)
                elif kind == "stream":
                    stream, state = payload
                    if not self._replay_stream_same(
                        stream, self._replay_stream_state(obj, stream), state
                    ):
                        self._replay_set_stream_state(obj, stream, state)
                elif kind == "frame":
                    if not _replay_frames_same(obj, payload):
                        inner = "_df" if type(obj) is pl.DataFrame else "_s"
                        object.__setattr__(obj, inner, getattr(payload.clone(), inner))
                elif kind == "partial":
                    state = resolved[oid]
                    current = functools.partial.__reduce__(obj)[2]
                    if any(a is not b for a, b in zip(current, state)):
                        functools.partial.__setstate__(obj, state)
                elif kind == "member":
                    self._restore_member_items(obj, payload)
                elif kind not in ("tuple", "method", "wrapper", "callable"):
                    ok = False
                    fail(oid)
            except Exception:
                ok = False
                fail(oid)
        note_instance_change()
        try:
            desired = {
                key: self._replay_resolve(ref, nodes) for key, ref in bindings
            }
            targets = (self, *owners)
            for index, owner in enumerate(targets, start=-1):
                live = raw_dict(owner)
                owned = self._is_replay_model_attr if index < 0 else self._is_replay_agent_attr
                for name in [
                    name for name in live
                    if owned(name) and (index, "dict", name) not in desired
                ]:
                    del live[name]
                for name, descriptor in self._replay_slots(type(owner), slots_cache):
                    if owned(name) and (index, "slot", name) not in desired:
                        try:
                            descriptor.__delete__(owner)
                        except AttributeError:
                            pass
            for (index, where, name), value in desired.items():
                owner = targets[index + 1]
                if where == "slot":
                    dict(self._replay_slots(type(owner), slots_cache))[name].__set__(owner, value)
                else:
                    raw_dict(owner)[name] = value
        except Exception:
            fail(None)
            return False
        return ok

    @staticmethod
    def _array_snapshot(value: np.ndarray) -> np.ndarray:
        """Copy ``value`` with its write flag for :meth:`_restore_array_in_place`."""
        saved = value.copy()
        saved.setflags(write=value.flags.writeable)
        return saved

    def _restore_array_in_place(self, obj: Any, saved: Any) -> bool:
        """Write ``saved`` back into ``obj``. False when the dtype changed."""
        if (
            not isinstance(obj, np.ndarray)
            or not isinstance(saved, np.ndarray)
            or obj.dtype != saved.dtype
        ):
            return False
        if not self._replay_values_equal(obj, saved):
            if not obj.flags.writeable:
                obj.setflags(write=True)
            if obj.shape != saved.shape:
                obj.resize(saved.shape, refcheck=False)
            obj[...] = saved
        if obj.flags.writeable != saved.flags.writeable:
            obj.setflags(write=saved.flags.writeable)
        return True

    def _replay_values_equal(self, left: Any, right: Any) -> bool:
        """Compare leaves and containers without using an array's truth value.

        Values of different types differ, so ``1 -> True`` is a change. A
        NaN equals a NaN (also in each part of a complex number), NaT equals
        NaT, and ``-0.0`` differs from ``0.0``, so an untouched value is
        never a change. Enum members and classes compare by identity, and the
        immutable standard-library values by an exact key, so no user
        ``__eq__`` runs. Slices compare by their parts, NumPy data types with
        NumPy's ``==``, and ``itemgetter`` and ``attrgetter`` objects by their
        arguments. CuPy arrays compare by value on the host, and a CuPy array
        differs from any value that is not one.
        """
        if _is_cupy_array(left) or _is_cupy_array(right):
            if not (_is_cupy_array(left) and _is_cupy_array(right)):
                return False
            return _replay_arrays_same(to_host(left), to_host(right))
        if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
            if not isinstance(left, np.ndarray) or not isinstance(right, np.ndarray):
                return False
            return _replay_arrays_same(left, right)
        if isinstance(left, dict) or isinstance(right, dict):
            if not isinstance(left, dict) or not isinstance(right, dict):
                return False
            if set(left) != set(right):
                return False
            return all(
                self._replay_values_equal(left[key], right[key]) for key in left
            )
        if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
            if type(left) is not type(right) or len(left) != len(right):
                return False
            return all(
                self._replay_values_equal(item, other)
                for item, other in zip(left, right)
            )
        kind = type(left)
        if kind is not type(right):
            return False
        if kind in _REPLAY_EXACT_EQUAL:
            return left == right
        if kind is float:
            return _replay_float_same(left, right)
        if kind is complex:
            return (
                _replay_float_same(left.real, right.real)
                and _replay_float_same(left.imag, right.imag)
            )
        if self._is_numpy_scalar(left):
            return _replay_numpy_scalar_same(left, right)
        value_key = _REPLAY_VALUE_KEYS.get(kind)
        if value_key is not None:
            return value_key(left) == value_key(right)
        if isinstance(kind, enum.EnumMeta):
            return left is right
        if kind is frozenset:
            return len(left) == len(right) and _replay_typed_set(left) == _replay_typed_set(right)
        if kind is slice:
            return self._replay_values_equal(
                (left.start, left.stop, left.step), (right.start, right.stop, right.step)
            )
        if isinstance(left, np.dtype):
            return bool(left == right)
        if kind in _REPLAY_GETTER_TYPES:
            return self._replay_values_equal(
                kind.__reduce__(left)[1], kind.__reduce__(right)[1]
            )
        if isinstance(left, type):
            return left is right
        compared = left == right
        if isinstance(compared, np.ndarray):
            return bool(np.array_equal(left, right, equal_nan=True))
        return bool(compared)

    def _replay_compare(
        self,
        original_post: pl.DataFrame,
        post_world: Any,
        entry_world: Any,
        recorded: Any,
        frame_members: Iterable[Any] = (),
    ) -> Tuple[Optional[bool], Optional[str]]:
        try:
            frame_differs = not bool(original_post.equals(self._agents_frame()))
        except Exception as exc:
            return None, _replay_failure_reason(exc)
        reasons: List[str] = []
        replay_world = self._capture_replay_world(
            self._replay_world_objects(entry_world), reasons, entry_world, frame_members
        )
        if replay_world is None:
            return None, "replay state could not be captured" + (
                f" ({reasons[0]})" if reasons else ""
            )
        differs: List[str] = []
        try:
            same_world = self._replay_worlds_equal(post_world, replay_world, differs)
        except _ReplayAliasMismatch as exc:
            where = str(exc)
            return None, "alias relationships are not one-to-one" + (
                f" ({where})" if where else ""
            )
        if same_world is None:
            return None, "replay state could not be compared" + (
                f" ({differs[0]})" if differs else ""
            )
        if frame_differs or not same_world:
            return True, None
        if recorded is None:
            return None, "recorded step values could not be captured"
        try:
            return not self._replay_values_equal(recorded, self._current_step_data), None
        except Exception as exc:
            return None, _replay_failure_reason(exc)

    def _replay_refs_equal(
        self,
        left: Tuple[str, Any],
        left_nodes: Dict[int, Any],
        right: Tuple[str, Any],
        right_nodes: Dict[int, Any],
        forward: Dict[int, int],
        inverse: Dict[int, int],
    ) -> bool:
        if left[0] in ("anchor", "external") or right[0] in ("anchor", "external"):
            return left[0] == right[0] and left[1] is right[1]
        if left[0] == "leaf" and right[0] == "leaf":
            left_value, right_value = left[1], right[1]
            kind = type(left_value)
            if kind is type(right_value) and kind in _REPLAY_EXACT_EQUAL:
                return left_value == right_value
            return self._replay_values_equal(left_value, right_value)
        if left[0] != "node" or right[0] != "node":
            return False
        left_id = left[1]
        right_id = right[1]
        if left_nodes[left_id][0] == "value" and right_nodes[right_id][0] == "value":
            return self._replay_value_nodes_equal(
                left_nodes[left_id], left_nodes, right_nodes[right_id], right_nodes
            )
        previous = forward.get(left_id)
        if previous is not None:
            if previous != right_id:
                raise _ReplayAliasMismatch()
            return True
        if right_id in inverse:
            raise _ReplayAliasMismatch()
        forward[left_id] = right_id
        inverse[right_id] = left_id
        left_node = left_nodes[left_id]
        right_node = right_nodes[right_id]
        if left_node[0] != right_node[0] or type(left_node[1]) is not type(right_node[1]):
            return False
        kind = left_node[0]
        if kind == "ndarray":
            left_array, right_array = left_node[2], right_node[2]
            return (left_array.flags.writeable == right_array.flags.writeable
                    and self._replay_values_equal(left_array, right_array))
        if kind == "set":
            return _replay_typed_set(left_node[2]) == _replay_typed_set(right_node[2])
        if kind == "view":
            return left_node[2][1:] == right_node[2][1:] and self._replay_refs_equal(
                left_node[2][0], left_nodes, right_node[2][0], right_nodes, forward, inverse
            )
        if kind == "cell":
            if left_node[2] is None or right_node[2] is None:
                return left_node[2] is None and right_node[2] is None
            return self._replay_refs_equal(
                left_node[2], left_nodes, right_node[2], right_nodes, forward, inverse
            )
        if kind == "class":
            (left_space, left_bases, *left_names, left_columns) = left_node[2]
            (right_space, right_bases, *right_names, right_columns) = right_node[2]
            # The column descriptors that the earlier state held are still
            # there; another thread or a first write may have added more.
            return (
                left_names == right_names
                and _columns_kept(left_columns, dict(right_columns))
                and [name for name, _ in left_space] == [name for name, _ in right_space]
                and self._replay_refs_equal(
                    left_bases, left_nodes, right_bases, right_nodes, forward, inverse
                )
                and all(
                    self._replay_refs_equal(ref, left_nodes, other, right_nodes, forward, inverse)
                    for (_, ref), (_, other) in zip(left_space, right_space)
                )
            )
        if kind == "object":
            (left_items, left_kept), (right_items, right_kept) = left_node[2], right_node[2]
            return (
                left_kept == right_kept
                and [key for key, _ in left_items] == [key for key, _ in right_items]
                and all(
                    self._replay_refs_equal(ref, left_nodes, other, right_nodes, forward, inverse)
                    for (_, ref), (_, other) in zip(left_items, right_items)
                )
            )
        if kind == "stream":
            (left_kind, left_state), (right_kind, right_state) = left_node[2], right_node[2]
            return left_kind == right_kind and self._replay_stream_same(
                left_kind, left_state, right_state
            )
        if kind == "frame":
            return _replay_frames_same(left_node[2], right_node[2])
        if kind == "member":
            return self._replay_member_same(left_node[2], right_node[2])
        if kind == "callable" and left_node[1] is not right_node[1]:
            # A NumPy ufunc or function is one object; another one differs.
            return False
        if kind in ("list", "tuple", "method", "function", "wrapper", "partial", "callable"):
            left_children = left_node[2]
            right_children = right_node[2]
            if len(left_children) != len(right_children):
                return False
            return all(
                self._replay_refs_equal(
                    item, left_nodes, other, right_nodes, forward, inverse
                )
                for item, other in zip(left_children, right_children)
            )
        if kind == "dict":
            (left_pairs, left_factory), (right_pairs, right_factory) = left_node[2], right_node[2]
            if (left_factory is None) != (right_factory is None):
                return False
            if left_factory is not None and not self._replay_refs_equal(
                left_factory, left_nodes, right_factory, right_nodes, forward, inverse
            ):
                return False
            return len(left_pairs) == len(right_pairs) and all(
                self._replay_values_equal(key, other_key)
                and self._replay_refs_equal(ref, left_nodes, other_ref, right_nodes, forward, inverse)
                for (key, ref), (other_key, other_ref) in zip(left_pairs, right_pairs)
            )
        return False

    def _replay_value_nodes_equal(
        self,
        left_node: Tuple[str, Any, Any],
        left_nodes: Dict[int, Any],
        right_node: Tuple[str, Any, Any],
        right_nodes: Dict[int, Any],
    ) -> bool:
        """Compare two value records field by field, ignoring identity.

        Their fields are leaves or other value records, so no mutable object
        is reached and no alias relationship is lost.
        """
        if type(left_node[1]) is not type(right_node[1]):
            return False
        left_items, right_items = left_node[2][0], right_node[2][0]
        if [key for key, _ in left_items] != [key for key, _ in right_items]:
            return False
        for (_key, left_ref), (_other, right_ref) in zip(left_items, right_items):
            if left_ref[0] == "leaf" and right_ref[0] == "leaf":
                if not self._replay_values_equal(left_ref[1], right_ref[1]):
                    return False
            elif left_ref[0] == "node" and right_ref[0] == "node":
                left_child = left_nodes[left_ref[1]]
                right_child = right_nodes[right_ref[1]]
                if left_child[0] != "value" or right_child[0] != "value":
                    return False
                if not self._replay_value_nodes_equal(
                    left_child, left_nodes, right_child, right_nodes
                ):
                    return False
            else:
                return False
        return True

    def _replay_worlds_equal(
        self, left: Any, right: Any, differs: Optional[List[str]] = None
    ) -> Optional[bool]:
        """Compare two snapshots. None when they cannot be compared.

        ``differs`` receives the attribute where they first differ. An alias
        mismatch raises :class:`_ReplayAliasMismatch` naming the attribute.
        """
        try:
            if len(left[2]) != len(right[2]) or any(
                a is not b for a, b in zip(left[2], right[2])
            ):
                return None
            left_bindings = dict(left[0])
            right_bindings = dict(right[0])
            if set(left_bindings) != set(right_bindings):
                if differs is not None:
                    key = min(set(left_bindings) ^ set(right_bindings))
                    differs.append(self._replay_binding_label(left, key))
                return False
            forward: Dict[int, int] = {}
            inverse: Dict[int, int] = {}
            for name in left_bindings:
                try:
                    same = self._replay_refs_equal(
                        left_bindings[name],
                        left[1],
                        right_bindings[name],
                        right[1],
                        forward,
                        inverse,
                    )
                except _ReplayAliasMismatch:
                    raise _ReplayAliasMismatch(self._replay_binding_label(left, name)) from None
                if not same:
                    if differs is not None:
                        differs.append(self._replay_binding_label(left, name))
                    return False
            shared = set(left[1]) & set(right[1])
            for oid in shared:
                try:
                    same = self._replay_refs_equal(
                        ("node", oid),
                        left[1],
                        ("node", oid),
                        right[1],
                        forward,
                        inverse,
                    )
                except _ReplayAliasMismatch:
                    raise _ReplayAliasMismatch(
                        self._replay_node_label(left, oid) or ""
                    ) from None
                if not same:
                    if differs is not None:
                        differs.append(
                            self._replay_node_label(left, oid)
                            or "an object the state held at step entry"
                        )
                    return False
            return True
        except _ReplayAliasMismatch:
            raise
        except Exception:
            return None

    def _agent_objects(self) -> List[Any]:
        return list(getattr(self.agents, "_agent_objects", ()) or ())

    def _snapshot_agent_attrs(
        self,
    ) -> List[Tuple[Any, Dict[str, Any], List[Tuple[Any, Any]]]]:
        """Save every instance attribute of every tracked agent.

        Public values are deep-copied. Private values and the framework's
        bindings keep the forward objects, so a replay that adds, rebinds, or
        deletes a private attribute leaves no trace in the forward run.
        Private lists, dicts, sets, and numeric arrays also keep a copy of
        their top-level contents, which the restore writes back in place.
        """
        settle_bindings()
        saved: List[Tuple[Any, Dict[str, Any], List[Tuple[Any, Any]]]] = []
        for agent in self._agent_objects():
            attrs: Dict[str, Any] = {}
            contents: List[Tuple[Any, Any]] = []
            for key, value in raw_dict(agent).items():
                if key == "_ambr_container_cells":
                    attrs[key] = value.copy()
                    continue
                if key in ("model", "id", "p"):
                    attrs[key] = value
                    continue
                if key.startswith("_"):
                    attrs[key] = value
                    self._keep_private_contents(value, contents)
                    continue
                try:
                    attrs[key] = copy.deepcopy(value)
                except Exception:
                    attrs[key] = value
            saved.append((agent, attrs, contents))
        return saved

    def _restore_agent_attrs(
        self, saved: List[Tuple[Any, Dict[str, Any], List[Tuple[Any, Any]]]]
    ) -> bool:
        """Put back what :meth:`_snapshot_agent_attrs` saved.

        Returns False when a private array could not be written back.
        """
        ok = True
        note_instance_change()
        for agent, attrs, contents in saved:
            live = raw_dict(agent)
            live.clear()
            live.update(attrs)
            ok = self._write_back_contents(contents) and ok
        return ok

    def _keep_private_contents(self, value: Any, contents: List[Tuple[Any, Any]]) -> None:
        """Copy the top-level contents of a container that can be restored in place."""
        if type(value) in (list, dict, set):
            contents.append((value, value.copy()))
        elif isinstance(value, np.ndarray) and self._ndarray_replay_supported(value):
            contents.append((value, self._array_snapshot(value)))

    def _write_back_contents(self, contents: List[Tuple[Any, Any]]) -> bool:
        """Write saved top-level contents back into the same objects."""
        ok = True
        for obj, items in contents:
            try:
                if isinstance(obj, np.ndarray):
                    ok = self._restore_array_in_place(obj, items) and ok
                elif isinstance(obj, list):
                    obj[:] = items
                else:
                    obj.clear()
                    obj.update(items)
            except Exception:
                ok = False
        return ok

    def _refresh_agent_cache(self, df: pl.DataFrame) -> None:
        """Load already-present agent attributes from ``df`` without queueing."""
        if "id" not in df.columns:
            return
        rows = {agent_id: index for index, agent_id in enumerate(df["id"].to_list())}
        note_instance_change()
        for agent in self._agent_objects():
            row = rows.get(agent.id)
            if row is None:
                continue
            attrs = raw_dict(agent)
            attrs.pop("_ambr_container_cells", None)
            for key in list(attrs):
                if key in ("model", "id", "p") or str(key).startswith("_"):
                    continue
                if key not in df.columns:
                    continue
                value = df[key][row]
                if isinstance(value, pl.Series):
                    value = value.to_list()
                object.__setattr__(agent, key, value)

    def _underlying_generator(self, obj: Any) -> Any:
        """Return a NumPy/CuPy Generator hidden behind a thin wrapper, if any."""
        if obj is None:
            return None
        if hasattr(obj, "bit_generator"):
            return obj
        inner = getattr(obj, "_rng", None)
        if inner is not None and hasattr(inner, "bit_generator"):
            return inner
        return None

    def _capture_rng_state(self) -> Optional[_RngSnapshot]:
        """Snapshot every random stream the step can draw from.

        The snapshot keeps the stream objects and the bindings that point at
        them, so a later step can put those objects back before restoring
        state. The legacy ``nprandom`` adapter is one of those bindings, along
        with its inner generator. Returns None when a stream has no
        restorable state. The snapshot does not advance any generator.
        """
        try:
            streams: Dict[int, Tuple[str, int, Any, Any]] = {}
            bindings: List[Tuple[str, str, int]] = []

            def keep(kind: str, obj: Any, state: Any) -> int:
                oid = id(obj)
                if oid not in streams:
                    streams[oid] = (kind, oid, obj, state)
                return oid

            def keep_generator(obj: Any) -> int:
                return keep(
                    "generator", obj, copy.deepcopy(obj.bit_generator.state)
                )

            random_obj = self.__dict__.get("random")
            if not isinstance(random_obj, random.Random):
                return None
            bindings.append((
                "model",
                "random",
                keep("random", random_obj, copy.deepcopy(random_obj.getstate())),
            ))

            host = self.__dict__.get("_host_rng")
            if host is not None:
                if not hasattr(host, "bit_generator"):
                    return None
                bindings.append(("model", "_host_rng", keep_generator(host)))

            execution = getattr(self, "_execution", None)
            device = (
                getattr(execution, "device_rng", None) if execution is not None else None
            )
            if isinstance(device, DeviceRNG):
                oid = keep("device_rng", device, device._snapshot_state())
                bindings.append(("execution", "device_rng", oid))
            elif device is not None:
                device_gen = self._underlying_generator(device)
                if device_gen is None:
                    return None
                gen_oid = keep_generator(device_gen)
                dev_oid = keep("binding", device, None)
                bindings.append(("execution", "device_rng", dev_oid))
                if getattr(device, "_rng", None) is device_gen and dev_oid != gen_oid:
                    bindings.append(("device_inner", "_rng", gen_oid))

            nprandom = getattr(self, "nprandom", None)
            if nprandom is not None:
                # The adapter attribute has to be restored before its inner
                # generator. Once the attribute is missing, the inner binding
                # has nowhere to go.
                npr_inner = getattr(nprandom, "_rng", None)
                if npr_inner is not None and not hasattr(npr_inner, "bit_generator"):
                    return None
                adapter_oid = keep("binding", nprandom, None)
                bindings.append(("model", "nprandom", adapter_oid))
                if npr_inner is not None:
                    gen_oid = keep_generator(npr_inner)
                    if gen_oid != adapter_oid:
                        bindings.append(("nprandom", "_rng", gen_oid))
            return _RngSnapshot(tuple(streams.values()), tuple(bindings))
        except Exception:
            return None

    def _rng_same_stream_ids(
        self,
        entry: Optional[_RngSnapshot],
        post: Optional[_RngSnapshot],
    ) -> bool:
        if entry is None or post is None:
            return False
        return (
            [item[1] for item in entry.streams] == [item[1] for item in post.streams]
            and entry.bindings == post.bindings
        )

    def _rng_states_equal(
        self, before: Optional[_RngSnapshot], after: Optional[_RngSnapshot]
    ) -> Optional[bool]:
        """Whether two stream snapshots hold the same states. None if unknown."""
        if before is None or after is None or not self._rng_same_stream_ids(before, after):
            return None
        try:
            return all(
                self._replay_values_equal(left[3], right[3])
                for left, right in zip(before.streams, after.streams)
            )
        except Exception:
            return None

    @contextmanager
    def _watch_sweep_rng(self):
        """Check model-owned streams around agent calls, excluding scheduler draws.

        Also records the state at the sweep's exit for the certificate.
        """
        monitor = self._contract
        if not (monitor.active or monitor._in_replay) or monitor._current_activation is not None:
            yield
            return
        before = self._capture_rng_state()
        try:
            yield
        finally:
            after = self._capture_rng_state()
            monitor.record_sweep_rng_check(self._rng_states_equal(before, after))
            monitor._end_sweep(self, after)

    def _sweep_boundary(self, rng_state: Any = None, *, capture_rng: bool = True) -> Any:
        """The committed frame, pending writes, and streams at a sweep boundary."""
        try:
            frame = self.population.data.clone()
            pending = {
                column: dict(values) for column, values in self._pending_writes.items()
            }
        except Exception:
            return None
        if rng_state is None and capture_rng:
            rng_state = self._capture_rng_state()
        return frame, pending, rng_state

    @staticmethod
    def _frame_with_pending(frame: Any, pending: Dict[str, Dict[Any, Any]]) -> Any:
        """``frame`` with buffered writes applied, as a flush would apply them.

        None when a write targets a column or ID the frame does not have.
        """
        if not pending:
            return frame
        if "id" not in frame.columns:
            return None
        rows = {aid: index for index, aid in enumerate(frame["id"].to_list())}
        columns = []
        for column, values in pending.items():
            if column not in frame.columns:
                return None
            cells = frame[column].to_list()
            for aid, value in values.items():
                row = rows.get(aid)
                if row is None:
                    return None
                cells[row] = value
            columns.append(pl.Series(column, cells, strict=False))
        return frame.with_columns(columns)

    @staticmethod
    def _frames_equal(left: Any, right: Any) -> bool:
        try:
            return (
                left is not None
                and right is not None
                and left.schema == right.schema
                and bool(left.equals(right))
            )
        except Exception:
            return False

    def _step_effects_outside_sweep(self, entry: Any, exit: Any) -> Optional[str]:
        """Why the step did more than its verified sweep, or None.

        Compares the agent frame and the random streams at step entry with
        the sweep's entry, and at the sweep's exit with step end, so an
        in-place frame edit, a ``Population`` write, or a draw before or after
        the sweep is found whichever path made it. Also checks the agent
        roster and the values recorded with :meth:`record_model`.
        """
        if entry is None or exit is None:
            return "The state at the verified sweep's entry or exit was not recorded."
        if not self._replay_roster_matches(getattr(self, "_pre_step_roster", None)):
            return "The agent roster or an agent's ID binding changed during the step."
        recorded = sorted(str(key) for key in (self._current_step_data or {}) if key != "t")
        if recorded:
            return (
                f"The step recorded model output ({', '.join(recorded)}) outside the "
                f"verified activation sweep."
            )
        entry_frame, entry_pending, entry_rng = entry
        exit_frame, exit_pending, exit_rng = exit
        final = self._frame_with_pending(self.population.data, self._pending_writes)
        if (
            entry_pending
            or not self._frames_equal(entry_frame, getattr(self, "_pre_step_state", None))
            or not self._frames_equal(self._frame_with_pending(exit_frame, exit_pending), final)
        ):
            return "The agent frame changed outside the verified activation sweep."
        if not (
            self._rng_states_equal(getattr(self, "_pre_step_rng", None), entry_rng)
            and self._rng_states_equal(exit_rng, self._capture_rng_state())
        ):
            return "A shared random stream changed outside the verified activation sweep."
        return None

    def _rng_bound(self, place: str, name: str) -> Any:
        if place == "model":
            return self.__dict__.get(name)
        if place == "execution":
            execution = getattr(self, "_execution", None)
            if execution is None:
                return None
            return getattr(execution, name, None)
        if place == "nprandom":
            nprandom = getattr(self, "nprandom", None)
            if nprandom is None:
                return None
            return getattr(nprandom, name, None)
        if place == "device_inner":
            execution = getattr(self, "_execution", None)
            device = (
                getattr(execution, "device_rng", None) if execution is not None else None
            )
            if device is None:
                return None
            return getattr(device, name, None)
        return None

    def _restore_rng_state(self, saved: Optional[_RngSnapshot]) -> bool:
        """Rebind the snapshotted stream objects, then restore their states.

        Returns False when a binding cannot be put back or a state cannot be
        applied. Does not draw.
        """
        if saved is None:
            return False
        objects = {oid: obj for _kind, oid, obj, _state in saved.streams}
        try:
            for place, name, oid in saved.bindings:
                obj = objects.get(oid)
                if obj is None:
                    return False
                if place == "model":
                    self.__dict__[name] = obj
                elif place == "execution":
                    execution = getattr(self, "_execution", None)
                    if execution is None:
                        return False
                    setattr(execution, name, obj)
                elif place == "nprandom":
                    nprandom = getattr(self, "nprandom", None)
                    if nprandom is None:
                        return False
                    setattr(nprandom, name, obj)
                elif place == "device_inner":
                    execution = getattr(self, "_execution", None)
                    device = (
                        getattr(execution, "device_rng", None)
                        if execution is not None else None
                    )
                    if device is None:
                        return False
                    setattr(device, name, obj)
                else:
                    return False
            for kind, _oid, obj, state in saved.streams:
                if kind == "binding":
                    continue
                if kind == "device_rng":
                    obj._restore_state(state)
                    continue
                payload = copy.deepcopy(state)
                if kind == "random":
                    obj.setstate(payload)
                elif kind == "generator":
                    obj.bit_generator.state = payload
                else:
                    return False
            for place, name, oid in saved.bindings:
                if self._rng_bound(place, name) is not objects[oid]:
                    return False
            return True
        except Exception:
            return False

    def _fast_path_is_eligible(
        self,
        config: Any,
        contract: str,
        fast_runner: Any,
        fast_setup: Any,
    ) -> bool:
        """Return whether the private loop may run under this configuration."""
        return bool(
            config.device == "gpu"
            and config.mode == "vectorized"
            and contract == "off"
            and not self._show_progress
            and not self.record_initial
            and not self.agent_reporters
            and not self.model_reporters
            and callable(fast_runner)
            and callable(fast_setup)
            and self._fast_path_approval is not None
        )

    def run(
        self,
        steps: Optional[int] = None,
        contract: str = "off",
        mode: Optional[str] = None,
        device: Optional[str] = None,
        backend: Optional[str] = None,
        *,
        auto_batch: bool = True,
    ) -> RunResults:
        """Run the simulation.

        Returns a :class:`~ambr.results.RunResults` mapping (dict subclass).
        Use ``results['agents']`` or ``results.agents`` interchangeably.

        Device placement is Keras-style: call :meth:`cpu` or :meth:`gpu` on the
        model (or pass ``device=`` / legacy ``backend=`` here). Use
        :meth:`vectorize` to select vectorized execution on the chosen device,
        or pass ``mode=`` here. On CPU, ``mode='vectorized'`` (default) dispatches
        :meth:`step_vectorized`; ``mode='oop'`` dispatches :meth:`step_oop` and
        expects tracked per-agent objects. Models that only implement
        :meth:`step` retain backwards-compatible fallback behavior.

        The run ends after ``steps`` steps, or earlier when the model calls
        :meth:`stop`.

        Args:
            steps: number of steps to run (defaults to ``self.p['steps']`` or 100).
            contract: snapshot-view conformance checking mode. One of
                ``'off'`` (default, zero overhead), ``'check'`` (record a
                per-step :class:`~ambr.contract.ContractCertificate` in
                ``self.contract_certificates`` and the ``'contract'`` results
                key), ``'warn'`` (also emit a warning per violation), or
                ``'raise'`` (raise :class:`~ambr.contract.ContractViolationError`
                on the first step with an error-severity violation).
            mode: ``'vectorized'`` (default) or ``'oop'``. Overrides
                fluent placement and ``parameters['mode']``.
            device: ``'cpu'`` or ``'gpu'``. Overrides :meth:`cpu` / :meth:`gpu`.
                Legacy alias: ``backend=``.
            auto_batch: batch eligible own-field agent rules on the selected device.
                Set to ``False`` to execute every agent call in Python.
                ``results.info["auto_batch"]["fallbacks"]`` lists each agent
                method that ran in the Python loop and the reason.
        """
        self._contract.reset_run(contract)
        self._auto_batch_enabled = auto_batch
        self._auto_batches = 0
        self._auto_batched_agent_calls = 0
        self._auto_batch_fallbacks = {}
        self._stop_requested = False

        start_time = time.time()
        max_steps = steps if steps is not None else self.p.get('steps', 100)
        config = resolve_config(
            self, device=device, backend=backend, mode=mode
        )
        self._device = config.device
        self._execution_mode = config.mode

        fast_runner = getattr(self, "_run_gpu_fast", None)
        fast_setup = getattr(self, "_setup_gpu_fast", None)
        can_fast_run = self._fast_path_is_eligible(
            config, contract, fast_runner, fast_setup
        )

        if self._show_progress:
            self._start_time = start_time
            self._print_start_info(max_steps)
            self._print_progress(0, max_steps, force=True)

        if can_fast_run:
            device_columns, device_rng = fast_setup()
            self._setup_done = True
            begin_fast_execution(
                self, config, device_columns, device_rng=device_rng
            )
        else:
            self._ensure_setup()
            begin_execution(self, config)

        run_status = "completed"
        run_error: Optional[BaseException] = None
        try:
            if can_fast_run:
                # The model-specific private loop owns only the hot step
                # execution and appends ordinary model-data rows.  Setup,
                # device placement, teardown, and result assembly remain the
                # same public Model lifecycle.
                fast_runner(max_steps)
            else:
                if self.record_initial:
                    self._record_initial_state()

                observers = self._step_observers
                if observers:
                    for observer in observers:
                        observer(self)
                # Use run_step() to execute exactly one model step per loop iteration.
                while self.t < max_steps and not self._stop_requested:
                    self.run_step()
                    if observers:
                        for observer in observers:
                            observer(self)
                    if self._show_progress:
                        self._print_progress(self.t, max_steps)

            prepare_end_hook(self)
            self.end()
        except Exception as exc:
            # Failures stay visible to the caller; no silent swallow.
            run_status = "failed"
            run_error = exc
            raise
        finally:
            # After the run, each agent instance holds its last written values.
            settle_bindings()
            # Teardown must not mask the original simulation exception.
            try:
                end_execution(self)
            except Exception as teardown_exc:
                if run_error is not None:
                    try:
                        run_error.add_note(  # type: ignore[attr-defined]
                            f"GPU/execution teardown also failed: {teardown_exc!r}"
                        )
                    except Exception:
                        pass
                    # Keep raising the simulation error (already active).
                else:
                    raise

        if self._show_progress:
            done = self.t if self._stop_requested else max_steps
            self._print_progress(done, max_steps, force=True)
            self._print_end_info(start_time, done)

        return self._collect_results(
            start_time,
            max_steps,
            device=config.device,
            mode=config.mode,
            status=run_status,
        )

    # --- Helper methods ---
    def _print_start_info(self, max_steps):
        print(f"Simulation: {self.__class__.__name__}")
        print(f"Steps: {max_steps:,}")

    def _print_end_info(self, start_time, max_steps):
        total_time = time.time() - start_time
        print(f"\nDone. Time: {timedelta(seconds=int(total_time))}")
        if total_time > 0:
            print(f"Rate: {max_steps/total_time:.1f} steps/s")
        else:
            print("Rate: Inf steps/s")

    def _collect_results(
        self,
        start_time,
        max_steps,
        *,
        device: str = "cpu",
        mode: str = "vectorized",
        status: str = "completed",
    ):
        if self._model_data:
            # Column-oriented construction to avoid Polars concat ShapeErrors with sparse data
            all_keys = sorted(list(set().union(*(d.keys() for d in self._model_data))))
            data_dict = {k: [] for k in all_keys}

            for d in self._model_data:
                for k in all_keys:
                    data_dict[k].append(d.get(k, None))

            series_list = []
            for k, v in data_dict.items():
                try:
                    s = pl.Series(k, v, strict=False)
                except (TypeError, ValueError):
                    # Fallback to Object type for columns with mixed None/Arrays which confuses Polars inference
                    try:
                        s = pl.Series(k, v, dtype=pl.Object, strict=False)
                    except Exception:
                        # thorough fallback
                        s = pl.Series(k, v, dtype=pl.Object)
                series_list.append(s)

            model_df = pl.DataFrame(series_list)
        else:
            model_df = pl.DataFrame({'t': []})

        end_time = time.time()
        info = build_run_info(
            self,
            steps=self.t,
            start_time=start_time,
            end_time=end_time,
            device=device,
            mode=mode,
            status=status,
            extra={
                # Keep requested step count alongside completed ``steps``.
                "steps_requested": max_steps,
                "auto_batch": {
                    "enabled": self._auto_batch_enabled,
                    "batches": self._auto_batches,
                    "agent_calls": self._auto_batched_agent_calls,
                    "fallbacks": [
                        dict(entry) for entry in self._auto_batch_fallbacks.values()
                    ],
                },
            },
        )
        final_frame = self._agents_frame()
        self._hand_out_frame(final_frame)
        results = RunResults(
            info=info,
            # agents_df flushes the buffered write queue so OOP /
            # update_agent_data writes land in the returned frame.
            agents=final_frame,
            model=model_df,
        )
        if self._contract.mode != "off":
            results['contract'] = self._contract.certificates
        if self._agent_vars:
            results['agent_vars'] = pl.concat(self._agent_vars, how='vertical_relaxed')
        return results

    # --- Agent Management Delegates ---
    def add_agent(self, agent: Agent):
        """Add a single agent. Prefer :meth:`add_agents` for bulk creation.

        A row whose values fit the columns of the agent table as they are
        joins the table when the table is next read or changed, together
        with the rows of the agents added until then (see
        :meth:`ambr.population.Population.add_agent`). ``agents_df``, agent
        attributes and the helpers of a grid include the agent at once.

        An agent that was removed (:meth:`ambr.Agent.remove`) is an agent of
        the model again, with its id and the values that the object holds.
        """
        self._add_row(agent)
        from .sequences import AgentList
        if isinstance(self.agents, AgentList):
            self.agents.append(agent)
            if self.agents.agent_type is None:
                self.agents.agent_type = type(agent)

    def _add_row(self, agent: Agent) -> None:
        """Give ``agent`` a row at the end of the agent table."""
        attrs = raw_dict(agent)
        if REMOVED in attrs:
            # An agent removed earlier is an agent of the model again.
            attrs["id"] = attrs.pop(REMOVED)
            note_id_change()
        if agent.id in self._pending_removals:
            # The row of its earlier time in the model leaves the table first.
            self._flush_pending_writes()
        # The device holds the newest values of the columns it changed.
        sync_all_device_columns(self, dirty_only=True)
        sync_device_memories(self)
        # Forward Python attributes set on the instance (e.g. ``agent.wealth = 5``
        # before this call) into the population row.
        attributes = {
            k: v
            for k, v in vars(agent).items()
            if k not in {"model", "id", "p"} and not k.startswith("_")
        }
        self.population.add_agent(agent.id, self.t, **attributes)
        self._bump_id_version(appended=True)
        ensure_memory_columns(self)
        refresh_tracked_device_columns(self)

    def add_agents(
        self,
        n: int,
        *,
        agent_class: Optional[Type] = None,
        **columns: Any,
    ):
        """Bulk-create ``n`` agents with columnar initial state::

            self.add_agents(100, wealth=self.rng.integers(1, 10, 100),
                                 status='S')

        Scalar kwargs broadcast; list / ``np.ndarray`` / ``pl.Series`` values
        must have length ``n``. Pass ``agent_class=`` to also spin up Python
        instances so ``AgentList.call`` and per-agent iteration work.

        Returns a view of the ``n`` new agents, of the type that
        ``self.agents.where(...)`` returns: its columns can be read and
        written, and with ``agent_class`` it can be iterated and its agents'
        methods called::

            wolves = self.add_agents(5, agent_class=Wolf)
            wolves.energy = 10

        The view lists the agents made by this call; ``self.agents`` lists
        every agent of the model. ``self.agents = self.add_agents(...)``
        leaves ``self.agents`` as it is, the list of every agent, also when
        an earlier call made agents.

        A NumPy array or Polars Series keeps its type. An existing column
        keeps its type when the new values convert to it exactly, and
        otherwise takes the first type that holds the old and the new values
        exactly; when Boolean, integer, float, datetime or duration values
        have none, TypeError is raised before any row is added to the agent
        table.

        When a ``setup()`` or the new rows raise, the model keeps the agents
        it had: the agents created by the call leave the agent list, with the
        writes their ``setup()`` queued, and the error propagates.

        An attribute that only some of the new agents set in ``setup()`` is
        null for the others.
        """
        return self._add_agents(n, agent_class, columns, None)

    def _live_population_size(self) -> int:
        """Return the current row count without forcing a GPU-to-host sync."""
        agents = self.__dict__.get("agents")
        roster = getattr(agents, "_agent_objects", None) if agents is not None else None
        if roster:
            return len(roster)
        if getattr(agents, "_emptied", False):
            return 0
        ex = active_execution(self)
        if ex is not None and getattr(ex, "device_rows_dirty", False) and "id" in ex.device_columns:
            return int(ex.device_columns["id"].size)
        if self._pending_removals:
            self._drop_removed_rows()
        return self.population.size

    def _snapshot_spawn_column(self, name: str, value: Any, count: int) -> Any:
        """Validate length and snapshot a spawn column value eagerly."""
        from .device_columns import DeviceColumn

        if name in ("id", "step"):
            raise ValueError(
                f"column {name!r} is managed by AMBER and cannot be passed to spawn_agents"
            )
        if isinstance(value, DeviceColumn):
            value = value._array().copy()
        if isinstance(value, pl.Series):
            if value.len() != count:
                raise ValueError(
                    f"length {value.len()} for column {name!r} does not match spawn count {count}"
                )
            return value.clone()
        if hasattr(value, "shape") and hasattr(value, "dtype"):
            if len(value.shape) == 0:
                return value.copy()
            if int(value.shape[0]) != count:
                raise ValueError(
                    f"length {int(value.shape[0])} for column {name!r} does not match spawn count {count}"
                )
            return value.copy()
        if isinstance(value, (list, tuple)):
            if len(value) != count:
                raise ValueError(
                    f"length {len(value)} for column {name!r} does not match spawn count {count}"
                )
            return list(value)
        return value

    def _normalize_removal_mask(self, raw_mask: Any) -> Tuple[str, Any]:
        """Validate a 1-D boolean mask matching the current live population."""
        from .device_columns import DeviceColumn

        if isinstance(raw_mask, DeviceColumn):
            raw_mask = raw_mask._array().copy()
        expected = self._live_population_size()
        if isinstance(raw_mask, pl.Series):
            if raw_mask.dtype != pl.Boolean:
                raise TypeError(
                    f"removal mask must be boolean, got {raw_mask.dtype}"
                )
            if raw_mask.null_count() > 0:
                raise ValueError("removal mask must not contain nulls")
            if raw_mask.len() != expected:
                raise ValueError(
                    f"removal mask length {raw_mask.len()} does not match population size {expected}"
                )
            return ("mask", raw_mask.clone())
        if hasattr(raw_mask, "shape") and hasattr(raw_mask, "dtype"):
            if np.dtype(raw_mask.dtype).kind != "b":
                raise TypeError(
                    f"removal mask must be boolean, got {raw_mask.dtype}"
                )
            if len(raw_mask.shape) != 1:
                raise ValueError(
                    f"removal mask must be 1-D, got shape {raw_mask.shape}"
                )
            if int(raw_mask.shape[0]) != expected:
                raise ValueError(
                    f"removal mask length {int(raw_mask.shape[0])} does not match population size {expected}"
                )
            return ("mask", raw_mask.copy())
        if isinstance(raw_mask, (list, tuple)):
            if not all(type(x) is bool for x in raw_mask):
                raise TypeError("removal mask sequence must contain only bool values")
            if len(raw_mask) != expected:
                raise ValueError(
                    f"removal mask length {len(raw_mask)} does not match population size {expected}"
                )
            return ("mask", np.asarray(raw_mask, dtype=bool))
        raise TypeError(
            f"removal mask must be a boolean Series, array, or sequence, got {type(raw_mask).__name__}"
        )

    def spawn_agents(
        self,
        n: int,
        *,
        agent_class: Optional[Type] = None,
        **columns: Any,
    ):
        """Schedule (during a step) or immediately create ``n`` new agents.

        When called inside :meth:`step`, :meth:`step_oop`, or
        :meth:`step_vectorized`, births are buffered and applied once at the
        step boundary (after all staged removals) with strictly monotonic,
        never-reused IDs and ``step`` stamped to the current step ``self.t``.
        Outside a step (for example in ``setup()`` or ``update()``), agents are
        created immediately and a view of the new agents is returned.

        On pure numeric GPU runs (no tracked Python agent objects and no
        nulls/dtype widening), staged spawns execute directly on device via
        array concatenation without a per-step host Polars rebuild.
        """
        from .sequences import AgentList

        if type(n) is bool or not isinstance(n, numbers.Integral):
            raise TypeError(f"n must be a non-negative integer, got {n!r}")
        count = int(n)
        if count < 0:
            raise ValueError(f"n must be >= 0, got {count}")

        snapped = {
            name: self._snapshot_spawn_column(name, val, count)
            for name, val in columns.items()
        }
        if (
            agent_class is None
            and isinstance(self.agents, AgentList)
            and self.agents.agent_type is not None
        ):
            agent_class = self.agents.agent_type

        if self._in_step:
            if count == 0:
                if (
                    agent_class is not None
                    and isinstance(self.agents, AgentList)
                    and self.agents.agent_type is None
                ):
                    self.agents.agent_type = agent_class
                return None
            self._staged_spawns.append((count, agent_class, snapped))
            return None

        if count == 0:
            return self._add_agents(0, agent_class, snapped, None)
        _, _, first_id = self._apply_staged_population([], [(count, agent_class, snapped)])
        assert first_id is not None
        return self._created(None, first_id, count, agent_class)

    def remove_agents(self, ids: Any = None, *, mask: Any = None) -> None:
        """Schedule (during a step) or immediately remove agents.

        Accepts either ``ids`` (single agent/ID, sequence/array/Series of IDs
        or agents, view, or boolean mask) or ``mask=`` (1-D boolean Series,
        array, or list matching the current population size), but not both.
        Duplicate or already-removed IDs are safely ignored.

        When called inside a step, removals are buffered and applied once at
        the step boundary *before* any staged spawns, so newborns are never
        removed by same-step masks and removed IDs are never reused. On pure
        numeric GPU runs, removals compact device arrays directly without a
        per-step host Polars rebuild.
        """
        from .device_columns import DeviceColumn
        from .sequences import ScatterAgentList, _BaseView

        if ids is not None and mask is not None:
            raise ValueError("pass either ids or mask, not both")
        if ids is None and mask is None:
            return

        entry: Optional[Tuple[str, Any]] = None
        if mask is not None:
            entry = self._normalize_removal_mask(mask)
        elif isinstance(ids, BaseAgent):
            attrs = raw_dict(ids)
            if REMOVED not in attrs:
                aid = attrs["id"] if "id" in attrs else getattr(ids, "id", None)
                if type(aid) is int or isinstance(aid, np.integer):
                    entry = ("ids", np.array([int(aid)], dtype=np.int64))
                else:
                    entry = ("ids", [aid])
        elif type(ids) is bool:
            raise TypeError(
                "ids must be an agent, id, sequence, view, or boolean mask, not bool"
            )
        elif isinstance(ids, (int, np.integer)):
            entry = ("ids", np.array([int(ids)], dtype=np.int64))
        elif isinstance(ids, DeviceColumn):
            arr = ids._array().copy()
            if np.dtype(arr.dtype).kind == "b":
                entry = self._normalize_removal_mask(arr)
            elif int(arr.size) > 0:
                entry = ("ids", arr.ravel())
        elif isinstance(ids, _BaseView):
            if isinstance(ids, ScatterAgentList) and getattr(ids, "_device_ids", None) is not None:
                dev_ids = ids._device_ids.copy().ravel()
                if int(dev_ids.size) > 0:
                    entry = ("ids", dev_ids)
            else:
                series = ids._ids_series()
                if series.len() > 0:
                    entry = ("ids", series.to_numpy().copy())
        elif isinstance(ids, pl.Series):
            if ids.dtype == pl.Boolean:
                entry = self._normalize_removal_mask(ids)
            elif ids.len() > 0:
                entry = ("ids", ids.to_numpy().copy())
        elif hasattr(ids, "shape") and hasattr(ids, "dtype"):
            if np.dtype(ids.dtype).kind == "b":
                entry = self._normalize_removal_mask(ids)
            elif int(ids.size) > 0:
                entry = ("ids", ids.copy().ravel())
        elif isinstance(ids, (str, bytes, dict)):
            raise TypeError(
                f"ids must be an agent, id, sequence, view, or boolean mask, not {type(ids).__name__}"
            )
        else:
            try:
                items = list(ids)
            except TypeError:
                raise TypeError(
                    f"ids must be an agent, id, sequence, view, or boolean mask, not {type(ids).__name__}"
                ) from None
            if items:
                if all(type(x) is bool for x in items):
                    entry = self._normalize_removal_mask(items)
                else:
                    extracted: List[Any] = []
                    for item in items:
                        if isinstance(item, BaseAgent):
                            attrs = raw_dict(item)
                            if REMOVED in attrs:
                                continue
                            extracted.append(
                                attrs["id"] if "id" in attrs else getattr(item, "id", None)
                            )
                        elif type(item) is bool:
                            raise TypeError("ids sequence cannot contain bool values")
                        else:
                            extracted.append(item)
                    if extracted:
                        if all(type(x) is int or isinstance(x, np.integer) for x in extracted):
                            entry = ("ids", np.array([int(x) for x in extracted], dtype=np.int64))
                        else:
                            entry = ("ids", extracted)

        if entry is None:
            return
        self._staged_removals.append(entry)
        if not self._in_step:
            self._flush_staged_population()

    def flush_population_changes(self) -> Dict[str, int]:
        """Apply any pending staged removals and spawns immediately.

        Removals run first, then spawns. Returns ``{"removed": r, "spawned": s}``.
        """
        n_removed, n_spawned, _ = self._flush_staged_population()
        return {"removed": n_removed, "spawned": n_spawned}

    def _flush_staged_population(self) -> Tuple[int, int, Optional[int]]:
        if not self._staged_removals and not self._staged_spawns:
            return 0, 0, None
        removals = self._staged_removals
        spawns = self._staged_spawns
        self._staged_removals = []
        self._staged_spawns = []
        return self._apply_staged_population(removals, spawns)

    def _register_environment(self, env: Any) -> None:
        """Track an environment or CSR network weakly for removal cleanup."""
        envs = self.__dict__.get("_environments")
        if envs is not None:
            envs.add(env)

    def _notify_environments_removed(self, removed_ids: List[Any]) -> None:
        """Notify registered environments/networks that ``removed_ids`` left."""
        if not removed_ids:
            return
        envs = self.__dict__.get("_environments")
        if not envs:
            return
        for env in list(envs):
            hook = getattr(env, "_on_agents_removed", None)
            if callable(hook):
                hook(removed_ids)

    def _detach_tracked_agents(self, removed_ids: List[Any], df: pl.DataFrame) -> None:
        """Detach tracked Python agent objects for ``removed_ids`` in one linear pass."""
        removed_set = set(removed_ids)
        lists = list(self.__dict__.get("_agent_lists") or ())
        detached_obj_ids: set[int] = set()
        detached_by_id: Dict[Any, Any] = {}
        for agents in lists:
            by_id = agents._agents_by_id
            for aid in removed_ids:
                agent = by_id.get(aid)
                if agent is None or id(agent) in detached_obj_ids:
                    continue
                attrs = raw_dict(agent)
                if REMOVED in attrs:
                    continue
                detached_obj_ids.add(id(agent))
                detached_by_id[aid] = agent
                self._keep_row_values(agent, attrs, aid)
                if self._listed_agents.get(aid) is agent:
                    del self._listed_agents[aid]
                for calls in tuple(running_calls):
                    calls.drop(agent)
                attrs.pop("id", None)
                attrs[REMOVED] = aid

        if detached_obj_ids:
            for agents in lists:
                roster = agents._agent_objects
                if roster:
                    last_agent = roster[-1]
                    kept = [a for a in roster if id(a) not in detached_obj_ids]
                    if len(kept) != len(roster):
                        agents._end_own_sweep()
                        roster[:] = kept
                        if not kept:
                            agents._note_departure(last_agent)
                by_id = agents._agents_by_id
                for aid in removed_set:
                    if aid in by_id and (
                        aid not in detached_by_id or by_id[aid] is detached_by_id[aid]
                    ):
                        del by_id[aid]
            note_id_change()

        self._removed_ids.extend(removed_ids)

    @staticmethod
    def _merge_staged_spawns(
        spawns: List[Tuple[int, Optional[Type], Dict[str, Any]]]
    ) -> List[Tuple[int, Optional[Type], Dict[str, Any]]]:
        """Coalesce consecutive spawns sharing ``agent_class`` and column names."""
        if len(spawns) <= 1:
            return spawns
        merged: List[Tuple[int, Optional[Type], Dict[str, Any]]] = []
        idx = 0
        while idx < len(spawns):
            n0, cls0, cols0 = spawns[idx]
            keys0 = set(cols0)
            end = idx + 1
            while (
                end < len(spawns)
                and spawns[end][1] is cls0
                and set(spawns[end][2]) == keys0
            ):
                end += 1
            if end == idx + 1:
                merged.append((n0, cls0, cols0))
            else:
                group = spawns[idx:end]
                total_n = sum(n for n, _, _ in group)
                merged_cols: Dict[str, Any] = {}
                for col_name in cols0:
                    chunks = [cols[col_name] for _, _, cols in group]
                    if all(isinstance(c, pl.Series) for c in chunks) and len({c.dtype for c in chunks}) == 1:
                        merged_cols[col_name] = pl.concat(chunks)
                    elif (
                        all(isinstance(c, np.ndarray) and c.ndim == 1 for c in chunks)
                        and len({c.dtype for c in chunks}) == 1
                    ):
                        merged_cols[col_name] = np.concatenate(chunks)
                    else:
                        flat: List[Any] = []
                        for n_batch, _, cols in group:
                            val = host_value(cols[col_name])
                            if isinstance(val, pl.Series):
                                flat.extend(val.to_list())
                            elif isinstance(val, np.ndarray):
                                if val.ndim == 0:
                                    flat.extend([val.item()] * n_batch)
                                else:
                                    flat.extend(val.tolist())
                            elif isinstance(val, (list, tuple)):
                                flat.extend(val)
                            else:
                                flat.extend([val] * n_batch)
                        merged_cols[col_name] = written_series(col_name, flat)
                merged.append((total_n, cls0, merged_cols))
            idx = end
        return merged

    def _apply_staged_population(
        self,
        removals: List[Tuple[str, Any]],
        spawns: List[Tuple[int, Optional[Type], Dict[str, Any]]],
    ) -> Tuple[int, int, Optional[int]]:
        """Apply removals first, then spawns, staying device-resident when eligible."""
        if self._pending_writes or self._pending_removals:
            self._flush_pending_writes()

        if can_apply_population_on_device(self, removals, spawns):
            return apply_population_on_device(self, removals, spawns)

        execution = self.__dict__.get("_execution")
        on_gpu = execution is not None and execution.config.device == "gpu"
        if on_gpu:
            sync_all_device_columns(self, dirty_only=True)
            sync_device_memories(self)

        n_removed = 0
        if removals:
            df = self.population.data
            n_cur = df.height
            if n_cur > 0 and "id" in df.columns:
                dead_mask = np.zeros(n_cur, dtype=bool)
                id_series = df["id"]
                for kind, payload in removals:
                    if kind == "mask":
                        mask_host = (
                            payload.to_numpy()
                            if isinstance(payload, pl.Series)
                            else np.asarray(to_host(payload), dtype=bool)
                        )
                        dead_mask |= mask_host.ravel()
                    else:
                        if isinstance(payload, pl.Series):
                            id_vals = payload.to_list()
                        elif hasattr(payload, "shape"):
                            id_vals = np.asarray(to_host(payload)).ravel().tolist()
                        else:
                            id_vals = list(payload)
                        if id_vals:
                            dead_mask |= id_series.is_in(id_vals).to_numpy()
                if dead_mask.any():
                    removed_ids = id_series.filter(pl.Series(dead_mask)).to_list()
                    n_removed = len(removed_ids)
                    population = self.population
                    int_ids = [
                        int(aid)
                        for aid in removed_ids
                        if type(aid) is int or isinstance(aid, np.integer)
                    ]
                    if int_ids:
                        highest = max(int_ids)
                        if highest >= population.__dict__.get("_id_floor", 0):
                            population._id_floor = highest + 1
                    self._detach_tracked_agents(removed_ids, df)
                    self.population.replace_frame(df.filter(pl.Series(~dead_mask)))
                    self._bump_id_version()
                    self._notify_environments_removed(removed_ids)
                    if on_gpu:
                        refresh_tracked_device_columns(self)
                    if self._contract.active:
                        self._contract.record_staged_removal(removed_ids)

        n_spawned = 0
        first_spawn_id: Optional[int] = None
        if spawns:
            mon = self._contract
            for group_n, group_cls, group_cols in self._merge_staged_spawns(spawns):
                if group_n <= 0:
                    continue
                start_id = int(self.population._next_id())
                if first_spawn_id is None:
                    first_spawn_id = start_id
                prev_active = mon.active
                mon.active = False
                try:
                    self._add_agents(group_n, group_cls, group_cols, None)
                finally:
                    mon.active = prev_active
                n_spawned += group_n
                if prev_active:
                    mon.record_staged_spawn(range(start_id, start_id + group_n))

        return n_removed, n_spawned, first_spawn_id

    def add_agents_from_table(
        self,
        source: Any,
        *,
        agent_class: Optional[Type] = None,
        columns: Optional[Sequence[str]] = None,
        geometry: str = "centroid",
        x_column: str = "x",
        y_column: str = "y",
        source_id_column: Optional[str] = "source_id",
        **extra_columns: Any,
    ):
        """Bulk-create agents from an external table without manual row loops.

        Accepted sources (all optional integrations are duck-typed with no new
        hard dependencies):

        - **Polars** ``DataFrame`` or ``LazyFrame`` (projection pushdown on
          ``columns``).
        - **File path** (``str`` or ``PathLike``): ``.parquet`` / ``.pq``,
          ``.csv``, ``.ipc`` / ``.feather``, ``.ndjson`` / ``.jsonl``.
        - **Arrow PyCapsule** source (``__arrow_c_stream__`` or
          ``__arrow_c_array__``), including DuckDB relations and PyArrow tables.
        - **pandas** ``DataFrame`` (falls back cleanly if ``pyarrow`` is absent).
        - **GeoPandas** ``GeoDataFrame``: ``geometry="centroid"`` extracts
          Point coordinates or Polygon centroids into ``x_column`` /
          ``y_column``; ``"wkb"`` stores binary WKB; ``"drop"`` removes the
          geometry column.
        - **Column mapping** (``dict[str, sequence]``).

        AMBER always assigns internal integer agent IDs and stamps ``self.t``
        into ``step``: any incoming ``"step"`` column is dropped, and any
        incoming ``"id"`` column is renamed to ``source_id_column`` (default
        ``"source_id"``, or dropped when ``None``), which also round-trips
        ``results.agents`` tables cleanly.

        Extra keyword arguments are merged onto the loaded columns (scalars
        broadcast; sequences must match the table height) and override any
        same-named source column.
        """
        df = coerce_agent_table(
            source,
            columns=columns,
            geometry=geometry,
            x_column=x_column,
            y_column=y_column,
            source_id_column=source_id_column,
        )
        col_dict: Dict[str, Any] = {name: df[name] for name in df.columns}
        col_dict.update(extra_columns)
        return self._add_agents(df.height, agent_class, col_dict, None)

    def _add_agents(self, n: int, agent_class: Optional[Type], columns: Dict[str, Any], into: Any):
        """:meth:`add_agents`, with the new agents joining the agent list ``into``.

        ``into`` is None for ``self.agents``. ``AgentList(model, n, agent_class)``
        passes itself, so its agents get their rows as those of
        :meth:`add_agents` do. ``agent_class`` can be any callable that makes
        an agent from the model and an id, such as ``functools.partial``.
        """
        from .sequences import AgentList

        execution = getattr(self, "_execution", None)
        # The device holds the newest values of the columns it changed.
        sync_all_device_columns(self, dirty_only=True)
        sync_device_memories(self)

        start_id = self.population._next_id()

        # If an agent_class is given, create Python instances first so
        # setup() can write extra columns via record(), then merge those
        # columns into the batch-add call.
        if (
            agent_class is not None
            and n == 0
            and isinstance(self.agents, AgentList)
            and self.agents.agent_type is None
        ):
            # Remember the class, so agents.step() on the empty population
            # calls no agent instead of reading the ``step`` column.
            self.agents.agent_type = agent_class
        if agent_class is not None and n > 0:
            agent_columns: Dict[str, Any] = dict(columns)
            # vars() of an Agent first brings pending GPU writes into the
            # instance and stores the values batches left on earlier agents;
            # a new agent outside a GPU run has neither, so read the dict.
            plain_vars = _reads_instance_dict(agent_class) and not (
                execution is not None and execution.config.device == "gpu"
            )
            # The attributes each agent has after its setup(), as columns in
            # agent order. An agent with the first agent's attribute names
            # adds one value to each of that agent's columns.
            extras: Dict[str, list] = {}
            first_names: Optional[set] = None
            first_columns: List[Tuple[str, list]] = []
            # The columns of attributes that the first agent lacks.
            later_columns: List[list] = []
            if into is not None:
                listed = into
            else:
                listed = self.agents if isinstance(self.agents, AgentList) else None
            before = _AgentsBefore(self, listed, range(start_id, start_id + n))
            made: List[Any] = []
            # Agents that a setup() makes take the ids after those of this call.
            population = self.population
            no_rows = population.data.is_empty()
            floor, population._id_floor = population._id_floor, start_id + n
            try:
                with _collector_paused():
                    for i in range(n):
                        agent = agent_class(self, start_id + i)
                        made.append(agent)
                        agent.setup()
                        state = instance_dict(agent) if plain_vars and type(agent) is agent_class else vars(agent)
                        if state.keys() == first_names:
                            for k, vals in first_columns:
                                vals.append(state[k])
                            for vals in later_columns:
                                vals.append(None)
                        else:
                            # Forward non-internal Python attrs set in setup()
                            for k, v in state.items():
                                if k in _AGENT_INTERNAL_NAMES or k.startswith("_"):
                                    continue
                                vals = extras.get(k)
                                if vals is None:
                                    # No earlier agent has the attribute.
                                    vals = extras[k] = [None] * i
                                    if first_names is not None:
                                        later_columns.append(vals)
                                vals.append(v)
                            if first_names is None:
                                first_names = set(state)
                                first_columns = list(extras.items())
                            else:
                                # An attribute this agent lacks is null for it.
                                for vals in extras.values():
                                    if len(vals) <= i:
                                        vals.append(None)
                        agents = self.agents if into is None else into
                        if isinstance(agents, AgentList):
                            agents._track_agent(agent)
                            if agents.agent_type is None:
                                agents.agent_type = type(agent)
                # Merge extras into columns, with explicit columns taking priority
                for k, vals in extras.items():
                    if k not in agent_columns:
                        agent_columns[k] = vals
                if no_rows:
                    before.drop_rows()
                population._append_agents(n, self.t, agent_columns, start_id)
            except BaseException:
                # A setup() or the new rows raised: the agent table has none
                # of the new agents, so the agent list keeps none either.
                before.restore()
                if no_rows:
                    before.drop_rows()
                raise
            finally:
                if population._id_floor == start_id + n:
                    population._id_floor = floor
            # Explicit initial values take precedence over agent setup defaults.
            for column in columns:
                pending = self._pending_writes.get(column)
                if pending:
                    for agent_id in range(start_id, start_id + n):
                        pending.pop(agent_id, None)
                    if not pending:
                        self._pending_writes.pop(column)
            self._bump_id_version(appended=True)
            ensure_memory_columns(self)
            # Read every column the new agents have through the agent table.
            classes = {agent_class} if isinstance(agent_class, type) else set(map(type, made))
            for cls in classes:
                if issubclass(cls, BaseAgent):
                    ensure_columns(cls, self.population.data.columns)
            if into is not None:
                self._listed_agents.update(zip(range(start_id, start_id + n), made))
            refresh_tracked_device_columns(self)
            return self._created(listed, start_id, n, classes.pop() if len(classes) == 1 else None)

        self.population._append_agents(n, self.t, columns)
        self._list_whole_table()
        self._bump_id_version(appended=True)
        ensure_memory_columns(self)
        refresh_tracked_device_columns(self)
        return self._created(into, start_id, n, agent_class)

    def _list_whole_table(self) -> None:
        """Let ``model.agents`` without agent objects stand for the rows of the table."""
        agents = self.__dict__.get("agents")
        if getattr(agents, "_emptied", False):
            agents._emptied = False

    def _created(self, agents: Any, start_id: int, n: int, agent_class: Optional[Type]) -> Any:
        """A view of the ``n`` agents with ids from ``start_id`` on, in the list ``agents``.

        ``agents`` is None for ``self.agents``. A model whose ``agents`` is
        not an :class:`~ambr.AgentList` gets that object back.
        """
        from .sequences import AgentList, FilteredAgentList

        if agents is None:
            agents = self.agents
        if not isinstance(agents, AgentList):
            return agents
        ids = pl.int_range(start_id, start_id + n, dtype=pl.Int64, eager=True).alias("id")
        view = FilteredAgentList(self, ids, parent=agents)
        object.__setattr__(view, "_added_to", agents)
        if agent_class is not None:
            object.__setattr__(view, "agent_type", agent_class)
        return view

    def get_agent_data(self, agent_id: Any) -> pl.DataFrame:
        """Return a 1-row DataFrame with the current state of ``agent_id``.

        Pending buffered writes are flushed first. Under contract checking,
        a call inside an activation counts as a whole-column read of every
        column, as a read of :attr:`agents_df` does.
        """
        if type(self).agents_df is not Model.agents_df:
            # The model class has a table of its own.
            return self.agents_df.filter(pl.col('id') == agent_id)
        frame = self._agents_frame()
        monitor = self._contract
        if monitor.active:
            monitor.record_frame_read(frame.columns)
        return frame.filter(pl.col('id') == agent_id)

    def update_agent_data(self, agent_id: int, data: Dict[str, Any]):
        """Deprecated: use ``agent.<col> = value`` or ``agents.at[id].set(...)``.

        Still routes through :meth:`_queue_write` so the snapshot-view contract
        can witness the writes.
        """
        warn_deprecated(
            "Model.update_agent_data(...)",
            "agent.<col> = value or agents.at[id].set(**cols)",
        )
        end_active_sweep(self)
        monitor = self._contract
        for key, value in data.items():
            self._queue_write(key, agent_id, value)
            if monitor.active:
                monitor._record_model_buffered_write(key, agent_id, value)

    def batch_update_agents(self, agent_ids: list, data: dict):
        """Deprecated: use ``agents.at[ids].set(**data)`` (or column assign).

        Still equivalent to ``self.agents.at[agent_ids].set(**data)`` so
        multi-column updates stay atomic and contract-observed.
        """
        warn_deprecated(
            "Model.batch_update_agents(...)",
            "agents.at[ids].set(**cols) or agents.where(...).set(**cols)",
        )
        self.agents.at[agent_ids].set(**data)

    def _print_progress(self, current_step: int, total_steps: int, force: bool = False):
        pass
