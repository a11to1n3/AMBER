"""Python-loop sweeps that hold agent columns in dicts keyed by agent.

A sweep of an agent method that automatic batching leaves to the Python loop
(``agents.<method>()``, ``agents.call(...)``, or a phase of
``ambr.scheduling.activate`` that no contract monitor watches) reads each
column through the agent class's ``_Column`` descriptor and queues each write
in ``model._pending_writes``. For the sweep's duration, ``begin``
holds the values of the columns that the swept method names in one dict per
column, keyed by agent, and gives each such ``_Column`` the class
``_SweepColumn``, a property whose getter is that dict's lookup. A swept
agent's read is then one dict lookup, and ``Agent.__setattr__`` stores a
written value in the dict and on the instance. ``_Sweep.end`` gives the
descriptors the class ``_Column`` back and queues each changed value as the
write it stands for. The agent classes themselves are not written to: the
attribute of a class stays the same descriptor object before, during and
after a sweep, so a sweep costs the class none of its type version tags
(see ``ambr.agent._Column``).

Each held value is what a read through the ``_Column`` returns when the sweep
starts: the agent's pending write, or else its cell in the agent table. While
the model has no id-to-row index, which the first read of the table or flush
after a table change builds, only columns that every agent has a pending
write of are held: their reads do not use the table. Code
that reads the pending writes or changes the agent table, the model's agent
list or an agent class ends the sweep first (``ambr.base.end_active_sweep``),
and so do writes of ``id``, ``model``, ``__class__`` or ``__dict__``,
deletions of agent attributes, and reads and writes of a held column by an
object that the sweep did not load (a copy of an agent, an agent of another
model or no longer in the model's agent list); that code, and the rest of
the sweep, then reads and writes through the ``_Column`` descriptors.

While a sweep runs, reading a held column's name on the class itself
(``AgentClass.wealth``) returns the descriptor, then a ``_SweepColumn``,
instead of raising AttributeError, in every thread, and reads of held
columns do not see in-place edits of a handed-out agent frame.

One sweep runs at a time in the process, and it belongs to the thread that
began it (see ``ambr.base.sweep_claim``). Models that run in other threads
meanwhile hold no column: their agents read and write through the
descriptors, a held one included, whose values do not have them, and what
those threads do with their own models leaves the sweep running. A thread
other than the sweep's ends it only by reading or changing the sweep's own
model, as a helper thread does that a step hands work to and waits for.
"""

from __future__ import annotations

import types
import weakref
from itertools import compress, repeat
from operator import is_not
from threading import get_ident
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Tuple

import numpy as np
import polars as pl

from . import base
from ._dtypes import written_series
from .agent import (
    _AGENT_PROTECTED_ATTRS,
    _HOST_TYPES,
    _MEMORY_NAMES,
    _MISSING,
    _class_lookup,
    _Column,
    _HeldValues,
    _held_columns,
    _state,
    class_attribute,
    class_values,
    container_cells_made,
    hold_column,
    id_assignments,
    instance_changes,
    queue_agent_write,
    release_column,
)
from .base import instance_dict, settle_bindings, write_hooks
from .population import Population

# Below this many called agents, holding the columns costs more than it
# saves.
_MIN_AGENTS = 64
# A sweep holds the columns of every agent in the model's agent list, at about
# a tenth of what it saves on each called agent; a call of fewer agents than
# this share of the list reads and writes through the descriptors.
_MIN_SHARE = 8

# A sweep writes a held column back whole when at least one in this many of
# its values changed (see _Sweep.end).
_WHOLE_SHARE = 4

# Column types, each with the Python types of values that a column of the
# type holds as they are. When only some of a column's values changed and
# all of them have these types, writing the changed values keeps the column's
# type (``ambr._dtypes.partial_write_dtype``), so the whole column, which
# also holds the unchanged values, can take their place (see _Sweep.end).
# Polars converts other values to the column's type without a check, as the
# number 4 to the string "4", where a write of them changes the type.
_KEPT_TYPES: Tuple[Tuple[Any, FrozenSet[type]], ...] = (
    (pl.Int64, frozenset({int, np.int64, type(None)})),
    (pl.Float64, frozenset({float, int, np.float64, type(None)})),
    (pl.Boolean, frozenset({bool, np.bool_, type(None)})),
    # pl.Utf8 is an alias of pl.String in every supported Polars version.
    (pl.Utf8, frozenset({str, type(None)})),
)


def _kept_types(dtype: Any) -> Optional[FrozenSet[type]]:
    """The Python types a ``dtype`` column holds as they are (see _KEPT_TYPES)."""
    for column_type, kinds in _KEPT_TYPES:
        if dtype == column_type:
            return kinds
    return None

# The names in the code of each (class, method) and of the class's methods
# and properties that it names, with the method they were found for.
_NAMES: "weakref.WeakKeyDictionary[type, Dict[str, Tuple[Any, FrozenSet[str]]]]" = (
    weakref.WeakKeyDictionary()
)


def _loadable(dtype: Any) -> bool:
    """Whether a column holds numbers, booleans or strings."""
    return dtype.is_numeric() or dtype == pl.Boolean or dtype == pl.Utf8


def _functions(value: Any) -> List[Any]:
    """The Python functions behind a class attribute."""
    if isinstance(value, property):
        found = [value.fget, value.fset, value.fdel]
    else:
        found = [getattr(value, "__func__", value)]
    return [f for f in found if isinstance(f, types.FunctionType)]


def _definitions(cls: type, name: str) -> List[Any]:
    """The functions behind ``name`` in each class of ``cls.__mro__``.

    ``super().<name>()`` calls reach the definitions after the first.
    """
    found: List[Any] = []
    for klass in cls.__mro__:
        value = klass.__dict__.get(name, _MISSING)
        if value is not _MISSING:
            found.extend(_functions(value))
    return found


def _method_names(cls: type, method_name: str) -> FrozenSet[str]:
    """Every name in the code of ``cls.<method_name>`` and of the class methods it names.

    The code includes the definitions in base classes, which ``super()``
    calls reach. The columns among these names are the ones a sweep holds;
    a column read only by a function defined outside the class reads and
    writes through its ``_Column``, which gives the same values.
    """
    method = class_attribute(cls, method_name, None)
    per_class = _NAMES.get(cls)
    if per_class is None:
        per_class = _NAMES.setdefault(cls, {})
    cached = per_class.get(method_name)
    if cached is not None and cached[0] is method:
        return cached[1]
    names: set = set()
    seen_codes: set = set()
    seen_names: set = set()
    pending = _definitions(cls, method_name)
    while pending:
        codes = [pending.pop().__code__]
        while codes:
            code = codes.pop()
            if code in seen_codes:
                continue
            seen_codes.add(code)
            for name in code.co_names:
                names.add(name)
                if name not in seen_names:
                    seen_names.add(name)
                    pending.extend(_definitions(cls, name))
            codes.extend(const for const in code.co_consts if isinstance(const, types.CodeType))
    result = frozenset(names)
    per_class[method_name] = (method, result)
    return result


def _subclasses(cls: type) -> List[type]:
    """``cls`` and every class that inherits from it."""
    found = [cls]
    for klass in found:
        found.extend(sub for sub in type.__subclasses__(klass) if sub not in found)
    return found


def _plan(classes: set, name: str) -> Optional[Tuple[Dict[type, _Column], Dict[type, _Column]]]:
    """How a sweep holds column ``name``: ``(held, swaps)``, or None.

    ``held`` maps each class whose agents the sweep loads to the ``_Column``
    its registry holds, and ``swaps`` maps each class whose dict holds a
    ``_Column`` for ``name`` in their MROs to that descriptor, which the sweep
    switches to ``_SweepColumn``. None unless each class reads the name
    through the descriptor its registry holds, that descriptor is the one of
    this name (a descriptor copied into a class under another name reads its
    own column, and can hold one column's values at a time), no class in
    their MROs has a plain value under the name, and every class that can
    reach a switched descriptor hashes and compares its agents by identity
    (the held values are keyed by agent).
    """
    held: Dict[type, _Column] = {}
    for cls in classes:
        column = _state(cls, name)
        found = next((value for _klass, value in class_values(cls, name)), _MISSING)
        if type(found) is not _Column:
            if type(column) is _Column:
                return None
            continue
        if column is not found or found.name != name or not cls.__dict__["_ambr_columns"][2]:
            return None
        if _class_lookup(cls, name) is not _MISSING:
            return None
        held[cls] = found
    if not held:
        return None
    swaps: Dict[type, _Column] = {}
    for cls in held:
        for klass, found in class_values(cls, name):
            if type(found) is _Column:
                if found.name != name:
                    return None
                swaps[klass] = found
    for owner in swaps:
        for klass in _subclasses(owner):
            if klass.__hash__ is not object.__hash__ or klass.__eq__ is not object.__eq__:
                return None
    return held, swaps


class _Sweep:
    """The columns one sweep holds, and how to put them back."""

    __slots__ = ("model", "root", "population", "thread", "restore", "held", "noted")

    def __init__(self, model: Any, root: Any, population: Any) -> None:
        self.model = model
        self.root = root
        self.population = population
        # The thread that began the sweep and has ``base.sweep_claim``.
        self.thread = get_ident()
        # The descriptors to give the class _Column back.
        self.restore: List[_Column] = []
        # (name, values, ids, snapshot, and when every row is held in order,
        # the table's ids and the table; the agents written, one per write)
        self.held: List[Tuple[str, _HeldValues, List[Any], List[Any], Any, Any, List[Any]]] = []
        # By held column, when a grid's helper was called in the sweep: how
        # many writes the last call found, and the values the calls found.
        self.noted: Optional[List[List[Any]]] = None

    def note(self) -> None:
        """Note the values written so far, at a call of a grid's helper (see _NotedWrites)."""
        noted = self.noted
        if noted is None:
            noted = self.noted = [[0, []] for _ in self.held]
        for (_, values, _, _, _, _, written), column in zip(self.held, noted):
            count = column[0]
            if len(written) > count:
                for agent in written[count:]:
                    column[1].append((agent, values[agent]))
                column[0] = len(written)

    def _queue_notes(self, pending: Dict[str, Any]) -> None:
        """Put the notes of the sweep with the writes that it queued."""
        from .model import _noted

        population = self.model.__dict__["population"]
        waiting = population._waiting_writes
        if waiting is None or waiting[0] is not pending:
            waiting = population._waiting_writes = (pending, {}, weakref.ref(self.model))
        for (name, values, _, _, _, _, written), (count, found) in zip(self.held, self.noted or ()):
            writes = pending.get(name)
            if writes is None:
                continue
            if waiting[1].get(name) is not writes:
                pending[name] = waiting[1][name] = writes = _noted(writes)
            fresh = set(written[count:])
            writes.fresh = {instance_dict(agent)["id"] for agent in fresh}
            writes.replaced.extend(
                (instance_dict(agent)["id"], value) for agent, value in found
                if agent in fresh or value is not values[agent]
            )

    def end(self, part: Any = None) -> None:
        """Make the descriptors ``_Column`` again and queue the changed values.

        In a thread other than the sweep's own, only when ``part`` is the
        sweep's model, population or agent list (``ambr.base.end_active_sweep``).
        """
        if base._active_sweep is not self:
            return
        if self.thread != get_ident() and (
            part is None
            or (part is not self.model and part is not self.population and part is not self.root)
        ):
            return
        # The sweep stays the running one, with the claim, until all of it is
        # put back: after an exception part-way, a KeyboardInterrupt say, the
        # next call that ends the sweep does this again. Agent writes reach
        # the held values until the descriptors are back, so none is lost.
        try:
            for column in reversed(self.restore):
                release_column(column)
            _held_columns.clear()
            if "held" in write_hooks:
                write_hooks.remove("held")
            base._active_sweep = None
        finally:
            if base._active_sweep is not self:
                base.sweep_claim.pop(0, None)
        from .model import _ColumnWrites

        pending = self.model.__dict__["_pending_writes"]
        records = getattr(self.model.__dict__.get("population"), "_sweep_rewrites", None)
        for name, values, ids, snapshot, frame_ids, frame, written in self.held:
            new = list(values.values())
            changed = list(map(is_not, new, snapshot))
            count = changed.count(True)
            if written and count < len(new) and records is not None:
                # Writes that left the object the column held are not queued
                # below; keep a record of them until the flush (see ambr.base).
                records.append((self.model, pending, name, values, ids, new, changed, written))
            if not count:
                continue
            writes = pending.get(name)
            # When a quarter of the values or more changed, writing the whole
            # column costs less than writing them one by one. The pending
            # writes are the changed values, as below; the values that did not
            # change are the table's, so the flush writes the whole column
            # while the table is still ``frame`` (see _ColumnWrites), provided
            # that the column keeps its type: it does when one Series of all
            # the values has it and every value has a type the column holds
            # as it is (see _KEPT_TYPES).
            if writes is None and frame_ids is not None and count * _WHOLE_SHARE >= len(new):
                try:
                    column = written_series(name, new)
                except Exception:
                    column = None
                if column is not None:
                    if count == len(new):
                        pending[name] = _ColumnWrites(zip(ids, new), column, frame_ids)
                        continue
                    dtype = frame.schema[name]
                    kinds = _kept_types(dtype) if column.dtype == dtype else None
                    if kinds is not None and kinds.issuperset(map(type, new)):
                        pending[name] = _ColumnWrites(
                            compress(zip(ids, new), changed), column, frame_ids, frame
                        )
                        continue
            if writes is None:
                writes = pending.setdefault(name, {})
            pairs = compress(zip(ids, new), changed)
            if type(writes) is dict:
                writes.update(pairs)
            else:
                for agent_id, value in pairs:
                    writes[agent_id] = value
        if self.noted is not None:
            self._queue_notes(pending)


def _layout(state: Dict[str, Any], root_attrs: Dict[str, Any], agents: Any,
            tracked: Dict[Any, Any], model: Any, frame: Any) -> Any:
    """The agents' classes, instance dicts, ids and table rows, kept until one may change.

    Returns ``(stamp, classes, dicts, ids, rows, in_order)``, where
    ``in_order`` says that the agents hold the table's rows in order, or
    None when an agent has no row, is not the one tracked under its id, or
    is bound to another model. ``rows`` is None while the model has no
    id-to-row index (see below).
    """
    changes = getattr(agents, "changes", None)
    version = state.get("_id_version")
    arange = state.get("_ids_arange_cache")
    positions = state.get("_id_pos_cache")
    stamp = (changes, id_assignments(), instance_changes(), version, arange, positions,
             frame.height, len(tracked))
    cached = root_attrs.get("_ambr_sweep_layout")
    if changes is not None and cached is not None and cached[0] is agents and cached[1] == stamp:
        return cached[1:]
    try:
        dicts = list(map(instance_dict, agents))
    except TypeError:
        return None
    ids = [attrs.get("id") for attrs in dicts]
    # An agent bound to another model, or to none, reads and writes there.
    if any(map(is_not, map(dict.get, dicts, repeat("model")), repeat(model))):
        return None
    try:
        if any(map(is_not, map(tracked.get, ids), agents)):
            return None
        id_array = np.fromiter(ids, dtype=np.int64, count=len(ids))
    except (TypeError, ValueError, OverflowError):
        return None
    # The rows a read of each agent uses (see ambr._id_index.resolve_position),
    # from the model's id caches. Filling those caches here would change which
    # rows later reads and flushes use after a table edited outside the write
    # API. Without them, and unless the agents hold the table's rows in
    # order, _hold holds only columns that every agent has a pending write
    # of: a read of such a column returns the write and does not use the
    # table.
    height = frame.height
    rows: Any
    if arange == (version, True):
        if len(ids) and (int(id_array.min()) < 0 or int(id_array.max()) >= height):
            return None
        rows = id_array
    elif positions is not None and positions[0] == version:
        try:
            rows = np.fromiter(map(positions[1].__getitem__, ids), dtype=np.int64, count=len(ids))
        except (KeyError, TypeError):
            return None
        if len(ids) and (int(rows.min()) < 0 or int(rows.max()) >= height):
            return None
    elif len(ids) == height and len(set(ids)) == height and frame["id"].to_list() == ids:
        # No id-to-row index yet, as after agents were added or removed, and
        # the agents hold the table's rows in order: each agent's row is its
        # place in the list, which is the row that a read finds when it
        # builds the index from this table. The index itself stays unbuilt.
        rows = np.arange(height, dtype=np.int64)
    else:
        rows = None
    in_order = rows is not None and len(ids) == height and bool((rows == np.arange(height)).all())
    layout = (stamp, set(map(type, agents)), dicts, ids,
              None if rows is None else rows.tolist(), in_order)
    if changes is not None:
        root_attrs["_ambr_sweep_layout"] = (agents, *layout)
    return layout


def begin(
    model: Any,
    method_name: str,
    count: int,
    only: Optional[Iterable[str]] = None,
) -> Optional[_Sweep]:
    """Start holding the columns ``method_name`` names, or return None.

    ``count`` is the number of agents the sweep calls. ``only`` names the
    columns to consider instead of the names in ``method_name``. Returns
    None unless ``count`` is at least ``_MIN_AGENTS`` and one
    ``_MIN_SHARE``-th of the model's agent list, the model runs on the CPU,
    queues writes with ``queue_agent_write``, keeps a ``Population`` whose
    table has a row for each agent in its agent list, the method names a
    column of numbers, booleans or strings that ``_plan`` accepts, and no
    sweep is already running. While the model has no id-to-row index,
    only columns that every agent has a pending write of are held. When no
    sweep is running, a named column that exists only in ``_pending_writes``
    is written into the table first. A running sweep is left unchanged.
    """
    state = getattr(model, "__dict__", None)
    if type(state) is not dict:
        return None
    root = state.get("agents")
    root_attrs = getattr(root, "__dict__", None)
    if root_attrs is None:
        return None
    agents = root_attrs.get("_agent_objects")
    tracked = root_attrs.get("_agents_by_id")
    if agents is None or tracked is None or count < _MIN_AGENTS or count * _MIN_SHARE < len(agents):
        return None
    execution = state.get("_execution")
    if execution is not None and (execution.tracked_agents or execution.config.device != "cpu"):
        return None
    if "_queue_write" in state or getattr(type(model), "_queue_write", None) is not queue_agent_write:
        return None
    population = state.get("population")
    if type(population) is not Population:
        return None
    if population._added:
        population._write_added()
    frame = population._data
    schema = frame.schema
    if not frame.height or "id" not in schema:
        return None

    layout = _layout(state, root_attrs, agents, tracked, model, frame)
    if layout is None:
        return None
    stamp, classes, dicts, ids, rows, in_order = layout
    if only is None:
        names: set = set()
        for cls in classes:
            names |= _method_names(cls, method_name)
    else:
        names = set(only)
    # A named column that exists only in ``_pending_writes`` joins the schema
    # here, so the sweep can hold it. The flush ends a running sweep, so it
    # waits until none is up. Other queued columns stay queued.
    pending = state.get("_pending_writes")
    if pending and base._active_sweep is None:
        missing = [
            name for name in names
            if name in pending and name not in schema and name != "id"
            and not name.startswith("_")
            and name not in _AGENT_PROTECTED_ATTRS and name not in _MEMORY_NAMES
        ]
        if missing:
            model._flush_pending_writes(columns=missing)
            frame = population._data
            schema = frame.schema
            if not frame.height or "id" not in schema:
                return None
            layout = _layout(state, root_attrs, agents, tracked, model, frame)
            if layout is None:
                return None
            stamp, classes, dicts, ids, rows, in_order = layout
    columns = [
        name for name in sorted(names)
        if name in schema and name != "id" and not name.startswith("_")
        and name not in _AGENT_PROTECTED_ATTRS and name not in _MEMORY_NAMES
        and _loadable(schema[name])
    ]
    if not columns:
        return None

    # The claim is taken before the classes are checked, so that a class made
    # or an agent created in another thread from here on finds it taken (see
    # ambr.agent._stand_apart), and kept until the sweep's end. Not waited
    # for: the thread that has it may itself be waiting for this one. An
    # exception at any point from here on, a KeyboardInterrupt included,
    # leaves the columns and the claim free, or the sweep for this thread's
    # next call to end.
    me = get_ident()
    claim = base.sweep_claim
    sweep = None
    kept = False
    try:
        # None too while a sweep of this thread still runs: the caller did
        # not end it.
        if claim.setdefault(0, me) != me or base._active_sweep is not None:
            return None
        plans = []
        for name in columns:
            plan = _plan(classes, name)
            if plan is not None:
                plans.append((name, *plan))
        if plans:
            sweep = base._active_sweep = _Sweep(model, root, population)
            for name, held, swaps in plans:
                _hold(sweep, frame, name, held, swaps, classes, agents, dicts, ids, rows,
                      in_order, root_attrs, stamp)
        kept = sweep is not None and bool(sweep.held)
        return sweep if kept else None
    finally:
        if not kept:
            if sweep is not None:
                sweep.end()
            _give_up_claim(me)


def callable_names(fn: Any) -> FrozenSet[str]:
    """Every name in ``fn``'s code, including code objects nested in its constants.

    A generator expression such as ``max(a.wealth for a in m.agents)`` keeps
    ``wealth`` on the nested code object, not on the lambda itself. A
    ``functools.partial`` and a bound method contribute the function they
    wrap. A callable with no code object contributes nothing.
    """
    import functools

    found: set = set()
    seen: set = set()
    stack = [fn]
    codes: List[Any] = []
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        code = getattr(current, "__code__", None)
        if isinstance(code, types.CodeType):
            codes.append(code)
        inner = getattr(current, "__func__", None)
        if inner is not None:
            stack.append(inner)
        wrapped = getattr(current, "__wrapped__", None)
        if wrapped is not None:
            stack.append(wrapped)
        if isinstance(current, functools.partial):
            stack.append(current.func)
    seen_codes: set = set()
    while codes:
        code = codes.pop()
        if code in seen_codes:
            continue
        seen_codes.add(code)
        found.update(code.co_names)
        codes.extend(const for const in code.co_consts if isinstance(const, types.CodeType))
    return frozenset(found)


def begin_names(model: Any, names: Iterable[str]) -> Optional[_Sweep]:
    """Hold the loadable agent columns among ``names`` for one sweep.

    The caller ends the sweep. Returns None when :func:`begin` would: too
    few agents, a running sweep, an active claim, or no column in ``names``
    that the sweep can hold. An agent the sweep did not load ends the sweep
    on read, and a raised reporter is ended by the caller.
    """
    state = getattr(model, "__dict__", None)
    if type(state) is not dict:
        return None
    root = state.get("agents")
    roster = getattr(root, "_agent_objects", None) if root is not None else None
    count = 0 if roster is None else len(roster)
    return begin(model, "", count, only=names)


def _give_up_claim(me: int) -> None:
    """Free the claim if it is this thread's and no sweep goes with it."""
    claim = base.sweep_claim
    if claim.get(0) == me and base._active_sweep is None:
        del claim[0]


def _hold(sweep: _Sweep, frame: Any, name: str, held: Dict[type, _Column],
          swaps: Dict[type, _Column], classes: set, agents: Any, dicts: List[Any],
          ids: List[Any], rows: Optional[List[int]], in_order: bool,
          root_attrs: Dict[str, Any], stamp: Any) -> None:
    """Hold column ``name`` for the agents of the ``held`` classes."""
    # Writes of held columns skip ``settle_bindings``: store any values that
    # batches left before the sweep can write the instances.
    settle_bindings()
    if len(held) == len(classes):
        members, member_dicts, member_ids, member_rows = agents, dicts, ids, rows
        whole = in_order
    else:
        keep = [type(agent) in held for agent in agents]
        members = list(compress(agents, keep))
        member_dicts = list(compress(dicts, keep))
        member_ids = list(compress(ids, keep))
        member_rows = None if rows is None else list(compress(rows, keep))
        whole = False
    # A read returns a callable that the instance holds under the name; such
    # a column stays with its _Column. Only counted instance changes store
    # callables, so a column found free of them stays so until the next one.
    checked = root_attrs.setdefault("_ambr_sweep_checked", {})
    if checked.get(name) != stamp:
        kinds = set(map(type, map(dict.get, member_dicts, repeat(name))))
        if not kinds <= _HOST_TYPES and any(
            value is not None and type(value) not in _HOST_TYPES and callable(value)
            for value in map(dict.get, member_dicts, repeat(name))
        ):
            return
        checked[name] = stamp
    # A write drops the container cell kept under the name (see
    # _read_container_cell); leave a column with such cells to its _Column.
    if container_cells_made() and any(
        name in cells
        for cells in map(dict.get, member_dicts, repeat("_ambr_container_cells"))
        if cells
    ):
        return
    writes = sweep.model.__dict__["_pending_writes"].get(name)
    if member_rows is None:
        # No id-to-row index: each agent must read its pending write.
        if not writes:
            return
        try:
            snapshot = list(map(writes.__getitem__, member_ids))
        except (KeyError, TypeError):
            return
    else:
        cells = frame.get_column(name).to_list()
        snapshot = cells if whole else [cells[row] for row in member_rows]
    if writes and member_rows is not None:
        if whole:
            snapshot = list(snapshot)
        position = {agent_id: i for i, agent_id in enumerate(member_ids)}
        for agent_id, value in writes.items():
            i = position.get(agent_id)
            if i is not None:
                snapshot[i] = value
    # The last sweep's values for these agents, in their order, if nothing
    # has changed which agents the model holds: updating them costs half as
    # much as building a dict.
    kept = root_attrs.get("_ambr_sweep_values")
    if kept is None or kept[0] != stamp:
        kept = (stamp, {})
        root_attrs["_ambr_sweep_values"] = kept
    classes_held = frozenset(held)
    previous = kept[1].get(name)
    if previous is not None and previous[0] == classes_held:
        values = previous[1]
        values.update(zip(members, snapshot))
    else:
        values = _HeldValues(zip(members, snapshot))
        kept[1][name] = (classes_held, values)
    values.column = next(iter(swaps.values()))
    # Values for every row in the table's order: the flush writes them as one
    # column while the table has these ids in this order.
    written: List[Any] = []
    sweep.held.append((name, values, member_ids, snapshot, frame["id"] if whole else None,
                       frame if whole else None, written))
    # Listed before it is switched, so that an interrupt between the two
    # still switches it back.
    for column in swaps.values():
        sweep.restore.append(column)
        hold_column(column, values)
    _held_columns[name] = (values, classes_held, written.append)
    if "held" not in write_hooks:
        write_hooks.append("held")
