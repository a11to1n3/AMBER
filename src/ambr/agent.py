from operator import index as integer_index
import threading
from inspect import getattr_static
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Dict, Iterable, Optional, Tuple

import polars as pl

from .base import BaseAgent, instance_dict, set_instance_dict
from ._deprecation import warn_deprecated
from ._id_index import resolve_position
from ._keyed_rng import keyed_uniform
from .execution import sync_agent_writes, sync_device_column_to_frame
from .gpu import host_value
from .population import Population

if TYPE_CHECKING:
    from .model import Model

# Every name declared as an ambr.Memory by some model. Attribute access
# checks the model's own memories only for these names.
_MEMORY_NAMES: set = set()

# Names that are set during __init__ or are internal and should NOT be
# routed to the DataFrame when assigned on a Python Agent instance.
_AGENT_PROTECTED_ATTRS = frozenset({"model", "id", "p"})

# Number of assignments to ``agent.id`` so far. AgentList keeps the ids of
# its agents between calls and rebuilds them when this number changes.
_id_assignments = 0


def id_assignments() -> int:
    """How many times an agent's ``id`` has been assigned in this process."""
    return _id_assignments


# Number of agent instance changes that can decide whether a batched sweep
# may run (see ``ambr._auto_batch``): assigning ``id``, ``model``,
# ``__class__`` or ``__dict__``, adding an instance attribute, assigning a
# callable, deleting an attribute, and the framework's bulk rewrites of
# instance attributes. A sweep keeps its per-agent checks until it changes.
# ``object.__setattr__(agent, ...)`` and writes to ``agent.__dict__`` entries
# bypass this count.
_instance_changes = 0
_IDENTITY_NAMES = frozenset({"id", "model"})


def instance_changes() -> int:
    """How many agent instance changes the batched sweeps have to recheck."""
    return _instance_changes


def note_instance_change() -> None:
    """Record a framework rewrite of agent instance attributes."""
    global _instance_changes
    _instance_changes += 1


def _read_container_cell(attrs, name, column, position, value):
    """Reuse a Python container while its committed cell is unchanged."""
    is_list = isinstance(value, pl.Series)
    cell = column.slice(position, 1)
    cells = attrs.setdefault("_ambr_container_cells", {})
    previous = cells.get(name)
    original = attrs.get(name)
    if isinstance(original, list if is_list else dict):
        if previous is None:
            try:
                previous = pl.Series(name, [original], dtype=cell.dtype, strict=False)
            except (TypeError, ValueError, pl.exceptions.PolarsError):
                previous = None
        if previous is not None and previous.dtype == cell.dtype and previous.equals(cell):
            cells[name] = cell
            return original
    if is_list:
        value = value.to_list()
    cells[name] = cell
    if name not in attrs:
        note_instance_change()
    attrs[name] = value
    return value


def _plain_getattr(obj: Any, name: str) -> Any:
    """``getattr(obj, name, None)`` that skips a Python-level ``__getattribute__``."""
    try:
        return object.__getattribute__(obj, name)
    except AttributeError:
        return getattr(obj, name, None)


_MISSING: Any = object()
_NO_ATTRS: Any = MappingProxyType({})


class _FrameReadCache:
    """Column names, height and, after repeated reads, Python column lists of one frame.

    The model replaces its frame object on every write, so the cache is valid
    while ``frame`` is the model's current frame, unless the frame was handed
    to code outside AMBER (``model.agents_df``, run results), which can edit it
    in place. Such a frame is ``live``: its names, height and cells are read
    from the frame on every access.
    A column becomes a Python list after ``LIST_AFTER`` reads of the frame, so a
    frame replaced after every few reads is never converted. Frames with more
    than ``LIST_MAX_ROWS`` rows are read cell by cell, which keeps the memory a
    list costs (about 32 bytes per float value) bounded.
    """

    __slots__ = (
        "frame", "live", "columns", "height", "lists", "reads",
        "population", "root", "tracked", "arange",
    )
    LIST_AFTER = 64
    LIST_MAX_ROWS = 1_000_000

    def __init__(self, frame: pl.DataFrame, live: bool = False) -> None:
        self.frame = frame
        self.live = live
        self.columns = frozenset(frame.columns)
        self.height = frame.height
        self.lists: dict = {}
        self.reads = 0
        # What the fast read in _Column.__get__ checks is still current: the
        # Population holding ``frame``, the agent list and its id index, and
        # the model's "ids are 0..N-1" marker for this frame.
        self.population: Any = _MISSING
        self.root: Any = _MISSING
        self.tracked: Any = _NO_ATTRS
        self.arange: Any = _MISSING

    def item(self, position: int, name: str) -> Any:
        """Read a cell of a frame that is not ``live``."""
        values = self.lists.get(name)
        if values is not None:
            return values[position]
        self.reads += 1
        if self.reads >= self.LIST_AFTER and self.height <= self.LIST_MAX_ROWS:
            column = self.frame.get_column(name)
            if not column.dtype.is_nested():
                values = self.lists[name] = column.to_list()
                return values[position]
        return self.frame.item(position, name)


def _class_lookup(cls: type, name: str) -> Any:
    """What the class defines under ``name``, leaving out AMBER's column descriptors."""
    for klass in cls.__mro__:
        value = klass.__dict__.get(name, _MISSING)
        if type(value) is _Column:
            value = value.default
        if value is not _MISSING:
            return value
    return _MISSING


def class_attribute(cls: type, name: str, default: Any = None) -> Any:
    """``inspect.getattr_static(cls, name, default)``, leaving out AMBER's column descriptors."""
    value = getattr_static(cls, name, default)
    if type(value) is _Column:
        value = _class_lookup(cls, name)
        if value is _MISSING:
            value = getattr_static(type(cls), name, default)
    return value


def _fallback(agent: Any, attrs: Dict[str, Any], name: str, column: Optional["_Column"]) -> Any:
    """The instance value, else the class value: an ordinary lookup without the column."""
    if name in attrs:
        return attrs[name]
    cls = type(agent)
    if column is not None and column.default is not _MISSING:
        value = column.default
    else:
        value = _class_lookup(cls, name)
    if value is _MISSING:
        raise AttributeError(f"{cls.__name__!r} object has no attribute {name!r}")
    get = getattr(type(value), "__get__", None)
    return value if get is None else get(value, agent, cls)


def _read(agent: Any, attrs: Dict[str, Any], name: str, column: Optional["_Column"]) -> Any:
    """Read ``name`` for ``agent``: a memory view, a pending write, the agent table, or the instance.

    ``column`` is the descriptor being read, or None when ``__getattr__`` asks
    whether ``name`` has a value; then ``_MISSING`` replaces the ordinary lookup.
    """
    model: Any = attrs.get("model")
    agent_id: Any = attrs.get("id")
    model_attrs = getattr(model, "__dict__", _NO_ATTRS)
    if name in _MEMORY_NAMES and not getattr(_RAW_READS, "active", False):
        declared = model_attrs.get("_memories")
        if declared and name in declared:
            from .memory import AgentMemory

            return AgentMemory(agent, declared[name])
    root = model_attrs.get("agents")
    tracked = getattr(root, "__dict__", _NO_ATTRS).get("_agents_by_id", _NO_ATTRS)
    if tracked.get(agent_id) is agent:
        pending = model_attrs["_pending_writes"].get(name)
        if pending is not None and agent_id in pending:
            value = pending[agent_id]
        else:
            execution = model_attrs.get("_execution")
            if execution is not None and execution.tracked_agents and name in execution.dirty_columns:
                sync_device_column_to_frame(model, name)
            frame = model_attrs["population"].data
            cache = model_attrs.get("_ambr_read_cache")
            if cache is None or cache.frame is not frame:
                cache = _FrameReadCache(
                    frame, model_attrs.get("_ambr_handed_out_frame_id") == id(frame)
                )
                population = model_attrs["population"]
                if type(population) is Population:
                    cache.population = population
                cache.root = root
                cache.tracked = tracked
                model_attrs["_ambr_read_cache"] = cache
            live = cache.live
            if live:
                columns = frame.columns
                height = frame.height
            else:
                columns = cache.columns
                height = cache.height
            if not height or "id" not in columns:
                return _MISSING if column is None else _fallback(agent, attrs, name, column)
            if name not in columns:
                if name in attrs:
                    raise AttributeError(f"Tracked column {name!r} does not exist")
                return _MISSING if column is None else _fallback(agent, attrs, name, column)
            try:
                if model_attrs.get("_ids_arange_cache") == (model_attrs["_id_version"], True):
                    position = int(agent_id)
                    if not 0 <= position < height:
                        raise KeyError(agent_id)
                else:
                    position = resolve_position(model, frame, agent_id)
                marker = model_attrs.get("_ids_arange_cache")
                if marker == (model_attrs["_id_version"], True):
                    cache.arange = marker
                value = frame.item(position, name) if live else cache.item(position, name)
            except (KeyError, IndexError):
                return _MISSING if column is None else _fallback(agent, attrs, name, column)
            # Polars materializes nested cells as new objects. Keep mutable
            # Python state created on the instance usable in ordinary methods.
            if isinstance(value, (pl.Series, dict)):
                frame_column = frame[name]
                if frame_column.dtype.base_type() in (pl.List, pl.Array, pl.Struct):
                    value = _read_container_cell(attrs, name, frame_column, position, value)
    elif column is None:
        return _MISSING
    else:
        value = _fallback(agent, attrs, name, column)

    monitor = model_attrs.get("_contract")
    if monitor is not None and monitor.active:
        monitor.record_activation_read(name, agent_id)
    return value


def _no_column(attrs: Dict[str, Any], name: str) -> bool:
    """Whether ``_read`` would find no value of ``name``: the model's current
    cached table has no such column, no agent has a pending write of it, and
    it is not a memory."""
    try:
        model_attrs = attrs["model"].__dict__
        cache = model_attrs["_ambr_read_cache"]
        execution = model_attrs.get("_execution")
        return (
            not cache.live
            and name not in cache.columns
            and name not in _MEMORY_NAMES
            and name not in model_attrs["_pending_writes"]
            and (execution is None or not execution.tracked_agents)
            and model_attrs.get("population") is cache.population
            and cache.population._data is cache.frame
        )
    except (KeyError, AttributeError):
        return False


class _Column:
    """An agent attribute stored in the agent table: a data descriptor on the agent class.

    A read returns, in order: a callable the instance holds under the name, a
    declared memory's view, the agent's pending write, its cell in the agent
    table, and otherwise the instance value or the class value. ``default`` is
    the plain class value the descriptor replaced on its class, if any.
    """

    __slots__ = ("name", "default")

    def __init__(self, name: str, default: Any = _MISSING) -> None:
        self.name = name
        self.default = default

    def __get__(self, agent: Any, owner: Optional[type] = None) -> Any:
        if agent is None:
            cls = owner if owner is not None else Agent
            value = self.default
            if value is _MISSING:
                value = _class_lookup(cls, self.name)
            if value is _MISSING:
                raise AttributeError(f"type object {cls.__name__!r} has no attribute {self.name!r}")
            get = getattr(type(value), "__get__", None)
            return value if get is None else get(value, None, cls)
        attrs = instance_dict(agent)
        name = self.name
        value = attrs.get(name)
        if value is not None and callable(value):
            return value
        # Fast path, equal to _read when every check holds: a tracked agent,
        # not a memory, no GPU columns to sync, and its pending write, its
        # cell in a cached column of the model's current frame (ids 0..N-1),
        # or, when that frame has no such column, the instance or class value.
        try:
            model_attrs = attrs["model"].__dict__
            cache = model_attrs["_ambr_read_cache"]
        except (KeyError, AttributeError):
            return _read(agent, attrs, name, self)
        agent_id = attrs.get("id")
        if (
            model_attrs.get("agents") is not cache.root
            or cache.tracked.get(agent_id) is not agent
            or name in _MEMORY_NAMES
        ):
            return _read(agent, attrs, name, self)
        pending = model_attrs["_pending_writes"].get(name)
        if pending is not None and agent_id in pending:
            value = pending[agent_id]
        else:
            execution = model_attrs.get("_execution")
            if (
                (execution is not None and execution.tracked_agents)
                or model_attrs.get("population") is not cache.population
                or cache.population._data is not cache.frame
            ):
                return _read(agent, attrs, name, self)
            values = cache.lists.get(name)
            if values is None:
                columns = cache.columns
                if cache.live or (name in columns and cache.height and "id" in columns):
                    return _read(agent, attrs, name, self)
                # No column of this name: a class value such as ``speed = 2``.
                if name in attrs and cache.height and "id" in columns:
                    raise AttributeError(f"Tracked column {name!r} does not exist")
                return _fallback(agent, attrs, name, self)
            if (
                model_attrs.get("_ids_arange_cache") is not cache.arange
                or type(agent_id) is not int
                or agent_id < 0
            ):
                return _read(agent, attrs, name, self)
            try:
                value = values[agent_id]
            except IndexError:
                return _read(agent, attrs, name, self)
        monitor = model_attrs.get("_contract")
        if monitor is not None and monitor.active:
            monitor.record_activation_read(name, agent_id)
        return value

    def __set__(self, agent: Any, value: Any) -> None:
        instance_dict(agent)[self.name] = value

    def __delete__(self, agent: Any) -> None:
        attrs = instance_dict(agent)
        if self.name not in attrs:
            raise AttributeError(self.name)
        del attrs[self.name]

    def __repr__(self) -> str:
        return f"<agent column {self.name!r}>"


# Marks a name the class does not define, so it can become a column descriptor.
_UNDEFINED: Any = object()


def _registry(cls: type) -> Dict[str, Any]:
    """The column state of each attribute name seen on ``cls``.

    A ``_Column`` reads the name through the agent table, None means the class
    defines the name itself (a method, property or other descriptor), and
    ``_UNDEFINED`` means neither yet. Creating the registry replaces each plain
    class value, such as ``energy = 10``, with a column descriptor, so that a
    column of that name is read from the agent table, not from the class.
    """
    entry = getattr(cls, "_ambr_columns", None)
    if entry is not None and entry[0] is cls:
        return entry[1]
    registry: Dict[str, Any] = {}
    # Writes take ``model`` and ``id`` from the instance unless the class
    # defines either, for example as a property.
    plain_identity = getattr(cls, "model", None) is None and getattr(cls, "id", None) is None
    type.__setattr__(cls, "_ambr_columns", (cls, registry, plain_identity))
    for klass in cls.__mro__:
        if klass is Agent or klass is BaseAgent or klass is object:
            continue
        for name in list(vars(klass)):
            if (
                type(name) is str and not name.startswith("_")
                and name not in _AGENT_PROTECTED_ATTRS and name not in registry
            ):
                ensure_column(cls, name)
    return registry


def _state(cls: type, name: str) -> Any:
    """The registry state of ``name`` on ``cls``, computed without installing a descriptor."""
    registry = _registry(cls)
    state = registry.get(name, _MISSING)
    if state is _MISSING:
        found = _MISSING
        for klass in cls.__mro__:
            found = klass.__dict__.get(name, _MISSING)
            if found is not _MISSING:
                break
        if type(found) is _Column:
            state = found
        elif found is _MISSING or (name == "draw" and found is _AGENT_DRAW) or not (
            isinstance(found, property) or hasattr(found, "__get__")
        ):
            state = _UNDEFINED
        else:
            state = None
        registry[name] = state
    return state


def ensure_column(cls: type, name: str) -> Optional[_Column]:
    """Make attribute ``name`` of ``cls`` agents read through the agent table.

    Returns the column descriptor, or None when the class defines ``name``
    itself (a method, property or other descriptor), which then keeps
    ordinary attribute lookup.
    """
    if name in _AGENT_PROTECTED_ATTRS or name.startswith("_"):
        return None
    state = _state(cls, name)
    if state is not _UNDEFINED:
        return state
    column = _Column(name, cls.__dict__.get(name, _MISSING))
    type.__setattr__(cls, name, column)
    _registry(cls)[name] = column
    return column


def ensure_columns(cls: type, names: Iterable[str]) -> None:
    """Call :func:`ensure_column` for each of ``names`` not yet a column of ``cls``."""
    registry = _registry(cls)
    for name in names:
        if type(registry.get(name)) is not _Column:
            ensure_column(cls, name)


# Values host_value returns unchanged.
_HOST_TYPES = frozenset({float, int, bool, str, type(None)})


def queue_agent_write(self: Any, column: str, agent_id: Any, value: Any) -> None:
    """``Model._queue_write``: buffer one agent attribute write until the next flush."""
    state = object.__getattribute__(self, "__dict__")
    state["_pending_writes"].setdefault(column, {})[agent_id] = value
    # Contract: count ordinary writes per (column, id) within a step so a
    # second write to an already-written cell (which the buffer would
    # silently clobber) is detectable as a partial-map conflict.
    contract = state["_contract"]
    if contract.active:
        contract.record_buffered_write(column, agent_id)


class Agent(BaseAgent):
    """Base class for all agents in the simulation.

    .. note::

        Setting an attribute on a Python ``Agent`` instance (e.g.
        ``agent.wealth = 5``) automatically queues a write to the
        underlying columnar DataFrame. This keeps the Python objects
        and the columnar store in sync — you can freely mix OOP-style
        attribute access with the view API (``model.agents.wealth``).
        Assign a list or dict after mutating it in place to publish the
        new value to the columnar store.
        Internal attributes (``model``, ``id``, ``p``, anything
        starting with ``_``) are stored on the instance only.

        An attribute stored in the agent table is read through a descriptor
        that AMBER puts on the agent class under the column's name, so
        ``vars(AgentClass)`` lists one per column. A plain class value of
        that name, such as ``energy = 10``, is still what
        ``AgentClass.energy`` returns and what agents read until the table
        has a column of that name, and so does ``super().energy`` in a
        subclass method. Methods and properties keep ordinary attribute
        lookup.
    """

    if TYPE_CHECKING:
        model: Model

    # (class, column state of each attribute name, whether the class leaves
    # ``model`` and ``id`` to the instance); see _registry.
    _ambr_columns: ClassVar[Tuple[type, Dict[str, Any], bool]]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _registry(cls)

    def __repr__(self):
        return f"Agent(id={self.id})"

    @property  # type: ignore[misc]
    def __dict__(self) -> Dict[str, Any]:  # type: ignore[override]
        """The instance attributes, after pending GPU writes reach them."""
        attrs = instance_dict(self)
        model = attrs.get("model")
        if model is not None:
            sync_agent_writes(model)
        return attrs

    @__dict__.setter
    def __dict__(self, value: Dict[str, Any]) -> None:
        set_instance_dict(self, value)

    def __getattr__(self, name: str) -> Any:
        # A column created without a Python write (a column write, an initial
        # value given to add_agents, an edit of the frame) has no descriptor
        # yet; give it one on first read.
        if (
            not name.startswith("_") and name not in _AGENT_PROTECTED_ATTRS
            and not _no_column(instance_dict(self), name)
        ):
            cls = type(self)
            if _state(cls, name) is _UNDEFINED:
                value = _read(self, instance_dict(self), name, None)
                if value is not _MISSING:
                    ensure_column(cls, name)
                    return value
        if name in ("random", "rng", "nprandom"):
            return getattr(self.model, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        """Route non-internal attribute writes to the DataFrame.

        * ``model``, ``id``, ``p`` — stored on the Python instance only.
        * Private names (``_`` prefix) — stored on the Python instance only.
        * Everything else is queued to the DataFrame. The instance copy is
          available during setup before the agent has a row.
        """
        global _id_assignments, _instance_changes
        attrs = instance_dict(self)
        # A new instance attribute can hide a method, and a callable value
        # stops a batch; both make batched sweeps check the agents again.
        changes_sweep = name not in attrs or callable(value)
        cls = type(self)
        entry = cls._ambr_columns
        column = entry[1].get(name) if entry[0] is cls else None
        if type(column) is not _Column:
            if name in _AGENT_PROTECTED_ATTRS or name.startswith("_"):
                object.__setattr__(self, name, value)
                if name == "id":
                    _id_assignments += 1
                if changes_sweep or name in _IDENTITY_NAMES:
                    _instance_changes += 1
                return
        if name in _MEMORY_NAMES:
            model = attrs.get("model")
            declared = getattr(model, "__dict__", _NO_ATTRS).get("_memories")
            if declared and name in declared:
                raise TypeError(
                    f"{name!r} is a memory; use agent.{name}.push(value) or agent.{name}.clear()"
                )
        if type(column) is not _Column:
            column = ensure_column(cls, name)
            entry = cls._ambr_columns
        if column is None:
            object.__setattr__(self, name, value)
        else:
            attrs[name] = value
        if changes_sweep:
            _instance_changes += 1
        cells = attrs.get("_ambr_container_cells")
        if cells is not None:
            cells.pop(name, None)
        if entry[0] is cls and entry[2] and "model" in attrs and "id" in attrs:
            model = attrs["model"]
            agent_id = attrs["id"]
            if getattr(type(model), "_queue_write", None) is queue_agent_write:
                model_attrs = model.__dict__
                if "_queue_write" not in model_attrs:
                    # queue_agent_write, inlined.
                    written = value if type(value) in _HOST_TYPES else host_value(value)
                    writes = model_attrs["_pending_writes"]
                    pending = writes.get(name)
                    if pending is None:
                        pending = writes.setdefault(name, {})
                    pending[agent_id] = written
                    contract = model_attrs["_contract"]
                    if contract.active:
                        contract.record_buffered_write(name, agent_id)
                        if contract.active:
                            contract.record_activation_write(name, agent_id, written)
                    return
        # Instance values unless the class overrides ``model`` or ``id``,
        # for example with a property.
        if "model" in attrs and getattr(cls, "model", None) is None:
            model = attrs["model"]
        else:
            model = getattr(self, "model", None)
        queue_write = _plain_getattr(model, "_queue_write")
        if queue_write is not None:
            if "id" in attrs and getattr(cls, "id", None) is None:
                agent_id = attrs["id"]
            else:
                agent_id = self.id
            # One host value for the queue and the monitor, so the race check
            # sees the written value of a device scalar, not an opaque array.
            written = host_value(value)
            queue_write(name, agent_id, written)
            monitor = _plain_getattr(model, "_contract")
            if monitor is not None and monitor.active:
                monitor.record_activation_write(name, agent_id, written)

    def __delattr__(self, name: str) -> None:
        global _id_assignments, _instance_changes
        object.__delattr__(self, name)
        if name == "id":
            _id_assignments += 1
        _instance_changes += 1

    def setup(self):
        """Override in subclasses to initialize agent attributes."""
        pass

    def draw(self, event: str, *, index: int = 0) -> float:
        """Return a uniform draw keyed by model seed, step, agent ID, event and index.

        Reusing a key returns the same value. Use distinct event names for
        distinct decisions, or different indices for multiple draws of one event.
        """
        if type(event) is not str or not event:
            raise ValueError("event must be a non-empty string")
        index = integer_index(index)
        if index < 0:
            raise ValueError("draw index must be non-negative")
        model = self.model
        aid = self.id
        seed, step = model._keyed_seed, model.t
        value = keyed_uniform(seed, step, aid, event, index)
        monitor = model._contract
        if monitor.active:
            monitor.record_keyed_draw(seed, step, aid, event, index, value)
        return value

    def scatter_add(self, **increments: Any) -> None:
        """Accumulate increments into this agent's columns."""
        self.model.agents.at[[self.id]].scatter_add(**increments)

    def scatter_max(self, **values: Any) -> None:
        """Take the maximum of each value and this agent's current column."""
        self.model.agents.at[[self.id]].scatter_max(**values)

    def record(self, name: str, value: Any):
        """Deprecated: assign the attribute directly (``agent.<name> = value``)."""
        warn_deprecated("Agent.record(name, value)", "agent.<name> = value")
        # Route through __setattr__ so instance cache and the write queue stay
        # consistent with direct assignment.
        setattr(self, name, value)

    def get_data(self) -> pl.DataFrame:
        """Return this agent's row as a 1-row DataFrame."""
        return self.model.agents_df.filter(pl.col('id') == self.id)

    def update_data(self, data: Dict[str, Any]):
        """Deprecated: assign attributes directly (``agent.<name> = value``)."""
        warn_deprecated("Agent.update_data(data)", "direct attribute assignment")
        for name, value in data.items():
            setattr(self, name, value)

    def get_neighbors(self, condition: Optional[pl.Expr] = None) -> pl.DataFrame:
        """Return all other agents, optionally filtered by ``condition``."""
        neighbors = self.model.agents_df.filter(pl.col('id') != self.id)
        if condition is not None:
            neighbors = neighbors.filter(condition)
        return neighbors


# Set while a memory reads its raw cell rather than its AgentMemory view.
_RAW_READS = threading.local()


def read_attribute(agent: "Agent", name: str) -> Any:
    """The stored value of ``name`` for ``agent``, or None when it has none.

    A memory reads its cell this way: as an attribute read, but returning
    the cell instead of the :class:`~ambr.memory.AgentMemory` view.
    """
    previous = getattr(_RAW_READS, "active", False)
    _RAW_READS.active = True
    try:
        column = ensure_column(type(agent), name)
        if column is None:
            return object.__getattribute__(agent, name)
        return column.__get__(agent, type(agent))
    except AttributeError:
        return None
    finally:
        _RAW_READS.active = previous


def write_attribute(agent: "Agent", name: str, value: Any) -> None:
    """Queue a write of ``name`` as an assignment would, for memory pushes.

    A tracked agent's value lives in the agent table, so only an agent
    without a row keeps the value on the instance (for ``add_agents`` to
    forward), as with an attribute set during ``setup``.
    """
    attrs = instance_dict(agent)
    model = attrs.get("model")
    agent_id = attrs.get("id")
    root = getattr(model, "__dict__", {}).get("agents")
    if getattr(root, "__dict__", {}).get("_agents_by_id", {}).get(agent_id) is not agent:
        ensure_column(type(agent), name)
        attrs[name] = value
    cells = attrs.get("_ambr_container_cells")
    if cells is not None:
        cells.pop(name, None)
    queue_write = getattr(model, "_queue_write", None)
    if queue_write is not None:
        queue_write(name, agent_id, value)
        monitor = getattr(model, "_contract", None)
        if monitor is not None and monitor.active:
            monitor.record_activation_write(name, agent_id, value)


_AGENT_DRAW = Agent.draw
Agent._ambr_columns = (Agent, {}, True)
