from operator import index as integer_index
import threading
from typing import TYPE_CHECKING, Any, Dict, Optional

import polars as pl

from .base import BaseAgent
from ._deprecation import warn_deprecated
from ._id_index import resolve_position
from ._keyed_rng import keyed_uniform
from .execution import sync_agent_writes, sync_device_column_to_frame
from .gpu import host_value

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

    __slots__ = ("frame", "live", "columns", "height", "lists", "reads")
    LIST_AFTER = 64
    LIST_MAX_ROWS = 1_000_000

    def __init__(self, frame: pl.DataFrame, live: bool = False) -> None:
        self.frame = frame
        self.live = live
        self.columns = frozenset(frame.columns)
        self.height = frame.height
        self.lists: dict = {}
        self.reads = 0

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
    """

    if TYPE_CHECKING:
        model: Model

    def __repr__(self):
        return f"Agent(id={self.id})"

    def __getattr__(self, name: str) -> Any:
        if name in ("random", "rng", "nprandom"):
            return getattr(self.model, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __getattribute__(self, name: str) -> Any:
        """Read pending writes before committed cells for tracked agents."""
        if name in _AGENT_PROTECTED_ATTRS or name.startswith("_"):
            value = object.__getattribute__(self, name)
            if name == "__dict__":
                model = value.get("model")
                if model is not None:
                    sync_agent_writes(model)
            return value
        attrs = object.__getattribute__(self, "__dict__")
        descriptor = getattr(type(self), name, None)
        # A tracked column named "draw" predates the keyed draw API.
        if isinstance(descriptor, property) or (
            name not in attrs and hasattr(descriptor, "__get__")
            and (name != "draw" or descriptor is not Agent.draw)
        ) or callable(attrs.get(name)):
            return object.__getattribute__(self, name)

        model = attrs.get("model")
        agent_id = attrs.get("id")
        model_attrs = getattr(model, "__dict__", {})
        if name in _MEMORY_NAMES and not getattr(_RAW_READS, "active", False):
            declared = model_attrs.get("_memories")
            if declared and name in declared:
                from .memory import AgentMemory

                return AgentMemory(self, declared[name])
        root = model_attrs.get("agents")
        tracked = getattr(root, "__dict__", {}).get("_agents_by_id", {})
        if tracked.get(agent_id) is self:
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
                    model_attrs["_ambr_read_cache"] = cache
                live = cache.live
                if live:
                    columns = frame.columns
                    height = frame.height
                else:
                    columns = cache.columns
                    height = cache.height
                if not height or "id" not in columns:
                    return object.__getattribute__(self, name)
                if name not in columns:
                    if name in attrs:
                        raise AttributeError(f"Tracked column {name!r} does not exist")
                    return object.__getattribute__(self, name)
                try:
                    if model_attrs.get("_ids_arange_cache") == (model_attrs["_id_version"], True):
                        position = int(agent_id)
                        if not 0 <= position < height:
                            raise KeyError(agent_id)
                    else:
                        position = resolve_position(model, frame, agent_id)
                    value = frame.item(position, name) if live else cache.item(position, name)
                except (KeyError, IndexError):
                    return object.__getattribute__(self, name)
                # Polars materializes nested cells as new objects. Keep mutable
                # Python state created on the instance usable in ordinary methods.
                if isinstance(value, (pl.Series, dict)):
                    column = frame[name]
                    if column.dtype.base_type() in (pl.List, pl.Array, pl.Struct):
                        value = _read_container_cell(attrs, name, column, position, value)
        else:
            value = object.__getattribute__(self, name)

        monitor = model_attrs.get("_contract")
        if monitor is not None and monitor.active:
            monitor.record_activation_read(name, agent_id)
        return value

    def __setattr__(self, name: str, value: Any) -> None:
        """Route non-internal attribute writes to the DataFrame.

        * ``model``, ``id``, ``p`` — stored on the Python instance only.
        * Private names (``_`` prefix) — stored on the Python instance only.
        * Everything else is queued to the DataFrame. The instance copy is
          available during setup before the agent has a row.
        """
        global _id_assignments, _instance_changes
        attrs = object.__getattribute__(self, "__dict__")
        # A new instance attribute can hide a method, and a callable value
        # stops a batch; both make batched sweeps check the agents again.
        changes_sweep = name not in attrs or callable(value)
        if name in _AGENT_PROTECTED_ATTRS or name.startswith("_"):
            object.__setattr__(self, name, value)
            if name == "id":
                _id_assignments += 1
            if changes_sweep or name in _IDENTITY_NAMES:
                _instance_changes += 1
            return
        if name in _MEMORY_NAMES:
            model = attrs.get("model")
            declared = getattr(model, "__dict__", {}).get("_memories")
            if declared and name in declared:
                raise TypeError(
                    f"{name!r} is a memory; use agent.{name}.push(value) or agent.{name}.clear()"
                )
        object.__setattr__(self, name, value)
        if changes_sweep:
            _instance_changes += 1
        cells = attrs.get("_ambr_container_cells")
        if cells is not None:
            cells.pop(name, None)
        cls = type(self)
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


# Set while a memory reads its raw cell through Agent.__getattribute__.
_RAW_READS = threading.local()


def read_attribute(agent: "Agent", name: str) -> Any:
    """The stored value of ``name`` for ``agent``, or None when it has none.

    A memory reads its cell this way: as an attribute read, but returning
    the cell instead of the :class:`~ambr.memory.AgentMemory` view.
    """
    previous = getattr(_RAW_READS, "active", False)
    _RAW_READS.active = True
    try:
        return Agent.__getattribute__(agent, name)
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
    attrs = object.__getattribute__(agent, "__dict__")
    model = attrs.get("model")
    agent_id = attrs.get("id")
    root = getattr(model, "__dict__", {}).get("agents")
    if getattr(root, "__dict__", {}).get("_agents_by_id", {}).get(agent_id) is not agent:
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
