from typing import Any, Dict, List, Tuple
import polars as pl
import numpy as np
import random
import threading
import warnings


def _coerce_param(typ, value):
    """Coerce a raw parameter to ``typ``, with string-aware bool handling.

    ``bool("false")`` would otherwise be ``True``; here the common string
    spellings of false ("0"/"false"/"no"/"off") map to ``False``.
    """
    if value is None:
        return None
    if typ is bool:
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on", "t", "y")
        return bool(value)
    return typ(value)


def _param_spec(spec):
    """``(type, default)`` of one entry of a ``params`` schema."""
    return spec if isinstance(spec, tuple) else (spec, None)


def declared_default(model_class, name):
    """The value that ``model_class.params`` gives ``name`` when a caller leaves it out.

    ``None`` when the class declares no such parameter or no default for it.
    """
    schema = getattr(model_class, 'params', None) or {}
    if name not in schema:
        return None
    typ, default = _param_spec(schema[name])
    return _coerce_param(typ, default)


class AttrDict(dict):
    """
    Dictionary that allows attribute-style access to its keys.

    This provides AgentPy compatibility where parameters are accessed as:
        self.p.param_name instead of self.p['param_name']

    Typed accessors (``get_int``/``get_float``/``get_bool``) coerce on read so
    callers don't litter ``int(self.p.get(...))`` everywhere; a class-level
    ``params`` schema (see :class:`~ambr.model.Model`) pre-coerces at init.
    """

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(f"'AttrDict' object has no attribute '{key}'")

    def __setattr__(self, key, value):
        self[key] = value

    def __delattr__(self, key):
        try:
            del self[key]
        except KeyError:
            raise AttributeError(f"'AttrDict' object has no attribute '{key}'")

    def get_int(self, key, default=None):
        """Return ``self[key]`` coerced to ``int`` (``default`` if absent/None)."""
        v = self.get(key, default)
        return default if v is None else int(v)

    def get_float(self, key, default=None):
        """Return ``self[key]`` coerced to ``float`` (``default`` if absent/None)."""
        v = self.get(key, default)
        return default if v is None else float(v)

    def get_bool(self, key, default=None):
        """Return ``self[key]`` as ``bool`` (string-aware: 'false' -> False)."""
        v = self.get(key, default)
        return default if v is None else _coerce_param(bool, v)


class NPRandomCompat:
    """Adapter exposing the legacy ``model.nprandom`` surface over ``model.rng``.

    Delegates everything to the wrapped ``numpy.random.Generator`` and adds the
    old-style ``randint`` (exclusive high) for AgentPy-shaped code. ``nprandom``
    is retained for compatibility; new code should use ``model.rng`` directly.
    """

    def __init__(self, rng):
        self._rng = rng

    def __getstate__(self):
        return {"_rng": self._rng}

    def __setstate__(self, state):
        self._rng = state["_rng"]

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        rng = self.__dict__.get("_rng")
        if rng is None:
            raise AttributeError(name)
        return getattr(rng, name)

    def randint(self, low, high=None, size=None, dtype=int):
        return self._rng.integers(low, high, size=size, dtype=dtype, endpoint=False)


def _parameter_column(name: str, value: Any) -> pl.Series:
    """A one-row column holding a model parameter.

    A value Polars cannot type is kept as an Object column; some Polars
    versions cannot type a dict of NumPy arrays, for example.
    """
    try:
        return pl.Series(name, [value])
    except Exception:
        return pl.Series(name, [value], dtype=pl.Object)


class BaseModel:
    """Base class for all simulation models, using DataFrames for data storage."""
    def __init__(self, parameters: Dict[str, Any]):
        self.p = AttrDict(parameters)  # Wrap parameters for attribute-style access
        # Optional class-level typed schema: ``params = {'n': (int, 200), ...}``.
        # Pre-coerces declared parameters so ``self.p.n`` is already typed and a
        # missing one falls back to the declared default.
        schema = getattr(type(self), 'params', None)
        if schema:
            for name, spec in schema.items():
                typ, default = _param_spec(spec)
                self.p[name] = _coerce_param(typ, parameters.get(name, default))
        hidden = sorted(k for k in self.p if isinstance(k, str) and hasattr(AttrDict, k))
        if hidden:
            warnings.warn(
                f"parameters {hidden} have the names of dictionary methods, so self.p.{hidden[0]} "
                f"is the method. Read the parameter as self.p[{hidden[0]!r}] or rename it.",
                UserWarning,
                stacklevel=3,
            )
        self.t = 0
        self.agents_df = pl.DataFrame({'id': [], 't': []})
        columns = {'t': pl.Series('t', [0]),
                   **{k: _parameter_column(k, v) for k, v in parameters.items()}}
        self.model_df = pl.DataFrame(list(columns.values()))
        # One coherent RNG story: `random` (stdlib) and `rng` (the canonical
        # numpy Generator). `nprandom` is the legacy alias over `rng`. The seed
        # is the one in ``self.p``, which holds a default that ``params``
        # declares when the caller gives none.
        seed = self.p.get('seed', None)
        self.random = random.Random(seed)
        self.rng = np.random.default_rng(seed)
        self.nprandom = NPRandomCompat(self.rng)

class BaseAgent:
    """Base class for all agents in the simulation, using DataFrames for data storage."""
    def __init__(self, model: 'BaseModel', agent_id: int):
        self.model = model
        self.id = agent_id
        self.p = model.p if model is not None else AttrDict({})


# The Python-loop sweep that holds agent column values, if one runs (see
# ``ambr._sweep``). Code that reads pending agent writes or changes the agent
# table, the agent list or an agent class calls ``end_active_sweep`` first.
#
# One sweep runs at a time in the process, because what it switches serves
# every thread: the descriptors on the agent classes, ``_held_columns`` and
# ``write_hooks``. The sweep belongs to the thread that began it, which has
# the claim from before it checks the classes until all of that is put back:
# ``sweep_claim`` is ``{0: the thread's ident}`` meanwhile and empty
# otherwise. ``dict.setdefault`` takes the claim and tells whose it is in one
# step, so a thread always knows whether the claim is its own, also after an
# exception raised between two of its instructions, such as a
# ``KeyboardInterrupt``; a claim that such an exception left behind is the
# thread's own when it next begins a sweep. A call that would begin a sweep
# while another thread has the claim holds no column.
#
# The sweep's thread ends it. Another thread ends it only through a call that
# names the sweep's own model (``end_active_sweep``): the model's values are
# the sweep's concern, and a model has one thread at a time, such as a helper
# thread that a step hands work to and waits for. Calls for other models,
# which the sweep's values do not concern, leave it running. Two threads that
# use one model at the same time are not supported.
_active_sweep: Any = None
sweep_claim: Dict[int, int] = {}


def end_active_sweep(part: Any = None) -> None:
    """Put the running sweep's values back as pending writes.

    The sweep's thread ends it whatever ``part`` is. Another thread ends it
    only when ``part`` is the sweep's model, its population or its agent
    list, which is what the caller is about to read or change.
    """
    sweep = _active_sweep
    if sweep is not None:
        sweep.end(part)


def claimed_by_another_thread() -> bool:
    """Whether another thread runs a sweep or is about to begin one."""
    owner = sweep_claim.get(0)
    return owner is not None and owner != threading.get_ident()


# A sweep queues a written value only when it is not the object that the
# column held when the sweep began (``ambr._sweep``). The other writes, such
# as ``agent.x = agent.x``, ``True`` over ``True``, or a value written and
# set back, leave the table as it is. They matter in two cases, where the
# exact path, which queues every write, gives another result: when code
# changes the table without the queue before the next flush, since the
# queued write then puts the value back; and when the flush gives the column
# a wider type, which the queued values take part in choosing. A sweep keeps
# a record of these writes for each held column, ``(model, queue, name,
# agents, ids, values, changed, written)``: the queue it wrote to, the held
# values by agent, the agents' ids, the values at its end, which of them
# changed, and the agents written, once per write. ``Population`` keeps the
# records until the next flush.


def kept_out_writes(record: Tuple[Any, ...]) -> List[Tuple[Any, Any]]:
    """The writes a sweep record kept out of the queue, as ``(agent id, value)``."""
    agents, ids, values, changed, written = record[3:]
    position = dict(zip(agents, range(len(ids))))
    return [
        (ids[i], values[i]) for i in map(position.get, dict.fromkeys(written))
        if i is not None and not changed[i]
    ]


def take_sweep_rewrites(
    records: List[Any], columns: Any = None
) -> Dict[str, List[Tuple[Any, ...]]]:
    """Remove the records of ``columns`` (all when None) and return them by column.

    Records of a queue that the model no longer holds were flushed or
    dropped with the queue; they are removed and not returned.
    """
    taken: Dict[str, List[Tuple[Any, ...]]] = {}
    kept = []
    for record in records:
        model, queue, name = record[0], record[1], record[2]
        current = getattr(model, "__dict__", {}).get("_pending_writes")
        if current is None or current is not queue:
            continue
        if columns is not None and name not in columns:
            kept.append(record)
        else:
            taken.setdefault(name, []).append(record)
    records[:] = kept
    return taken


def queue_sweep_rewrites(records: List[Any], columns: Any = None) -> None:
    """Queue the writes that sweeps kept out of the queue for ``columns`` (all when None).

    ``Population`` calls this before it changes those columns, so the
    queued writes apply after the change at the next flush, as when every
    write is queued. An agent that the queue already holds a write for keeps
    it: the write is newer, or of the same value.
    """
    for name, taken in take_sweep_rewrites(records, columns).items():
        queue = taken[0][1]
        for record in taken:
            writes = None
            for agent_id, value in kept_out_writes(record):
                if writes is None:
                    writes = queue.setdefault(name, {})
                if agent_id not in writes:
                    writes[agent_id] = value


# Values that a batch wrote for every agent of a sweep (``ambr._auto_batch``)
# and that the agents' instances do not hold yet, as ``(bindings, field,
# values)``: the instance dicts in sweep order and a Series of the values.
# Reads of a tracked agent's column use the agent table, not the instance,
# so the instances need the values only when code reads or changes an
# instance dict. Such code calls ``settle_bindings`` first, which stores
# every value as the scalar writes would have, in the same key order: the
# ``Agent.__dict__`` property (``vars``, copies, pickling), attribute
# assignment and column descriptors, reads of untracked agents and of
# columns the table lacks, and every write to an instance dict. Checks that
# only ask whether an instance value is callable may skip it: a batch writes
# numbers, and it runs only while no agent holds a callable in the field.
# The list object never changes.
#
# The list serves every model and every thread. An entry stays in it until
# all of its values are stored, and ``defer_bindings`` and ``settle_bindings``
# run under ``state_lock``, so a thread that finds the list empty reads
# instance dicts that hold every value, and one that finds an entry waits
# for the thread that is storing it.
binding_debts: List[Tuple[List[Dict[str, Any]], str, Any]] = []

# Held while a thread changes what serves every thread outside a sweep: the
# list above and the agent classes' column registries and descriptors
# (``ambr.agent``). One lock for both, taken again freely by the thread that
# has it, so no two threads can each wait for what the other holds.
state_lock = threading.RLock()

# Non-empty while an agent attribute write must do more than store the value:
# it holds "held" while a Python-loop sweep holds columns (``ambr._sweep``)
# and "debts" while ``binding_debts`` has entries, so that
# ``Agent.__setattr__`` checks one list. The list object never changes.
write_hooks: List[str] = []


def defer_bindings(bindings: List[Dict[str, Any]], field: str, values: Any) -> None:
    """Store ``values`` on the instances in ``bindings`` later, by ``settle_bindings``.

    A later batch of the same field over the same ``bindings`` list replaces
    the earlier values; values of the field for other agents are stored now,
    so the list holds at most one entry per field.
    """
    with state_lock:
        for index, (held, name, _) in enumerate(binding_debts):
            if name == field:
                if held is bindings:
                    del binding_debts[index]
                else:
                    settle_bindings()
                break
        binding_debts.append((bindings, field, values))
        if "debts" not in write_hooks:
            write_hooks.append("debts")


def settle_bindings() -> None:
    """Store the values that batches left to store on agent instances, oldest first."""
    with state_lock:
        while binding_debts:
            entry = binding_debts[0]
            bindings, field, values = entry
            for attrs, value in zip(bindings, values.to_list()):
                attrs[field] = value
            # Removed once stored; a call made while the values were being
            # stored (from a finalizer, say) has stored and removed it already.
            if binding_debts and binding_debts[0] is entry:
                del binding_debts[0]
        if "debts" in write_hooks:
            write_hooks.remove("debts")


class SkippedAgent:
    """Stands in a running sweep for an agent removed before its turn.

    Any method of it does nothing, so the sweep's call for the removed agent
    has no effect, and ``id`` is None. Its other attributes have names that a
    method of an agent is unlikely to have.
    """

    __slots__ = ("_ambr_calls", "_ambr_index")
    id = None

    def __init__(self, calls: "Calls", index: int) -> None:
        self._ambr_calls = calls
        self._ambr_index = index

    def __getattr__(self, name: str) -> Any:
        return self._ambr_skip

    def _ambr_skip(self, *args: Any, **kwargs: Any) -> None:
        self._ambr_calls.skipped.append(self._ambr_index)


class Calls:
    """The agents that a sweep is calling, as a list that removals can reach.

    A sweep iterates ``agents``, its own copy of the agents it calls. When an
    agent is removed during the sweep (``Agent.remove``), :meth:`drop` puts a
    :class:`SkippedAgent` in its place, so the agent is not called if its
    turn had not come and no other agent loses its turn. ``skipped`` lists the
    places whose call went to a stand-in.

    ``source`` is the list of agent objects that the sweep's agent list
    holds, if any: an agent taken out of that list during the sweep is
    dropped too (:func:`roster_removed`), and an agent put back into it
    before its turn came gets that turn back (:func:`roster_added`). An agent
    new to the list is not called: a sweep calls the agents it started with,
    in their order then. Such a sweep is iterated through :meth:`start`,
    which shows whose turn came.
    """

    __slots__ = ("agents", "positions", "repeated", "skipped", "source", "turns", "dropped", "held")

    def __init__(self, agents: List[Any], source: Any = None) -> None:
        self.agents = agents
        # The place of each agent in ``agents``, once an agent was dropped,
        # and whether ``agents`` holds an agent at more than one place.
        self.positions: Any = None
        self.repeated = False
        self.skipped: List[int] = []
        self.source = source
        self.turns: Any = None
        # The places of agents that were dropped before their turn came, by
        # object id: an agent put back into the list gets them back.
        self.dropped: Dict[int, List[int]] = {}
        # Those agents, kept so a new agent cannot reuse a dropped agent's id
        # and take its turn. The id of a freed object is free for the next one.
        self.held: List[Any] = []

    def start(self) -> Any:
        """The iterator over ``agents`` that makes the calls."""
        self.turns = iter(self.agents)
        return self.turns

    def restore(self, agent: Any) -> None:
        """Give ``agent`` back the turns it lost when it was dropped, if they have not come."""
        places = self.dropped.pop(id(agent), None)
        if places is None:
            return
        agents = self.agents
        begun = len(agents) - self.turns.__length_hint__()
        places = [index for index in places if index >= begun]
        if not places:
            return
        for index in places:
            agents[index] = agent
        self.positions[id(agent)] = places[0]

    def drop(self, agent: Any) -> None:
        """Do not call ``agent`` if its turn has not come."""
        agents = self.agents
        positions = self.positions
        if positions is None:
            positions = self.positions = {id(item): i for i, item in enumerate(agents)}
            self.repeated = len(positions) != len(agents)
        place = positions.pop(id(agent), None)
        if place is None:
            return
        places = [place]
        if self.repeated:
            places = [index for index, item in enumerate(agents) if item is agent]
        # The number of agents whose turn has come.
        begun = 0 if self.turns is None else len(agents) - self.turns.__length_hint__()
        waiting = [index for index in places if index >= begun]
        if waiting and self.turns is not None:
            self.dropped[id(agent)] = waiting
            self.held.append(agent)
        for index in places:
            agents[index] = SkippedAgent(self, index)

    def results(self, results: List[Any]) -> List[Any]:
        """``results`` without the entries of calls that went to a stand-in."""
        if not self.skipped:
            return results
        skipped = set(self.skipped)
        return [value for index, value in enumerate(results) if index not in skipped]


# The sweeps that are calling agents now, innermost last. The list object
# never changes.
running_calls: List[Calls] = []


def roster_added(roster: Any, agents: Any) -> None:
    """Agents were put into ``roster``: those that its running sweeps dropped get their turns back."""
    for calls in tuple(running_calls):
        if calls.source is roster and calls.dropped:
            for agent in agents:
                calls.restore(agent)


def roster_removed(roster: Any, agents: Any) -> None:
    """Agents were taken out of ``roster``: the running sweeps of its list pass over them."""
    for calls in tuple(running_calls):
        if calls.source is roster:
            for agent in agents:
                calls.drop(agent)


_AGENT_DICT = BaseAgent.__dict__["__dict__"]
# The attribute dict of an agent, read and replaced without running the
# ``__dict__`` property of ``ambr.Agent`` (which first syncs pending GPU writes).
instance_dict = _AGENT_DICT.__get__
set_instance_dict = _AGENT_DICT.__set__


def raw_dict(obj: Any) -> Dict[str, Any]:
    """``object.__getattribute__(obj, "__dict__")`` that skips an agent's ``__dict__`` property."""
    if isinstance(obj, BaseAgent):
        return instance_dict(obj)
    return object.__getattribute__(obj, "__dict__")
