"""Run a Mesa 3 model class on AMBER (experimental compatibility adapter).

Intended for trying existing Mesa models on AMBER before rewriting them into
native vectorized AMBER; grid operations run in Python on CPU rather than
AMBER's columnar or GPU engine. The class body stays as written and the import
changes to ``import ambr.mesa as mesa``.

``Agent`` is an :class:`ambr.Agent`. ``unique_id`` is that agent's id, which
starts at 0. ``Model.random`` is the model's ``random.Random``. ``agents.do``
calls the agent list, so a wealth exchange that AMBER already batches still
batches. ``shuffle_do`` shuffles with that same ``random.Random`` and then calls
each agent. ``run_for`` runs a fixed number of steps and ``run_model`` steps
while ``running`` is true.

``OrthogonalMooreGrid`` is the 8-neighbor grid Schelling uses. ``CellAgent.cell``
moves the agent and writes ``grid_position``. ``select_random_empty_cell`` draws
the way Mesa 3.5.4 draws.
"""

from __future__ import annotations

import contextvars
import copy
import functools
import gc
import random
import warnings
from typing import Any, Callable, Iterable

import numpy as np

import ambr.base as _base
from ambr._auto_batch import _RANDOM_ORDER, note_unbatched
from ambr._sweep import begin_names, callable_names
from ambr.agent import Agent as _AmbrAgent
from ambr.agent import class_assignments, class_attribute, id_assignments, instance_dict
from ambr.base import Calls, SkippedAgent, end_active_sweep, running_calls, settle_bindings
from ambr.execution import begin_execution, end_execution, resolve_config
from ambr.model import Model as _AmbrModel
from ambr.scheduling import _activate_ordered, _replay_order

# Set only while Model._add_agents builds rows. AMBER passes the new id as
# Agent(model, id). A user call Agent(model, 5) is outside this context.
_TABLE_CONSTRUCT: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "ambr_mesa_table_construct", default=False
)

_IMMUTABLE = (str, int, bool, float, tuple, type(None))
_MISSING = object()


def _seed(seed: Any, rng: Any, scenario: Any) -> int:
    """The integer Mesa would give ``random.Random`` for this ``rng`` or ``seed``."""
    if scenario is not None and rng is None:
        rng = getattr(scenario, "rng", None)
    if seed is not None and rng is not None:
        raise ValueError("you have to pass either rng or seed, not both")
    if isinstance(rng, (int, np.integer)):
        return int(rng)
    if rng is not None:
        raise TypeError("ambr.mesa.Model accepts an integer rng")
    if seed is None:
        return random.SystemRandom().randrange(2**31)
    return int(seed)


def _split(value: Any, n: int) -> list[Any] | None:
    """Mesa's rule: a list, tuple, or ndarray of length ``n`` is one value per agent."""
    if isinstance(value, (str, bytes)):
        return None
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) == n:
        return list(value)
    return None


def _invoke(
    model: Any,
    order: list[Any],
    method: str | Callable[..., Any],
    args: tuple,
    kwargs: dict,
) -> None:
    if model is not None:
        end_active_sweep(model)
    mon = getattr(model, "_contract", None) if model is not None else None
    calls = Calls(order)
    running_calls.append(calls)
    try:
        for agent in order:
            if type(agent) is SkippedAgent:
                continue
            aid = getattr(agent, "id", None)
            traced = mon is not None and mon.active and aid is not None
            replaying = not traced and mon is not None and mon._in_replay
            if traced:
                mon.begin_activation(aid)
            elif replaying:
                mon._current_activation = aid
            try:
                if isinstance(method, str):
                    getattr(agent, method)(*args, **kwargs)
                else:
                    method(agent, *args, **kwargs)
            finally:
                if traced:
                    mon.end_activation()
                elif replaying:
                    mon._current_activation = None
    finally:
        running_calls.remove(calls)


def _do(agents: Any, method: str | Callable[..., Any], *args: Any, **kwargs: Any):
    if hasattr(agents, "call") and isinstance(method, str) and not args and not kwargs:
        agents.call(method)
        return agents
    model = getattr(agents, "model", None) or getattr(agents, "_model", None)
    order = list(agents)
    if order:
        if isinstance(method, str) and not args and not kwargs and model is not None:
            end_active_sweep(model)
            mon = getattr(model, "_contract", None)
            calls = Calls(order)
            running_calls.append(calls)
            try:
                _activate_ordered(agents, order, "sequential", method, model, mon, None)
            finally:
                running_calls.remove(calls)
        else:
            _invoke(model, order, method, args, kwargs)
    return agents


def _shuffle_do(
    model: _AmbrModel,
    agents: Any,
    method: str | Callable[..., Any],
    *args: Any,
    **kwargs: Any,
):
    end_active_sweep(model)
    order = list(agents)
    if not order:
        return agents
    if isinstance(method, str) and not args and not kwargs:
        if agents is getattr(model, "agents", None):
            note_unbatched(agents, method, _RANDOM_ORDER)
        mon = getattr(model, "_contract", None)
        override = getattr(model, "_activation_override_order", None)
        if mon is not None and mon._in_replay and override is None:
            raise ValueError("replay requires one sequential or random activation sweep")
        entry_rng = None
        if mon is not None and mon.active and mon._current_activation is None:
            entry_rng = model._capture_rng_state()
        model.random.shuffle(order)
        if override is not None:
            order = _replay_order(order, model, override)
        calls = Calls(order)
        running_calls.append(calls)
        try:
            _activate_ordered(agents, order, "random", method, model, mon, entry_rng)
        finally:
            running_calls.remove(calls)
    else:
        model.random.shuffle(order)
        _invoke(model, order, method, args, kwargs)
    return agents


def _bind(model: _AmbrModel) -> None:
    """Add Mesa's ``do`` and ``shuffle_do`` to this model's agent list."""
    agents = model.agents

    # AgentList.__setattr__ stores a public name as a column. These methods
    # live on the instance via functools.partial so model stays picklable and
    # the list stays a plain AgentList, the type a batch accepts.
    object.__setattr__(agents, "do", functools.partial(_do, agents))
    object.__setattr__(agents, "shuffle_do", functools.partial(_shuffle_do, model, agents))


class _AgentSet(list):
    """A picklable list of agents supporting Mesa's ``do`` and ``shuffle_do``."""

    def __init__(self, model: _AmbrModel, items: Iterable[Agent] = ()) -> None:
        super().__init__(items)
        self._model = model

    def do(self, method: str | Callable[..., Any], *args: Any, **kwargs: Any):
        return _do(self, method, *args, **kwargs)

    def shuffle_do(self, method: str | Callable[..., Any], *args: Any, **kwargs: Any):
        return _shuffle_do(self._model, self, method, *args, **kwargs)


class Agent(_AmbrAgent):
    """A Mesa ``Agent`` whose row lives in the AMBER agent table."""

    def __init__(self, model: _AmbrModel, *args: Any, **kwargs: Any) -> None:
        if (
            _TABLE_CONSTRUCT.get()
            and len(args) == 1
            and type(args[0]) is int
            and not kwargs
        ):
            super().__init__(model, args[0])
            return
        if args or kwargs:
            raise TypeError("ambr.mesa.Agent is constructed with the model")
        super().__init__(model, model.population._next_id())
        model.add_agent(self)

    @property
    def unique_id(self) -> int:
        """This agent's AMBER id."""
        return self.id

    @classmethod
    def create_agents(cls, model: _AmbrModel, n: int, *args: Any, **kwargs: Any) -> _AgentSet:
        """Create ``n`` agents. A sequence of length ``n`` is one value per agent."""
        enabled = gc.isenabled()
        if enabled:
            gc.disable()
        try:
            if not args and not kwargs:
                return _AgentSet(model, (cls(model) for _ in range(n)))
            columns = [_split(arg, n) for arg in args]
            fields = {key: _split(value, n) for key, value in kwargs.items()}
            made = []
            for index in range(n):
                positional = [
                    column[index] if column is not None else arg
                    for column, arg in zip(columns, args)
                ]
                named = {
                    key: (values[index] if values is not None else kwargs[key])
                    for key, values in fields.items()
                }
                made.append(cls(model, *positional, **named))
            return _AgentSet(model, made)
        finally:
            if enabled:
                gc.enable()


def _wrap_step(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Keep ``steps``, ``time``, and ``t`` synced without instance closures."""

    @functools.wraps(fn)
    def wrapped(self: Model, *args: Any, **kwargs: Any) -> Any:
        state = self.__dict__
        if state.get("_ambr_mesa_in_step"):
            return fn(self, *args, **kwargs)
        state["_ambr_mesa_in_step"] = True
        try:
            self.steps += 1
            self.time = float(self.steps)
            result = fn(self, *args, **kwargs)
            if not state.get("_ambr_mesa_in_run_step"):
                self.t = self.steps
            return result
        finally:
            state["_ambr_mesa_in_step"] = False

    wrapped._ambr_mesa_wrapped = True  # type: ignore[attr-defined]
    return wrapped


class Model(_AmbrModel):
    """A Mesa ``Model`` whose agents and ``random`` belong to AMBER."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        raw = cls.__dict__.get("step")
        if raw is not None and not getattr(raw, "_ambr_mesa_wrapped", False):
            cls.step = _wrap_step(raw)  # type: ignore[method-assign]

    def __init__(
        self,
        *args: Any,
        seed: Any = None,
        rng: Any = None,
        scenario: Any = None,
        **kwargs: Any,
    ) -> None:
        if args or kwargs:
            raise TypeError("ambr.mesa.Model is constructed with rng, seed, or scenario")
        super().__init__({"seed": _seed(seed, rng, scenario)})
        _bind(self)
        self.running = True
        self.time = 0.0
        self.steps = 0
        self._setup_done = True

    def step(self) -> None:
        state = self.__dict__
        if state.get("_ambr_mesa_in_step"):
            return
        self.steps += 1
        self.time = float(self.steps)
        if not state.get("_ambr_mesa_in_run_step"):
            self.t = self.steps

    def run_step(self) -> None:
        state = self.__dict__
        state["_ambr_mesa_in_run_step"] = True
        try:
            super().run_step()
        finally:
            state["_ambr_mesa_in_run_step"] = False

    def _run_loop(
        self, limit: int | None = None, *, stop_on_running: bool = False
    ) -> None:
        prev_enabled = self._auto_batch_enabled
        self._auto_batch_enabled = True
        started = getattr(self, "_execution", None) is None
        if started:
            config = resolve_config(self)
            self._device = config.device
            self._execution_mode = config.mode
            begin_execution(self, config)
        error: BaseException | None = None
        try:
            if stop_on_running:
                while self.running:
                    self.step()
            elif limit is not None:
                for _ in range(limit):
                    self.step()
        except Exception as exc:
            error = exc
            raise
        finally:
            try:
                settle_bindings()
                if started:
                    end_execution(self)
            except Exception as teardown_exc:
                if error is not None:
                    try:
                        error.add_note(
                            f"Execution teardown also failed: {teardown_exc!r}"
                        )
                    except Exception:
                        pass
                else:
                    raise
            finally:
                self._auto_batch_enabled = prev_enabled

    def _add_agents(self, n: int, agent_class: Any, columns: dict, into: Any):
        token = _TABLE_CONSTRUCT.set(True)
        try:
            return super()._add_agents(n, agent_class, columns, into)
        finally:
            _TABLE_CONSTRUCT.reset(token)

    def stop(self) -> None:
        """Set ``running`` to false, which ends :meth:`run_model`."""
        super().stop()
        self.running = False

    def run_for(self, duration: int | float) -> None:
        """Run ``duration`` more steps.

        Mesa 3.5.4 advances the clock by ``duration`` and does not read
        ``running``. ``running`` is unchanged here. A second call runs
        ``duration`` steps past the current one.
        """
        if isinstance(duration, bool):
            raise TypeError("duration must be an integer")
        if isinstance(duration, (float, np.floating)):
            if not float(duration).is_integer():
                raise ValueError("ambr.mesa.Model.run_for accepts integer step counts")
        elif not isinstance(duration, (int, np.integer)):
            raise TypeError("duration must be an integer")
        steps = int(duration)
        if steps < 0:
            raise ValueError("duration must be non-negative")
        self._run_loop(steps, stop_on_running=False)

    def run_model(self) -> None:
        """Run steps while ``running`` is true, matching Mesa 3's ``run_model``."""
        self._run_loop(stop_on_running=True)


def _snapshot(value: Any) -> Any:
    if isinstance(value, _IMMUTABLE):
        return value
    return copy.deepcopy(value)


def _pandas():
    try:
        import pandas as pd
    except ImportError:
        return None
    return pd


def _empty_frame():
    pd = _pandas()
    if pd is not None:
        return pd.DataFrame()
    import polars as pl

    return pl.DataFrame()


def _frame_from_columns(columns: dict[str, list[Any]]):
    pd = _pandas()
    if pd is not None:
        return pd.DataFrame(columns)
    import polars as pl

    return pl.DataFrame(columns)


def _frame_from_records(records: list[tuple], columns: list[str], index: list[str]):
    pd = _pandas()
    if pd is not None:
        return pd.DataFrame.from_records(records, columns=columns, index=index)
    import polars as pl

    if not records:
        return pl.DataFrame({name: [] for name in columns})
    data = {name: [row[i] for row in records] for i, name in enumerate(columns)}
    return pl.DataFrame(data)


def _plain_dtype(dtype: Any) -> bool:
    """True when a column holds numbers, booleans, or strings."""
    import polars as pl

    return bool(dtype.is_numeric() or dtype == pl.Boolean or dtype == pl.Utf8)


def _agents_match_ids(model: _AmbrModel, ids: np.ndarray) -> bool:
    """Whether ``model.agents`` is in the same order as the id column."""
    roster = getattr(getattr(model, "agents", None), "_agent_objects", None)
    if roster is None or len(roster) != len(ids):
        return False
    for agent, agent_id in zip(roster, ids.tolist()):
        if instance_dict(agent).get("id") != agent_id:
            return False
    return True


def _frame_from_agent_columns(chunks: list[tuple], names: list[str]):
    """Assemble columnar agent snapshots into the collector's frame."""
    pd = _pandas()
    if not chunks:
        columns = ["Step", "AgentID", *names]
        if pd is not None:
            return pd.DataFrame.from_records([], columns=columns, index=["Step", "AgentID"])
        import polars as pl

        return pl.DataFrame({name: [] for name in columns})
    steps = []
    ids = []
    columns = {name: [] for name in names}
    for step, agent_ids, arrays in chunks:
        width = len(agent_ids)
        steps.append(np.full(width, step, dtype=float))
        ids.append(np.asarray(agent_ids))
        for name in names:
            columns[name].append(np.asarray(arrays[name]))
    step_values = steps[0] if len(steps) == 1 else np.concatenate(steps)
    id_values = ids[0] if len(ids) == 1 else np.concatenate(ids)
    data = {
        name: (values[0] if len(values) == 1 else np.concatenate(values))
        for name, values in columns.items()
    }
    if pd is not None:
        index = pd.MultiIndex.from_arrays([step_values, id_values], names=["Step", "AgentID"])
        return pd.DataFrame(data, index=index)
    import polars as pl

    return pl.DataFrame({"Step": step_values, "AgentID": id_values, **data})


class DataCollector:
    """Model reporters, and one snapshot of agent reporters per ``collect``.

    With pandas installed, the frames are pandas DataFrames. Model columns are
    the reporters. Agent rows are indexed by ``Step`` and ``AgentID``.
    ``Step`` is ``model.time``. ``AgentID`` is ``unique_id``. Without pandas,
    both methods return a polars DataFrame, and ``Step`` and ``AgentID`` are
    columns of the agent frame.

    Agent-type reporters and tables are refused.
    """

    def __init__(
        self,
        model_reporters: dict[str, Any] | None = None,
        agent_reporters: dict[str, Any] | None = None,
        agenttype_reporters: dict[str, Any] | None = None,
        tables: dict[str, Any] | None = None,
    ) -> None:
        if agenttype_reporters or tables:
            raise NotImplementedError(
                "ambr.mesa.DataCollector records model reporters and agent reporters"
            )
        self.model_reporters = dict(model_reporters or {})
        self.agent_reporters = dict(agent_reporters or {})
        self.model_vars: dict[str, list[Any]] = {
            name: [] for name in self.model_reporters
        }
        self._agent_records: list[tuple] = []
        # One entry per columnar collect: ``(step, ids, {reporter: array})``.
        # None once a collect had to read agents one by one; the chunks are
        # then copied into ``_agent_records`` and later collects stay there.
        self._agent_columns: list[tuple] | None = []
        self._agent_classes_cache: Any = None
        self._ids_match_cache: Any = None

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_agent_classes_cache": None, "_ids_match_cache": None}

    def _read(self, reporter: Any, target: Any) -> Any:
        if callable(reporter):
            return reporter(target)
        return getattr(target, reporter)

    def _collect_model(self, model: Model) -> None:
        names: set[str] = set()
        for reporter in self.model_reporters.values():
            if callable(reporter):
                names.update(callable_names(reporter))
        monitor = model.__dict__.get("_contract")
        traced = monitor is not None and (monitor.active or monitor._in_replay)
        sweep = None if traced or not names else begin_names(model, names)
        try:
            for name, reporter in self.model_reporters.items():
                self.model_vars[name].append(_snapshot(self._read(reporter, model)))
        finally:
            if sweep is not None:
                sweep.end()

    def _column_snapshot(self, model: Model):
        """Id and reporter columns, or None when a reporter must visit each agent."""
        monitor = model.__dict__.get("_contract")
        if monitor is not None and (monitor.active or monitor._in_replay):
            return None
        # The agent table is read by flushing pending writes, and that flush
        # ends the running sweep. A collect from inside the sweep reads each
        # agent instead, which leaves the sweep holding its columns.
        if _base._active_sweep is not None:
            return None
        shadowed = model.__dict__.get("_ambr_callable_columns") or ()
        roster = getattr(getattr(model, "agents", None), "_agent_objects", None)
        if roster is None:
            return None
        cache_key = (id(roster), getattr(roster, "changes", None), class_assignments())
        cached = self._agent_classes_cache
        if cached is not None and cached[0] == cache_key:
            classes = cached[1]
        else:
            classes = frozenset(map(type, roster))
            self._agent_classes_cache = (cache_key, classes)
        for cls in classes:
            if cls.__getattribute__ is not object.__getattribute__:
                return None
        for reporter in self.agent_reporters.values():
            if isinstance(reporter, str):
                for cls in classes:
                    if class_attribute(cls, reporter, _MISSING) is not _MISSING:
                        return None
        frame = model._agents_frame()
        schema = frame.schema
        arrays: dict[str, np.ndarray] = {}
        for name, reporter in self.agent_reporters.items():
            if not isinstance(reporter, str) or reporter in shadowed or reporter not in schema:
                return None
            column = frame.get_column(reporter)
            if not _plain_dtype(column.dtype) or column.null_count():
                return None
            arrays[name] = column.to_numpy().copy()
        ids = frame.get_column("id").to_numpy().copy()
        model_attrs = model.__dict__
        if model_attrs.get("_ambr_handed_out_frame_id") == id(frame):
            if not _agents_match_ids(model, ids):
                return None
        else:
            ids_key = (
                id(roster),
                getattr(roster, "changes", None),
                id_assignments(),
                model_attrs.get("_id_version"),
                model_attrs.get("_ambr_hand_outs", 0),
                len(ids),
            )
            if self._ids_match_cache != ids_key:
                if not _agents_match_ids(model, ids):
                    return None
                self._ids_match_cache = ids_key
        return ids, arrays

    def _unlock_rows(self) -> None:
        chunks = self._agent_columns
        self._agent_columns = None
        if not chunks:
            return
        names = list(self.agent_reporters)
        for step, agent_ids, arrays in chunks:
            for index, agent_id in enumerate(agent_ids.tolist()):
                values = tuple(arrays[name][index] for name in names)
                self._agent_records.append((step, agent_id, *values))

    def _collect_agent_rows(self, model: Model, step: float) -> None:
        names = list(self.agent_reporters)
        reporters = [self.agent_reporters[name] for name in names]
        for agent in model.agents:
            values = [_snapshot(self._read(reporter, agent)) for reporter in reporters]
            self._agent_records.append((step, agent.unique_id, *values))

    def collect(self, model: Model) -> None:
        step = float(model.time)
        self._collect_model(model)
        if not self.agent_reporters:
            return
        if self._agent_columns is not None:
            snapped = self._column_snapshot(model)
            if snapped is not None:
                self._agent_columns.append((step, *snapped))
                return
            self._unlock_rows()
        self._collect_agent_rows(model, step)

    def get_model_vars_dataframe(self):
        """One column per model reporter, in collect order."""
        if not self.model_reporters:
            warnings.warn(
                "No model reporters have been defined in the DataCollector, "
                "returning empty DataFrame.",
                UserWarning,
                stacklevel=2,
            )
            return _empty_frame()
        return _frame_from_columns(self.model_vars)

    def get_agent_vars_dataframe(self):
        """Agent reporters indexed by ``Step`` and ``AgentID`` when pandas is installed."""
        if not self.agent_reporters:
            warnings.warn(
                "No agent reporters have been defined in the DataCollector, "
                "returning empty DataFrame.",
                UserWarning,
                stacklevel=2,
            )
            return _empty_frame()
        columns = ["Step", "AgentID", *self.agent_reporters]
        if self._agent_columns is not None:
            return _frame_from_agent_columns(self._agent_columns, list(self.agent_reporters))
        return _frame_from_records(self._agent_records, columns, ["Step", "AgentID"])


from ambr.mesa import discrete_space  # noqa: E402
from ambr.mesa import experimental  # noqa: E402
from ambr.mesa.discrete_space import Cell, CellAgent, OrthogonalMooreGrid  # noqa: E402
from ambr.mesa.experimental.scenarios import Scenario  # noqa: E402

__all__ = [
    "Agent",
    "Cell",
    "CellAgent",
    "DataCollector",
    "Model",
    "OrthogonalMooreGrid",
    "Scenario",
    "discrete_space",
    "experimental",
]
