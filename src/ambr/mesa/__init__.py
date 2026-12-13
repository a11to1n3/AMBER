"""Run a Mesa 3 model class on AMBER.

The class body stays as written. The import changes to ``import ambr.mesa as mesa``.
``Agent`` is an :class:`ambr.Agent`. ``unique_id`` is that agent's id, which starts
at 0. ``Model.random`` is the model's ``random.Random``. ``agents.do`` calls the
agent list, so a wealth exchange that AMBER already batches still batches.
``shuffle_do`` shuffles with that same ``random.Random`` and then calls each agent.

``OrthogonalMooreGrid`` is the 8-neighbor grid Schelling uses. ``CellAgent.cell``
moves the agent and writes ``grid_position``. ``select_random_empty_cell`` draws
the way Mesa 3.5.4 draws.
"""

from __future__ import annotations

import contextvars
import copy
import random
import warnings
from typing import Any, Callable

import numpy as np

from ambr.agent import Agent as _AmbrAgent
from ambr.model import Model as _AmbrModel

# Set only while Model._add_agents builds rows. AMBER passes the new id as
# Agent(model, id). A user call Agent(model, 5) is outside this context.
_TABLE_CONSTRUCT: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "ambr_mesa_table_construct", default=False
)

_IMMUTABLE = (str, int, bool, float, tuple, type(None))


def _new_id(model: _AmbrModel) -> int:
    """The next agent id.

    ``Population._next_id`` walks every row ``add_agent`` is holding. This
    adapter appends those rows in id order, so the last held id is enough.
    """
    population = model.population
    added = population._added
    if not added:
        return population._next_id()
    highest = int(added[-1]["id"])
    data = population._data
    if data.height and "id" in data.columns:
        table_max = data["id"].max()
        if table_max is not None:
            highest = max(highest, int(table_max))
    floor = int(population.__dict__.get("_id_floor", 0))
    return max(highest + 1, floor)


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


def _invoke(order: list[Any], method: str | Callable[..., Any], args: tuple, kwargs: dict) -> None:
    for agent in order:
        if isinstance(method, str):
            getattr(agent, method)(*args, **kwargs)
        else:
            method(agent, *args, **kwargs)


def _bind(model: _AmbrModel) -> None:
    """Add Mesa's ``do`` and ``shuffle_do`` to this model's agent list."""
    agents = model.agents

    def do(method: str | Callable[..., Any], *args: Any, **kwargs: Any):
        if isinstance(method, str) and not args and not kwargs:
            agents.call(method)
        else:
            _invoke(list(agents), method, args, kwargs)
        return agents

    def shuffle_do(method: str | Callable[..., Any], *args: Any, **kwargs: Any):
        order = list(agents)
        model.random.shuffle(order)
        if isinstance(method, str) and not args and not kwargs:
            from ambr.scheduling import _call_each

            _call_each(model, order, method)
        else:
            _invoke(order, method, args, kwargs)
        return agents

    # AgentList.__setattr__ stores a public name as a column. These methods
    # live on the instance. The list stays an AgentList, the type a batch accepts.
    object.__setattr__(agents, "do", do)
    object.__setattr__(agents, "shuffle_do", shuffle_do)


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
        super().__init__(model, _new_id(model))
        model.add_agent(self)

    @property
    def unique_id(self) -> int:
        """This agent's AMBER id."""
        return self.id

    @classmethod
    def create_agents(cls, model: _AmbrModel, n: int, *args: Any, **kwargs: Any) -> list[Agent]:
        """Create ``n`` agents. A sequence of length ``n`` is one value per agent."""
        if not args and not kwargs:
            return [cls(model) for _ in range(n)]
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
        return made


class Model(_AmbrModel):
    """A Mesa ``Model`` whose agents and ``random`` belong to AMBER."""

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
        user_step = self.step
        if getattr(user_step, "__func__", None) is not _AmbrModel.step:
            def _mesa_step() -> None:
                self.steps += 1
                self.time = float(self.steps)
                user_step()

            self.step = _mesa_step

    def _add_agents(self, n: int, agent_class: Any, columns: dict, into: Any):
        token = _TABLE_CONSTRUCT.set(True)
        try:
            return super()._add_agents(n, agent_class, columns, into)
        finally:
            _TABLE_CONSTRUCT.reset(token)

    def run_for(self, duration: int) -> None:
        """Run ``duration`` more steps.

        Mesa 3.5.4 advances the clock by ``duration`` and does not read
        ``running``. ``running`` is unchanged here. A second call runs
        ``duration`` steps past the current one.
        """
        self.run(steps=self.t + int(duration))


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
        self._model_columns: dict[str, list[Any]] = {
            name: [] for name in self.model_reporters
        }
        self._agent_records: list[tuple] = []

    def _read(self, reporter: Any, target: Any) -> Any:
        if callable(reporter):
            return reporter(target)
        return getattr(target, reporter)

    def collect(self, model: Model) -> None:
        step = float(model.time)
        for name, reporter in self.model_reporters.items():
            self._model_columns[name].append(_snapshot(self._read(reporter, model)))
        if not self.agent_reporters:
            return
        names = list(self.agent_reporters)
        reporters = [self.agent_reporters[name] for name in names]
        for agent in model.agents:
            values = [_snapshot(self._read(reporter, agent)) for reporter in reporters]
            self._agent_records.append((step, agent.unique_id, *values))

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
        return _frame_from_columns(self._model_columns)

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
