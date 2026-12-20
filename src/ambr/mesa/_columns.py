"""Run one part of a Mesa model on AMBER columns."""

from __future__ import annotations

from contextlib import contextmanager
from enum import Enum
from typing import Any, Callable, Iterable, Iterator

import numpy as np
import polars as pl

from ambr.model import Model
from ambr.sequences import AgentList

_NUMBERS = (int, float, np.integer, np.floating)


@contextmanager
def columns(
    agents: Iterable[Any], /, *names: str, **computed: Callable[[Any], Any]
) -> Iterator[AgentList]:
    """Give agents of a Mesa model as AMBER columns for the length of a ``with`` block.

    .. code-block:: python

        from ambr.mesa import columns

        class Economy(mesa.Model):
            def step(self):
                with columns(self.agents, "wealth") as a:
                    donors = a.where(a.wealth > 0)
                    donors.wealth -= 1
                    chosen = self.rng.choice(len(a), size=len(donors))
                    a.at[chosen].scatter_add(wealth=1)

    The block starts with one column per name, read from the agents, and
    supports every column operation of :class:`~ambr.AgentList`. When it
    ends, each changed value is assigned to its agent, so the rest of the
    model, its data collector and its visualization see ordinary Mesa agents.
    If the block raises an exception, no agent is changed.

    Inside the block, use the columns and not the agents: a value assigned to
    an agent there does not reach the column.

    Args:
        agents: A Mesa ``AgentSet`` or any other collection of agents. Row
            ``i`` is the ``i``-th agent, and ``a.ids`` are the row numbers.
        names: The attributes to read. A column that the block adds, such as
            ``a.happy = ...``, is assigned to the agents too and need not be
            named.
        computed: Columns worked out from each agent by a function, such as
            ``x=lambda agent: agent.cell.coordinate[0]``. They are not
            assigned to the agents.

    Yields:
        The :class:`~ambr.AgentList` that holds the columns.
    """
    for name in (*names, *computed):
        if name == "id" or name.startswith("_"):
            raise ValueError(f"{name!r} cannot be a column name; pass another one, such as "
                             f"column=lambda agent: agent.{name}")
    both = set(names) & set(computed)
    if both:
        raise ValueError(f"given both as an attribute and as a function: {sorted(both)}")
    rows = list(agents)
    before = {name: _series(name, [getattr(agent, name) for agent in rows]) for name in names}
    derived = {name: _series(name, [read(agent) for agent in rows])
               for name, read in computed.items()}
    table = Model({"show_progress": False})
    table.add_agents(len(rows), **before, **derived)
    # The table's own columns, such as ``id`` and ``step``, are no attributes of the agents.
    kept = {*table.population.data.columns, *computed} - set(names)
    yield table.agents
    frame = table.agents_df
    if not np.array_equal(frame["id"].to_numpy(), np.arange(len(rows))):
        raise ValueError("a columns() block cannot add, remove or reorder agents; "
                         "do that on the Mesa model, outside the block")
    changes = []
    for name in frame.columns:
        if name not in kept:
            changes.append((name, *_changed(frame[name], before.get(name))))
    for name, values, positions in changes:
        for position in positions:
            setattr(rows[position], name, values[position])


def _series(name: str, values: list[Any]) -> pl.Series:
    """A column of ``values``, or an error that says what to do about them."""
    if not values:  # no agent is left to tell the type
        return pl.Series(name, [], dtype=pl.Float64)
    series = None
    first = next((value for value in values if value is not None), None)
    try:
        if not isinstance(first, Enum):  # Polars would keep the value and lose the member
            series = pl.Series(name, values)
    except (TypeError, OverflowError, pl.exceptions.PolarsError):
        if all(value is None or isinstance(value, _NUMBERS) for value in values):
            return pl.Series(name, [None if value is None else float(value) for value in values])
    if series is None or series.dtype == pl.Object:
        kinds = sorted({type(value).__name__ for value in values})
        raise TypeError(
            f"the column {name!r} would hold values of type {', '.join(kinds)}. A column holds "
            f"numbers, Booleans or strings; give a function that returns one, such as "
            f"code=lambda agent: agent.{name}.value for an enumeration")
    return series


def _changed(after: pl.Series, before: pl.Series | None) -> tuple[list[Any], Iterable[int]]:
    """The values of a column and the positions of those that differ from ``before``."""
    values = after.to_list()
    if before is None or after.dtype != before.dtype:
        return values, range(len(values))
    return values, np.flatnonzero(after.ne_missing(before).to_numpy()).tolist()
