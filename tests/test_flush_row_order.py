"""Pending agent writes reach the table whatever the row order of their agents.

Polars 1.18 scatters values into a column only at ascending row positions,
so the flush sorts the written values by row. A column whose values Polars
does not scatter takes them from a join of the table with the values. A join
leaves out a written None and raises ``SchemaError`` for a tuple that goes
into an Object column, such as ``grid_position`` after a grid placement, so
it takes no column that can be scattered.
"""

import numpy as np
import polars as pl
import pytest

import ambr as am
from ambr.model import _scattered


class Walker(am.Agent):
    def setup(self):
        self.kind = "walker"


class GridModel(am.Model):
    def setup(self):
        pass


def test_values_are_scattered_at_positions_in_any_order():
    column = pl.Series("x", [1, 2, 3, 4, 5])
    result = _scattered(column, np.array([3, 0, 2]), pl.Series([40, 10, 30]))
    assert result.to_list() == [10, 2, 30, 40, 5]
    assert column.to_list() == [1, 2, 3, 4, 5]
    words = pl.Series("kind", ["a", "b", "c"])
    assert _scattered(words, np.array([2, 1]), pl.Series(["z", "y"])).to_list() == ["a", "y", "z"]


def test_writes_in_descending_row_order_flush_together_with_a_position():
    model = GridModel({"show_progress": False, "seed": 1})
    model.add_agents(5, agent_class=Walker)
    grid = am.GridEnvironment(model, size=(5, 4))
    grid.add_agent_from_id(1, (3, 1))
    assert model.agents_df["grid_position"].dtype == pl.Object

    model.agents.by_id(4).kind = "late"
    model.agents.by_id(2).kind = "early"
    model.agents.by_id(4).grid_position = (4, 3)

    frame = model.agents_df
    assert frame["kind"].to_list() == ["walker", "walker", "early", "walker", "late"]
    cells = [None if cell is None else tuple(cell) for cell in frame["grid_position"].to_list()]
    assert cells == [None, (3, 1), None, None, (4, 3)]
    assert model.agents.by_id(4).grid_position is not None
    assert grid.get_agent_at_pos((4, 3)) == 4


@pytest.mark.parametrize("values, value", [([None] * 5, None), ([{"a": 1}] * 5, {"a": 2})])
def test_a_column_that_is_joined_leaves_the_other_columns_their_values(values, value):
    model = GridModel({"show_progress": False, "seed": 1})
    model.add_agents(5, agent_class=Walker, note=values)
    grid = am.GridEnvironment(model, size=(5, 4))
    grid.add_agent_from_id(1, (3, 1))
    assert model.agents_df["grid_position"].dtype == pl.Object

    for agent in model.agents:
        agent.note = value
        agent.kind = None if agent.id == 2 else "late"
    model.agents.by_id(4).grid_position = (4, 3)

    frame = model.agents_df
    assert frame["note"].to_list() == [value] * 5
    assert frame["kind"].to_list() == ["late", "late", None, "late", "late"]
    cells = [None if cell is None else tuple(cell) for cell in frame["grid_position"].to_list()]
    assert cells == [None, (3, 1), None, None, (4, 3)]
