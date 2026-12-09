"""Writing a Polars expression to a column of every agent.

When the view is every row of the agent table in table order, the expression
is evaluated with ``with_columns`` over the table. Each test writes the same
expression twice, once that way and once through the filter and join that
other views use, and compares the tables: values, dtypes and column order.
"""

import polars as pl
import pytest

import ambr as am
from ambr import sequences

N = 9


class Walker(am.Agent):
    def setup(self):
        self.w = self.id / 4
        self.x = self.id
        self.tag = "abc"[self.id % 3]


def frame_model():
    """Agents that live only in the table, with a null and unsorted ids."""
    model = am.Model({"seed": 1, "show_progress": False})
    model.agents_df = pl.DataFrame({
        "id": [4, 0, 7, 1, 8, 2, 6, 3, 5],
        "step": [0] * N,
        "w": [0.25, 1.5, None, 0.75, 2.0, 0.0, 1.25, 0.5, 1.0],
        "x": [4, 0, 7, 1, 8, 2, 6, 3, 5],
        "tag": ["a", "b", "c", "a", "b", "c", "a", "b", "c"],
    })
    return model


def agent_model():
    """Tracked Python agents whose setup() wrote the columns."""
    model = am.Model({"seed": 1, "show_progress": False})
    model.add_agents(N, agent_class=Walker)
    return model


w = pl.col("w")
WRITES = {
    "scale": lambda agents: agents.set(w=w * 0.99),
    "branch": lambda agents: agents.set(w=pl.when(w > 0.5).then(w * 0.99).otherwise(w + 0.1)),
    "nulls keep the old value": lambda agents: agents.set(w=pl.when(w > 1).then(w * 10)),
    "new column": lambda agents: agents.set(fresh=w * 2),
    "int to float": lambda agents: agents.set(x=pl.col("x") / 2),
    "aggregate": lambda agents: agents.set(w=w.mean()),
    "table order": lambda agents: agents.set(w=w.cum_sum()),
    "literal": lambda agents: agents.set(label=pl.lit("on")),
    "over all columns": lambda agents: agents.set(fresh=pl.sum_horizontal(pl.all().is_null())),
    "null literal": lambda agents: agents.set(w=pl.lit(None)),
    "string": lambda agents: agents.set(tag=pl.col("tag") + "!"),
    "in sequence": lambda agents: agents.set(w=w + 1, v=w * 2),
    "attribute": lambda agents: setattr(agents, "w", w + 1),
}


def written(make, write, monkeypatch, *, join):
    model = make()
    if join:
        with monkeypatch.context() as patch:
            patch.setattr(sequences, "_is_full_population", lambda ids, df: False)
            write(model.agents)
    else:
        write(model.agents)
    return model


def assert_same_table(left, right):
    assert left.columns == right.columns
    assert left.schema == right.schema
    assert left.to_dict(as_series=False) == right.to_dict(as_series=False)


@pytest.mark.parametrize("make", [frame_model, agent_model], ids=["frame", "agents"])
@pytest.mark.parametrize("name", list(WRITES))
def test_a_write_to_every_agent_gives_what_the_join_gives(make, name, monkeypatch):
    write = WRITES[name]
    fast = written(make, write, monkeypatch, join=False)
    joined = written(make, write, monkeypatch, join=True)
    assert_same_table(fast.population.data, joined.population.data)
    assert_same_table(fast.agents_df, joined.agents_df)


def test_a_write_to_every_agent_does_not_match_ids(monkeypatch):
    model = frame_model()

    def no_lookup(*args, **kwargs):
        raise AssertionError("matched ids")

    monkeypatch.setattr(pl.Expr, "is_in", no_lookup)
    monkeypatch.setattr(pl.DataFrame, "join", no_lookup)
    model.agents.set(w=w * 2)
    assert model.agents_df["w"].to_list() == [0.5, 3.0, None, 1.5, 4.0, 0.0, 2.5, 1.0, 2.0]


def test_tracked_agents_read_the_written_values():
    model = agent_model()
    model.agents.set(w=w * 2)
    assert [agent.w for agent in model.agents] == [i / 2 for i in range(N)]


def test_pending_writes_are_applied_before_the_expression_reads_them():
    model = agent_model()
    for agent in model.agents:
        agent.w = 10.0
    model.agents.set(w=w + 1)
    assert model.agents_df["w"].to_list() == [11.0] * N


def with_null_id():
    model = frame_model()
    model.agents_df = model.agents_df.with_columns(
        pl.when(pl.col("id") == 8).then(None).otherwise(pl.col("id")).alias("id")
    )
    return model


def with_new_column():
    model = frame_model()
    model.agents_df = model.agents_df.with_columns(__new__=pl.lit(1.0))
    return model


@pytest.mark.parametrize("make", [with_null_id, with_new_column], ids=["null id", "__new__ column"])
def test_a_table_the_join_handles_differently_takes_the_join(make, monkeypatch):
    calls = []
    join = pl.DataFrame.join

    def counted(self, *args, **kwargs):
        calls.append(kwargs.get("how"))
        return join(self, *args, **kwargs)

    monkeypatch.setattr(pl.DataFrame, "join", counted)
    model = make()
    model.agents.set(w=pl.lit(3.0))
    assert calls == ["left"]


def test_a_null_id_row_keeps_its_value():
    model = with_null_id()
    model.agents.set(w=pl.lit(3.0))
    data = model.agents_df
    assert data.filter(pl.col("id").is_null())["w"].to_list() == [2.0]
    assert data.filter(pl.col("id").is_not_null())["w"].to_list() == [3.0] * (N - 1)


@pytest.mark.parametrize("view", ["subset", "reordered"])
def test_other_views_still_take_the_join(view, monkeypatch):
    calls = []
    join = pl.DataFrame.join

    def counted(self, *args, **kwargs):
        calls.append(kwargs.get("how"))
        return join(self, *args, **kwargs)

    model = agent_model()
    if view == "subset":
        target = model.agents.where(w > 1)
    else:
        target = am.AgentList(model, list(reversed(list(model.agents))))
    monkeypatch.setattr(pl.DataFrame, "join", counted)
    target.set(w=w.cum_sum())
    assert calls == ["left"]


def test_a_null_result_keeps_the_old_value():
    model = frame_model()
    model.agents.set(w=pl.when(w > 1).then(w * 10))
    assert model.agents_df["w"].to_list() == [0.25, 15.0, None, 0.75, 20.0, 0.0, 12.5, 0.5, 1.0]


def test_an_empty_population_gives_what_the_join_gives(monkeypatch):
    def empty():
        model = am.Model({"seed": 1, "show_progress": False})
        model.add_agents(0)
        return model

    def write(agents):
        agents.set(w=pl.lit(3.0))
        agents.set(w=w * 2)

    fast = written(empty, write, monkeypatch, join=False)
    joined = written(empty, write, monkeypatch, join=True)
    assert fast.population.data.height == 0
    assert_same_table(fast.population.data, joined.population.data)
