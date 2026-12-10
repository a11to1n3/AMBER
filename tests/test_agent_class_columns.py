"""Columns of agents of class ``am.Agent`` itself stay with that class.

Agents read their columns through descriptors on their class, so the
columns of plain ``am.Agent`` agents get descriptors on ``am.Agent``. A
subclass gets a descriptor of its own also where ``am.Agent`` has one, and a
sweep of its agents holds the column on the subclass and leaves the
descriptor on ``am.Agent`` in place.
"""

import polars as pl
import pytest

import ambr as am
from ambr import _sweep
from ambr.agent import _Column, class_values


@pytest.fixture(autouse=True)
def agent_class():
    """Take the column descriptors a test puts on ``am.Agent`` off again."""
    names = set(vars(am.Agent))
    registry = dict(am.Agent._ambr_columns[1])
    yield
    for name in set(vars(am.Agent)) - names:
        type.__delattr__(am.Agent, name)
    am.Agent._ambr_columns[1].clear()
    am.Agent._ambr_columns[1].update(registry)


@pytest.fixture
def held(monkeypatch):
    """The columns that each sweep holds, one sorted list per sweep."""
    found = []
    begin = _sweep.begin

    def recording(*args, **kwargs):
        sweep = begin(*args, **kwargs)
        if sweep is not None:
            found.append(sorted(entry[0] for entry in sweep.held))
        return sweep

    monkeypatch.setattr(_sweep, "begin", recording)
    return found


def plain_agents(**values):
    """A model of two ``am.Agent`` agents that set ``values``."""
    m = am.Model({"seed": 1, "show_progress": False})
    m.add_agents(2, agent_class=am.Agent, **{name: pl.Series([value] * 2) for name, value in values.items()})
    for agent in m.agents:
        for name, value in values.items():
            setattr(agent, name, value)
    m.agents_df
    return m


class Trader(am.Agent):
    def setup(self):
        self.wealth = 1.0

    def step(self):
        self.model.seen.append(type(vars(am.Agent).get("wealth")).__name__)
        self.wealth = self.wealth * 0.5 + self.id


def traders(n=128):
    m = am.Model({"seed": 1, "show_progress": False})
    m.seen = []
    m.add_agents(n, agent_class=Trader)
    return m


def test_agents_of_class_agent_read_their_columns_from_the_table():
    m = plain_agents(age=1)
    assert type(vars(am.Agent)["age"]) is _Column
    m.agents.age = pl.Series([5, 6])
    assert [agent.age for agent in m.agents] == [5, 6]
    m.agents[0].age = 9
    assert m.agents_df.sort("id")["age"].to_list() == [9, 6]


@pytest.mark.parametrize("order", ["subclass first", "plain agents first"])
def test_a_subclass_gets_a_column_descriptor_of_its_own(order):
    class Counter(am.Agent):
        def setup(self):
            self.age = 0

    if order == "plain agents first":
        plain_agents(age=1)
    m = am.Model({"seed": 1, "show_progress": False})
    m.add_agents(3, agent_class=Counter)
    if order == "subclass first":
        plain_agents(age=1)
        m.agents[0].age = 4
    own = vars(Counter)["age"]
    assert type(own) is _Column and own is not vars(am.Agent)["age"]
    assert Counter._ambr_columns[1]["age"] is own
    assert m.agents_df.sort("id")["age"].to_list() == ([4, 0, 0] if order == "subclass first" else [0, 0, 0])


def test_class_values_leave_out_agent_columns_for_subclasses_only():
    class Counter(am.Agent):
        pass

    plain_agents(age=1)
    assert [klass for klass, _value in class_values(am.Agent, "age")] == [am.Agent]
    assert list(class_values(Counter, "age")) == []
    assert [klass for klass, _value in class_values(Counter, "setup")] == [am.Agent]


def test_a_subclass_reads_a_column_it_has_no_descriptor_for():
    class Quiet(am.Agent):
        pass

    plain_agents(level=1)
    m = am.Model({"seed": 1, "show_progress": False})
    m.add_agents(3, agent_class=Quiet)
    m.agents.level = pl.Series([7, 8, 9])
    assert [agent.level for agent in m.agents] == [7, 8, 9]


def test_a_sweep_leaves_the_agent_class_alone(held):
    plain = plain_agents(wealth=2.0)
    m = traders()
    m.agents.step()
    m.agents_df
    held.clear()
    m.seen.clear()
    m.agents.step()
    assert held == [["wealth"]]
    assert set(m.seen) == {"_Column"}
    assert [agent.wealth for agent in plain.agents] == [2.0, 2.0]


def test_a_class_compared_by_value_elsewhere_leaves_sweeps_on(held):
    class Keyed(am.Agent):
        def __eq__(self, other):
            return self is other

        def __hash__(self):
            return id(self)

    plain_agents(wealth=2.0)
    m = traders()
    m.agents.step()
    m.agents_df
    held.clear()
    m.agents.step()
    assert held == [["wealth"]]


def test_plain_agents_elsewhere_leave_the_results_unchanged():
    def run():
        m = traders()
        for _ in range(3):
            m.agents.step()
        return m.agents_df

    alone = run()
    plain_agents(wealth=2.0)
    assert run().equals(alone)


def test_a_class_without_its_own_descriptor_leaves_the_sweep_on(held):
    # Idle agents join before the table has a wealth column, so their class
    # has no wealth descriptor; the sweep holds wealth for the traders.
    class Idle(am.Agent):
        def step(self):
            self.model.seen.append("idle")

    plain_agents(wealth=2.0)
    m = am.Model({"seed": 1, "show_progress": False})
    m.seen = []
    m.add_agents(64, agent_class=Idle)
    m.add_agents(128, agent_class=Trader)
    assert "wealth" not in vars(Idle)
    m.agents.step()
    m.agents_df
    held.clear()
    m.agents.step()
    assert held == [["wealth"]]
