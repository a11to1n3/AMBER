"""A failed ``add_agents(agent_class=...)`` call keeps the model's agents.

The call creates each agent, runs its ``setup()`` and adds it to the agent
list, then adds the agents' rows to the agent table. When a ``setup()`` or
the new rows raise, the agents created so far leave the agent list again,
with the writes their ``setup()`` queued, so the list and the table hold the
same agents and the next call numbers its agents from the table.
"""

import polars as pl
import pytest

import ambr as am

BIG = 2**53 + 1
FAIL = {"id": None, "error": ValueError}


class Person(am.Agent):
    def setup(self):
        self.age = 1
        if self.id == FAIL["id"]:
            raise FAIL["error"]("setup failed")


def model_with(n):
    FAIL["id"] = None
    m = am.Model({"seed": 1, "show_progress": False})
    if n:
        m.add_agents(n, agent_class=Person, wealth=pl.Series([BIG] + [0] * (n - 1)))
        m.agents_df
    return m


def snapshot(m):
    """The agent list, its id index, its type and the queued writes."""
    agents = m.agents
    return (
        list(agents._agent_objects),
        dict(agents._agents_by_id),
        agents.agent_type,
        {column: dict(writes) for column, writes in m._pending_writes.items()},
    )


def setup_fails_at(position):
    def call(m, start):
        FAIL["id"] = start + position
        m.add_agents(3, agent_class=Person)

    return call


def interrupted(m, start):
    FAIL["id"], FAIL["error"] = start + 1, KeyboardInterrupt
    try:
        m.add_agents(3, agent_class=Person)
    finally:
        FAIL["error"] = ValueError


def wrong_length(m, start):
    m.add_agents(3, agent_class=Person, wealth=[1, 2])


def no_type_holds(m, start):
    m.add_agents(2, agent_class=Person, wealth=[2.5, 0.5] if start else [BIG, 2.5])


FAILURES = [
    pytest.param(setup_fails_at(0), ValueError, id="first setup raises"),
    pytest.param(setup_fails_at(1), ValueError, id="second setup raises"),
    pytest.param(setup_fails_at(2), ValueError, id="last setup raises"),
    pytest.param(interrupted, KeyboardInterrupt, id="setup interrupted"),
    pytest.param(wrong_length, ValueError, id="column of the wrong length"),
    pytest.param(no_type_holds, TypeError, id="values no column type holds"),
]


@pytest.mark.parametrize("existing", [0, 3], ids=["empty model", "three agents"])
@pytest.mark.parametrize("fail, error", FAILURES)
def test_a_failed_call_keeps_the_agents(fail, error, existing):
    m = model_with(existing)
    if existing:
        m.agents[1].age = 7
    before = snapshot(m)
    table = m.population.data
    with pytest.raises(error):
        fail(m, existing)
    assert snapshot(m) == before
    assert m.population.data.equals(table)
    if existing:
        result = m.agents_df.sort("id")
        assert result["age"].to_list() == [1, 7, 1]
        assert result["wealth"].to_list() == [BIG, 0, 0]


@pytest.mark.parametrize("fail, error", FAILURES)
def test_the_next_call_numbers_its_agents_from_the_table(fail, error):
    m = model_with(3)
    with pytest.raises(error):
        fail(m, 3)
    FAIL["id"] = None
    m.add_agents(2, agent_class=Person)
    ids = m.agents_df["id"].to_list()
    assert ids == [0, 1, 2, 3, 4]
    assert [agent.id for agent in m.agents] == ids
    assert sorted(m.agents._agents_by_id) == ids
    assert all(m.agents._agents_by_id[agent.id] is agent for agent in m.agents)
    m.agents.age += 1
    assert m.agents_df["age"].to_list() == [2] * 5


def test_a_failed_first_call_leaves_no_agent_type():
    m = model_with(0)
    with pytest.raises(ValueError):
        setup_fails_at(1)(m, 0)
    assert m.agents.agent_type is None and len(m.agents) == 0

    class Other(am.Agent):
        pass

    m.add_agents(2, agent_class=Other)
    assert m.agents.agent_type is Other
    assert m.agents_df["id"].to_list() == [0, 1]


def test_writes_queued_for_the_new_ids_before_the_call_stay():
    class Single(am.Agent):
        pass

    m = model_with(0)
    first = Single(m, 0)
    first.age = 9
    before = snapshot(m)
    with pytest.raises(ValueError):
        setup_fails_at(1)(m, 0)
    assert snapshot(m) == before
    assert m.agents_df["age"].to_list() == [9]


def test_whole_column_writes_queued_before_the_call_stay():
    class Ager(am.Agent):
        def setup(self):
            self.age = 1

        def step(self):
            self.age = self.age + 1

    m = am.Model({"seed": 1, "show_progress": False})
    m.add_agents(128, agent_class=Ager)
    m.agents.step()
    m.agents_df
    m.agents.step()
    before = snapshot(m)
    with pytest.raises(ValueError):
        m.add_agents(3, agent_class=Ager, age=[1, 2])
    assert snapshot(m) == before
    assert m.agents_df["age"].to_list() == [3] * 128
