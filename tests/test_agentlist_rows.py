"""``AgentList(model, n, AgentClass)`` gives its agents rows in the agent table.

The agents have their rows before any of them writes an attribute, so reads
and writes of whole columns work on the new list, and the table equals the
one that ``add_agents(n, agent_class=AgentClass)`` makes.
"""

import functools
from unittest.mock import Mock

import numpy as np
import polars as pl
import pytest

import ambr as am

N = 4


class Plain(am.Agent):
    pass


class Saver(am.Agent):
    def setup(self):
        self.wealth = 1 if self.id % 2 else 2.5
        self.tags = [self.id]

    def earn(self):
        self.wealth += 1.0


class Earner(am.Agent):
    """Sets nothing in ``setup()``: the model writes the columns."""

    def earn(self):
        self.wealth += 1.0


class Odd(am.Agent):
    """Only the agents with an odd id set ``mark``."""

    def setup(self):
        if self.id % 2:
            self.mark = 1


class Late(am.Agent):
    """The first agent lacks ``late``; the others lack ``early`` or ``late``."""

    def setup(self):
        if self.id == 0:
            self.early = "e"
        elif self.id == 2:
            self.late = "l"
        else:
            self.early = "e"


class Failing(am.Agent):
    def setup(self):
        self.wealth = 1
        if self.id == 2:
            raise RuntimeError("no setup for agent 2")


def make_model(**params):
    class Model(am.Model):
        def setup(self):
            pass

    model = Model({"seed": 1, "steps": 1, "show_progress": False, **params})
    model.setup()
    return model


def listed(agent_class=Plain, n=N):
    """A model whose agents are ``AgentList(model, n, agent_class)``."""
    model = make_model()
    model.agents = am.AgentList(model, n, agent_class)
    return model


# --- the rows of a new list ---


def test_new_agents_have_rows_before_any_write():
    model = listed()
    assert len(model.agents) == N
    table = model.agents_df
    assert table.columns == ["id", "step"]
    assert table.dtypes == [pl.Int64, pl.Int64]
    assert table["id"].to_list() == list(range(N))
    assert table["step"].to_list() == [0] * N
    assert model.agents.ids.to_list() == [agent.id for agent in model.agents]


def test_set_in_model_setup_writes_one_value_per_agent():
    class Model(am.Model):
        def setup(self):
            self.agents = am.AgentList(self, N, Plain)
            self.agents.set(x=np.arange(N))

        def step(self):
            pass

    results = Model({"steps": 1, "show_progress": False}).run()
    assert results.agents.height == N
    assert results.agents["x"].to_list() == [0, 1, 2, 3]


def test_agents_that_never_write_are_in_the_table_and_the_results():
    class Model(am.Model):
        def setup(self):
            self.agents = am.AgentList(self, N, Plain)

        def step(self):
            pass

    model = Model({"steps": 3, "show_progress": False})
    results = model.run()
    assert len(model.agents_df) == N
    assert results.agents.columns == ["id", "step"]
    assert results.agents["id"].to_list() == list(range(N))


def test_a_list_of_no_agents_adds_no_rows():
    model = listed(n=0)
    assert len(model.agents) == 0
    assert model.agents_df.height == 0
    assert model.agents.agent_type is Plain


# --- whole columns of a new list ---


@pytest.mark.parametrize(
    "value, expected",
    [
        (np.arange(N) * 1.5, [0.0, 1.5, 3.0, 4.5]),
        ([3, 2, 1, 0], [3, 2, 1, 0]),
        (pl.Series([True, False, True, False]), [True, False, True, False]),
        (7, [7] * N),
        (pl.col("id") * 2, [0, 2, 4, 6]),
    ],
    ids=["array", "list", "series", "scalar", "expression"],
)
def test_column_assignment(value, expected):
    model = listed()
    model.agents.x = value
    assert model.agents_df["x"].to_list() == expected
    assert [agent.x for agent in model.agents] == expected


def test_set_writes_several_columns():
    model = listed()
    model.agents.set(x=np.arange(N), kind="a")
    assert model.agents_df["x"].to_list() == [0, 1, 2, 3]
    assert model.agents_df["kind"].to_list() == ["a"] * N
    assert model.agents.numpy("x").tolist() == [0, 1, 2, 3]


def test_where_selects_agents_by_expression_and_by_mask():
    model = listed()
    high = model.agents.where(pl.col("id") >= 2)
    assert high.ids.to_list() == [2, 3]
    assert [agent.id for agent in high] == [2, 3]
    even = model.agents.where(np.array([True, False, True, False]))
    assert even.ids.to_list() == [0, 2]

    high.set(x=1)
    model.agents.update_where(pl.col("id") < 2, x=0)
    assert model.agents_df["x"].to_list() == [0, 0, 1, 1]


def test_reading_a_column_that_does_not_exist_names_it():
    model = listed()
    with pytest.raises(AttributeError, match=r"no column 'x'; available columns: \['id', 'step'\]"):
        model.agents.numpy("x")
    with pytest.raises(AttributeError, match="no column 'x'"):
        model.agents.x
    assert model.agents.numpy("id").tolist() == list(range(N))


def test_scatter_add_sums_repeated_ids():
    model = listed()
    model.agents.at[[0, 1, 1]].scatter_add(w=1)
    assert model.agents_df["w"].to_list() == [1, 2, 0, 0]
    model.agents.at[[3]].scatter_add(w=2.5)
    assert model.agents_df["w"].to_list() == [1.0, 2.0, 0.0, 2.5]


def test_writes_of_single_agents_follow_a_column_write():
    model = listed()
    model.agents.x = 0
    for agent in model.agents:
        agent.x += agent.id
    assert model.agents_df["x"].to_list() == [0, 1, 2, 3]


# --- the same table as add_agents ---


@pytest.mark.parametrize("agent_class", [Plain, Saver, Odd, Late])
def test_the_table_equals_the_one_add_agents_makes(agent_class):
    model = listed(agent_class)
    added = make_model()
    added.add_agents(N, agent_class=agent_class)
    assert model.population.data.schema == added.population.data.schema
    assert model.population.data.equals(added.population.data)
    assert model.agents_df.schema == added.agents_df.schema
    assert model.agents_df.equals(added.agents_df)
    assert [agent.id for agent in model.agents] == [agent.id for agent in added.agents]


def test_setup_attributes_are_columns():
    model = listed(Saver)
    assert model.agents_df.columns == ["id", "step", "wealth", "tags"]
    assert model.agents_df["wealth"].to_list() == [2.5, 1.0, 2.5, 1.0]
    assert model.agents_df["tags"].to_list() == [[0], [1], [2], [3]]


@pytest.mark.parametrize("create", ["AgentList", "add_agents"])
def test_an_attribute_that_some_agents_set_is_null_for_the_others(create):
    def model_of(agent_class):
        if create == "AgentList":
            return listed(agent_class)
        model = make_model()
        model.add_agents(N, agent_class=agent_class)
        return model

    model = model_of(Odd)
    assert model.agents_df["mark"].to_list() == [None, 1, None, 1]
    assert [agent.mark for agent in model.agents] == [None, 1, None, 1]

    model = model_of(Late)
    assert model.agents_df.columns == ["id", "step", "early", "late"]
    assert model.agents_df["early"].to_list() == ["e", "e", None, "e"]
    assert model.agents_df["late"].to_list() == [None, None, "l", None]


@pytest.mark.parametrize("agent_class", [Saver, Earner])
@pytest.mark.parametrize("n, batches", [(40, 0), (96, 3)], ids=["python-loop", "batched"])
def test_rules_give_the_results_of_a_model_made_with_add_agents(
    monkeypatch, agent_class, n, batches
):
    # Coverage and debuggers set a trace function; the default run batches
    # sweeps over 64 agents or more without one.
    monkeypatch.setattr("ambr._auto_batch.gettrace", lambda: None)

    class Model(am.Model):
        def setup(self):
            if self.p.create == "AgentList":
                self.agents = am.AgentList(self, n, agent_class)
            else:
                self.add_agents(n, agent_class=agent_class)
            self.agents.set(age=np.arange(n))
            if agent_class is Earner:
                self.agents.wealth = 1.0

        def step(self):
            self.agents.earn()
            self.agents.age = self.agents.age + 1

    runs = {
        create: Model({"steps": 3, "seed": 2, "show_progress": False, "create": create}).run()
        for create in ("AgentList", "add_agents")
    }
    assert runs["AgentList"].agents.equals(runs["add_agents"].agents)
    assert runs["AgentList"].agents["age"].to_list() == list(range(3, n + 3))
    if agent_class is Earner:
        assert runs["AgentList"].agents["wealth"].to_list() == [4.0] * n
    assert runs["AgentList"].info["auto_batch"] == runs["add_agents"].info["auto_batch"]
    assert runs["AgentList"].info["auto_batch"]["batches"] == batches


# --- ids ---


def test_a_second_list_continues_the_ids():
    model = make_model()
    first = am.AgentList(model, 3, Saver)
    second = am.AgentList(model, 2, Plain)
    assert [agent.id for agent in first] == [0, 1, 2]
    assert [agent.id for agent in second] == [3, 4]
    assert model.agents_df["id"].to_list() == [0, 1, 2, 3, 4]

    second.set(wealth=9.0)
    assert model.agents_df["wealth"].to_list() == [2.5, 1.0, 2.5, 9.0, 9.0]


def test_a_list_made_after_add_agents_continues_the_ids():
    model = make_model()
    model.add_agents(3, agent_class=Plain, x=1)
    more = am.AgentList(model, 2, Plain)
    assert [agent.id for agent in more] == [3, 4]
    assert len(model.agents) == 3
    assert model.agents_df["x"].to_list() == [1, 1, 1, None, None]


# --- attribute names and agent factories ---


@pytest.mark.parametrize("create", ["list", "add_agents"])
@pytest.mark.parametrize("name", ["count", "step", "n", "columns"])
def test_an_attribute_can_have_the_name_of_a_parameter(create, name):
    class Named(am.Agent):
        def setup(self):
            setattr(self, name, 10 + self.id)

    model = make_model()
    if create == "list":
        model.agents = am.AgentList(model, N, Named)
    else:
        model.add_agents(N, agent_class=Named)
    assert model.agents_df[name].to_list() == [10, 11, 12, 13]
    assert [getattr(agent, name) for agent in model.agents] == [10, 11, 12, 13]


def test_a_column_of_add_agents_can_be_called_count():
    model = make_model()
    model.add_agents(N, count=[1, 2, 3, 4])
    assert model.agents_df["count"].to_list() == [1, 2, 3, 4]


class Kind(am.Agent):
    def __init__(self, model, agent_id, kind="plain"):
        super().__init__(model, agent_id)
        self.kind = kind

    def setup(self):
        self.wealth = 1

    def earn(self):
        self.wealth += 1


@pytest.mark.parametrize(
    "make",
    [functools.partial(Kind, kind="rich"), lambda model, agent_id: Kind(model, agent_id, "rich")],
    ids=["partial", "lambda"],
)
def test_a_function_can_make_the_agents(make):
    model = make_model()
    people = am.AgentList(model, N, make)
    people.earn()
    assert people.agent_type is Kind
    assert model.agents_df["id"].to_list() == [0, 1, 2, 3]
    assert model.agents_df["kind"].to_list() == ["rich"] * N
    assert model.agents_df["wealth"].to_list() == [2] * N


def test_a_class_that_is_not_an_agent_class_makes_objects_without_rows():
    class Thing:
        def __init__(self, model, number):
            self.number = number

        def setup(self):
            self.ready = True

    model = make_model()
    things = am.AgentList(model, 3, Thing)
    assert [thing.number for thing in things] == [0, 1, 2]
    assert all(thing.ready for thing in things)
    assert model.agents_df.height == 0


# --- column writes to a list that is not model.agents ---


def test_agents_read_a_column_written_through_their_own_list():
    class Town(am.Model):
        def setup(self):
            self.people = am.AgentList(self, 3, Saver)
            self.people.wealth = [10.0, 20.0, 30.0]

        def step(self):
            self.people.earn()

    model = Town({"seed": 1, "steps": 2, "show_progress": False})
    results = model.run()
    assert results.agents["wealth"].to_list() == [12.0, 22.0, 32.0]
    assert [agent.wealth for agent in model.people] == [12.0, 22.0, 32.0]


def test_agents_read_a_column_that_only_their_list_has_written():
    model = make_model()
    people = am.AgentList(model, 3, Earner)
    people.set(wealth=[1.0, 2.0, 3.0])
    people.earn()
    assert [agent.wealth for agent in people] == [2.0, 3.0, 4.0]


@pytest.mark.parametrize(
    "write, expected",
    [
        (lambda people: people.set(wealth=7.0), [7.0, 7.0, 7.0]),
        (lambda people: people.where(people.wealth > 2).set(wealth=0.0), [0.0, 1.0, 0.0]),
        (lambda people: people.at[[0, 0, 1]].scatter_add(wealth=1.0), [4.5, 2.0, 2.5]),
        (lambda people: people.at[[1]].scatter_max(wealth=9.0), [2.5, 9.0, 2.5]),
        (lambda people: setattr(people, "wealth", pl.col("wealth") * 2), [5.0, 2.0, 5.0]),
        (lambda people: people.commit(wealth=[4.0, 5.0, 6.0]), [4.0, 5.0, 6.0]),
    ],
    ids=["set", "where", "scatter_add", "scatter_max", "expression", "commit"],
)
def test_each_column_write_reaches_the_agents_of_its_list(write, expected):
    model = make_model()
    people = am.AgentList(model, 3, Saver)
    write(people)
    assert [agent.wealth for agent in people] == expected
    assert model.agents_df["wealth"].to_list() == expected
    people[0].wealth = -1.0
    assert people[0].wealth == -1.0
    assert model.agents_df["wealth"].to_list() == [-1.0, *expected[1:]]


def test_an_attribute_no_column_write_changed_keeps_its_python_value():
    model = make_model()
    people = am.AgentList(model, 2, Saver)
    people[0].place = (1, 2)
    people.wealth = 3.0
    assert model.agents_df["place"].to_list()[0] == [1, 2]
    assert people[0].place == (1, 2)


# --- errors ---


def test_a_setup_that_raises_leaves_the_table_and_the_queue_as_they_were():
    model = make_model()
    model.add_agents(2, agent_class=Plain, wealth=5)
    with pytest.raises(RuntimeError, match="no setup for agent 2"):
        am.AgentList(model, 3, Failing)
    assert model._pending_writes == {}
    assert model.agents_df["id"].to_list() == [0, 1]
    assert model.agents_df["wealth"].to_list() == [5, 5]
    assert len(model.agents) == 2


def test_an_agent_class_is_required_for_new_agents():
    with pytest.raises(ValueError, match="agent_type is required"):
        am.AgentList(make_model(), N)


def test_a_write_to_an_id_without_a_row_names_the_id():
    model = listed()
    with pytest.raises(KeyError, match="agent id 99 has no row in the agent table"):
        model.agents.at[[1, 99]].set(x=1)
    with pytest.raises(KeyError, match="agent id 99 has no row in the agent table"):
        model.agents.at[[99]].scatter_add(x=1)
    assert "x" not in model.agents_df.columns


def test_agents_made_one_by_one_have_no_rows_until_the_model_adds_them():
    model = make_model()
    made = [Plain(model, i) for i in range(N)]
    model.agents = am.AgentList(model, made)
    with pytest.raises(KeyError, match="agent id 0 has no row in the agent table"):
        model.agents.set(x=np.arange(N))

    model = make_model()
    for i in range(N):
        model.add_agent(Plain(model, i))
    model.agents.set(x=np.arange(N))
    assert model.agents_df["x"].to_list() == [0, 1, 2, 3]


# --- a model that is not an ambr.Model ---


def test_a_list_of_another_model_object_only_makes_the_agents():
    model = Mock()
    model.p = {}
    agents = am.AgentList(model, 3, am.Agent)
    assert [agent.id for agent in agents] == [0, 1, 2]
    assert agents.agent_type is am.Agent
