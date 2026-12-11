"""``agents.of_type(AgentClass)`` lists the agents of one class."""

from __future__ import annotations

import polars as pl
import pytest

import ambr as am


def _params(**extra):
    return {"steps": 2, "seed": 1, "show_progress": False, **extra}


READS = []


class Animal(am.Agent):
    def setup(self):
        self.energy = 5

    def __getattribute__(self, name):
        if name == "__class__":
            READS.append(name)
        return super().__getattribute__(name)


class Sheep(Animal):
    def graze(self):
        self.energy += 1
        return "sheep"


class Wolf(Animal):
    def setup(self):
        self.energy = 3

    def hunt(self):
        self.energy += 2
        return "wolf"


class Dog(Wolf):
    pass


class Meadow(am.Model):
    def setup(self):
        self.add_agents(3, agent_class=Sheep)
        self.add_agents(2, agent_class=Wolf)


def _meadow():
    model = Meadow(_params())
    model._ensure_setup()
    return model


def test_of_type_lists_the_agents_of_the_class_in_list_order():
    model = _meadow()
    wolves = model.agents.of_type(Wolf)
    assert type(wolves) is type(model.agents.where(model.agents.energy > 0))
    assert wolves.id.to_list() == [3, 4]
    assert len(wolves) == 2
    assert [type(agent) for agent in wolves] == [Wolf, Wolf]
    assert model.agents.of_type(Sheep).id.to_list() == [0, 1, 2]


def test_of_type_includes_subclasses():
    model = _meadow()
    model.add_agents(1, agent_class=Dog)
    assert model.agents.of_type(Wolf).id.to_list() == [3, 4, 5]
    assert model.agents.of_type(Dog).id.to_list() == [5]
    assert model.agents.of_type(Animal).id.to_list() == [0, 1, 2, 3, 4, 5]
    assert model.agents.of_type(am.Agent).id.to_list() == [0, 1, 2, 3, 4, 5]


def test_a_class_without_agents_gives_an_empty_view():
    model = _meadow()
    dogs = model.agents.of_type(Dog)
    assert len(dogs) == 0 and list(dogs) == []
    assert dogs.energy.to_list() == []
    assert dogs.hunt().tolist() == []


def test_of_type_takes_a_class():
    model = _meadow()
    with pytest.raises(TypeError, match="of_type takes an agent class, not str"):
        model.agents.of_type("wolf")


def test_columns_of_the_view_read_and_write_the_agent_table():
    model = _meadow()
    wolves = model.agents.of_type(Wolf)
    assert wolves.energy.to_list() == [3, 3]
    wolves.energy = wolves.energy + 10
    assert model.agents_df["energy"].to_list() == [5, 5, 5, 13, 13]
    hungry = wolves.where(wolves.energy > 100)
    assert len(hungry) == 0
    strong = wolves.where(wolves.id > 3)
    assert strong.id.to_list() == [4]


def test_methods_of_the_class_are_called_on_the_view():
    model = _meadow()
    # The list's first agent is a Sheep, which has no ``hunt``.
    assert model.agents.of_type(Wolf).hunt().tolist() == ["wolf", "wolf"]
    assert model.agents.of_type(Sheep).graze().tolist() == ["sheep"] * 3
    assert model.agents_df["energy"].to_list() == [6, 6, 6, 5, 5]
    wolves = model.agents.where(model.agents.energy < 6)
    assert wolves.hunt().tolist() == ["wolf", "wolf"]
    with pytest.raises(AttributeError):
        model.agents.of_type(Sheep).hunt()


def test_a_method_call_on_an_empty_selection_of_a_class_reaches_no_agent():
    model = _meadow()
    wolves = model.agents.of_type(Wolf)
    assert wolves.where(wolves.energy > 100).hunt().tolist() == []
    assert wolves[[False, False]].hunt().tolist() == []
    assert model.agents_df["energy"].to_list() == [5, 5, 5, 3, 3]


def test_of_type_on_a_view_keeps_the_view_order_and_selection():
    model = _meadow()
    rich = model.agents.where(model.agents.id >= 2)
    assert rich.of_type(Wolf).id.to_list() == [3, 4]
    assert rich.of_type(Sheep).id.to_list() == [2]
    assert model.agents.of_type(Wolf).of_type(Sheep).id.to_list() == []


def test_a_view_holds_the_agents_the_list_had_when_it_was_made():
    model = _meadow()
    wolves = model.agents.of_type(Wolf)
    model.add_agents(2, agent_class=Wolf)
    assert wolves.id.to_list() == [3, 4]
    assert model.agents.of_type(Wolf).id.to_list() == [3, 4, 5, 6]
    model.agents.by_id(3).remove()
    assert wolves.id.to_list() == [4]
    assert model.agents.of_type(Wolf).id.to_list() == [4, 5, 6]


def test_the_classes_are_read_once_between_changes_of_the_list():
    model = _meadow()
    READS.clear()
    for _ in range(5):
        assert len(model.agents.of_type(Wolf)) == 2
        assert len(model.agents.of_type(Sheep)) == 3
    assert READS == []
    first = model.agents._type_cache
    model.agents.of_type(Dog)
    assert model.agents._type_cache is first
    model.add_agents(1, agent_class=Dog)
    assert model.agents.of_type(Dog).id.to_list() == [5]
    assert model.agents._type_cache is not first


def test_an_assignment_to_the_class_of_an_agent_is_seen():
    model = _meadow()
    assert model.agents.of_type(Wolf).id.to_list() == [3, 4]
    model.agents.by_id(0).__class__ = Wolf
    assert model.agents.of_type(Wolf).id.to_list() == [0, 3, 4]
    assert model.agents.of_type(Sheep).id.to_list() == [1, 2]


def test_rows_without_an_agent_object_belong_to_no_class():
    class Columns(am.Model):
        def setup(self):
            self.add_agents(4, wealth=1)

    model = Columns(_params())
    model._ensure_setup()
    assert len(model.agents.of_type(am.Agent)) == 0


def test_of_type_on_another_list_of_the_model():
    model = _meadow()
    some = am.AgentList(model, [model.agents.by_id(4), model.agents.by_id(1)])
    assert some.of_type(Wolf).id.to_list() == [4]
    assert some.of_type(Sheep).id.to_list() == [1]


def test_a_predator_prey_step():
    class Model(am.Model):
        def setup(self):
            self.sheep = self.add_agents(4, agent_class=Sheep)
            self.wolves = self.add_agents(2, agent_class=Wolf)

        def step(self):
            self.agents.of_type(Sheep).graze()
            wolves = self.agents.of_type(Wolf)
            wolves.hunt()
            for wolf in wolves:
                prey = self.agents.of_type(Sheep)
                if len(prey):
                    prey[0].remove()
            self.record_model("sheep", len(self.agents.of_type(Sheep)))
            self.record_model("wolves", len(self.agents.of_type(Wolf)))

    results = Model(_params(steps=3)).run()
    assert results.model["sheep"].to_list() == [2, 0, 0]
    assert results.model["wolves"].to_list() == [2, 2, 2]
    assert results.agents["id"].to_list() == [4, 5]
    assert results.agents["energy"].to_list() == [9, 9]
    assert isinstance(results.agents, pl.DataFrame)


def test_a_class_that_no_agent_was_added_of_has_empty_columns():
    class Empty(am.Model):
        def setup(self):
            self.first = self.add_agents(0, agent_class=Sheep, x=1)

    model = Empty(_params())
    model.run()
    assert model.agents_df.schema == {"id": pl.Int64, "step": pl.Int64, "x": pl.Null}
    for view in (model.agents.of_type(Sheep), model.first, model.agents.of_type(Wolf)):
        assert len(view) == 0
        assert view.x.to_list() == [] and view.numpy("x").tolist() == []
        assert view.id.dtype == pl.Int64
        view.x = 3
    model.add_agents(5, x=1.0)
    assert model.agents_df.schema == {"id": pl.Int64, "step": pl.Int64, "x": pl.Float64}
    assert model.agents_df["id"].to_list() == [0, 1, 2, 3, 4]
    assert model.agents.x.to_list() == [1.0] * 5


def test_adding_no_agents_keeps_the_types_of_the_table():
    model = am.Model(_params())
    model.agents_df = pl.DataFrame(
        {"id": [4, 7], "step": [0.5, 1.5]}, schema={"id": pl.UInt32, "step": pl.Float32}
    )
    model.add_agents(0, agent_class=Sheep, x=1)
    assert dict(model.agents_df.schema) == {"id": pl.UInt32, "step": pl.Float32, "x": pl.Null}
