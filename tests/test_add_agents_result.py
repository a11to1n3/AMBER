"""``model.add_agents(...)`` returns a view of the agents it made."""

from __future__ import annotations

import pytest

import ambr as am


def _params(**extra):
    return {"steps": 3, "seed": 1, "show_progress": False, **extra}


class Sheep(am.Agent):
    def setup(self):
        self.energy = 5

    def graze(self):
        self.energy += 1
        return self.id


class Wolf(am.Agent):
    def setup(self):
        self.energy = 3

    def hunt(self):
        return self.id


class Meadow(am.Model):
    def setup(self):
        self.sheep = self.add_agents(3, agent_class=Sheep)
        self.wolves = self.add_agents(2, agent_class=Wolf)


def _meadow():
    model = Meadow(_params())
    model._ensure_setup()
    return model


def test_add_agents_returns_the_agents_it_made():
    model = _meadow()
    assert type(model.sheep) is type(model.agents.where(model.agents.energy > 0))
    assert len(model.sheep) == 3 and len(model.wolves) == 2
    assert model.sheep.id.to_list() == [0, 1, 2]
    assert model.wolves.id.to_list() == [3, 4]
    assert [type(agent) for agent in model.wolves] == [Wolf, Wolf]
    assert model.wolves[0] is model.agents.by_id(3)
    assert len(model.agents) == 5


def test_assigning_the_result_to_model_agents_keeps_the_list_of_every_agent():
    class Births(am.Model):
        def setup(self):
            self.agents = self.add_agents(2, agent_class=Sheep)

        def step(self):
            self.agents.graze()
            self.agents = self.add_agents(1, agent_class=Sheep)

    model = Births(_params())
    roster = model.agents
    results = model.run()
    assert model.agents is roster and type(roster) is am.AgentList
    assert len(model.agents) == 5
    assert results.agents["energy"].to_list() == [8, 8, 7, 6, 5]


def test_assigning_the_result_for_rows_only_to_model_agents():
    class Rows(am.Model):
        def setup(self):
            self.agents = self.add_agents(2, energy=1)
            self.agents = self.add_agents(1, energy=4)

        def step(self):
            self.agents.energy = self.agents.energy + 1

    model = Rows(_params())
    results = model.run()
    assert results.agents["energy"].to_list() == [4, 4, 7]


def test_a_function_can_make_the_agents():
    model = am.Model(_params())
    wolves = model.add_agents(2, agent_class=lambda model, agent_id: Wolf(model, agent_id))
    assert wolves.hunt().tolist() == [0, 1]
    for wolf in list(wolves):
        wolf.remove()
    assert len(wolves.hunt()) == 0 and len(model.agents.hunt()) == 0


def test_other_values_can_be_assigned_to_model_agents():
    model = _meadow()
    roster = model.agents
    strong = roster.where(roster.energy > 4)
    model.agents = strong
    assert model.agents is strong
    model.agents = wolves = am.AgentList(model, list(model.wolves))
    assert model.agents is wolves
    # The view lists agents of another list than this one.
    model.agents = model.sheep
    assert model.agents is model.sheep


def test_a_sum_of_lists_assigned_to_model_agents_takes_removed_agents_back():
    model = _meadow()
    sheep = model.sheep[0]
    model.agents.remove(sheep)
    model.agents = model.agents + [sheep]
    model.agents.where(model.agents.id < 3).graze()
    assert [agent.id for agent in model.agents] == [1, 2, 3, 4, 0]
    assert model.agents_df["id"].to_list() == [1, 2, 3, 4, 0]
    assert model.agents.energy.to_list() == [6, 6, 3, 3, 6]


def test_a_model_class_can_define_agents_itself():
    class Own(am.Model):
        @property
        def agents(self):
            return self._mine

        @agents.setter
        def agents(self, value):
            self._mine = value

        def setup(self):
            self.add_agents(2, agent_class=Sheep)

    model = Own(_params())
    model._ensure_setup()
    assert [agent.id for agent in model.agents] == [0, 1]


def test_the_returned_view_reads_and_writes_columns():
    model = _meadow()
    model.wolves.energy = 10
    assert model.agents_df["energy"].to_list() == [5, 5, 5, 10, 10]
    assert model.sheep.energy.to_list() == [5, 5, 5]
    strong = model.wolves.where(model.wolves.energy > 5)
    assert strong.id.to_list() == [3, 4]


def test_methods_are_called_on_the_returned_agents():
    model = _meadow()
    assert model.wolves.hunt().tolist() == [3, 4]
    assert model.sheep.graze().tolist() == [0, 1, 2]
    assert model.agents_df["energy"].to_list() == [6, 6, 6, 3, 3]


def test_add_agents_without_a_class_returns_the_new_rows():
    class Columns(am.Model):
        def setup(self):
            self.first = self.add_agents(4, wealth=1)
            self.second = self.add_agents(2, wealth=[5, 6])

    model = Columns(_params())
    model._ensure_setup()
    assert model.first.id.to_list() == [0, 1, 2, 3]
    assert model.second.id.to_list() == [4, 5]
    assert model.second.wealth.to_list() == [5, 6]
    model.second.wealth = 9
    assert model.agents.wealth.to_list() == [1, 1, 1, 1, 9, 9]
    assert len(model.agents) == 6


def test_adding_no_agents_returns_an_empty_view():
    model = _meadow()
    none = model.add_agents(0, agent_class=Wolf)
    assert len(none) == 0 and list(none) == []
    assert none.hunt().tolist() == []
    assert len(model.agents) == 5


def test_a_later_removal_leaves_the_returned_view():
    model = _meadow()
    model.agents.by_id(1).remove()
    assert model.sheep.id.to_list() == [0, 2]
    more = model.add_agents(2, agent_class=Sheep)
    assert more.id.to_list() == [5, 6]
    assert model.sheep.id.to_list() == [0, 2]


def test_agent_list_with_a_count_is_the_list_of_its_agents():
    model = _meadow()
    more = am.AgentList(model, 2, Wolf)
    assert type(more) is am.AgentList
    assert [agent.id for agent in more] == [5, 6]


def test_a_method_call_on_a_view_of_the_whole_list_is_batched(monkeypatch):
    monkeypatch.setattr("ambr._auto_batch.gettrace", lambda: None)

    class Saver(am.Agent):
        def setup(self):
            self.wealth = 1

        def step(self):
            self.wealth += 1

    class Model(am.Model):
        def setup(self):
            self.savers = self.add_agents(200, agent_class=Saver)

        def step(self):
            self.savers.step()

    results = Model(_params()).run()
    info = results.info["auto_batch"]
    assert info["batches"] == 3 and info["agent_calls"] == 600
    assert info["fallbacks"] == []
    assert results.agents["wealth"].unique().to_list() == [4]


def test_a_method_call_on_a_view_of_part_of_the_list_runs_in_the_loop(monkeypatch):
    monkeypatch.setattr("ambr._auto_batch.gettrace", lambda: None)

    class Saver(am.Agent):
        def setup(self):
            self.wealth = 1

        def step(self):
            self.wealth += 1

    class Model(am.Model):
        def setup(self):
            self.first = self.add_agents(200, agent_class=Saver)
            self.second = self.add_agents(100, agent_class=Saver)

        def step(self):
            self.first.step()

    results = Model(_params()).run()
    info = results.info["auto_batch"]
    assert info["batches"] == 0
    assert [entry["kind"] for entry in info["fallbacks"]] == ["agent_selection"]
    assert results.agents["wealth"].to_list() == [4] * 200 + [1] * 100


def test_the_contract_check_runs_its_replay_with_a_returned_view_on_the_model():
    class Racer(am.Agent):
        def step(self):
            if self.id == 0:
                self.x = 1
            else:
                self.y = self.model.agents.x.sum()

    class Model(am.Model):
        def setup(self):
            self.racers = self.add_agents(2, agent_class=Racer, x=0, y=0)

        def step(self):
            self.activate_agents()

    results = Model(_params(steps=1)).run(contract="check")
    race, = [v for v in results["contract"][0].violations if v.kind == "activation_race"]
    # The swapped order ran and gave another result.
    assert race.divergence_witness is True
    assert results.agents["y"].to_list() == [0, 1]
