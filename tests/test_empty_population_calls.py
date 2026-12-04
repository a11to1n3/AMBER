"""Calling an agent method on a population with no agents calls nothing."""

import ambr as am


class _Person(am.Agent):
    def setup(self):
        self.age = 0

    def step(self):
        self.age += 1


class _Empty(am.Model):
    def setup(self):
        self.add_agents(self.p.n, agent_class=_Person)

    def step(self):
        self.agents.step()


def test_a_model_started_with_no_agents_runs():
    result = _Empty({"n": 0, "steps": 3, "show_progress": False}).run()
    assert result.agents.height == 0


def test_step_on_an_empty_population_returns_an_empty_array():
    model = _Empty({"n": 0, "steps": 1, "show_progress": False})
    model._ensure_setup()
    assert len(model.agents.step()) == 0


def test_a_population_whose_agent_objects_are_all_removed_keeps_running():
    class Shrinking(am.Model):
        def setup(self):
            self.add_agents(3, agent_class=_Person)

        def step(self):
            self.agents.step()
            for agent in list(self.agents):
                self.agents.remove(agent)

    model = Shrinking({"steps": 3, "show_progress": False})
    model.run()
    assert len(model.agents._agent_objects) == 0
