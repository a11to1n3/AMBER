"""``agents.random_agent()``, and ``agents.random()`` without building the ids."""

import copy
import random

import numpy as np
import pytest

import ambr as am


N = 120


class Person(am.Agent):
    def setup(self):
        self.wealth = 10
        self.group = self.id % 3


class People(am.Model):
    def setup(self):
        self.add_agents(self.p.n, agent_class=Person)

    def step(self):
        pass


def make_model(n=N, seed=5):
    model = People({"n": n, "steps": 1, "seed": seed})
    model.run()
    return model


# --- agents.random_agent() --------------------------------------------------


def test_random_agent_returns_the_agent_object():
    model = make_model()
    for _ in range(50):
        agent = model.agents.random_agent()
        assert agent is model.agents.by_id(agent.id)


def test_random_agent_repeats_with_the_seed():
    first, second, other = (
        [model.agents.random_agent().id for _ in range(40)]
        for model in (make_model(), make_model(), make_model(seed=6))
    )
    assert first == second
    assert first != other


def test_random_agent_picks_every_agent_equally_often():
    model = make_model(n=20)
    counts = np.bincount([model.agents.random_agent().id for _ in range(20_000)], minlength=20)
    # 1,000 expected per agent; the bounds lie about five standard deviations away.
    assert counts.sum() == 20_000
    assert counts.min() > 850 and counts.max() < 1150


def test_random_agent_is_one_draw_from_model_rng():
    model = make_model()
    reference = copy.deepcopy(model.rng)
    for _ in range(50):
        assert model.agents.random_agent().id == int(reference.random() * N)
    assert model.rng.random() == reference.random()


def test_the_largest_draw_picks_the_last_agent():
    # random() is at most 1 - 2**-53.
    largest = 1 - 2**-53
    for n in [1, 2, 3, 7, 64, 1000, 99_999, 2**20, 2**31 - 1, 2**31]:
        assert int(largest * n) == n - 1


def test_random_agent_never_returns_a_removed_agent():
    model = make_model(n=10)
    for agent in list(model.agents)[:7]:
        model.agents.remove(agent)
    assert {model.agents.random_agent().id for _ in range(200)} == {7, 8, 9}


def test_random_agent_of_a_selection_is_in_the_selection():
    model = make_model()
    view = model.agents.where(model.agents.group == 1)
    picked = {view.random_agent().id for _ in range(1_000)}
    assert picked == set(range(1, N, 3))
    nested = view.where(view.id < 10)
    assert {nested.random_agent().id for _ in range(200)} == {1, 4, 7}


def test_random_agent_of_another_agent_list_is_in_that_list():
    model = make_model()
    few = am.AgentList(model, [model.agents.by_id(i) for i in (3, 5, 8)])
    assert {few.random_agent().id for _ in range(200)} == {3, 5, 8}


def test_random_agent_with_another_generator_uses_its_choice():
    model = make_model()
    model.rng = random.Random(1)
    reference = random.Random(1)
    ids = model.agents.ids.to_list()
    for _ in range(20):
        assert model.agents.random_agent().id == reference.choice(ids)


def test_random_agent_of_an_empty_view_raises():
    model = make_model()
    with pytest.raises(ValueError, match="empty agent view"):
        model.agents.where(model.agents.wealth < 0).random_agent()
    with pytest.raises(ValueError, match="empty agent view"):
        make_model(n=0).agents.random_agent()


def test_random_agent_without_agent_objects_raises():
    class Columns(am.Model):
        def setup(self):
            self.add_agents(5, wealth=1)

        def step(self):
            pass

    model = Columns({"steps": 1, "seed": 1})
    model.run()
    with pytest.raises(ValueError, match="no agent object"):
        model.agents.random_agent()


class Giver(am.Agent):
    def setup(self):
        self.wealth = 10

    def step(self):
        if self.wealth > 0:
            self.model.agents.random_agent().wealth += 1
            self.wealth -= 1


class Giving(am.Model):
    def setup(self):
        self.add_agents(self.p.n, agent_class=Giver)

    def step(self):
        self.agents.step()


@pytest.mark.parametrize("auto_batch", [True, False])
def test_a_rule_that_writes_to_a_random_agent(auto_batch):
    model = Giving({"n": N, "steps": 5, "seed": 3})
    results = model.run(auto_batch=auto_batch)

    # The same exchange on a list, one agent after another.
    rng = np.random.default_rng(3)
    wealth = [10] * N
    for _ in range(5):
        for giver in range(N):
            if wealth[giver] > 0:
                wealth[int(rng.random() * N)] += 1
                wealth[giver] -= 1
    assert results.agents.sort("id")["wealth"].to_list() == wealth


def test_the_contract_names_each_agent_that_picks_a_random_agent():
    certificate = Giving({"n": 4, "steps": 1, "seed": 2}).run(contract="check")["contract"][0]
    shared = [v for v in certificate.violations if v.kind == "premise_p3_violation"]
    assert len(shared) == 1
    assert shared[0].ids == [0, 1, 2, 3]


def test_a_rule_that_picks_a_random_agent_is_reported_as_a_shared_draw(monkeypatch):
    # Coverage uses the tracing API that stops batching under a debugger.
    monkeypatch.setattr("ambr._auto_batch.gettrace", lambda: None)

    class Reader(Person):
        def step(self):
            self.wealth = self.model.agents.random_agent().wealth

    class Readers(am.Model):
        def setup(self):
            self.add_agents(self.p.n, agent_class=Reader)

        def step(self):
            self.agents.step()

    results = Readers({"n": N, "steps": 1, "seed": 1}).run()
    (entry,) = results.info["auto_batch"]["fallbacks"]
    assert entry["kind"] == "shared_random"
    assert "self.model.agents.random_agent" in entry["reason"]


# --- agents.random() --------------------------------------------------------


def test_random_after_removals_draws_what_rng_choice_draws():
    model = make_model()
    for agent in list(model.agents)[::4]:
        model.agents.remove(agent)
    ids = model.agents.ids.to_list()
    assert len(ids) == N - N // 4
    reference = copy.deepcopy(model.rng)
    for _ in range(50):
        assert model.agents.random() == int(reference.choice(ids))
    assert model.rng.random() == reference.random()


def test_random_returns_a_python_int():
    model = make_model()
    assert type(model.agents.random()) is int
    assert type(model.agents.where(model.agents.group == 1).random()) is int


def test_random_checks_the_number_of_agents():
    model = make_model()
    with pytest.raises(ValueError, match="n must be >= 1"):
        model.agents.random(0)
    with pytest.raises(ValueError, match="cannot sample"):
        model.agents.random(N + 1)
    assert len(model.agents.random(3)) == 3
