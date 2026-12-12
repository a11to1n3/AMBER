"""A gift to one random partner matches the Python loop and Mesa."""
import random

import pytest

import ambr as am


@pytest.fixture(autouse=True)
def disable_debugger_detection(monkeypatch):
    # Coverage uses the same tracing API as debuggers. Keep the coverage hook
    # installed while testing the path a model takes outside a debugger.
    monkeypatch.setattr("ambr._auto_batch.gettrace", lambda: None)


def _column(result, field="wealth"):
    return result.agents.sort("id")[field].to_list()


def _run_pair(model_class, parameters):
    batched = model_class(parameters)
    looped = model_class(dict(parameters))
    batched_result = batched.run()
    looped_result = looped.run(auto_batch=False)
    return batched, looped, batched_result, looped_result


class Giver(am.Agent):
    def setup(self):
        self.wealth = 1 + self.id % 4

    def step(self):
        if self.wealth > 0:
            other = self.model.random.choice(self.model.everyone)
            other.wealth += 1
            self.wealth -= 1


class Givers(am.Model):
    def setup(self):
        self.add_agents(self.p.n, agent_class=Giver)
        self.everyone = list(self.agents)

    def step(self):
        self.agents.step()


def test_choice_and_randrange_consume_the_same_draws():
    # random.Random.choice(seq) is seq[randrange(len(seq))]. The gift pass uses
    # randrange so it can write the column by index.
    seq = [object() for _ in range(17)]
    by_index, by_choice = random.Random(1), random.Random(1)
    for _ in range(200):
        assert seq[by_index.randrange(len(seq))] is by_choice.choice(seq)
    assert by_index.getstate() == by_choice.getstate()


def test_the_gift_matches_the_loop_and_the_random_state():
    parameters = {"n": 80, "steps": 7, "seed": 3}
    batched, looped, batched_result, looped_result = _run_pair(Givers, parameters)
    assert _column(batched_result) == _column(looped_result)
    assert batched.random.getstate() == looped.random.getstate()
    report = batched_result.info["auto_batch"]
    assert report["batches"] == 7
    assert report["agent_calls"] == 80 * 7
    assert report["fallbacks"] == []
    assert looped_result.info["auto_batch"]["batches"] == 0
    assert sum(_column(batched_result)) == sum(1 + i % 4 for i in range(80))


def test_a_higher_threshold_and_a_larger_gift_match_the_loop():
    class Saver(am.Agent):
        def setup(self):
            self.coins = self.id % 5

        def step(self):
            if self.coins > 2:
                other = self.model.random.choice(self.model.circle)
                other.coins += 2
                self.coins -= 2

    class Town(am.Model):
        def setup(self):
            self.add_agents(self.p.n, agent_class=Saver)
            self.circle = list(self.agents)

        def step(self):
            self.agents.step()

    batched, looped, result, looped_result = _run_pair(Town, {"n": 90, "steps": 4, "seed": 9})
    assert _column(result, "coins") == _column(looped_result, "coins")
    assert batched.random.getstate() == looped.random.getstate()
    assert result.info["auto_batch"]["batches"] == 4
    assert result.info["auto_batch"]["fallbacks"] == []
    assert sum(_column(result, "coins")) == sum(i % 5 for i in range(90))


def test_a_batched_update_in_the_same_step_is_visible_to_the_gift():
    class Grower(Giver):
        def grow(self):
            self.wealth += 1

    class Town(Givers):
        def setup(self):
            self.add_agents(self.p.n, agent_class=Grower)
            self.everyone = list(self.agents)

        def step(self):
            self.agents.grow()
            self.agents.step()

    batched, looped, result, looped_result = _run_pair(Town, {"n": 70, "steps": 3, "seed": 4})
    assert _column(result) == _column(looped_result)
    assert batched.random.getstate() == looped.random.getstate()
    assert result.info["auto_batch"]["batches"] == 6


def test_reading_an_agent_after_the_run_sees_the_column():
    model = Givers({"n": 64, "steps": 2, "seed": 1})
    result = model.run()
    assert [agent.wealth for agent in model.agents] == result.agents.sort("id")["wealth"].to_list()


def test_fewer_than_64_agents_stay_in_the_loop():
    result = Givers({"n": 40, "steps": 2, "seed": 1}).run()
    report = result.info["auto_batch"]
    assert report["batches"] == 0
    assert {entry["kind"] for entry in report["fallbacks"]} == {"too_few_agents"}


def test_a_reordered_list_stays_in_the_loop_with_the_same_wealth():
    class Town(Givers):
        def setup(self):
            self.add_agents(self.p.n, agent_class=Giver)
            self.everyone = list(reversed(self.agents))

    batched, looped, result, looped_result = _run_pair(Town, {"n": 64, "steps": 3, "seed": 2})
    assert _column(result) == _column(looped_result)
    assert batched.random.getstate() == looped.random.getstate()
    assert result.info["auto_batch"]["batches"] == 0
    assert {entry["kind"] for entry in result.info["auto_batch"]["fallbacks"]} == {"partner_list"}


def test_a_list_edited_between_steps_matches_the_loop():
    class Town(Givers):
        def step(self):
            if self.t == 1:
                self.everyone.reverse()
            self.agents.step()

    batched, looped, result, looped_result = _run_pair(Town, {"n": 64, "steps": 2, "seed": 5})
    assert _column(result) == _column(looped_result)
    assert batched.random.getstate() == looped.random.getstate()
    assert result.info["auto_batch"]["batches"] == 1
    assert {entry["kind"] for entry in result.info["auto_batch"]["fallbacks"]} == {"partner_list"}


def test_replacing_choice_stays_in_the_loop_and_uses_the_replacement():
    class Town(Givers):
        def setup(self):
            self.add_agents(self.p.n, agent_class=Giver)
            self.everyone = list(self.agents)
            self.random.choice = lambda seq: seq[-1]

    batched, looped, result, looped_result = _run_pair(Town, {"n": 64, "steps": 2, "seed": 1})
    assert _column(result) == _column(looped_result)
    assert batched.random.getstate() == looped.random.getstate()
    assert result.info["auto_batch"]["batches"] == 0
    assert {entry["kind"] for entry in result.info["auto_batch"]["fallbacks"]} == {"shared_random"}
    # The replacement sends every gift to the last agent, so the others never gain a coin.
    start = [1 + i % 4 for i in range(64)]
    wealth = _column(result)
    assert sum(wealth) == sum(start)
    assert wealth[-1] > start[-1]
    assert all(wealth[i] <= start[i] for i in range(63))


def test_a_stranger_in_the_partner_list_raises_from_the_loop():
    class Town(Givers):
        def setup(self):
            self.add_agents(self.p.n, agent_class=Giver)
            self.everyone = [object()] * self.p.n

    parameters = {"n": 64, "steps": 1, "seed": 1}
    with pytest.raises(AttributeError):
        Town(parameters).run()
    with pytest.raises(AttributeError):
        Town(parameters).run(auto_batch=False)


def test_a_float_field_and_an_uneven_gift_stay_in_the_loop():
    class Floater(am.Agent):
        def setup(self):
            self.wealth = 1.0

        def step(self):
            if self.wealth > 0:
                other = self.model.random.choice(self.model.everyone)
                other.wealth += 1
                self.wealth -= 1

    class Uneven(am.Agent):
        def setup(self):
            self.wealth = 3

        def step(self):
            if self.wealth > 0:
                other = self.model.random.choice(self.model.everyone)
                other.wealth += 1
                self.wealth -= 2

    class Town(am.Model):
        def setup(self):
            self.add_agents(self.p.n, agent_class=self.p.kind)
            self.everyone = list(self.agents)

        def step(self):
            self.agents.step()

    for kind, expected in ((Floater, "column_data"), (Uneven, "shared_random")):
        model = Town({"n": 64, "steps": 2, "seed": 1, "kind": kind})
        looped = Town({"n": 64, "steps": 2, "seed": 1, "kind": kind})
        result = model.run()
        looped_result = looped.run(auto_batch=False)
        assert _column(result) == _column(looped_result)
        assert model.random.getstate() == looped.random.getstate()
        report = result.info["auto_batch"]
        assert report["batches"] == 0
        assert {entry["kind"] for entry in report["fallbacks"]} == {expected}


def test_an_update_past_int64_stays_in_the_loop_without_drawing_first():
    class Rich(Giver):
        def setup(self):
            self.wealth = (1 << 63) - 1 if self.id == 0 else 1

    class Town(Givers):
        def setup(self):
            self.add_agents(self.p.n, agent_class=Rich)
            self.everyone = list(self.agents)

    batched, looped, result, looped_result = _run_pair(Town, {"n": 64, "steps": 1, "seed": 1})
    assert _column(result) == _column(looped_result)
    assert batched.random.getstate() == looped.random.getstate()
    assert result.info["auto_batch"]["batches"] == 0
    assert {entry["kind"] for entry in result.info["auto_batch"]["fallbacks"]} == {"integer_overflow"}


def test_a_contract_check_names_each_agent():
    result = Givers({"n": 64, "steps": 1, "seed": 1}).run(contract="check")
    report = result.info["auto_batch"]
    assert report["batches"] == 0
    assert {entry["kind"] for entry in report["fallbacks"]} == {"contract_check"}


def test_giving_to_oneself_keeps_the_coin():
    # choice can return the agent whose turn it is. The two updates cancel.
    values = [1, 0, 4]
    calls = iter((0, 2))

    def draw(count):
        assert count == 3
        return next(calls)

    from ambr._auto_batch import _give_in_order

    _give_in_order(values, draw, 0, 1)
    assert values == [1, 0, 4]


def test_the_page_exchange_matches_mesa_and_the_loop():
    mesa = pytest.importorskip("mesa")

    class MoneyAgent(am.Agent):
        def setup(self):
            self.wealth = 1

        def step(self):
            if self.wealth > 0:
                other = self.model.random.choice(self.model.everyone)
                other.wealth += 1
                self.wealth -= 1

    class MoneyModel(am.Model):
        def setup(self):
            self.add_agents(self.p.n, agent_class=MoneyAgent)
            self.everyone = list(self.agents)

        def step(self):
            self.agents.step()

    class MesaAgent(mesa.Agent):
        def __init__(self, model):
            super().__init__(model)
            self.wealth = 1

        def step(self):
            if self.wealth > 0:
                other = self.model.random.choice(self.model.everyone)
                other.wealth += 1
                self.wealth -= 1

    class MesaModel(mesa.Model):
        def __init__(self, n, seed):
            super().__init__(rng=seed)
            MesaAgent.create_agents(self, n)
            self.everyone = list(self.agents)

        def step(self):
            self.agents.do("step")

    parameters = {"n": 100, "steps": 50, "seed": 42}
    batched, looped, result, looped_result = _run_pair(MoneyModel, parameters)
    mesa_model = MesaModel(100, 42)
    for _ in range(50):
        mesa_model.step()
    mesa_wealth = [agent.wealth for agent in mesa_model.everyone]
    assert _column(result) == _column(looped_result) == mesa_wealth
    assert batched.random.getstate() == looped.random.getstate()
    assert sorted(mesa_wealth)[-5:] == [4, 4, 5, 5, 7]
    assert result.info["auto_batch"]["batches"] == 50
    assert result.info["auto_batch"]["fallbacks"] == []
