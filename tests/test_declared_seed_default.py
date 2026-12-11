"""A model class may declare a default ``seed`` in ``params``.

When the caller gives no seed, the run is seeded with the declared default,
as if the caller had given it: two such runs are equal, and the seed that
``model.p`` and the results report is the seed that the run used.
"""
import pytest

import ambr as am


class Seeded(am.Model):
    params = {"n": (int, 4), "steps": (int, 3), "seed": (int, 0)}

    def setup(self):
        self.add_agents(self.p.n, agent_class=am.Agent)

    def step(self):
        self.record_model("random", self.random.random())
        self.record_model("rng", float(self.rng.random()))
        self.record_model("nprandom", float(self.nprandom.random()))
        self.record_model("keyed", self.agents[0].draw("move"))


class Unseeded(Seeded):
    params = {"n": (int, 4), "steps": (int, 3)}


class SeedWithoutDefault(Seeded):
    params = {"n": (int, 4), "steps": (int, 3), "seed": int}


def draws(model_class, **parameters):
    model = model_class({"show_progress": False, **parameters})
    results = model.run()
    frame = results.model.select("random", "rng", "nprandom", "keyed")
    return model, results, frame.to_dicts()


def test_a_run_without_a_seed_uses_the_declared_default():
    first, _, a = draws(Seeded)
    second, _, b = draws(Seeded)
    _, _, given = draws(Seeded, seed=0)
    assert a == b == given
    assert first.p.seed == second.p.seed == 0


def test_the_results_report_the_seed_the_run_used():
    _, results, _ = draws(Seeded)
    assert results.info["seed"] == 0
    assert results.info["parameters"]["seed"] == 0


def test_a_given_seed_wins_over_the_default():
    model, _, a = draws(Seeded, seed=5)
    _, _, default = draws(Seeded)
    assert model.p.seed == 5
    assert a != default
    assert draws(Seeded, seed=5)[2] == a


def test_a_given_seed_of_none_runs_unseeded():
    first, _, a = draws(Seeded, seed=None)
    _, _, b = draws(Seeded, seed=None)
    assert first.p.seed is None
    assert a != b


@pytest.mark.parametrize("model_class", [Unseeded, SeedWithoutDefault])
def test_a_class_without_a_default_seed_runs_unseeded(model_class):
    first, _, a = draws(model_class)
    _, _, b = draws(model_class)
    assert first.p.get("seed") is None
    assert a != b


def test_a_declared_default_is_coerced_like_a_given_seed():
    class TextSeed(Seeded):
        params = {"n": (int, 4), "steps": (int, 3), "seed": (int, "0")}

    model, _, a = draws(TextSeed)
    assert model.p.seed == 0
    assert a == draws(Seeded, seed=0)[2]


def test_compare_modes_runs_with_the_declared_default():
    report = am.compare_modes(Seeded, {"n": 4, "show_progress": False}, steps=2)
    assert report.seed == 0
