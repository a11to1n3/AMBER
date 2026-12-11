"""Repeated runs of an experiment: one seed per iteration.

With ``iterations > 1`` and a ``seed`` in the parameters, iteration 0 runs
with the given seed and iteration ``i >= 1`` with a seed derived from it and
``i``. The runs differ, the experiment gives the same frames every time, and
the frames name the seed each run used.
"""

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

import ambr as am
import ambr.experiment as experiment_module
from ambr import Experiment, Sample, iteration_seeds
from ambr.optimization import (
    ParameterSpace,
    grid_search,
    objective_function,
    random_search,
)


class Giver(am.Agent):
    def setup(self):
        self.wealth = 1

    def step(self):
        if self.wealth > 0:
            other = self.model.agents.random_agent()
            other.wealth += 1
            self.wealth -= 1


class WealthModel(am.Model):
    model_reporters = {"richest": lambda m: m.agents.wealth.max()}

    def setup(self):
        self.add_agents(self.p.n, agent_class=Giver)

    def step(self):
        self.agents.step()


class Coin(am.Agent):
    def setup(self):
        self.heads = 0.0

    def step(self):
        self.heads = self.draw("flip")


class StreamsModel(am.Model):
    """Reads the NumPy generator, the stdlib generator and keyed draws."""

    model_reporters = {
        "numpy": lambda m: float(m.rng.random()),
        "stdlib": lambda m: m.random.random(),
        "keyed": lambda m: float(m.agents.heads.sum()),
        "seed_seen": lambda m: m.p.get("seed"),
        "iteration_seen": lambda m: m.p.get("iteration"),
    }

    def setup(self):
        self.add_agents(5, agent_class=Coin)

    def step(self):
        self.agents.step()


WEALTH = {"n": 40, "seed": 7, "steps": 15}
LABELS = ("n", "seed", "steps", "iteration", "run_seed")


def wealth_experiment(iterations, parameters=WEALTH, n=1):
    return Experiment(WealthModel, Sample(dict(parameters), n=n), iterations=iterations).run()


def of_iteration(frame, i):
    """Rows of one iteration without the columns the experiment adds."""
    rows = frame.filter(pl.col("iteration") == i)
    return rows.drop([c for c in LABELS if c in rows.columns])


def richest(frame, i):
    return frame.filter(pl.col("iteration") == i)["richest"].to_list()


# --- iteration_seeds ---------------------------------------------------------


def test_iteration_seeds_values():
    assert iteration_seeds(7, 3) == [7, 3618983171, 3831650445]


def test_iteration_seeds_are_the_spawned_children_of_the_seed():
    children = np.random.SeedSequence(7).spawn(6)
    seeds = iteration_seeds(7, 6)
    assert seeds[0] == 7
    for i in range(1, 6):
        assert seeds[i] == int(children[i].generate_state(1)[0])


def test_iteration_seeds_are_python_integers_below_two_to_the_32():
    seeds = iteration_seeds(2**40 + 5, 50)
    assert seeds[0] == 2**40 + 5
    assert all(type(seed) is int for seed in seeds)
    assert all(0 <= seed < 2**32 for seed in seeds[1:])


def test_iteration_seeds_are_distinct():
    seeds = iteration_seeds(0, 3000)
    assert len(set(seeds)) == 3000


def test_a_longer_list_starts_with_the_shorter_one():
    assert iteration_seeds(11, 9)[:4] == iteration_seeds(11, 4)


def test_iteration_seeds_of_zero_and_one_iteration():
    assert iteration_seeds(7, 0) == []
    assert iteration_seeds(7, 1) == [7]


def test_iteration_seeds_differ_between_seeds():
    assert not set(iteration_seeds(1, 20)) & set(iteration_seeds(2, 20))


def test_iteration_seeds_accept_numpy_integers():
    assert iteration_seeds(np.int64(7), np.int32(3)) == iteration_seeds(7, 3)


@pytest.mark.parametrize("seed", ["abc", 7.5, None, [1, 2]])
def test_iteration_seeds_reject_a_seed_that_is_not_an_integer(seed):
    with pytest.raises(TypeError, match="integer seed"):
        iteration_seeds(seed, 3)


def test_iteration_seeds_reject_negative_values():
    with pytest.raises(ValueError, match="seed must be non-negative"):
        iteration_seeds(-1, 3)
    with pytest.raises(ValueError, match="iterations must be non-negative"):
        iteration_seeds(1, -3)


def test_a_repeated_word_is_replaced_by_the_next_word_of_the_child(monkeypatch):
    words = {
        1: [7, 7, 11],   # 7 is the given seed
        2: [11, 12],     # 11 is the seed of iteration 1
        3: [13],
    }

    class Child:
        def __init__(self, entropy, spawn_key):
            assert entropy == 7
            (self.index,) = spawn_key

        def generate_state(self, n_words):
            return words[self.index][:n_words]

    fake_numpy = SimpleNamespace(random=SimpleNamespace(SeedSequence=Child))
    monkeypatch.setattr(experiment_module, "np", fake_numpy)

    assert iteration_seeds(7, 4) == [7, 11, 12, 13]


# --- Experiment --------------------------------------------------------------


def test_replicates_differ():
    model = wealth_experiment(3)["model"]

    runs = [richest(model, i) for i in range(3)]
    assert all(len(run) == WEALTH["steps"] for run in runs)
    assert runs[0] != runs[1]
    assert runs[0] != runs[2]
    assert runs[1] != runs[2]


def test_agent_tables_of_the_replicates_differ():
    agents = wealth_experiment(3)["agents"]

    tables = [of_iteration(agents, i)["wealth"].to_list() for i in range(3)]
    assert tables[0] != tables[1]
    assert tables[0] != tables[2]
    assert tables[1] != tables[2]


def test_running_the_experiment_twice_gives_the_same_frames():
    first = wealth_experiment(3)
    second = wealth_experiment(3)

    for key in ("parameters", "agents", "model"):
        assert first[key].height > 0
        assert first[key].equals(second[key]), key


def test_every_random_stream_of_the_model_differs_between_replicates():
    out = Experiment(
        StreamsModel, Sample({"seed": 3, "steps": 2}, n=1), iterations=3
    ).run()["model"]

    for column in ("numpy", "stdlib", "keyed"):
        values = [
            out.filter(pl.col("iteration") == i)[column].to_list() for i in range(3)
        ]
        assert values[0] != values[1], column
        assert values[0] != values[2], column
        assert values[1] != values[2], column


def test_the_frames_hold_the_seed_each_run_used():
    out = wealth_experiment(3)
    seeds = iteration_seeds(7, 3)

    assert out["info"]["run_seeds"] == [seeds]
    assert out["parameters"]["seed"].to_list() == [7]
    for key in ("model", "agents"):
        frame = out[key]
        assert frame["run_seed"].dtype == pl.Int64
        assert frame["seed"].unique().to_list() == [7]
        per_run = (
            frame.select("iteration", "run_seed").unique().sort("iteration")
        )
        assert per_run["iteration"].to_list() == [0, 1, 2]
        assert per_run["run_seed"].to_list() == seeds


def test_the_model_reads_the_seed_of_its_run_as_a_parameter():
    out = Experiment(
        StreamsModel, Sample({"seed": 3, "steps": 2}, n=1), iterations=3
    ).run()["model"]

    assert out["seed_seen"].to_list() == out["run_seed"].to_list()
    assert out["iteration_seen"].to_list() == out["iteration"].to_list()
    assert out["seed"].unique().to_list() == [3]


def test_iteration_zero_equals_a_single_run_with_the_given_seed():
    out = wealth_experiment(3)
    single = WealthModel(dict(WEALTH)).run()

    assert of_iteration(out["model"], 0).equals(single["model"])
    assert of_iteration(out["agents"], 0).equals(single["agents"])


def test_a_single_run_with_a_run_seed_repeats_that_replicate():
    out = wealth_experiment(3)

    for i, seed in enumerate(out["info"]["run_seeds"][0]):
        single = WealthModel({**WEALTH, "seed": seed}).run()
        assert of_iteration(out["model"], i).equals(single["model"]), i
        assert of_iteration(out["agents"], i).equals(single["agents"]), i


def test_more_iterations_keep_the_earlier_replicates():
    two = wealth_experiment(2)
    three = wealth_experiment(3)

    for key in ("model", "agents"):
        kept = three[key].filter(pl.col("iteration") < 2)
        assert kept.equals(two[key]), key


def test_one_iteration_runs_with_the_given_seed_and_adds_no_columns():
    out = wealth_experiment(1)
    single = WealthModel(dict(WEALTH)).run()
    labels = [pl.lit(value).alias(name) for name, value in WEALTH.items()]

    assert out["parameters"].equals(pl.DataFrame([WEALTH]))
    assert out["model"].columns == ["richest", "t", "n", "seed", "steps"]
    assert out["model"].equals(single["model"].with_columns(labels))
    assert out["agents"].columns == ["id", "step", "wealth", "n", "seed", "steps"]
    assert out["agents"].equals(single["agents"].with_columns(labels))


def test_each_combination_derives_its_seeds_from_its_own_seed():
    out = wealth_experiment(3, {"n": 40, "seed": [1, 2], "steps": 5}, n=2)

    assert out["info"]["run_seeds"] == [
        iteration_seeds(1, 3),
        iteration_seeds(2, 3),
    ]
    runs = out["model"].select("seed", "iteration", "run_seed").unique()
    assert runs.height == 6
    assert runs["run_seed"].n_unique() == 6
    trajectories = {
        tuple(rows["richest"].to_list())
        for rows in out["model"].partition_by("run_seed")
    }
    assert len(trajectories) == 6


def test_without_a_seed_no_seed_is_passed_or_recorded():
    out = Experiment(
        StreamsModel, Sample({"steps": 2}, n=1), iterations=3
    ).run()

    assert "run_seeds" not in out["info"]
    for key in ("model", "agents"):
        assert "run_seed" not in out[key].columns
        assert out[key]["iteration"].unique().sort().to_list() == [0, 1, 2]
    assert out["model"]["seed_seen"].null_count() == out["model"].height


def test_a_seed_of_none_is_passed_on_unchanged():
    out = Experiment(
        StreamsModel, Sample({"steps": 2, "seed": None}, n=1), iterations=2
    ).run()

    assert "run_seeds" not in out["info"]
    assert "run_seed" not in out["model"].columns
    assert out["model"]["seed_seen"].null_count() == out["model"].height


def test_seeded_and_unseeded_combinations_in_one_sample():
    out = Experiment(
        StreamsModel, Sample({"steps": 2, "seed": [3, None]}, n=2), iterations=2
    ).run()

    assert out["info"]["run_seeds"] == [iteration_seeds(3, 2), None]
    seeded = out["model"].filter(pl.col("seed") == 3)
    unseeded = out["model"].filter(pl.col("seed").is_null())
    assert seeded["run_seed"].to_list() == seeded["seed_seen"].to_list()
    assert unseeded.height == 4
    assert unseeded["run_seed"].null_count() == 4


@pytest.mark.parametrize("seed", [2**63 + 5, 2**64 + 5, 2**100])
def test_a_seed_beyond_the_int64_range_is_recorded_exactly(seed):
    out = Experiment(
        StreamsModel, Sample({"seed": seed, "steps": 2}, n=1), iterations=3
    ).run()
    seeds = iteration_seeds(seed, 3)

    assert out["info"]["run_seeds"] == [seeds]
    for key in ("model", "agents"):
        per_run = out[key].select("iteration", "run_seed").unique().sort("iteration")
        assert per_run["run_seed"].to_list() == seeds


def test_a_parameter_named_like_a_run_column_does_not_break_the_frames():
    out = wealth_experiment(
        2, {"n": 40, "seed": 7, "steps": 3, "iteration": 99, "run_seed": -1}
    )

    for key in ("model", "agents"):
        assert out[key]["iteration"].unique().sort().to_list() == [0, 1]
        assert out[key]["run_seed"].unique().sort().to_list() == sorted(
            iteration_seeds(7, 2)
        )


def test_a_seed_that_is_not_an_integer_is_rejected_before_any_run():
    runs = []

    class Counted(am.Model):
        def setup(self):
            runs.append(self.p.seed)

    experiment = Experiment(Counted, Sample({"seed": "abc", "steps": 1}, n=1), iterations=2)
    with pytest.raises(TypeError, match="integer seed"):
        experiment.run()
    assert runs == []


# --- objective_function, grid_search, random_search --------------------------


def last_richest(seed, n=40):
    return WealthModel({"n": n, "seed": seed, "steps": 15}).run()["model"]["richest"][-1]


def test_objective_function_averages_over_the_iteration_seeds():
    expected = [last_richest(seed) for seed in iteration_seeds(7, 4)]
    assert len(set(expected)) > 1

    value = objective_function(WealthModel, dict(WEALTH), "richest", iterations=4)

    assert value == pytest.approx(sum(expected) / 4)
    assert value == objective_function(WealthModel, dict(WEALTH), "richest", iterations=4)


def test_objective_function_with_one_iteration_uses_the_given_seed():
    value = objective_function(WealthModel, dict(WEALTH), "richest", iterations=1)

    assert value == last_richest(7)


def test_objective_function_does_not_change_the_parameters():
    parameters = dict(WEALTH)

    objective_function(WealthModel, parameters, "richest", iterations=3)

    assert parameters == WEALTH


def test_objective_function_without_a_seed_passes_none():
    seen = []

    class Recorder(am.Model):
        def setup(self):
            seen.append(self.p.get("seed", "missing"))

        def step(self):
            self.record_model("value", 1.0)

    objective_function(Recorder, {"steps": 1}, "value", iterations=3)
    objective_function(Recorder, {"steps": 1, "seed": None}, "value", iterations=2)

    assert seen == ["missing", "missing", "missing", None, None]


def test_grid_search_averages_over_the_iteration_seeds():
    space = ParameterSpace({"n": [30, 40], "seed": 7, "steps": 15})

    results = grid_search(WealthModel, space, "richest", iterations=3)

    by_n = {result["parameters"]["n"]: result["objective"] for result in results}
    for n in (30, 40):
        expected = [last_richest(seed, n) for seed in iteration_seeds(7, 3)]
        assert by_n[n] == pytest.approx(sum(expected) / 3)
    assert results == grid_search(WealthModel, space, "richest", iterations=3)


def test_random_search_averages_over_the_iteration_seeds():
    space = ParameterSpace({"n": [30, 40], "seed": 7, "steps": 15})

    results = random_search(
        WealthModel, space, "richest", n_samples=3, iterations=3, seed=0
    )

    for result in results:
        n = result["parameters"]["n"]
        expected = [last_richest(seed, n) for seed in iteration_seeds(7, 3)]
        assert result["objective"] == pytest.approx(sum(expected) / 3)


def test_the_parameters_frame_can_be_written_to_csv(tmp_path):
    out = wealth_experiment(2)
    out["parameters"].write_csv(tmp_path / "parameters.csv")
    assert pl.read_csv(tmp_path / "parameters.csv").equals(out["parameters"])


def test_seeds_on_both_sides_of_int64_run_together():
    seeds = [7, 2**63 + 5]
    out = Experiment(
        StreamsModel, Sample({"steps": 1, "seed": seeds}, n=2), iterations=2
    ).run()
    assert out["info"]["run_seeds"] == [iteration_seeds(seed, 2) for seed in seeds]


def test_the_tutorial_tells_the_repeats_of_a_combination_apart():
    page = (Path(__file__).parents[1] / "docs" / "tutorial.rst").read_text(encoding="utf-8")
    design = page[page.index("**Step 1: Design Experiment**"):]
    assert re.search(r"iterations=[2-9]", design)
    assert "group_by(['n_agents', 'seed', 'iteration'])" in design
