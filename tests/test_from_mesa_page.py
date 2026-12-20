"""The "Coming from Mesa" page.

The tests run the page's code as printed and compare the output with the
output shown, evaluate every call that the page's table names, check each
difference the page describes, and compare the page's timings with the
benchmark records. The Mesa half runs where Mesa 3.5 or later is installed.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest

import ambr as am
from tests.test_doc_fences import DOC_PATHS, _extract_rst

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "docs/from_mesa.rst").read_text(encoding="utf-8")
PYTHON_BLOCKS = _extract_rst(PAGE)
# The page as one line, for sentences that wrap.
FLAT = " ".join(PAGE.split())


def _block(start: str) -> str:
    """The one Python block of the page that begins with ``start``."""
    found = [code for code in PYTHON_BLOCKS if code.startswith(start)]
    assert len(found) == 1, start
    return found[0]


def _text_blocks() -> list[str]:
    blocks = []
    for match in re.finditer(r"\.\. code-block:: text\n\n((?:   .*\n|\n)+)", PAGE):
        lines = [line[3:] for line in match.group(1).splitlines()]
        blocks.append("\n".join(lines).strip() + "\n")
    return blocks


MESA_MODEL = _block("import mesa")
AMBER_MODEL = _block("import ambr as am")
SWEEP = _block("sample = am.Sample(")
COLUMN_MODEL = _block("class ColumnMoneyModel(MoneyModel):")
MODEL_OUTPUT, SWEEP_OUTPUT = _text_blocks()
# The AMBER block without its run, for tests that build their own models.
AMBER_CLASSES = AMBER_MODEL.split("\nresults = ")[0]


def _run(code: str, tmp_path: Path, *options: str) -> str:
    """Run ``code`` as a script and return what it prints."""
    script = tmp_path / "example.py"
    script.write_text(code, encoding="utf-8")
    path = [str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]
    proc = subprocess.run(
        [sys.executable, *options, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(filter(None, path)),
            "PYTHONUTF8": "1",
        },
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def _mesa():
    """Mesa 3.5 or later, the versions the page's Mesa code is written for."""
    mesa = pytest.importorskip("mesa")
    version = tuple(int(part) for part in mesa.__version__.split(".")[:2])
    if not (3, 5) <= version < (4, 0):
        pytest.skip(f"the page's Mesa code is for Mesa 3.5 and later 3.x, not {mesa.__version__}")
    return mesa


def _page_classes() -> dict:
    namespace: dict = {}
    exec(AMBER_CLASSES, namespace)
    return namespace


# --- The model in both frameworks ---------------------------------------------


def test_the_amber_model_prints_the_output_shown(tmp_path):
    assert _run(AMBER_MODEL, tmp_path) == MODEL_OUTPUT


def test_the_mesa_model_prints_the_same_output(tmp_path):
    _mesa()
    assert _run(MESA_MODEL, tmp_path, "-W", "error") == MODEL_OUTPUT


def test_the_agent_step_is_the_same_text_in_both():
    def agent_step(code):
        agent = code.split("class MoneyAgent")[1].split("class MoneyModel")[0]
        return agent[agent.index("    def step(self):"):].strip()

    assert agent_step(MESA_MODEL) == agent_step(AMBER_MODEL)
    assert "self.model.random.choice" in agent_step(AMBER_MODEL)


def test_the_benchmark_exchange_agent_has_the_page_rule():
    runner = (ROOT / "benchmarks/run_mesa_style.py").read_text(encoding="utf-8")
    agent = runner.split("class AmberExchangeAgent")[1].split("AMBER_AGENTS")[0]
    page = AMBER_MODEL.split("class MoneyAgent")[1].split("class MoneyModel")[0]

    def rule(code):
        body = code[code.index("    def step(self):"):]
        return re.sub(r"self\.model\.\w+\)", "self.model.AGENTS)", " ".join(body.split()))

    assert rule(agent) == rule(page)


def test_the_sweep_prints_the_output_shown(tmp_path):
    assert _run(AMBER_MODEL + "\n" + SWEEP, tmp_path) == MODEL_OUTPUT + SWEEP_OUTPUT


def test_the_column_model_keeps_every_coin():
    namespace = _page_classes()
    exec(COLUMN_MODEL, namespace)
    results = namespace["ColumnMoneyModel"]({"n": 300, "steps": 40, "seed": 3}).run()
    wealth = results.agents["wealth"]
    assert results.info["mode"] == "vectorized"
    assert wealth.sum() == 300 and wealth.min() >= 0 and wealth.max() > 1


# --- The table of calls -------------------------------------------------------


def _table() -> list[tuple[str, str]]:
    calls = PAGE[PAGE.index("Mesa calls and their AMBER counterparts"):PAGE.index(".. _from-mesa-differences:")]
    body = calls[calls.index(".. list-table::"):]
    rows = []
    for row in re.split(r"\n   \* - ", body)[1:]:
        left, right = row.split("\n     - ", 1)
        rows.append((" ".join(left.split()), " ".join(right.split())))
    assert rows[0] == ("Mesa 3", "AMBER")
    return rows[1:]


def _literals(cells) -> list[str]:
    found: list[str] = []
    for cell in cells:
        for literal in re.findall(r"``(.+?)``", cell):
            if literal not in found:
                found.append(literal)
    return found


AMBER_LITERALS = _literals(right for _, right in _table())
MESA_LITERALS = _literals(left for left, _ in _table())

# Literals that are not expressions; the named test covers each.
AMBER_DESCRIBED = {
    "class MoneyAgent(am.Agent)": "test_the_amber_model_prints_the_output_shown",
    "setup(self)": "test_the_amber_model_prints_the_output_shown",
    "random.Random": "test_random_streams_have_the_types_in_the_table",
    '"steps": 50': "test_the_amber_model_prints_the_output_shown",
    "model_reporters": "test_reporters_fill_the_result_tables",
    "agent_reporters": "test_reporters_fill_the_result_tables",
    'self.record_model("richest", value)': "test_reporters_fill_the_result_tables",
    "update()": "test_reporters_fill_the_result_tables",
    "x": "test_every_amber_call_in_the_table_runs[am.plot_grid(results.agents)]",
    "y": "test_every_amber_call_in_the_table_runs[am.plot_grid(results.agents)]",
}
AMBER_CALLS = [literal for literal in AMBER_LITERALS if literal not in AMBER_DESCRIBED]


class _Wolf(am.Agent):
    def setup(self):
        self.wealth = 1 + self.id
        self.kind = "wolf"
        self.x = self.id % 3
        self.y = self.id // 3

    def step(self):
        self.wealth += 1


class _World(am.Model):
    model_reporters = {"richest": lambda m: m.agents.wealth.max()}
    agent_reporters = {"wealth": "wealth"}

    def setup(self):
        self.add_agents(self.p.n, agent_class=_Wolf)

    def step(self):
        self.agents.step()

    def update(self):
        self.record_model("total", int(self.agents.wealth.sum()))


def _world_parameters():
    return {"n": 6, "steps": 2, "seed": 1}


def test_the_table_has_no_unsorted_amber_literal():
    assert set(AMBER_DESCRIBED) <= set(AMBER_LITERALS)
    assert len(AMBER_CALLS) >= 20


@pytest.mark.parametrize("literal", AMBER_CALLS)
def test_every_amber_call_in_the_table_runs(literal):
    if literal.startswith("am.plot_"):
        matplotlib = pytest.importorskip("matplotlib")
        matplotlib.use("Agg")
    model = _World(_world_parameters())
    # ``model.run...`` entries start a model that has not run yet.
    results = _World(_world_parameters()).run() if literal.startswith("model.run") else model.run()
    names = {
        "am": am,
        "model": model,
        "self": model,
        "results": results,
        "agent": model.agents[0] if len(model.agents) else None,
        "MoneyAgent": _Wolf,
        "MoneyModel": _World,
        "Wolf": _Wolf,
        "n": 2,
        "parameters": {"n": [6, 6, 8, 8], "seed": [1, 2, 1, 2], "steps": 2},
    }
    value = eval(literal, names)
    expected = {
        "agent.id": 0,
        "model.t": 2,
        "self.agents.wealth.sum()": 6 + 15 + 2 * 6,
    }
    if literal in expected:
        assert value == expected[literal]
    if literal in ("self.random", "self.rng"):
        # The table says: in a model or an agent.
        assert eval(literal, {**names, "self": model.agents[0]}) is value


def test_random_streams_have_the_types_in_the_table():
    import random

    import numpy as np

    model = _World(_world_parameters())
    model.run()
    agent = model.agents[0]
    assert type(model.random) is random.Random and agent.random is model.random
    assert isinstance(model.rng, np.random.Generator) and agent.rng is model.rng


def test_reporters_fill_the_result_tables():
    results = _World(_world_parameters()).run()
    # model_reporters and record_model() in update() both give a column per step.
    assert results.model.sort("t")["richest"].to_list() == [7, 8]
    assert results.model.sort("t")["total"].to_list() == [27, 33]
    assert results.model["t"].to_list() == [1, 2]
    # agent_reporters give one row per agent and step.
    assert results.agent_vars.shape == (12, 3)
    assert set(results.agent_vars.columns) == {"id", "wealth", "t"}
    assert isinstance(results.model, pl.DataFrame) and isinstance(results.agents, pl.DataFrame)


MESA_DESCRIBED = {
    "class MoneyAgent(mesa.Agent)",
    "__init__(self, model)",
    "mesa.DataCollector(model_reporters=..., agent_reporters=...)",
    "mesa.visualization.SolaraViz",
}


def test_every_mesa_call_in_the_table_runs():
    mesa = _mesa()
    importlib.import_module("mesa.discrete_space")
    importlib.import_module("mesa.experimental.continuous_space")

    class Wolf(mesa.Agent):
        def __init__(self, model):
            super().__init__(model)
            self.wealth = 1

        def step(self):
            self.wealth += 1

    class World(mesa.Model):
        def __init__(self, n=3, rng=None):
            super().__init__(rng=rng)
            Wolf.create_agents(self, n)
            self.datacollector = mesa.DataCollector(
                model_reporters={"richest": lambda m: max(a.wealth for a in m.agents)},
                agent_reporters={"wealth": "wealth"},
            )

        def step(self):
            self.agents.do("step")
            self.datacollector.collect(self)

    assert MESA_DESCRIBED <= set(MESA_LITERALS)
    for literal in MESA_LITERALS:
        if literal in MESA_DESCRIBED:
            continue
        model = World(rng=1)
        model.step()
        names = {
            "mesa": mesa,
            "model": model,
            "self": model,
            "agent": next(iter(model.agents)),
            "datacollector": model.datacollector,
            "MoneyAgent": Wolf,
            "MoneyModel": World,
            "Wolf": Wolf,
            "n": 2,
            "parameters": {"n": [2, 3]},
        }
        if literal == "mesa.batch_run(MoneyModel, parameters)":
            literal = "mesa.batch_run(MoneyModel, parameters, max_steps=3, display_progress=False)"
        if literal == "model.running = False":
            exec(literal, names)
            assert model.running is False
            continue
        eval(literal, names)
        if literal in ("self.random", "self.rng"):
            eval(literal, {**names, "self": names["agent"]})
    assert callable(mesa.DataCollector)
    visualization = importlib.util.find_spec("mesa.visualization")
    sources = Path(visualization.submodule_search_locations[0]).glob("*.py")
    assert any("def SolaraViz" in source.read_text(encoding="utf-8") for source in sources)


# --- What works differently ---------------------------------------------------


def test_an_attribute_can_hold_a_list_a_dictionary_or_an_agent():
    class Keeper(am.Agent):
        def setup(self):
            self.seen = []
            self.tags = {"a": 1}
            self.friend = None

        def step(self):
            self.seen.append(self.model.t)
            self.friend = self.model.agents[(self.id + 1) % len(self.model.agents)]

    class Keepers(am.Model):
        def setup(self):
            self.add_agents(3, agent_class=Keeper)

        def step(self):
            self.agents.step()

    model = Keepers({"steps": 2, "seed": 0})
    model.run()
    first = model.agents[0]
    assert list(first.seen) == [0, 1]
    assert dict(first.tags) == {"a": 1}
    assert isinstance(first.friend, Keeper) and first.friend.id == 1


def test_the_step_counter_is_zero_in_the_first_step():
    seen = {"step": [], "update": []}

    class Counter(am.Model):
        def setup(self):
            self.add_agents(2)

        def step(self):
            seen["step"].append(self.t)

        def update(self):
            seen["update"].append(self.t)

    results = Counter({"steps": 3, "seed": 0}).run()
    # update() also runs once after setup(), before the first step.
    assert seen["step"] == [0, 1, 2]
    assert seen["update"][-3:] == [1, 2, 3]
    assert results.model["t"].to_list() == [1, 2, 3]


def test_mesa_time_is_one_in_the_first_step():
    mesa = _mesa()
    seen = []

    class Counter(mesa.Model):
        def step(self):
            seen.append(self.time)

    model = Counter(rng=1)
    model.run_for(2)
    assert seen == [1.0, 2.0]


class _Kind(am.Agent):
    def step(self):
        self.energy -= 1
        self.calls += 1


class _WolfKind(_Kind):
    def setup(self):
        self.kind = "wolf"
        self.energy = 5
        self.calls = 0


class _SheepKind(_Kind):
    def setup(self):
        self.kind = "sheep"
        self.energy = 3
        self.calls = 0


def test_one_list_holds_every_kind_of_agent():
    lists = {}

    class Pasture(am.Model):
        def setup(self):
            lists["wolves"] = self.add_agents(2, agent_class=_WolfKind)
            lists["sheep"] = self.add_agents(3, agent_class=_SheepKind)

        def step(self):
            self.agents.step()

    model = Pasture({"steps": 1, "seed": 0})
    model.run()
    assert len(model.agents) == 5
    assert [type(agent) for agent in model.agents] == [_WolfKind] * 2 + [_SheepKind] * 3
    # add_agents returns the agents it made.
    assert [type(agent) for agent in lists["wolves"]] == [_WolfKind] * 2
    assert [type(agent) for agent in lists["sheep"]] == [_SheepKind] * 3
    wolves = model.agents.of_type(_WolfKind)
    assert len(wolves) == 2 and {type(agent) for agent in wolves} == {_WolfKind}
    # The agents of a subclass are among them.
    assert len(model.agents.of_type(_Kind)) == 5
    # Both hold the agents that existed when they were made.
    model.add_agents(1, agent_class=_WolfKind)
    assert len(wolves) == 2 and len(lists["wolves"]) == 2
    assert len(model.agents.of_type(_WolfKind)) == 3


def test_mesa_keeps_each_agent_under_its_own_class_in_one_growing_set():
    mesa = _mesa()

    class Wolf(mesa.Agent):
        pass

    class Dog(Wolf):
        pass

    model = mesa.Model(rng=1)
    Wolf.create_agents(model, 2)
    wolves = model.agents_by_type[Wolf]
    Dog.create_agents(model, 1)
    assert len(model.agents_by_type[Wolf]) == 2 and len(model.agents_by_type[Dog]) == 1
    Wolf.create_agents(model, 1)
    assert len(wolves) == 3


def test_a_removed_agent_leaves_the_table():
    called = []

    class Marked(_SheepKind):
        def step(self):
            super().step()
            called.append((self.model.t, self.id))
            if self.model.t == 0 and self.id == 1:
                # A later agent, an earlier one, and none loses its turn.
                self.model.agents.by_id(2).remove()
                self.model.agents.by_id(0).remove()

    class Pasture(am.Model):
        def setup(self):
            self.add_agents(5, agent_class=Marked)

        def step(self):
            self.agents.step()

    model = Pasture({"steps": 3, "seed": 0})
    model._ensure_setup()
    removed = model.agents.by_id(2)
    results = model.run()
    assert [agent.id for agent in model.agents] == [1, 3, 4]
    assert [agent_id for t, agent_id in called if t == 0] == [0, 1, 3, 4]
    assert [agent_id for t, agent_id in called if t == 2] == [1, 3, 4]
    # Column reads and the results leave the removed agents out.
    assert model.agents.energy.to_list() == [0, 0, 0]
    assert results.agents["id"].to_list() == [1, 3, 4]
    assert results.agents["calls"].to_list() == [3, 3, 3]
    # The object keeps its id and the values it had.
    assert removed.id == 2 and removed.energy == 3 and removed.calls == 0
    # No later agent gets a removed agent's id.
    assert model.add_agents(1, agent_class=Marked).id.to_list() == [5]
    # A loop that removes agents runs over a copy of the list.
    for agent in list(model.agents):
        agent.remove()
    assert len(model.agents) == 0 and model.agents_df.height == 0


def test_mesa_remove_takes_the_agent_out_of_the_model():
    mesa = _mesa()
    model = mesa.Model(rng=1)
    mesa.Agent.create_agents(model, 3)
    agent = next(iter(model.agents))
    agent.remove()
    assert len(model.agents) == 2 and agent not in model.agents


def test_random_order_draws_from_the_numpy_generator():
    class Shuffled(am.Model):
        def setup(self):
            self.add_agents(20, agent_class=_SheepKind)

        def step(self):
            self.activate_agents(mode="random")

    model = Shuffled({"steps": 1, "seed": 5})
    model.run_step()
    python_stream = model.random.getstate()
    numpy_stream = model.rng.bit_generator.state
    model.run_step()
    assert model.random.getstate() == python_stream
    assert model.rng.bit_generator.state != numpy_stream
    assert model.agents.calls.to_list() == [2] * 20


class _Parent(am.Agent):
    def step(self):
        self.model.called.append((self.model.t, self.id))
        if self.model.t == 0 and self.id == 0:
            self.model.add_agents(1, agent_class=_Parent)


@pytest.mark.parametrize("call", ["self.agents.step()", "self.activate_agents()"])
def test_agents_added_during_a_step(call):
    class Family(am.Model):
        def setup(self):
            self.called = []
            self.add_agents(2, agent_class=_Parent)

        def step(self):
            eval(call)

    assert f"``{call}``" in PAGE
    model = Family({"steps": 2, "seed": 0})
    model.run()
    assert [agent for t, agent in model.called if t == 0] == [0, 1]
    assert [agent for t, agent in model.called if t == 1] == [0, 1, 2]


def test_mesa_calls_an_agent_added_during_a_step_at_the_next_one():
    mesa = _mesa()
    called = []

    class Parent(mesa.Agent):
        def step(self):
            called.append((self.model.time, self.unique_id))
            if self.model.time == 1 and self.unique_id == 1:
                Parent(self.model)

    class Family(mesa.Model):
        def __init__(self, rng=None):
            super().__init__(rng=rng)
            Parent.create_agents(self, 2)

        def step(self):
            self.agents.do("step")

    Family(rng=1).run_for(2)
    assert called == [(1, 1), (1, 2), (2, 1), (2, 2), (2, 3)]


def test_a_grid_holds_one_agent_per_cell_and_plot_grid_needs_x_and_y():
    class Town(am.Model):
        def setup(self):
            self.add_agents(2)
            self.env = am.GridEnvironment(self, size=3)
            self.env.add_agent(0, (1, 1))

    model = Town({"steps": 1, "seed": 0})
    results = model.run()
    with pytest.raises(ValueError, match="already occupied"):
        model.env.add_agent(1, (1, 1))
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    with pytest.raises(KeyError, match="requires column 'x'"):
        am.plot_grid(results.agents)


def test_results_convert_to_pandas():
    pandas = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    results = _World(_world_parameters()).run()
    assert isinstance(results.model.to_pandas(), pandas.DataFrame)


def test_a_sample_matches_its_lists_by_position():
    sample = am.Sample({"n": [50, 50, 100, 100], "seed": [1, 2, 1, 2], "steps": 50}, n=4)
    assert sample.combinations == [
        {"steps": 50, "n": 50, "seed": 1},
        {"steps": 50, "n": 50, "seed": 2},
        {"steps": 50, "n": 100, "seed": 1},
        {"steps": 50, "n": 100, "seed": 2},
    ]


def test_two_runs_with_the_same_seed_are_equal():
    model_class = _page_classes()["MoneyModel"]
    # The lists of a Sample are matched by position: two runs with seed 7.
    sample = am.Sample({"n": [40, 40], "seed": [7, 7], "steps": 15}, n=2)
    sweep = am.Experiment(model_class, sample).run()
    richest = sweep["model"]["richest"].to_list()
    runs = [richest[:15], richest[15:]]
    assert runs[0] == runs[1] and len(runs[0]) == 15
    other = am.Experiment(model_class, am.Sample({"n": 40, "seed": 8, "steps": 15}, n=1)).run()
    assert other["model"]["richest"].to_list() != runs[0]


def test_grid_search_returns_one_value_per_combination():
    model_class = _page_classes()["MoneyModel"]
    space = am.ParameterSpace({"n": [20, 30], "seed": [1, 2], "steps": 5})
    found = am.grid_search(model_class, space, metric="richest")
    assert len(found) == 4
    assert {(entry["parameters"]["n"], entry["parameters"]["seed"]) for entry in found} == {
        (20, 1), (20, 2), (30, 1), (30, 2)}
    assert all(isinstance(entry["objective"], float) for entry in found)


def test_a_rule_on_own_numbers_is_batched_and_other_rules_are_not(monkeypatch):
    # Coverage uses the tracing API that stops batching under a debugger.
    monkeypatch.setattr("ambr._auto_batch.gettrace", lambda: None)

    class Saver(am.Agent):
        def setup(self):
            self.wealth = 0.25 + (self.id % 40) / 40

        def step(self):
            if self.wealth > 0.5:
                self.wealth = self.wealth * 0.99
            else:
                self.wealth = self.wealth + 0.1

    class Savers(am.Model):
        def setup(self):
            self.add_agents(self.p.n, agent_class=Saver)

        def step(self):
            self.agents.step()

    parameters = {"n": 200, "steps": 6, "seed": 1}
    batched = Savers(parameters).run()
    looped = Savers(parameters).run(auto_batch=False)
    report = batched.info["auto_batch"]
    assert report["batches"] == 6 and report["agent_calls"] == 1200 and report["fallbacks"] == []
    assert batched.agents.sort("id")["wealth"].to_list() == looped.agents.sort("id")["wealth"].to_list()

    # A string, a draw from a shared stream and a helper method keep a rule in the loop.
    def named(self):
        self.mood = "rich" if self.wealth > 0.5 else "poor"

    def lucky(self):
        self.wealth = self.wealth + self.random.random()

    def helped(self):
        self.grow()

    for step in (named, lucky, helped):
        person = type("Person", (Saver,), {
            "step": step, "grow": Saver.step,
            "setup": lambda self: (Saver.setup(self), setattr(self, "mood", "poor")),
        })

        class Town(am.Model):
            def setup(self):
                self.add_agents(self.p.n, agent_class=person)

            def step(self):
                self.agents.step()

        report = Town(parameters).run().info["auto_batch"]
        assert report["batches"] == 0 and len(report["fallbacks"]) == 1, step.__name__
        assert report["fallbacks"][0]["kind"] in ("unsupported_operation", "shared_random")

    exchange = _page_classes()["MoneyModel"]({"n": 50, "steps": 4, "seed": 1}).run()
    report = exchange.info["auto_batch"]
    assert report["batches"] == 0
    assert [(entry["class"], entry["method"]) for entry in report["fallbacks"]] == [("MoneyAgent", "step")]
    assert report["fallbacks"][0]["reason"]


# --- What each framework has ---------------------------------------------------


def test_amber_lacks_what_the_page_says_it_lacks():
    # When one of these arrives, the page's list of what AMBER lacks changes.
    for name in ("HexGrid", "VoronoiGrid", "PropertyLayer", "SolaraViz"):
        assert not hasattr(am, name), name
    assert not hasattr(am.Model, "schedule_event")


def test_amber_has_what_the_page_says_it_has():
    import inspect

    assert callable(am.Model.gpu)
    assert "contract" in inspect.signature(am.Model.run).parameters
    assert "auto_batch" in inspect.signature(am.Model.run).parameters
    assert callable(am.SMACOptimizer) and callable(am.smac_batch_calibrate)
    for page in ("going_faster", "api/contract", "api/optimization", "environments_schelling",
                 "quickstart", "comparison"):
        assert f":doc:`{page}`" in PAGE and (ROOT / "docs" / f"{page}.rst").is_file()
    # The comparison page has the mesa-frames example that the page refers to.
    assert "\nmesa-frames\n-----------\n" in (ROOT / "docs/comparison.rst").read_text(encoding="utf-8")


def test_mesa_has_what_the_page_says_it_has():
    mesa = _mesa()
    space = importlib.import_module("mesa.discrete_space")
    for name in ("HexGrid", "VoronoiGrid", "PropertyLayer"):
        assert hasattr(space, name), name
    assert hasattr(mesa.Model, "schedule_event")


# --- Timings --------------------------------------------------------------------


def _mesa_style():
    report = json.loads((ROOT / "benchmarks/results/mesa_style.json").read_text())
    return report, {(c["workload"], c["lane"], c["n"]): c["median_s"] for c in report["cells"]}


def test_the_same_code_timings_are_the_benchmark_record():
    report, seconds = _mesa_style()
    assert report["environment"]["mesa"] == "3.5.4" and report["environment"]["cpu"] == "Apple M2 Pro"
    assert report["environment"]["python"].startswith("3.13") and report["protocol"]["steps"] == 50
    commit = report["environment"]["revision"][:7]
    assert f"commit ``{commit}`` for the same agent code" in FLAT
    sizes = [n for n in report["protocol"]["agents"] if n >= 10_000]
    ratios = [seconds[("decay", "mesa", n)] / seconds[("decay", "amber", n)] for n in sizes]
    assert f"{min(ratios):.1f}–{max(ratios):.1f} times faster" in FLAT
    # At 1,000 agents Mesa runs the own-field rule slightly faster.
    amber, mesa = seconds[("decay", "amber", 1_000)], seconds[("decay", "mesa", 1_000)]
    assert mesa < amber
    assert f"Mesa is slightly faster: {mesa * 1e3:.1f} ms instead of {amber * 1e3:.1f} ms" in FLAT
    amber, mesa = seconds[("decay", "amber", 100_000)], seconds[("decay", "mesa", 100_000)]
    assert f"{amber:.2f} s instead of {mesa:.2f} s" in FLAT
    amber, mesa = seconds[("exchange", "amber", 100_000)], seconds[("exchange", "mesa", 100_000)]
    assert f"{amber:.1f} s instead of {mesa:.1f} s" in FLAT
    faster = [seconds[("exchange", "mesa", n)] / seconds[("exchange", "amber", n)] for n in sizes]
    assert min(faster) > 1
    assert f"exchange, which writes another agent's field, runs {min(faster):.1f}–{max(faster):.1f} times faster" in FLAT
    small = seconds[("exchange", "amber", 1_000)] / seconds[("exchange", "mesa", 1_000)]
    assert small > 1 and f"Mesa runs the exchange {small:.1f} times faster" in FLAT
    # One Python call per agent is slower than Mesa on both rules at every size.
    assert all(seconds[(workload, "amber-loop", n)] > seconds[(workload, "mesa", n)]
               for workload in ("decay", "exchange") for n in report["protocol"]["agents"])
    assert all(check["same_final_state"] for check in report["checks"])


def test_the_table_at_the_top_follows_from_the_records():
    start = PAGE.index(".. list-table:: Time for the same work")
    table = " ".join(PAGE[start:PAGE.index("There are three ways to start")].split())
    report, seconds = _mesa_style()
    sizes = [n for n in report["protocol"]["agents"] if n >= 10_000]
    batched = [seconds[(w, "mesa", n)] / seconds[(w, "amber", n)] for w in ("decay", "exchange") for n in sizes]
    assert f"{min(batched):.1f} to {max(batched):.1f} times faster from 10,000 agents" in table
    _, cells = _schelling()
    times = {key: cell["median_ms_per_step"] for key, cell in cells.items()}
    smallest, *larger = sorted({side for _, side in cells})
    households = cells[("amber-columns", larger[0])]["households"]
    columns = [times[("mesa", side)] / times[("amber-columns", side)] for side in larger]
    assert (f"{_whole(min(columns))} to {_whole(max(columns))} times faster for Schelling's model "
            f"from {households} households") in table
    # One Python call per agent: both rules of the same-code record and Schelling's model.
    loop = [seconds[(w, "amber-loop", n)] / seconds[(w, "mesa", n)]
            for w in ("decay", "exchange") for n in report["protocol"]["agents"]]
    loop += [times[("amber-households", side)] / times[("mesa", side)] for side in larger]
    assert min(report["protocol"]["agents"]) > households
    assert f"{min(loop):.1f} to {max(loop):.1f} times slower from {households} agents" in table
    _, cells = _column_gpu()
    gpu = _column_gpu_ratios(cells, GPU, 100_000)
    assert len(gpu) == 4
    assert f"{_times(min(gpu.values()))} to {_times(max(gpu.values()))} times faster for four models with 100,000 agents" in table
    # The smallest cases, with and without one step in columns.
    report = json.loads((ROOT / "benchmarks/results/mesa_columns.json").read_text())
    smallest_cells = {(c["model"], c["lane"]): c for c in report["cells"] if c["side"] == 10}
    assert all(smallest_cells[(m, "mesa")]["median_ms_per_step"]
               < smallest_cells[(m, "mesa-with-columns")]["median_ms_per_step"] for m in ("life", "schelling"))
    assert times[("mesa", smallest)] < min(times[("amber-columns", smallest)], times[("amber-households", smallest)])
    assert "with about 100 agents, Mesa is faster than AMBER" in FLAT


def test_the_readme_speed_table_is_the_benchmark_record():
    report, seconds = _mesa_style()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    flat = " ".join(readme.split())
    environment, sizes = report["environment"], report["protocol"]["agents"]
    assert (f"AMBER {environment['ambr']} and Mesa {environment['mesa']}, "
            f"{report['protocol']['steps']} steps on an {environment['cpu']}") in flat
    small, large = sizes[0], sizes[1:]
    assert f"| Agent rule | {small:,} agents | {large[0]:,} to {large[-1]:,} agents |" in readme
    rows = {line.split(" | ")[0][2:]: line for line in readme.splitlines() if line.startswith("| ")}

    def span(values):
        return f"{min(values):.1f}–{max(values):.1f}×"

    for workload, label in (
        ("decay", "Changes the agent's own numbers (batched automatically)"),
        ("exchange", "Gives one coin to a partner drawn with `self.model.random.choice` (batched automatically)"),
    ):
        mesa_ahead = seconds[(workload, "amber", small)] / seconds[(workload, "mesa", small)]
        amber_ahead = [seconds[(workload, "mesa", n)] / seconds[(workload, "amber", n)] for n in large]
        assert mesa_ahead > 1 and min(amber_ahead) > 1
        assert rows[label] == (f"| {label} | Mesa {mesa_ahead:.1f}× faster | "
                               f"AMBER {span(amber_ahead)} faster |")
    loop = {n: [seconds[(w, "amber-loop", n)] / seconds[(w, "mesa", n)] for w in ("decay", "exchange")]
            for n in sizes}
    assert min(min(values) for values in loop.values()) > 1
    label = "Either rule, one Python call per agent (`auto_batch=False`)"
    assert rows[label] == (f"| {label} | Mesa {span(loop[small])} faster | "
                           f"Mesa {span([v for n in large for v in loop[n]])} faster |")
    # Column operations: Schelling's record, from the smallest grid on which they win.
    schelling = json.loads((ROOT / "benchmarks/results/schelling_examples.json").read_text())
    cells = {(c["lane"], c["side"]): c for c in schelling["cells"]}
    sides = schelling["protocol"]["sides"]
    ratios = [cells[("mesa", side)]["median_ms_per_step"]
              / cells[("amber-columns", side)]["median_ms_per_step"] for side in sides]
    assert ratios[0] < 1 and min(ratios[1:]) > 1
    households = [cells[("amber-columns", side)]["households"] for side in sides[1:]]
    assert (f"runs {_whole(min(ratios[1:]))} to {_whole(max(ratios[1:]))} times faster than "
            f"Mesa's own example from {households[0]:,} to {households[-1]:,} households "
            f"(AMBER {schelling['environment']['ambr']}, {schelling['environment']['cpu']};") in flat
    # Column and GPU modes: the 0.9.2 run on the RTX 3090 workstation.
    report, cells = _column_gpu()
    assert report["amber"].startswith("0.9.2") and report["mesa"] == ["3.5.4"]
    assert report["machine"]["cpu"].startswith("11th Gen Intel(R) Core(TM) i9-11900KF")
    assert report["machine"]["gpu"] == "NVIDIA GeForce RTX 3090"
    assert ("AMBER 0.9.2 and Mesa 3.5.4, "
            f"{report['steps']} steps on an Intel Core i9-11900KF and an NVIDIA RTX 3090:") in flat
    assert "| Agents | Column operations on the CPU | Column operations on the GPU |" in readme
    sizes = sorted({n for (implementation, _, n) in cells if implementation == "Mesa"})
    assert sizes == [1_000, 10_000, 100_000, 1_000_000]

    def comparison(implementation, n):
        ratios = _column_gpu_ratios(cells, implementation, n)
        ahead = [r for r in ratios.values() if r >= 1]
        text = f"AMBER {_times(min(ahead))}–{_times(max(ahead))}× faster"
        behind = {w: 1 / r for w, r in ratios.items() if r < 1}
        assert len(behind) <= 1
        for workload, ratio in behind.items():
            text += f"; Mesa {ratio:.1f}× faster on {_WORKLOADS[workload]}"
        return text

    rows = {line.split(" | ")[0][2:]: line for line in readme.splitlines() if line.startswith("| ")}
    for n in sizes:
        assert rows[f"{n:,}"] == f"| {n:,} | {comparison(COLUMN, n)} | {comparison(GPU, n)} |"
    unfinished = [w for w in _WORKLOADS if cells[("Mesa", w, sizes[-1])]["status"] != "complete"]
    assert unfinished == ["sir"] and report["guard_seconds"] == 600
    assert (f"At {sizes[-1]:,} agents Mesa's SIR did not finish within 10 minutes, so that row "
            "covers the other three workloads") in flat


COLUMN, GPU = "AMBER vectorized CPU", "AMBER GPU"
_WORKLOADS = {"wealth": "Wealth transfer", "walk": "Random walk", "sir": "SIR", "schelling": "Schelling"}


def _column_gpu():
    report = json.loads((ROOT / "benchmarks/results/column_gpu_mesa_0_9_2.json").read_text())
    return report, {(c["implementation"], c["workload"], c["agents"]): c for c in report["cells"]}


def _column_gpu_ratios(cells, implementation, n) -> dict[str, float]:
    """Mesa's median over AMBER's, for each workload that Mesa finished."""
    return {w: cells[("Mesa", w, n)]["median_s"] / cells[(implementation, w, n)]["median_s"]
            for w in _WORKLOADS if cells[("Mesa", w, n)]["status"] == "complete"}


def _times(value: float) -> str:
    return f"{value:.1f}" if value < 10 else f"{value:,.0f}"


def _seconds(value: float) -> str:
    return f"{value:.0f}" if value >= 100 else f"{value:#.3g}".rstrip(".")


def test_the_column_gpu_table_is_the_benchmark_record():
    report, cells = _column_gpu()
    assert report["gates"] == {"amber_modes": "ALL_MODE_AGREEMENT_CHECKS_PASSED 1007",
                               "mesa_port_cases": 1007, "mesa_port_passed": 1007}
    assert (report["seed"], report["steps"], report["warmups"], report["retained_runs"]) == (42, 50, 2, 5)
    compare = json.loads((ROOT / "benchmarks/results/compare_0_8_0.json").read_text())
    # The timing drivers are the files of the 0.8.0 and 0.9.0 comparison.
    assert compare["driver_sha256"].items() <= report["driver_sha256"].items()
    assert set(report["driver_sha256"]) - set(compare["driver_sha256"]) == {"modes/check_mode_agreement.py"}
    guard = report["guard_seconds"]
    lines = []
    for workload, name in _WORKLOADS.items():
        for i, n in enumerate(sorted({n for (_, w, n) in cells if w == workload})):
            column, gpu = cells[(COLUMN, workload, n)], cells[(GPU, workload, n)]
            assert column["status"] == gpu["status"] == "complete"
            assert len(column["samples_s"]) == len(gpu["samples_s"]) == 5
            mesa = cells.get(("Mesa", workload, n))
            if mesa is None:
                times = ["not run", "—", "—"]
            elif mesa["status"] == "complete":
                times = [_seconds(mesa["median_s"]),
                         f"{_times(mesa['median_s'] / column['median_s'])}×",
                         f"{_times(mesa['median_s'] / gpu['median_s'])}×"]
            else:
                assert mesa["seconds_lower_bound"] == guard
                times = [f"> {guard}", f"> {guard // column['median_s']:,.0f}×",
                         f"> {guard // gpu['median_s']:,.0f}×"]
            lines.append(f"| {name if i == 0 else ''} | {n:,} | {times[0]} | {_seconds(column['median_s'])} | "
                         f"{_seconds(gpu['median_s'])} | {times[1]} | {times[2]} |")
    readme = (ROOT / "benchmarks/README.md").read_text(encoding="utf-8")
    section = readme[readme.index("### Column and GPU modes next to Mesa"):readme.index("### AMBER 0.8.0 and 0.9.0")]
    assert "\n".join(lines) in section
    flat = " ".join(section.split())
    stop = next(c for c in cells.values() if c["status"] != "complete")
    assert (stop["stopped_phase"], stop["stopped_repeat"]) == ("warmup", 0)
    assert (f"At {stop['agents']:,} agents the {guard}-second guard stopped Mesa's SIR in its first "
            f"warm-up, after {stop['steps_completed_before_stop']} of the {report['steps']} steps") in flat
    assert ("Python 3.11.4" in flat and report["machine"]["amber_python"] == "3.11.4"
            and f"Mesa on Python {report['machine']['mesa_python']}" in flat)


def test_the_benchmarks_page_quotes_the_column_gpu_record():
    report, cells = _column_gpu()
    page = " ".join((ROOT / "docs/benchmarks.rst").read_text(encoding="utf-8").split())

    def span(implementation, n):
        ratios = _column_gpu_ratios(cells, implementation, n).values()
        return f"{_times(min(ratios))} to {_times(max(ratios))} times faster"

    assert (f"At 100,000 agents the column mode ran {span(COLUMN, 100_000)} than Mesa and the GPU "
            f"{span(GPU, 100_000).removesuffix(' times faster')} times faster") in page
    finished = _column_gpu_ratios(cells, COLUMN, 1_000_000)
    assert len(finished) == 3
    assert (f"At 1 million agents, on the three workloads that Mesa finished within the "
            f"{report['guard_seconds']}-second guard, the column mode ran {span(COLUMN, 1_000_000)} "
            f"and the GPU {span(GPU, 1_000_000)}") in page
    stop = next(c for c in cells.values() if c["status"] != "complete")
    assert (f"The guard stopped Mesa's SIR after {stop['steps_completed_before_stop']} of its "
            f"{report['steps']} steps") in page
    sir, schelling = (lambda i: cells[(i, "sir", 1_000)]["median_s"]), (lambda i: cells[(i, "schelling", 1_000)]["median_s"])
    assert sir("Mesa") < sir(COLUMN) and schelling("Mesa") < schelling(GPU)
    assert (f"Mesa was faster than the column mode on SIR ({sir('Mesa'):.2f} s instead of {sir(COLUMN):.2f} s) "
            f"and than the GPU on Schelling ({schelling('Mesa'):.3f} s instead of {schelling(GPU):.3f} s)") in page


def _milliseconds(value: float) -> str:
    """Two significant digits, as the page prints a time per step."""
    if value >= 100:
        return f"{round(value, -1):,.0f}"
    for limit, digits in ((10, 0), (1, 1), (0.1, 2)):
        if value >= limit:
            return f"{value:.{digits}f}"
    return f"{value:.3f}"


def _schelling():
    report = json.loads((ROOT / "benchmarks/results/schelling_examples.json").read_text())
    return report, {(c["lane"], c["side"]): c for c in report["cells"]}


def _schelling_rows() -> list[list[str]]:
    lines = PAGE[PAGE.index(".. list-table:: Milliseconds per step"):].splitlines()
    # The table is the directive line and the indented lines that follow it.
    end = next(i for i, line in enumerate(lines[1:], 1) if line and not line.startswith(" "))
    body = "\n".join(lines[:end])
    rows = [[" ".join(cell.split()) for cell in re.split(r"\n\s+- ", row)]
            for row in re.split(r"\n   \* - ", body)[1:]]
    assert rows[0] == ["Households", "Mesa's example", "AMBER, column operations",
                       "AMBER, method per household"]
    return rows[1:]


def test_the_schelling_table_is_the_benchmark_record():
    report, cells = _schelling()
    environment, protocol = report["environment"], report["protocol"]
    assert environment["mesa"] == "3.5.4" and environment["cpu"] == "Apple M2 Pro"
    assert environment["python"].startswith("3.13")
    revision = environment["revision"][:7]
    assert (f"``{revision}`` for Schelling's model" in FLAT
            or f"``{revision}`` for the same agent code and for Schelling's model" in FLAT)
    assert (protocol["density"], protocol["threshold"], protocol["steps"], protocol["runs"]) == (
        0.8, 0.5, 20, 5)
    assert "80% occupied" in FLAT and "half of its" in FLAT
    assert f"{protocol['steps']} steps" in FLAT and "five runs" in FLAT
    rows = _schelling_rows()
    assert len(rows) == len(protocol["sides"])
    for side, row in zip(protocol["sides"], rows):
        columns = cells[("amber-columns", side)]
        assert row == [
            f"{columns['households']:,}",
            _milliseconds(cells[("mesa", side)]["median_ms_per_step"]),
            _milliseconds(columns["median_ms_per_step"]),
            _milliseconds(cells[("amber-households", side)]["median_ms_per_step"]),
        ]
        # The three lanes time about the same number of households.
        for lane in ("mesa", "amber-households"):
            assert abs(cells[(lane, side)]["households"] / columns["households"] - 1) < 0.1
        for lane in ("mesa", "amber-columns", "amber-households"):
            timed = [s for s in cells[(lane, side)]["samples"] if s["phase"] == "timed"]
            assert len(timed) == protocol["runs"]
            # Every lane sorts the households: most are content after the last step.
            assert cells[(lane, side)]["median_content_share"] > 0.9


def test_the_schelling_sentences_follow_from_the_table():
    _, cells = _schelling()
    sides = sorted({side for _, side in cells})

    def ratio(slow, fast, side):
        return cells[(slow, side)]["median_ms_per_step"] / cells[(fast, side)]["median_ms_per_step"]

    smallest, larger = sides[0], sides[1:]
    # On the smallest grid Mesa's example is the fastest of the three.
    assert ratio("amber-columns", "mesa", smallest) > 1
    assert ratio("amber-households", "mesa", smallest) > 1
    faster = [ratio("mesa", "amber-columns", side) for side in larger]
    slower = [ratio("amber-households", "mesa", side) for side in larger]
    assert min(faster) > 1 and faster == sorted(faster)
    assert f"{_whole(min(faster))} to {_whole(max(faster))} times faster" in FLAT
    assert f"{min(slower):.1f} to {max(slower):.1f} times slower" in FLAT
    households = [cells[("amber-columns", side)]["households"] for side in sides]
    assert f"With {households[0]:,} households" in FLAT
    assert f"From {households[1]:,} households" in FLAT


def _whole(value: float) -> str:
    return f"{value:,.0f}"


# --- The page in the docs -----------------------------------------------------


def test_the_page_is_linked_and_its_code_is_scanned():
    index = (ROOT / "docs/index.rst").read_text(encoding="utf-8")
    assert re.search(r"^   from_agentpy\n   from_mesa\n", index, re.M)
    assert ":doc:`from_mesa`" in (ROOT / "docs/quickstart.rst").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "https://ambr.readthedocs.io/en/latest/from_mesa.html" in readme
    assert "docs/from_mesa.rst" in DOC_PATHS
    assert ":ref:`from-mesa-differences`" in PAGE and ".. _from-mesa-differences:" in PAGE


def test_the_agentpy_page_describes_mesa_3():
    page = (ROOT / "docs/from_agentpy.rst").read_text(encoding="utf-8")
    assert "scheduler" not in page.lower()
