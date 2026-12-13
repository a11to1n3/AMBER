"""The Mesa 3 adapter runs the wealth tutorial and Schelling on AMBER.

The class bodies stay as written. Parity tests compare one run on Mesa 3.5.4
with one run on ``ambr.mesa``. The other tests run without Mesa installed.
"""

from __future__ import annotations

import copy
import importlib.util
import io
import pickle
import random

import pytest

import ambr as am
import ambr.mesa as amber


@pytest.fixture(autouse=True)
def disable_debugger_detection(monkeypatch):
    # Coverage uses tracing/monitoring APIs. Keep the hook active in CI
    # while testing the batching path a model takes outside a debugger.
    monkeypatch.setattr("ambr._auto_batch._interpreter_instrumented", lambda: False)


def _listed(column):
    """Python values from a pandas or polars column."""
    convert = getattr(column, "to_list", None)
    if convert is None:
        convert = column.tolist
    return convert()


def test_subpackages_import():
    assert importlib.util.find_spec("ambr.mesa.discrete_space") is not None
    assert importlib.util.find_spec("ambr.mesa.experimental.scenarios") is not None
    from ambr.mesa.discrete_space import CellAgent, OrthogonalMooreGrid
    from ambr.mesa.experimental.scenarios import Scenario

    assert OrthogonalMooreGrid is amber.OrthogonalMooreGrid
    assert CellAgent is amber.CellAgent
    assert Scenario is amber.Scenario
    assert amber.experimental.scenarios.Scenario is Scenario


WEALTH = """
class MoneyAgent(mesa.Agent):
    def __init__(self, model):
        super().__init__(model)
        self.wealth = 1

    def step(self):
        if self.wealth > 0:
            other = self.model.random.choice(self.model.everyone)
            other.wealth += 1
            self.wealth -= 1

class MoneyModel(mesa.Model):
    def __init__(self, n=100, rng=None):
        super().__init__(rng=rng)
        MoneyAgent.create_agents(self, n)
        self.everyone = list(self.agents)
        self.datacollector = mesa.DataCollector(
            model_reporters={"richest": lambda m: max(a.wealth for a in m.agents)},
            agent_reporters={"wealth": "wealth"},
        )

    def step(self):
        self.agents.ACTIVATE("step")
        self.datacollector.collect(self)
"""


def _wealth(module, n, steps, activate):
    namespace = {"mesa": module}
    source = WEALTH.replace("ACTIVATE", activate)
    exec(source, namespace)
    model = namespace["MoneyModel"](n=n, rng=42)
    model.run_for(steps)
    wealth = sorted(int(agent.wealth) for agent in model.agents)
    frame = model.datacollector.get_model_vars_dataframe()
    richest = [int(value) for value in _listed(frame["richest"])]
    return model, wealth, richest


def test_unique_id_is_the_amber_id():
    namespace = {"mesa": amber}
    exec(WEALTH.replace("ACTIVATE", "do"), namespace)
    model = namespace["MoneyModel"](n=3, rng=1)
    ids = [agent.unique_id for agent in model.agents]
    assert ids == [agent.id for agent in model.agents]
    assert ids == [0, 1, 2]


def test_create_agents_splits_a_sequence():
    class Kind(amber.Agent):
        def __init__(self, model, kind):
            super().__init__(model)
            self.kind = kind

    class Pocket(amber.Model):
        def __init__(self):
            super().__init__(rng=1)
            self.made = Kind.create_agents(self, 3, [10, 20, 30])

    model = Pocket()
    assert [agent.kind for agent in model.made] == [10, 20, 30]
    assert [agent.unique_id for agent in model.agents] == [0, 1, 2]


def test_add_agents_still_registers_rows():
    class Pocket(amber.Model):
        def __init__(self):
            super().__init__(rng=1)
            self.add_agents(3, agent_class=amber.Agent)

    model = Pocket()
    assert [agent.unique_id for agent in model.agents] == [0, 1, 2]


def test_an_agent_after_an_out_of_order_id_takes_the_next_free_one():
    import ambr

    model = amber.Model(rng=1)
    amber.Agent(model)
    model.add_agent(ambr.Agent(model, 10))
    model.add_agent(ambr.Agent(model, 4))
    nxt = amber.Agent(model)
    ids = [agent.id for agent in model.agents]
    assert ids == [0, 10, 4, 11]
    assert nxt.id == 11
    assert len(set(ids)) == len(ids)


def test_agent_rejects_an_extra_argument():
    class Pocket(amber.Model):
        def __init__(self):
            super().__init__(rng=1)

    model = Pocket()
    with pytest.raises(TypeError):
        amber.Agent(model, 5)


def test_tables_are_refused():
    with pytest.raises(NotImplementedError):
        amber.DataCollector(tables={"wealth": []})


def test_collector_frames_match_mesa_shape():
    class Person(amber.Agent):
        def __init__(self, model):
            super().__init__(model)
            self.wealth = 1

    class Pocket(amber.Model):
        def __init__(self):
            super().__init__(rng=1)
            Person.create_agents(self, 2)
            self.dc = amber.DataCollector(
                model_reporters={"n": lambda m: len(m.agents)},
                agent_reporters={"wealth": "wealth"},
            )
            self.dc.collect(self)

        def step(self):
            self.dc.collect(self)

    model = Pocket()
    model.run_for(1)
    frame = model.dc.get_model_vars_dataframe()
    agents = model.dc.get_agent_vars_dataframe()
    assert list(frame.columns) == ["n"]
    try:
        import pandas as pd
    except ImportError:
        pd = None
    if pd is not None and isinstance(frame, pd.DataFrame):
        assert frame["n"].tolist() == [2, 2]
        assert list(frame.index) == [0, 1]
        assert frame["n"].tail(1).tolist() == [2]
        buffer = io.StringIO()
        frame.to_csv(buffer)
        assert "n" in buffer.getvalue()
        assert list(frame.plot().get_lines())
        assert list(agents.index.names) == ["Step", "AgentID"]
        assert list(agents.columns) == ["wealth"]
        steps = [float(value) for value in agents.index.get_level_values("Step")]
        assert [int(value) for value in agents["wealth"].tolist()] == [1, 1, 1, 1]
    else:
        import polars as pl

        assert isinstance(frame, pl.DataFrame)
        assert frame["n"].to_list() == [2, 2]
        assert isinstance(agents, pl.DataFrame)
        assert agents.columns == ["Step", "AgentID", "wealth"]
        steps = [float(value) for value in agents["Step"].to_list()]
        assert [int(value) for value in agents["wealth"].to_list()] == [1, 1, 1, 1]
    assert steps == [0.0, 0.0, 1.0, 1.0]
    assert model.time == 1.0
    assert model.steps == 1


def test_run_for_does_not_stop_when_running_is_false():
    class Counter(amber.Agent):
        def __init__(self, model):
            super().__init__(model)

        def step(self):
            self.model.seen += 1

    class Clock(amber.Model):
        def __init__(self):
            super().__init__(rng=1)
            Counter(self)
            self.calls = 0
            self.seen = 0

        def step(self):
            self.calls += 1
            self.agents.do("step")
            if self.calls >= 2:
                self.running = False

    model = Clock()
    model.run_for(5)
    assert model.calls == 5
    assert model.seen == 5
    assert model.running is False
    assert model.time == 5.0
    model.run_for(2)
    assert model.calls == 7
    assert model.time == 7.0


def test_a_full_cell_keeps_its_first_agent():
    grid = amber.OrthogonalMooreGrid((2, 2), random=random.Random(1), capacity=1)
    cell = grid.all_cells[0]
    first = object()
    cell.add_agent(first)
    with pytest.raises(Exception):
        cell.add_agent(object())
    assert cell.agents == [first]


SCHELLING = """
class SchellingAgent(mesa.CellAgent):
    def __init__(self, model, cell, agent_type, homophily=0.4, radius=1):
        super().__init__(model)
        self.cell = cell
        self.type = agent_type
        self.homophily = homophily
        self.radius = radius
        self.happy = False

    def assign_state(self):
        neighbors = list(self.cell.get_neighborhood(radius=self.radius).agents)
        similar_neighbors = len([n for n in neighbors if n.type == self.type])
        if (valid_neighbors := len(neighbors)) > 0:
            similarity_fraction = similar_neighbors / valid_neighbors
        else:
            similarity_fraction = 0.0
        if similarity_fraction < self.homophily:
            self.happy = False
        else:
            self.happy = True
            self.model.happy += 1

    def step(self):
        if not self.happy:
            self.cell = self.model.grid.select_random_empty_cell()

class SchellingScenario(mesa.Scenario):
    height: int = 20
    width: int = 20
    density: float = 0.8
    minority_pc: float = 0.5
    homophily: float = 0.4
    radius: int = 1

class Schelling(mesa.Model):
    def __init__(self, scenario=None):
        if scenario is None:
            scenario = SchellingScenario()
        super().__init__(scenario=scenario)
        self.density = scenario.density
        self.minority_pc = scenario.minority_pc
        self.grid = mesa.OrthogonalMooreGrid(
            (scenario.width, scenario.height), random=self.random, capacity=1
        )
        self.happy = 0
        self.datacollector = mesa.DataCollector(
            model_reporters={
                "happy": "happy",
                "pct_happy": lambda m: (
                    (m.happy / len(m.agents)) * 100 if len(m.agents) > 0 else 0
                ),
                "population": lambda m: len(m.agents),
            },
            agent_reporters={"agent_type": "type"},
        )
        for cell in self.grid.all_cells:
            if self.random.random() < self.density:
                agent_type = 1 if self.random.random() < scenario.minority_pc else 0
                SchellingAgent(
                    self,
                    cell,
                    agent_type,
                    homophily=scenario.homophily,
                    radius=scenario.radius,
                )
        self.agents.do("assign_state")
        self.datacollector.collect(self)

    def step(self):
        self.happy = 0
        self.agents.shuffle_do("step")
        self.agents.do("assign_state")
        self.datacollector.collect(self)
        self.running = self.happy < len(self.agents)
"""


def _schelling(module, steps, *, width=12, height=12, use_run_for=False):
    namespace = {"mesa": module}
    exec(SCHELLING, namespace)
    scenario = namespace["SchellingScenario"](rng=42, width=width, height=height)
    model = namespace["Schelling"](scenario=scenario)
    if use_run_for:
        model.run_for(steps)
    else:
        for _ in range(steps):
            model.step()
    homes = sorted(
        (tuple(agent.cell.coordinate), int(agent.type)) for agent in model.agents
    )
    frame = model.datacollector.get_model_vars_dataframe()
    happy = [int(value) for value in _listed(frame["happy"])]
    return model, homes, happy


def _coord(value):
    return tuple(int(part) for part in value)


def test_animate_reads_grid_position():
    model, _homes, _happy = _schelling(amber, 0, width=8, height=6)
    columns = list(model.agents_df.columns)
    assert "grid_position" in columns
    assert "x" not in columns
    assert "y" not in columns
    for agent in model.agents:
        assert _coord(agent.grid_position) == _coord(agent.cell.coordinate)
    recording = am.animate(model, steps=4)
    assert recording.document["grid"] == [8, 6]
    assert recording.frames == 5
    assert [frame["t"] for frame in recording.document["frames"]] == [0, 1, 2, 3, 4]
    for agent in model.agents:
        assert _coord(agent.grid_position) == _coord(agent.cell.coordinate)


def test_run_for_schelling_matches_stepping():
    _ran, ran_homes, ran_happy = _schelling(amber, 4, use_run_for=True)
    _stepped, stepped_homes, stepped_happy = _schelling(amber, 4, use_run_for=False)
    assert ran_homes == stepped_homes
    assert ran_happy == stepped_happy
    assert len(ran_happy) == 5


def _mesa():
    """Mesa 3.5 or later, the versions the adapter parity tests target."""
    mesa = pytest.importorskip("mesa")
    version = tuple(int(part) for part in mesa.__version__.split(".")[:2])
    if not (3, 5) <= version < (4, 0):
        pytest.skip(f"the adapter parity tests target Mesa 3.5 and later 3.x, not {mesa.__version__}")
    return mesa


def test_the_wealth_tutorial_matches_mesa():
    mesa = _mesa()

    _mesa_model, mesa_wealth, mesa_richest = _wealth(mesa, 100, 50, "do")
    amber_model, amber_wealth, amber_richest = _wealth(amber, 100, 50, "do")
    assert amber_wealth == mesa_wealth
    assert amber_wealth[-5:] == [4, 4, 5, 5, 7]
    assert amber_richest == mesa_richest
    assert amber_richest[-5:] == [5, 5, 7, 7, 7]
    assert amber_model._auto_batches == 50


def test_shuffle_do_uses_the_model_random():
    mesa = _mesa()

    _mesa_model, mesa_wealth, mesa_richest = _wealth(mesa, 40, 10, "shuffle_do")
    amber_model, amber_wealth, amber_richest = _wealth(amber, 40, 10, "shuffle_do")
    assert amber_wealth == mesa_wealth
    assert amber_richest == mesa_richest
    assert amber_model._auto_batches == 0


def test_agent_reporter_steps_match_mesa():
    mesa = _mesa()

    mesa_model, _wealth_m, _richest_m = _wealth(mesa, 20, 3, "do")
    amber_model, _wealth_a, _richest_a = _wealth(amber, 20, 3, "do")
    mesa_agents = mesa_model.datacollector.get_agent_vars_dataframe()
    amber_agents = amber_model.datacollector.get_agent_vars_dataframe()
    assert list(amber_agents.index.names) == ["Step", "AgentID"]
    assert list(amber_agents.columns) == list(mesa_agents.columns)
    assert [int(value) for value in amber_agents["wealth"].tolist()] == [
        int(value) for value in mesa_agents["wealth"].tolist()
    ]
    assert [float(value) for value in amber_agents.index.get_level_values("Step")] == [
        float(value) for value in mesa_agents.index.get_level_values("Step")
    ]


def test_schelling_matches_mesa():
    mesa = _mesa()
    import mesa.discrete_space
    import mesa.experimental.scenarios

    class _Mesa:
        Agent = mesa.Agent
        Model = mesa.Model
        DataCollector = mesa.DataCollector
        CellAgent = mesa.discrete_space.CellAgent
        OrthogonalMooreGrid = mesa.discrete_space.OrthogonalMooreGrid
        Scenario = mesa.experimental.scenarios.Scenario

    mesa_model, mesa_homes, mesa_happy = _schelling(_Mesa, 4)
    amber_model, amber_homes, amber_happy = _schelling(amber, 4)
    assert amber_homes == mesa_homes
    assert amber_happy == mesa_happy
    assert len(amber_happy) == 5
    mesa_types = mesa_model.datacollector.get_agent_vars_dataframe()
    amber_types = amber_model.datacollector.get_agent_vars_dataframe()
    assert [int(value) for value in amber_types["agent_type"].tolist()] == [
        int(value) for value in mesa_types["agent_type"].tolist()
    ]
    assert [float(value) for value in amber_types.index.get_level_values("Step")] == [
        float(value) for value in mesa_types.index.get_level_values("Step")
    ]


def test_schelling_run_for_matches_mesa():
    mesa = _mesa()
    import mesa.discrete_space
    import mesa.experimental.scenarios

    class _Mesa:
        Agent = mesa.Agent
        Model = mesa.Model
        DataCollector = mesa.DataCollector
        CellAgent = mesa.discrete_space.CellAgent
        OrthogonalMooreGrid = mesa.discrete_space.OrthogonalMooreGrid
        Scenario = mesa.experimental.scenarios.Scenario

    _mesa_model, mesa_homes, mesa_happy = _schelling(_Mesa, 4, use_run_for=True)
    _amber_model, amber_homes, amber_happy = _schelling(amber, 4, use_run_for=True)
    assert amber_homes == mesa_homes
    assert amber_happy == mesa_happy


def test_the_empty_cell_draw_matches_mesa():
    mesa = _mesa()
    import mesa.discrete_space

    occupy = random.Random(3)
    mesa_grid = mesa.discrete_space.OrthogonalMooreGrid(
        (30, 30), random=random.Random(7), capacity=1
    )
    amber_grid = amber.OrthogonalMooreGrid((30, 30), random=random.Random(7), capacity=1)
    for left, right in zip(mesa_grid.all_cells, amber_grid.all_cells, strict=True):
        if occupy.random() < 0.97:
            left.add_agent(object())
            right.add_agent(object())
    mesa_drawn = [
        tuple(int(part) for part in mesa_grid.select_random_empty_cell().coordinate)
        for _ in range(40)
    ]
    amber_drawn = [
        tuple(int(part) for part in amber_grid.select_random_empty_cell().coordinate)
        for _ in range(40)
    ]
    assert amber_drawn == mesa_drawn
    assert len(set(amber_drawn)) > 1


def test_agent_reporter_reads_a_callable_and_copies_a_mutable():
    class Person(amber.Agent):
        def __init__(self, model):
            super().__init__(model)
            self.wealth = 1
            self.notes = ["keep"]

    class Pocket(amber.Model):
        def __init__(self):
            super().__init__(rng=1)
            Person.create_agents(self, 3)
            self.agents[0].wealth = lambda: 5
            self.dc = amber.DataCollector(
                agent_reporters={"wealth": "wealth", "notes": "notes", "plus": lambda a: 1},
            )

    model = Pocket()
    model.dc.collect(model)
    model.agents[1].notes.append("later")
    frame = model.dc.get_agent_vars_dataframe()
    wealth = _listed(frame["wealth"])
    notes = _listed(frame["notes"])
    assert callable(wealth[0])
    assert [int(value) for value in wealth[1:]] == [1, 1]
    assert list(notes[1]) == ["keep"]
    assert _listed(frame["plus"]) == [1, 1, 1]


def test_a_model_reporter_can_mutate_agents_and_a_failure_releases_the_hold():
    class Person(amber.Agent):
        def __init__(self, model):
            super().__init__(model)
            self.wealth = 1

    class Pocket(amber.Model):
        def __init__(self):
            super().__init__(rng=1)
            Person.create_agents(self, 80)

    model = Pocket()

    def bump(host):
        host.agents[0].wealth += 1
        return max(agent.wealth for agent in host.agents)

    collector = amber.DataCollector(model_reporters={"richest": bump})
    collector.collect(model)
    assert model.agents[0].wealth == 2
    assert _listed(collector.get_model_vars_dataframe()["richest"]) == [2]

    def boom(host):
        next(agent.wealth for agent in host.agents)
        raise RuntimeError("stop")

    failing = amber.DataCollector(
        model_reporters={"richest": boom},
        agent_reporters={"wealth": "wealth"},
    )
    with pytest.raises(RuntimeError, match="stop"):
        failing.collect(model)
    assert model.agents[3].wealth == 1
    again = amber.DataCollector(agent_reporters={"wealth": "wealth"})
    again.collect(model)
    wealth = _listed(again.get_agent_vars_dataframe()["wealth"])
    assert int(wealth[0]) == 2
    assert int(wealth[3]) == 1


def test_collect_during_a_sweep_leaves_the_sweep_holding():
    import ambr.base as base
    from ambr._sweep import begin_names

    class Person(amber.Agent):
        def __init__(self, model):
            super().__init__(model)
            self.wealth = 1

        def step(self):
            if self.id == 0:
                self.note = "x"
                self.model.seen = base._active_sweep
                begin_names(self.model, ["note"])
                self.model.after_begin = base._active_sweep
                self.model.dc.collect(self.model)
                self.model.after = base._active_sweep
            self.wealth += 1

    class Pocket(amber.Model):
        def __init__(self):
            super().__init__(rng=1)
            Person.create_agents(self, 80)
            self.dc = amber.DataCollector(
                model_reporters={"richest": lambda m: max(a.wealth for a in m.agents)},
                agent_reporters={"wealth": "wealth"},
            )

    model = Pocket()
    model.agents.do("step")
    assert model.seen is not None
    assert model.after_begin is model.seen
    assert model.after is model.seen
    assert base._active_sweep is None
    assert model.agents[0].note == "x"
    assert [agent.wealth for agent in model.agents] == [2] * 80
    frame = model.dc.get_agent_vars_dataframe()
    assert [int(value) for value in _listed(frame["wealth"])] == [1] * 80
    assert int(_listed(model.dc.get_model_vars_dataframe()["richest"])[0]) == 1


class _PicklableAgent(amber.Agent):
    def __init__(self, model, wealth=1):
        super().__init__(model)
        self.wealth = wealth

    def step(self):
        self.wealth += 1


def _total_wealth(model):
    return sum(agent.wealth for agent in model.agents)


class _PicklableWealth(amber.Model):
    def __init__(self, n=5, rng=1):
        super().__init__(rng=rng)
        self.made = _PicklableAgent.create_agents(self, n, wealth=list(range(n)))
        self.dc = amber.DataCollector(
            model_reporters={"total": _total_wealth},
            agent_reporters={"wealth": "wealth"},
        )

    def step(self):
        self.agents.shuffle_do("step")
        self.dc.collect(self)
        if self.steps >= 3:
            self.running = False


class _PicklableCellAgent(amber.CellAgent):
    def __init__(self, model, cell):
        super().__init__(model)
        self.cell = cell

    def step(self):
        self.cell = self.model.grid.select_random_empty_cell()


class _PicklableGridModel(amber.Model):
    def __init__(self, rng=2):
        super().__init__(rng=rng)
        self.grid = amber.OrthogonalMooreGrid((4, 4), random=self.random, capacity=1)
        for cell in list(self.grid.all_cells)[:4]:
            _PicklableCellAgent(self, cell)

    def step(self):
        self.agents.shuffle_do("step")


def test_cell_agent_remove_frees_cell_and_neighborhood():
    grid = amber.OrthogonalMooreGrid((3, 3), random=random.Random(1), capacity=1)
    model = amber.Model(rng=1)
    cell0 = grid._cells[(0, 0)]
    cell1 = grid._cells[(0, 1)]
    a1 = amber.CellAgent(model)
    a1.cell = cell0
    a2 = amber.CellAgent(model)
    a2.cell = cell1

    assert not cell0.is_empty
    assert not cell0.empty
    assert bool(grid.empty.data[0, 0]) is False
    assert a1 in cell1.neighborhood.agents

    a1.remove()
    a1.remove()

    assert a1.cell is None
    assert cell0.is_empty
    assert cell0.empty
    assert bool(grid.empty.data[0, 0]) is True
    assert a1 not in cell1.neighborhood.agents
    assert a1 not in list(model.agents)

    a3 = amber.CellAgent(model)
    a3.cell = cell0
    assert cell0.agents == [a3]


def test_shuffle_do_and_do_skip_removed_agents():
    class Actor(amber.Agent):
        def __init__(self, model, name):
            super().__init__(model)
            self.name = name

        def step(self, bonus=0):
            self.model.called.append((self.name, bonus))
            if self.name == "first":
                self.model.target.remove()

    model = amber.Model(rng=1)
    a0 = Actor(model, "first")
    a1 = Actor(model, "victim")
    a2 = Actor(model, "third")
    model.target = a1
    model.called = []
    # Seed RNG so "first" runs before "victim" on shuffle.
    for seed in range(20):
        model.random.seed(seed)
        probe = [a0, a1, a2]
        model.random.shuffle(probe)
        if probe.index(a0) < probe.index(a1):
            model.random.seed(seed)
            break
    model.agents.shuffle_do("step")
    called_names = [name for name, _bonus in model.called]
    assert "first" in called_names
    assert "third" in called_names
    assert "victim" not in called_names

    # _invoke paths: do with args and do with callable.
    model2 = amber.Model(rng=1)
    Actor(model2, "first")
    b1 = Actor(model2, "victim")
    Actor(model2, "third")
    model2.target = b1
    model2.called = []
    model2.agents.do("step", 7)
    assert model2.called == [("first", 7), ("third", 7)]

    model3 = amber.Model(rng=1)
    Actor(model3, "first")
    c1 = Actor(model3, "victim")
    Actor(model3, "third")
    model3.target = c1
    model3.called = []
    model3.agents.do(lambda ag: ag.step(3))
    assert model3.called == [("first", 3), ("third", 3)]

    # shuffle_do under AMBER contract checking.
    class ContractAgent(amber.Agent):
        def __init__(self, model):
            super().__init__(model)
            self.x = 1

        def step(self):
            self.x += 1

    class ContractModel(amber.Model):
        def __init__(self):
            super().__init__(rng=5)
            ContractAgent.create_agents(self, 4)

        def step(self):
            self.agents.shuffle_do("step")

    cm = ContractModel()
    res = cm.run(steps=1, contract="check")
    assert len(res.model) == 1
    assert [int(a.x) for a in cm.agents] == [2, 2, 2, 2]


def test_model_is_picklable_and_deepcopyable():
    wealth = _PicklableWealth(n=5, rng=4)
    wealth.run_for(2)

    for restored in (pickle.loads(pickle.dumps(wealth)), copy.deepcopy(wealth)):
        restored.run_model()
        assert restored.steps == 3
        assert restored.time == 3.0
        assert restored.t == 3
        assert restored.running is False
        assert restored.dc.model_vars["total"] == [15, 20, 25]
        assert wealth.steps == 2
        assert wealth.running is True

    grid_model = _PicklableGridModel(rng=4)
    grid_model.run_for(2)
    for restored in (pickle.loads(pickle.dumps(grid_model)), copy.deepcopy(grid_model)):
        restored.run_for(1)
        assert restored.steps == 3
        assert restored.t == 3
        assert grid_model.steps == 2


def test_run_model_stops_when_running_is_false_and_keeps_counters_synced():
    class BatchAgent(amber.Agent):
        def __init__(self, model):
            super().__init__(model)
            self.wealth = 1

        def step(self):
            if self.wealth > 0:
                other = self.model.random.choice(self.model.everyone)
                other.wealth += 1
                self.wealth -= 1

    class BatchModel(amber.Model):
        def __init__(self):
            super().__init__(rng=42)
            BatchAgent.create_agents(self, 80)
            self.everyone = list(self.agents)

        def setup(self, needed):
            raise AssertionError("run_model should not invoke setup")

        def end(self):
            raise AssertionError("run_model and run_for should not invoke end")

        def step(self):
            self.agents.do("step")
            if self.steps >= 3:
                self.running = False

    bm = BatchModel()
    bm.run_model()
    assert bm.steps == 3
    assert bm.time == 3.0
    assert bm.t == 3
    assert bm.running is False
    assert bm._auto_batches == 3
    bm.run_for(1)
    assert bm.steps == 4
    assert bm.t == 4

    class ClockGrid(amber.Model):
        def __init__(self):
            super().__init__(rng=1)
            self.grid = amber.OrthogonalMooreGrid((4, 4), random=self.random, capacity=1)
            for cell in list(self.grid.all_cells)[:2]:
                agent = amber.CellAgent(self)
                agent.cell = cell
                agent.mark = 1

        def setup(self, required_arg):
            raise AssertionError("Mesa Model __init__ already completed setup")

        def step(self):
            if self.steps >= 3:
                self.running = False

    cg = ClockGrid()
    cg.step()
    assert (cg.steps, cg.time, cg.t) == (1, 1.0, 1)
    cg.run_for(1)
    assert (cg.steps, cg.time, cg.t) == (2, 2.0, 2)
    cg.run_model()
    assert (cg.steps, cg.time, cg.t, cg.running) == (3, 3.0, 3, False)
    rec = am.animate(cg, steps=4, color="mark")
    assert (cg.steps, cg.time, cg.t) == (4, 4.0, 4)
    assert rec.frames == 2


def test_step_inheritance_with_super_counts_once():
    class Base(amber.Model):
        def __init__(self):
            super().__init__(rng=1)
            self.log = []

        def step(self):
            self.log.append("base")

    class Child(Base):
        def step(self):
            super().step()
            self.log.append("child")

    model = Child()
    model.step()
    model.run_for(2)
    assert (model.steps, model.time, model.t) == (3, 3.0, 3)
    assert model.log == ["base", "child"] * 3


def test_create_agents_supports_do_and_shuffle_do():
    class Counter(amber.Agent):
        def __init__(self, model, start):
            super().__init__(model)
            self.value = start

        def inc(self, delta):
            self.value += delta

    model = amber.Model(rng=3)
    made = Counter.create_agents(model, 5, [0, 1, 2, 3, 4])
    assert isinstance(made, list)
    made.do("inc", 10)
    made.shuffle_do("inc", 1)
    assert [a.value for a in made] == [11, 12, 13, 14, 15]


def test_column_snapshot_respects_class_property_and_exposes_model_vars():
    class BasePerson(amber.Agent):
        def __init__(self, model, raw):
            super().__init__(model)
            self.raw = raw
            self.score = raw

    class SubPerson(BasePerson):
        def __init__(self, model, raw):
            super(BasePerson, self).__init__(model)
            self.raw = raw

        @property
        def score(self):
            return self.raw * 10

    class MixedModel(amber.Model):
        def __init__(self):
            super().__init__(rng=1)
            BasePerson(self, 2)
            SubPerson(self, 3)
            self.dc = amber.DataCollector(
                model_reporters={"n": lambda m: len(m.agents)},
                agent_reporters={"score": "score"},
            )

    model = MixedModel()
    model.dc.collect(model)
    assert model.dc.model_vars["n"] == [2]
    assert _listed(model.dc.get_model_vars_dataframe()["n"]) == [2]
    scores = [int(v) for v in _listed(model.dc.get_agent_vars_dataframe()["score"])]
    assert scores == [2, 30]


def test_neighborhood_iteration_and_cell_neighborhood_property():
    grid = amber.OrthogonalMooreGrid((3, 3), torus=False, random=random.Random(1))
    model = amber.Model(rng=1)
    center = grid._cells[(1, 1)]
    east = grid._cells[(1, 2)]
    agent = amber.CellAgent(model)
    agent.cell = east

    nb = center.neighborhood
    assert nb.cells == center.get_neighborhood(1).cells
    assert len(nb) == 8
    iterated = list(nb)
    assert len(iterated) == 8
    assert all(isinstance(cell, amber.Cell) for cell in iterated)
    assert nb.agents == [agent]


def test_scenario_preserves_subclass_default_rng():
    class WithDefaultRng(amber.Scenario):
        rng: int = 42
        scale: int = 3

    class WithoutDefaultRng(amber.Scenario):
        scale: int = 5

    assert WithDefaultRng().rng == 42
    assert WithDefaultRng().scale == 3
    assert WithDefaultRng(rng=7).rng == 7
    assert WithDefaultRng(rng=None).rng is None
    assert WithoutDefaultRng().rng is None
    assert WithoutDefaultRng(rng=9).rng == 9


def test_run_for_rejects_fractional_and_bool_durations():
    class Counter(amber.Model):
        def __init__(self):
            super().__init__(rng=1)
            self.ticks = 0

        def step(self):
            self.ticks += 1

    model = Counter()
    with pytest.raises(ValueError, match="integer"):
        model.run_for(1.5)
    with pytest.raises(ValueError, match="non-negative"):
        model.run_for(-1)
    with pytest.raises(TypeError, match="integer"):
        model.run_for(True)
    model.run_for(2.0)
    assert model.ticks == 2
    assert model.steps == 2
    assert model.t == 2


def test_column_snapshot_ids_cache_invalidates_on_id_mutation_and_hits_when_stable(monkeypatch):
    import ambr.mesa as mesa_mod

    class Person(amber.Agent):
        def __init__(self, model, v):
            super().__init__(model)
            self.v = v

    model = amber.Model(rng=1)
    Person.create_agents(model, 3, [10, 20, 30])
    dc = amber.DataCollector(agent_reporters={"v": "v"})

    calls = 0
    real_match = mesa_mod._agents_match_ids

    def tracked_match(m, ids):
        nonlocal calls
        calls += 1
        return real_match(m, ids)

    monkeypatch.setattr(mesa_mod, "_agents_match_ids", tracked_match)

    dc.collect(model)
    assert calls == 1
    assert dc._ids_match_cache is not None

    # Second collect with stable ids/roster hits O(1) cache without _agents_match_ids.
    model.steps = 1
    model.time = 1.0
    model.agents[0].v = 11
    dc.collect(model)
    assert calls == 1

    # Mutating an agent's id bumps id_assignments and invalidates the cache.
    model.steps = 2
    model.time = 2.0
    model.agents[0].id = 99
    dc.collect(model)
    assert calls == 2
    assert dc._agent_columns is None

    # Restore id and test that reordering agents_df invalidates a fresh collector.
    model.agents[0].id = 0
    dc2 = amber.DataCollector(agent_reporters={"v": "v"})
    dc2.collect(model)
    calls_before = calls
    dc2.collect(model)
    assert calls == calls_before
    model.agents_df = model.agents_df.sort("id", descending=True)
    dc2.collect(model)
    assert calls == calls_before + 1
    assert dc2._agent_columns is None
