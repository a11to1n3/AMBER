"""The Mesa 3 adapter runs the wealth tutorial and Schelling on AMBER.

The class bodies stay as written. Parity tests compare one run on Mesa 3.5.4
with one run on ``ambr.mesa``. The other tests run without Mesa installed.
"""

from __future__ import annotations

import importlib.util
import io
import random

import pytest

import ambr as am
import ambr.mesa as amber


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
    richest = [int(value) for value in frame["richest"].tolist()]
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
    happy = [int(value) for value in frame["happy"].tolist()]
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


def test_the_wealth_tutorial_matches_mesa():
    pytest.importorskip("mesa")
    import mesa

    _mesa_model, mesa_wealth, mesa_richest = _wealth(mesa, 100, 50, "do")
    amber_model, amber_wealth, amber_richest = _wealth(amber, 100, 50, "do")
    assert amber_wealth == mesa_wealth
    assert amber_wealth[-5:] == [4, 4, 5, 5, 7]
    assert amber_richest == mesa_richest
    assert amber_richest[-5:] == [5, 5, 7, 7, 7]
    assert amber_model._auto_batches == 50


def test_shuffle_do_uses_the_model_random():
    pytest.importorskip("mesa")
    import mesa

    _mesa_model, mesa_wealth, mesa_richest = _wealth(mesa, 40, 10, "shuffle_do")
    amber_model, amber_wealth, amber_richest = _wealth(amber, 40, 10, "shuffle_do")
    assert amber_wealth == mesa_wealth
    assert amber_richest == mesa_richest
    assert amber_model._auto_batches == 0


def test_agent_reporter_steps_match_mesa():
    pytest.importorskip("mesa")
    import mesa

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
    mesa = pytest.importorskip("mesa")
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
    mesa = pytest.importorskip("mesa")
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
    pytest.importorskip("mesa")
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
