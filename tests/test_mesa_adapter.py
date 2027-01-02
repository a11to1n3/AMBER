"""``ambr.mesa``: Mesa's own names, the column block, and the player for Mesa models."""

import importlib.util
import json
import subprocess
import sys
from enum import Enum
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import ambr as am

ROOT = Path(__file__).resolve().parents[1]

NEEDS_MESA = pytest.mark.skipif(importlib.util.find_spec("mesa") is None,
                                reason="Mesa is not installed")


def test_without_mesa_the_error_names_the_package_to_install():
    code = (
        "import sys; sys.modules['mesa'] = None\n"
        "try:\n"
        "    import ambr.mesa\n"
        "except ModuleNotFoundError as error:\n"
        "    print(error.name, '|', error)\n"
    )
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            check=True).stdout
    assert output.startswith("mesa | ") and "pip install 'ambr[mesa]'" in output


def test_import_ambr_does_not_load_mesa():
    code = "import ambr, sys; print('mesa' in sys.modules)"
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            check=True).stdout
    assert output.strip() == "False"


if importlib.util.find_spec("mesa") is not None:
    import mesa
    from mesa.discrete_space import CellAgent, OrthogonalMooreGrid

    import ambr.mesa
    from ambr.mesa import columns

    class Person(mesa.Agent):
        def __init__(self, model, wealth=1):
            super().__init__(model)
            self.wealth = wealth
            self.group = "a"

        def step(self):
            if self.wealth > 0:
                self.random.choice(self.model.people).wealth += 1
                self.wealth -= 1

    class Economy(mesa.Model):
        def __init__(self, wealth, seed=1):
            super().__init__(rng=seed)
            self.people = [Person(self, value) for value in wealth]

    class Walker(CellAgent):
        def __init__(self, model, cell, kind):
            super().__init__(model)
            self.cell = cell
            self.kind = kind

        def step(self):
            self.cell = self.cell.neighborhood.select_random_cell()

    class Walk(mesa.Model):
        def __init__(self, n=6, stop_at=None, seed=1):
            super().__init__(rng=seed)
            self.stop_at, self.done = stop_at, 0
            self.grid = OrthogonalMooreGrid((5, 4), torus=True, random=self.random)
            cells = list(self.grid.all_cells)
            for index in range(n):
                Walker(self, cells[index], "left" if index % 2 else "right")
            self.collector = mesa.DataCollector(
                model_reporters={"left": lambda m: sum(a.kind == "left" for a in m.agents),
                                 "first": lambda m: next(iter(m.agents)).cell.coordinate})
            self.collector.collect(self)

        def step(self):
            self.agents.shuffle_do("step")
            self.collector.collect(self)
            self.done += 1
            if self.done == self.stop_at:
                self.running = False


# --- Mesa's own names --------------------------------------------------------

@NEEDS_MESA
def test_the_names_are_mesas_own():
    for name in mesa.__all__:
        assert getattr(ambr.mesa, name) is getattr(mesa, name)
    assert {"columns", "Agent", "Model", "DataCollector"} <= set(dir(ambr.mesa))
    assert set(mesa.__all__) <= set(ambr.mesa.__all__)
    with pytest.raises(AttributeError, match="module 'ambr.mesa' has no attribute 'nothing'"):
        ambr.mesa.nothing


@NEEDS_MESA
def test_a_submodule_is_mesas_module_and_keeps_its_name():
    code = (
        "import ambr.mesa.discrete_space.cell_agent as ours\n"
        "import ambr.mesa.datacollection\n"
        "from ambr.mesa.discrete_space import CellAgent\n"
        "import mesa.discrete_space.cell_agent as theirs\n"
        "import mesa.datacollection, sys\n"
        "assert ours is theirs and CellAgent is theirs.CellAgent\n"
        "assert sys.modules['ambr.mesa.datacollection'] is mesa.datacollection\n"
        "assert ours.__name__ == ours.__spec__.name == 'mesa.discrete_space.cell_agent'\n"
        "try:\n"
        "    import ambr.mesa.nothing\n"
        "except ModuleNotFoundError as error:\n"
        "    print(error)\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "No module named 'ambr.mesa.nothing'" in done.stdout


# --- columns() ---------------------------------------------------------------

@NEEDS_MESA
def test_changed_values_reach_the_agents():
    model = Economy([0, 3, 5])
    with columns(model.agents, "wealth") as a:
        assert a.wealth.to_list() == [0, 3, 5] and a.ids.to_list() == [0, 1, 2]
        rich = a.where(a.wealth > 1)
        rich.wealth -= 1
        a.at[[0, 0, 2]].scatter_add(wealth=10)
    assert [person.wealth for person in model.people] == [20, 2, 14]
    assert all(type(person.wealth) is int for person in model.people)


@NEEDS_MESA
def test_only_changed_values_are_assigned():
    class Watched(mesa.Agent):
        def __init__(self, model, value):
            super().__init__(model)
            self._value = value
            self.writes = 0

        @property
        def value(self):
            return self._value

        @value.setter
        def value(self, value):
            self._value = value
            self.writes += 1

    model = mesa.Model(rng=1)
    agents = [Watched(model, value) for value in (1, 2.5, float("nan"), None)]
    with columns(agents, "value") as a:
        a.at[[1]].value = 7.0
    assert [agent.writes for agent in agents] == [0, 1, 0, 0]
    assert type(agents[0].value) is int and agents[1].value == 7.0 and agents[3].value is None


@NEEDS_MESA
def test_the_columns_of_the_table_itself_do_not_reach_the_agents():
    model = Economy([1, 1])
    before = [set(vars(person)) for person in model.people]
    with columns(model.agents, "wealth") as a:
        a.wealth += 1
    assert [set(vars(person)) for person in model.people] == before
    model.agents.do("step")  # the method is still a method
    assert sum(person.wealth for person in model.people) == 4


@NEEDS_MESA
def test_a_new_column_is_assigned_and_a_computed_one_is_not():
    model = Economy([1, 2, 3])
    with columns(model.agents, double=lambda person: 2 * person.wealth) as a:
        a.rich = a.double > 2
        a.double += 1
    assert [person.rich for person in model.people] == [False, True, True]
    assert not any(hasattr(person, "double") for person in model.people)


@NEEDS_MESA
def test_an_exception_in_the_block_leaves_the_agents_unchanged():
    model = Economy([1, 2])
    with pytest.raises(RuntimeError, match="stop here"):
        with columns(model.agents, "wealth") as a:
            a.wealth += 5
            raise RuntimeError("stop here")
    assert [person.wealth for person in model.people] == [1, 2]


@NEEDS_MESA
def test_strings_numpy_numbers_and_part_of_the_agents():
    model = Economy([np.int64(1), np.int64(2), np.int64(3)])
    chosen = model.agents.select(lambda person: person.wealth > 1)
    with columns(chosen, "wealth", "group") as a:
        assert len(a) == 2
        a.where(a.wealth == 3).group = "b"
    assert [person.group for person in model.people] == ["a", "a", "b"]


@NEEDS_MESA
def test_no_agents_left():
    with columns([], "wealth") as a:
        donors = a.where(a.wealth > 0)
        donors.wealth -= 1
        assert len(a) == len(donors) == 0


@NEEDS_MESA
def test_a_value_that_is_no_number_is_refused_with_the_way_out():
    class Health(Enum):
        WELL = 0
        ILL = 1

    model = Economy([1, 2])
    for person, health in zip(model.people, Health):
        person.health = health
    with pytest.raises(TypeError, match=r"'health' would hold values of type Health.*"
                                        r"code=lambda agent: agent\.health\.value"):
        with columns(model.agents, "health"):
            pass
    with columns(model.agents, code=lambda person: person.health.value) as a:
        assert a.code.to_list() == [0, 1]


@NEEDS_MESA
def test_misuse_is_refused():
    model = Economy([1, 2])
    with pytest.raises(AttributeError, match="age"):
        with columns(model.agents, "age"):
            pass
    for name in ("id", "_hidden"):
        with pytest.raises(ValueError, match="cannot be a column name"):
            with columns(model.agents, name):
                pass
    with pytest.raises(ValueError, match="both as an attribute and as a function"):
        with columns(model.agents, "wealth", wealth=lambda person: 0):
            pass
    with pytest.raises(ValueError, match="cannot add, remove or reorder agents"):
        with columns(model.agents, "wealth") as a:
            a.model.add_agents(1, wealth=1)
    assert [person.wealth for person in model.people] == [1, 2]


def _load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def example():
    """``examples/mesa_with_columns.py``, on a Mesa that ships the two models it uses."""
    theirs = pytest.importorskip("mesa.examples.basic.schelling.model")
    if not hasattr(theirs, "SchellingScenario"):
        pytest.skip("the Schelling example of this Mesa version takes no scenario")
    return _load(ROOT / "examples" / "mesa_with_columns.py")


@NEEDS_MESA
@pytest.mark.parametrize("name, theirs, ours", [
    ("life", "ConwaysGameOfLife", "ColumnLife"), ("schelling", "Schelling", "ColumnSchelling")])
def test_the_example_gives_mesas_state_after_every_step(example, name, theirs, ours):
    histories = []
    for class_name in (theirs, ours):
        model = getattr(example, name)(getattr(example, class_name), side=13, seed=3)
        states = []
        for _ in range(6):
            model.step()
            states.append((example.state(model), model.running))
        collector = getattr(model, "datacollector", None)
        histories.append((states, collector and collector.model_vars))
    assert histories[0] == histories[1]
    assert len({str(state) for state in histories[0][0]}) > 1


@NEEDS_MESA
def test_the_example_prints_both_times(example, capsys):
    example.main(side=8, steps=2)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2 and all(line.endswith("same state: True") for line in lines)


@NEEDS_MESA
def test_the_benchmark_runner_records_both_lanes(example, tmp_path):
    out = tmp_path / "report.json"
    runner = _load(ROOT / "benchmarks" / "run_mesa_columns.py")
    runner.main(["--sides", "6", "--steps", "2", "--runs", "2", "--out", str(out)])
    report = json.loads(out.read_text())
    assert [(cell["model"], cell["lane"]) for cell in report["cells"]] == [
        (model, lane) for model in runner.MODELS for lane in runner.LANES]
    for cell in report["cells"]:
        assert [s["phase"] for s in cell["samples"]] == ["warmup", "timed", "timed"]
        assert cell["median_ms_per_step"] > 0 and cell["same_end_state"]
    with pytest.raises(SystemExit):
        runner.main(["--out", str(out)])


# --- animate() ---------------------------------------------------------------

@NEEDS_MESA
def test_animate_records_a_grid_model():
    seen = []
    model, same = Walk(), Walk()
    recording = am.animate(model, steps=3, color="kind", cells=lambda m: seen.append(m) or
                           np.zeros((5, 4)))
    document = recording.document
    assert document["title"] == "Walk" and document["grid"] == [5, 4]
    assert [frame["t"] for frame in document["frames"]] == [0, 1, 2, 3]
    assert [frame["n"] for frame in document["frames"]] == [6] * 4
    assert set(document["color"]["labels"]) == {"left", "right"}
    assert document["chart"]["names"] == ["left"] and document["chart"]["t"] == [0, 1, 2, 3]
    assert set(map(id, seen)) == {id(model)}
    same.run_for(3) if hasattr(same, "run_for") else [same.step() for _ in range(3)]
    assert [a.cell.coordinate for a in model.agents] == [a.cell.coordinate for a in same.agents]


@NEEDS_MESA
def test_animate_stops_when_the_model_stops_running():
    model = Walk(stop_at=2)
    recording = am.animate(model, steps=9)
    assert model.done == 2 and recording.frames == 3
    with pytest.raises(TypeError, match="Mesa model takes no 'device'"):
        am.animate(Walk(), steps=1, device="gpu")


@NEEDS_MESA
def test_animate_records_a_network_model_and_enumerations():
    import networkx as nx
    from mesa.discrete_space import Network

    class State(Enum):
        ON = 1
        OFF = 2

    class Node(CellAgent):
        state = State.ON

    class Net(mesa.Model):
        def __init__(self):
            super().__init__(rng=1)
            self.net = Network(nx.path_graph(4), random=self.random)
            for cell in list(self.net.all_cells)[:3]:
                Node(self).cell = cell

        def step(self):
            next(iter(self.agents)).state = State.OFF

    document = am.animate(Net(), steps=1, color="state").document
    assert document["edges"] and document["nodes"]["n"] == 4
    assert set(document["color"]["labels"]) == {"ON", "OFF"}


@NEEDS_MESA
def test_the_agent_table_of_a_mesa_model():
    from ambr.mesa._view import MesaRun

    model = Walk(n=2)
    FixedAgent = pytest.importorskip("mesa.discrete_space").FixedAgent

    class Patch(FixedAgent):
        grown = True

    Patch(model).cell = list(model.grid.all_cells)[7]
    frame = MesaRun(model, ["grown", "missing"], every_field=True).agents_df
    assert frame["agent_class"].to_list() == ["Patch", "Walker", "Walker"]
    assert frame["grid_position"].to_list()[0] == list(list(model.grid.all_cells)[7].coordinate)
    assert frame["kind"].to_list() == [None, "right", "left"]
    assert frame["grown"].to_list() == [True, None, None]
    assert frame.schema["id"] == pl.Int64 and "model" not in frame.columns


@NEEDS_MESA
def test_animate_records_continuous_spaces():
    ContinuousSpace = pytest.importorskip("mesa.space").ContinuousSpace

    class Drift(mesa.Model):
        def __init__(self):
            super().__init__(rng=1)
            self.space = ContinuousSpace(10, 8, torus=True)
            for index in range(3):
                self.space.place_agent(mesa.Agent(self), (index, index / 2))

        def step(self):
            for agent in self.agents:
                self.space.move_agent(agent, (agent.pos[0] + 1, agent.pos[1]))

    document = am.animate(Drift(), steps=2).document
    assert document["bounds"] == [[0.0, 10.0], [0.0, 8.0]] and document["grid"] is None


def _decode_cells(document, frame):
    import base64
    import zlib

    blob = document["blobs"][frame["cells"]]
    raw = base64.b64decode(blob["b64"])
    if blob["z"]:
        raw = zlib.decompress(raw)
    return np.frombuffer(raw, dtype=np.uint8)


@NEEDS_MESA
def test_property_layers_are_read_as_copies():
    from ambr.mesa._view import MesaRun

    class Field(mesa.Model):
        def __init__(self):
            super().__init__(rng=1)
            self.grid = OrthogonalMooreGrid((3, 2), torus=False, random=self.random)
            self.grid.create_property_layer("sugar", default_value=0.0)
            self.grid.sugar.data[1, 0] = 4.0

    model = Field()
    layers = MesaRun(model, [], every_field=False).property_layers()
    assert set(layers) == {"empty", "sugar"}
    assert layers["sugar"].shape == (3, 2) and layers["sugar"][1, 0] == 4.0
    layers["sugar"][1, 0] = 0.0
    assert model.grid.sugar.data[1, 0] == 4.0


@NEEDS_MESA
def test_animate_draws_a_property_layer_under_the_agents():
    class Grower(CellAgent):
        def step(self):
            self.cell.sugar += 1

    class Field(mesa.Model):
        def __init__(self):
            super().__init__(rng=1)
            self.grid = OrthogonalMooreGrid((3, 2), torus=False, random=self.random)
            self.grid.create_property_layer("sugar", default_value=0.0)
            self.grid.sugar.data[0, 0] = 2.0
            Grower(self).cell = next(iter(self.grid.all_cells))

        def step(self):
            self.agents.do("step")

    document = am.animate(Field(), steps=2, cells_cmap="cividis").document
    assert document["cells"]["width"] == 3 and document["cells"]["height"] == 2
    assert document["cells"]["color"]["kind"] == "continuous"
    first = _decode_cells(document, document["frames"][0])
    last = _decode_cells(document, document["frames"][-1])
    assert first.tolist() != last.tolist()
    assert document["grid"] == [3, 2]


@NEEDS_MESA
def test_a_non_square_property_layer_keeps_x_y_and_updates():
    class Field(mesa.Model):
        def __init__(self):
            super().__init__(rng=1)
            self.grid = OrthogonalMooreGrid((4, 2), torus=False, random=self.random)
            self.grid.create_property_layer("sugar", default_value=0.0)
            self.grid.sugar.data[3, 0] = 10.0
            self.grid.sugar.data[0, 1] = 4.0

        def step(self):
            self.grid.sugar.data[:] = 0.0
            self.grid.sugar.data[3, 1] = 10.0

    document = am.animate(Field(), steps=1, cells_cmap="cividis").document
    assert document["cells"]["width"] == 4 and document["cells"]["height"] == 2
    assert document["grid"] == [4, 2]
    first = _decode_cells(document, document["frames"][0]).reshape(4, 2)
    last = _decode_cells(document, document["frames"][-1]).reshape(4, 2)
    assert first[3, 0] == 255 and first[0, 1] == 102 and first[3, 1] == 0
    assert last[3, 1] == 255 and last[3, 0] == 0 and last[0, 1] == 0


@NEEDS_MESA
def test_animate_leaves_the_occupancy_layer_undrawn():
    document = am.animate(Walk(), steps=1).document
    assert document["cells"] is None


@NEEDS_MESA
def test_explicit_cells_override_a_property_layer():
    class Field(mesa.Model):
        def __init__(self):
            super().__init__(rng=1)
            self.grid = OrthogonalMooreGrid((2, 2), torus=False, random=self.random)
            self.grid.create_property_layer("sugar", default_value=1.0)

    document = am.animate(Field(), steps=1, cells=lambda m: np.zeros((2, 2))).document
    assert set(_decode_cells(document, document["frames"][0]).tolist()) == {0}


@NEEDS_MESA
def test_animate_draws_the_first_user_layer_unless_cells_overrides():
    class Field(mesa.Model):
        def __init__(self):
            super().__init__(rng=1)
            self.grid = OrthogonalMooreGrid((3, 2), torus=False, random=self.random)
            self.grid.create_property_layer("sugar", default_value=1.0)
            self.grid.create_property_layer("spice", default_value=7.0)

        def step(self):
            pass

    default = am.animate(Field(), steps=1).document
    chosen = am.animate(Field(), steps=1, cells=lambda m: m.grid.spice.data).document
    assert default["cells"]["color"]["vmin"] == 1.0
    assert chosen["cells"]["color"]["vmin"] == 7.0


@NEEDS_MESA
def test_animate_draws_a_classic_property_layer():
    MultiGrid = pytest.importorskip("mesa.space").MultiGrid
    PropertyLayer = pytest.importorskip("mesa.space").PropertyLayer

    class Field(mesa.Model):
        def __init__(self):
            super().__init__(rng=1)
            self.grid = MultiGrid(3, 2, torus=False)
            layer = PropertyLayer("spice", 3, 2, default_value=0.0)
            layer.data[2, 1] = 5.0
            self.grid.add_property_layer(layer)

        def step(self):
            self.grid.properties["spice"].data[2, 1] += 1

    document = am.animate(Field(), steps=1).document
    assert document["cells"]["width"] == 3 and document["cells"]["height"] == 2
    assert document["cells"]["color"]["vmax"] == 6.0


@NEEDS_MESA
def test_a_3d_property_layer_is_not_drawn():
    class Field(mesa.Model):
        def __init__(self):
            super().__init__(rng=1)
            self.grid = OrthogonalMooreGrid((2, 2, 2), torus=False, random=self.random)
            self.grid.create_property_layer("heat", default_value=1.0)

        def step(self):
            pass

    document = am.animate(Field(), steps=1).document
    assert document["cells"] is None


@NEEDS_MESA
def test_animate_skips_a_layer_on_another_grid():
    class Field(mesa.Model):
        def __init__(self, other_size):
            super().__init__(rng=1)
            self.grid = OrthogonalMooreGrid((7, 5), torus=False, random=self.random)
            self.other = OrthogonalMooreGrid(other_size, torus=False, random=self.random)
            self.other.create_property_layer("heat", default_value=1.0)
            CellAgent(self).cell = next(iter(self.grid.all_cells))

        def step(self):
            pass

    for other_size in ((3, 4), (7, 5)):
        model = Field(other_size)
        document = am.animate(model, steps=1).document
        assert document["cells"] is None
        assert document["grid"] == [7, 5]
        assert model.steps == 1


@NEEDS_MESA
def test_animate_draws_the_active_grid_layer_when_another_grid_has_one():
    class Field(mesa.Model):
        def __init__(self):
            super().__init__(rng=1)
            self.grid = OrthogonalMooreGrid((7, 5), torus=False, random=self.random)
            self.grid.create_property_layer("sugar", default_value=2.0)
            self.other = OrthogonalMooreGrid((3, 4), torus=False, random=self.random)
            self.other.create_property_layer("heat", default_value=9.0)
            CellAgent(self).cell = next(iter(self.grid.all_cells))

        def step(self):
            pass

    document = am.animate(Field(), steps=1).document
    assert document["cells"]["width"] == 7 and document["cells"]["height"] == 5
    assert document["cells"]["color"]["vmin"] == 2.0
    assert document["grid"] == [7, 5]


@NEEDS_MESA
def test_an_integer_auto_layer_uses_gray_instead_of_trail_colors():
    class Walker(CellAgent):
        def __init__(self, model):
            super().__init__(model)
            self.path = [(4, 1), (2, 3), None]

        def step(self):
            dest = self.path.pop(0)
            if dest is None:
                self.remove()
            else:
                self.cell = self.model.grid._cells[dest]

    class Field(mesa.Model):
        def __init__(self):
            super().__init__(rng=1)
            self.grid = OrthogonalMooreGrid((7, 5), torus=True, random=self.random)
            self.grid.create_property_layer("mark", default_value=0, dtype=int)
            self.grid.mark.data[2, 3] = 1
            Walker(self).cell = self.grid._cells[(1, 1)]

        def step(self):
            self.agents.do("step")

    document = am.animate(Field(), steps=3).document
    color = document["cells"]["color"]
    drawn = {color["lut"][0], color["lut"][-1]} if color["kind"] == "continuous" else set(
        color["colors"])
    assert "#0072B2" not in drawn and "#D55E00" not in drawn
    first = _decode_cells(document, document["frames"][0]).reshape(7, 5)
    assert first[2, 3] != first[0, 0]


@NEEDS_MESA
def test_explicit_cell_colors_are_kept_for_an_automatic_mesa_layer():
    class Field(mesa.Model):
        def __init__(self):
            super().__init__(rng=1)
            self.grid = OrthogonalMooreGrid((3, 2), torus=False, random=self.random)
            self.grid.create_property_layer("mark", default_value=0, dtype=int)
            self.grid.mark.data[1, 0] = 1

        def step(self):
            pass

    mapped = am.animate(Field(), steps=1, cells_palette={0: "white", 1: "black"}).document
    assert mapped["cells"]["color"]["kind"] == "categorical"
    assert mapped["cells"]["color"]["colors"] == ["white", "black"]
    shaded = am.animate(Field(), steps=1, cells_cmap="cividis").document
    auto = am.animate(Field(), steps=1).document["cells"]["color"]
    assert shaded["cells"]["color"]["kind"] == "continuous"
    assert auto["kind"] == "categorical"
    assert "#0072B2" not in auto["colors"] and "#D55E00" not in auto["colors"]


@NEEDS_MESA
def test_explicit_integer_cells_keep_the_default_palette():
    class Field(mesa.Model):
        def __init__(self):
            super().__init__(rng=1)
            self.grid = OrthogonalMooreGrid((3, 2), torus=False, random=self.random)
            self.grid.create_property_layer("mark", default_value=0, dtype=int)

        def step(self):
            pass

    document = am.animate(Field(), steps=1, cells=lambda m: m.grid.mark.data).document
    assert document["cells"]["color"]["kind"] == "categorical"
    assert document["cells"]["color"]["colors"] == ["#0072B2"]


@NEEDS_MESA
def test_a_string_auto_layer_stays_categorical_in_gray():
    class Field(mesa.Model):
        def __init__(self):
            super().__init__(rng=1)
            self.grid = OrthogonalMooreGrid((3, 2), torus=False, random=self.random)
            self.grid.create_property_layer("terrain", default_value="A", dtype=str)
            self.grid.terrain.data[1, 0] = "B"
            CellAgent(self).cell = next(iter(self.grid.all_cells))

        def step(self):
            pass

    document = am.animate(Field(), steps=1).document
    color = document["cells"]["color"]
    assert color["kind"] == "categorical"
    assert color["labels"] == ["A", "B"]
    assert "#0072B2" not in color["colors"] and "#D55E00" not in color["colors"]
    mapped = am.animate(Field(), steps=1, cells_palette={"A": "white", "B": "black"}).document
    assert mapped["cells"]["color"]["colors"] == ["white", "black"]


@NEEDS_MESA
def test_an_alias_of_another_grids_layer_is_not_drawn():
    class Field(mesa.Model):
        def __init__(self):
            super().__init__(rng=1)
            self.grid = OrthogonalMooreGrid((7, 5), torus=False, random=self.random)
            self.other = OrthogonalMooreGrid((7, 5), torus=False, random=self.random)
            self.other.create_property_layer("heat", default_value=1.0)
            self.h = self.other.heat
            CellAgent(self).cell = next(iter(self.grid.all_cells))

        def step(self):
            pass

    document = am.animate(Field(), steps=1).document
    assert document["cells"] is None
    assert document["grid"] == [7, 5]


@NEEDS_MESA
def test_the_occupied_grid_is_used_when_an_idle_grid_was_assigned_first():
    class Field(mesa.Model):
        def __init__(self):
            super().__init__(rng=1)
            self.idle = OrthogonalMooreGrid((3, 4), torus=False, random=self.random)
            self.idle.create_property_layer("heat", default_value=1.0)
            self.grid = OrthogonalMooreGrid((7, 5), torus=True, random=self.random)
            CellAgent(self).cell = self.grid._cells[(6, 4)]

        def step(self):
            pass

    document = am.animate(Field(), steps=1).document
    assert document["grid"] == [7, 5]
    assert document["cells"] is None
    assert document["bounds"] == [[0.0, 7.0], [0.0, 5.0]]
    assert document["frames"][0]["n"] == 1


@NEEDS_MESA
def test_a_second_name_for_the_occupied_grid_is_the_same_grid():
    class Field(mesa.Model):
        def __init__(self):
            super().__init__(rng=1)
            self.idle = OrthogonalMooreGrid((3, 4), torus=False, random=self.random)
            self.idle.create_property_layer("heat", default_value=1.0)
            self.grid = OrthogonalMooreGrid((7, 5), torus=True, random=self.random)
            self.grid.create_property_layer("sugar", default_value=2.0)
            self.second_name = self.grid
            CellAgent(self).cell = self.grid._cells[(6, 4)]

        def step(self):
            pass

    document = am.animate(Field(), steps=1).document
    assert document["grid"] == [7, 5]
    assert document["cells"]["width"] == 7 and document["cells"]["height"] == 5
    assert document["cells"]["color"]["vmin"] == 2.0


@NEEDS_MESA
def test_the_occupied_grid_is_kept_when_the_last_agent_is_removed():
    class Field(mesa.Model):
        def __init__(self, idle_size):
            super().__init__(rng=1)
            self.idle = OrthogonalMooreGrid(idle_size, torus=False, random=self.random)
            self.idle.create_property_layer("heat", default_value=9.0)
            self.grid = OrthogonalMooreGrid((7, 5), torus=True, random=self.random)
            self.grid.create_property_layer("sugar", default_value=2.0)
            CellAgent(self).cell = self.grid._cells[(6, 4)]
            self.tstep = 0

        def step(self):
            self.tstep += 1
            if self.tstep == 3:
                for agent in list(self.agents):
                    agent.remove()
            elif self.tstep == 4:
                CellAgent(self).cell = self.grid._cells[(1, 1)]

    for idle_size in ((3, 4), (7, 5)):
        document = am.animate(Field(idle_size), steps=4).document
        assert document["grid"] == [7, 5]
        assert document["cells"]["width"] == 7 and document["cells"]["height"] == 5
        assert document["cells"]["color"]["vmin"] == 2.0
        assert document["cells"]["color"]["vmax"] == 3.0
        assert [frame["n"] for frame in document["frames"]] == [1, 1, 1, 0, 1]
