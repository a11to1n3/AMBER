"""The docs pages of the four classic models state what the models do.

Each page includes code from its example by name, shows the example's
picture, and says what happens when a parameter is changed. These tests run
the code that the pages print and run the models again for every number that
the pages give.
"""

from __future__ import annotations

import importlib.util
import re
import sys
import textwrap
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
PAGES = ROOT / "docs" / "examples"
NAMES = ("game_of_life", "wolf_sheep", "sugarscape", "virus_on_network")
QUIET = {"show_progress": False}


def _example(name: str):
    key = f"_classic_pages_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, EXAMPLES / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


def _page(name: str) -> str:
    return (PAGES / f"{name}.rst").read_text(encoding="utf-8")


def _words(name: str) -> str:
    """The text of a page with every run of white space as one blank."""
    return " ".join(_page(name).split())


def _code_blocks(name: str):
    """The Python code blocks of a page, without their indentation."""
    found = re.findall(
        r"\.\. code-block:: python\n\n((?:(?:   .*)?\n)+)", _page(name) + "\n"
    )
    return [textwrap.dedent(block).strip() for block in found]


def _span(values) -> str:
    return f"{min(values)} to {max(values)}"


# -- Every page ---------------------------------------------------------------

@pytest.mark.unit
@pytest.mark.parametrize("name", NAMES)
def test_a_page_is_listed_shows_its_picture_and_links_its_script(name):
    index = (PAGES / "index.rst").read_text(encoding="utf-8")
    listed = re.search(r"\.\. toctree::\n(?:   :\w+:.*\n)*\n((?:   \w+\n)+)", index)
    assert name in listed.group(1).split()
    assert f":doc:`{name}`" in index

    page = _page(name)
    shown = re.findall(r"\.\. image:: (\S+)\n((?:[ ]+:\w+:.*\n)*)", page)
    assert [path for path, _ in shown] == [f"images/{name}.gif"]
    assert re.search(r":alt: \S", shown[0][1])
    assert (PAGES / "images" / f"{name}.gif").is_file()
    assert (
        f"`examples/{name}.py <https://github.com/a11to1n3/AMBER/blob/main/examples/{name}.py>`_"
        in page
    )
    assert f"python examples/{name}.py" in page


@pytest.mark.unit
@pytest.mark.parametrize("name", NAMES)
def test_a_page_includes_code_that_the_example_has(name):
    module = _example(name)
    included = re.findall(
        r"\.\. literalinclude:: (\S+)\n   :pyobject: (\S+)\n", _page(name)
    )
    assert len(included) >= 3
    for path, dotted in included:
        assert (PAGES / path).resolve() == EXAMPLES / f"{name}.py"
        target = module
        for part in dotted.split("."):
            target = getattr(target, part)
        assert callable(target), dotted


@pytest.mark.unit
@pytest.mark.parametrize("name", NAMES)
def test_a_page_gives_the_caption_of_its_picture(name):
    spec = importlib.util.spec_from_file_location(
        "_classic_pages_make_gallery", ROOT / "docs" / "make_gallery.py"
    )
    script = sys.modules.get(spec.name)
    if script is None:
        script = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = script
        spec.loader.exec_module(script)
    picture = next(p for p in script.PICTURES if p.name == name)
    assert picture.caption in _words(name)
    # The run of the picture is the run that the page's numbers are from.
    assert script.RUNS[name]["full"]["seed"] in (1, 3)


# -- Game of Life -------------------------------------------------------------

@pytest.mark.slow
def test_the_life_page_states_what_its_runs_give():
    life = _example("game_of_life")
    words = _words("game_of_life")

    def alive_after_100_steps(density):
        return [
            int(life.LifeModel({**QUIET, "density": density, "seed": seed})
                .run().model["alive"][-1])
            for seed in range(100)
        ]

    assert (
        f"{_span(alive_after_100_steps(0.3))} cells are alive after 100 steps when 30% "
        "are alive at the start (seeds 0 to 99)."
    ) in words
    assert (
        f'With ``"density": 0.9`` no cell is left in '
        f"{alive_after_100_steps(0.9).count(0)} of the 100 runs, and with "
        f'``"density": 0.05`` at most {max(alive_after_100_steps(0.05))} are.'
    ) in words


@pytest.mark.unit
def test_the_life_page_glider_and_rule_run_as_printed():
    life = _example("game_of_life")
    glider, highlife = _code_blocks("game_of_life")

    model = eval(glider, {"LifeModel": life.LifeModel})
    assert (model.p.width, model.p.height, model.p.steps) == (9, 7, 40)
    start = np.zeros((7, 9), dtype=bool)
    for x, y in model.p.cells:
        start[y, x] = True
    model.run()
    # Forty steps are ten moves of one cell along both axes.
    np.testing.assert_array_equal(model.grid(), np.roll(start, (10, 10), axis=(0, 1)))

    bounded = life.LifeModel({**dict(model.p), "torus": False})
    bounded.run()
    grid = bounded.grid()
    assert grid.sum() == 4 and grid[5:7, 5:7].all()
    assert "ends as a block of four cells" in _words("game_of_life")

    # The printed line takes the place of the last line of next_generation.
    assert highlife.startswith("return ")
    rng = np.random.default_rng(0)
    alive = rng.random((12, 15)) < 0.5
    near = life.live_neighbours(alive)
    after = eval(highlife[len("return "):], {"alive": alive, "near": near})
    born = ~alive & ((near == 3) | (near == 6))
    stays = alive & ((near == 2) | (near == 3))
    np.testing.assert_array_equal(after, born | stays)
    assert (~alive & (near == 6)).any()


# -- Wolf-sheep ---------------------------------------------------------------

@pytest.mark.slow
def test_the_wolf_sheep_page_states_what_its_runs_give():
    wolf_sheep = _example("wolf_sheep")
    words = _words("wolf_sheep")
    assert "which has the seed 1 and 300 steps" in words

    def counts(**changed):
        model = wolf_sheep.WolfSheepModel({**QUIET, "seed": 1, **changed})
        assert model.p.steps == 300
        table = model.run().model
        return table["sheep"].to_list(), table["wolves"].to_list()

    sheep, wolves = counts()
    assert (
        f"In that run there are {sheep[-1]} sheep and {wolves[-1]} wolves at step 300, "
        f"and over the run between {min(sheep)} and {max(sheep)} sheep and between "
        f"{min(wolves)} and {max(wolves)} wolves."
    ) in words
    most_wolves = max(wolves)

    sheep, wolves = counts(wolves=0)
    assert wolves == [0] * 300
    assert f'With ``"wolves": 0`` the grass alone limits the sheep: {sheep[-1]} of them' in words

    last_wolves = [counts(grass_regrowth=40, seed=seed)[1][-1] for seed in range(5)]
    assert last_wolves == [0] * 5
    assert (
        'With ``"grass_regrowth": 40`` there are too few sheep to feed the wolves: with '
        "each of the five seeds 0 to 4 the last wolf dies before step 300."
    ) in words

    # NetLogo's default parameters.
    sheep, wolves = counts(size=51, sheep=100, wolves=50, grass_regrowth=30)
    assert wolves[-1] < 15
    assert "With NetLogo's default parameters few wolves stay alive here" in words

    sheep, wolves = counts(wolf_gain=10.0)
    assert wolves[-1] == 0
    assert (
        f'With ``"wolf_gain": 10.0`` the last wolf dies at step {wolves.index(0) + 1}.'
    ) in words

    sheep, wolves = counts(sheep_reproduce=0.08)
    assert max(wolves) > most_wolves
    assert (
        f"there are up to {max(wolves)} wolves, and {sheep[-1]} sheep at step 300."
    ) in words

    sheep, wolves = counts(size=20, sheep=30, wolves=6, seed=5)
    assert wolves[-1] == 0 and sheep[-1] > 0
    assert (
        'With ``"size": 20, "sheep": 30, "wolves": 6`` the counts are small enough for '
        f"chance to end a kind: with the seed 5 the last wolf dies at step {wolves.index(0) + 1}."
    ) in words


@pytest.mark.unit
def test_the_wolf_sheep_page_prints_the_report_of_its_comparison(monkeypatch):
    # Under coverage the report has a note that automatic batching is off.
    monkeypatch.setattr("ambr._auto_batch.gettrace", lambda: None)
    wolf_sheep = _example("wolf_sheep")
    report = wolf_sheep.compare()
    assert report.agree
    (printed,) = re.findall(r"\.\. code-block:: text\n\n((?:(?:   .*)?\n)+)", _page("wolf_sheep"))
    assert textwrap.dedent(printed).strip() == report.describe()
    words = _words("wolf_sheep")
    assert "``run()`` uses ``step_vectorized()``" in words
    assert '``model.cpu(mode="oop").run()`` uses ``step_oop()``' in words
    assert "passes the ids of the wolves and the grass as ``state``" in words


@pytest.mark.unit
def test_the_wolf_sheep_page_writes_the_run_as_one_html_file(tmp_path):
    wolf_sheep = _example("wolf_sheep")
    page = _page("wolf_sheep")
    assert "python examples/wolf_sheep.py --animate wolf_sheep.html" in page
    written = wolf_sheep.animate(tmp_path / "wolf_sheep.html", {"size": 8, "steps": 4})
    text = written.read_text(encoding="utf-8")
    assert written == tmp_path / "wolf_sheep.html" and text.lstrip().startswith("<!")
    assert "Wolf-sheep predation" in text
    # The script writes no file unless it is asked to.
    before = sorted(tmp_path.iterdir())
    wolf_sheep.main()
    assert sorted(tmp_path.iterdir()) == before
    wolf_sheep.main(["--animate", str(tmp_path / "asked.html")])
    assert (tmp_path / "asked.html").is_file()


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["oop", "vectorized"])
def test_the_wolf_sheep_page_describes_who_acts_first_and_who_is_eaten(mode):
    wolf_sheep = _example("wolf_sheep")
    words = _words("wolf_sheep")
    called, eaten = [], []

    class Walker(wolf_sheep.Sheep):
        def step(self):
            called.append(self.id)
            super().step()

    class OneCell(wolf_sheep.WolfSheepModel):
        def setup(self):
            super().setup()
            self.regrow[:] = 0
            self.add_agents(6, agent_class=Walker, x=0, y=0, energy=50.0)

        def remove_agents(self, ids=None, *, mask=None):
            eaten.extend(np.atleast_1d(ids).tolist())
            super().remove_agents(ids)

    # A grid of one cell: every sheep finds the grass and every wolf every sheep.
    model = OneCell({
        **QUIET, "size": 1, "sheep": 0, "wolves": 2, "sheep_reproduce": 0.0,
        "wolf_reproduce": 0.0, "steps": 1, "seed": 0,
    })
    model.cpu(mode=mode).run()
    assert called == ([2, 3, 4, 5, 6, 7] if mode == "oop" else [])
    assert eaten == [7, 6]
    assert "The animals of a kind act in a fixed order" in words
    assert "a wolf eats the youngest sheep of its cell" in words
    # The sheep that are left: the oldest has eaten the grass.
    left = model.agents.of_type(wolf_sheep.Sheep)
    assert left.ids.to_list() == [2, 3, 4, 5]
    assert left.numpy("energy").tolist() == [49.0 + model.p.sheep_gain, 49.0, 49.0, 49.0]
    assert "the oldest finds the grass" in words


@pytest.mark.unit
def test_the_wolf_sheep_page_describes_births_and_deaths_as_they_behave():
    # remove_agents() and spawn_agents() only note a change within a step;
    # the model makes the changes when the step ends, the deaths first.
    wolf_sheep = _example("wolf_sheep")
    words = _words("wolf_sheep")
    called, seen, counted = [], [], []

    class Hunted(wolf_sheep.Sheep):
        def step(self):
            called.append(self.id)
            seen.append((len(self.model.agents), self.model.agents_df.height))
            if self.model.t == 0:
                # Each sheep with an even id takes the next one out, twice,
                # and every sheep gives birth.
                if self.id % 2 == 0:
                    self.model.remove_agents(self.id + 1)
                    self.model.remove_agents(self.id + 1)
                self.model.spawn_agents(
                    1, agent_class=Hunted, x=0, y=0, energy=float(self.id)
                )

    class Flock(wolf_sheep.WolfSheepModel):
        def setup(self):
            self.regrow = np.zeros((self.p.size, self.p.size), dtype=np.int64)
            self.add_agents(6, agent_class=Hunted, x=0, y=0, energy=5.0)

        def step_oop(self):
            sheep = self.agents.of_type(wolf_sheep.Sheep)
            sheep.step()
            # The list made before the calls is the list after them.
            assert len(sheep) == len(self.agents.of_type(wolf_sheep.Sheep))

        def update(self):
            counted.append(len(self.agents))

    model = Flock({**QUIET, "size": 5, "steps": 2, "seed": 0})
    results = model.cpu(mode="oop").run()
    # In the first step the dead are called and counted, and the young are not.
    assert called[:6] == [0, 1, 2, 3, 4, 5] and seen[:6] == [(6, 6)] * 6
    assert "the dead are still in ``self.agents`` and in the agent table, and the young are not" in words
    assert "the young of a step are not in the list" in words
    # In the second step the living of the first are called: three old, six young.
    assert called[6:] == [0, 2, 4, 6, 7, 8, 9, 10, 11] and seen[6:] == [(9, 9)] * 9
    assert "the model first takes out the dead and then adds the young" in words
    assert "no later step calls it" in words
    # The young have new ids in the order of the calls of their parents.
    young = model.agents_df.filter(model.agents_df["id"] > 5).sort("id")
    assert young["energy"].to_list() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert "The young get new ids in the order of the calls" in words
    assert "no later animal gets the id of a dead one" in words
    # "the row of a dead animal has left the agent table"
    assert sorted(agent.id for agent in model.agents) == [0, 2, 4, 6, 7, 8, 9, 10, 11]
    assert sorted(model.agents_df["id"].to_list()) == [0, 2, 4, 6, 7, 8, 9, 10, 11]
    assert len(model.agents.numpy("energy")) == 9
    assert "the row of a dead animal has left the agent table" in words
    assert sorted(results.agents["id"].to_list()) == [0, 2, 4, 6, 7, 8, 9, 10, 11]
    assert "``results.agents`` holds the animals that are alive when the run ends" in words
    # "update() runs after the changes are made, so it counts the living"
    assert counted == [9, 9]
    assert "``update()`` runs after the changes are made, so it counts the living" in words


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["oop", "vectorized"])
def test_the_wolf_sheep_page_says_that_no_wolf_eats_a_starved_sheep(mode):
    wolf_sheep = _example("wolf_sheep")
    words = _words("wolf_sheep")

    class OneCell(wolf_sheep.WolfSheepModel):
        def setup(self):
            super().setup()
            self.regrow[:] = 5
            # One step takes one unit of energy: the first sheep starves.
            self.add_agents(2, agent_class=wolf_sheep.Sheep, x=0, y=0, energy=[0.5, 30.0])
            self.add_agents(2, agent_class=wolf_sheep.Wolf, x=0, y=0, energy=10.0)

    model = OneCell({
        **QUIET, "size": 1, "sheep": 0, "wolves": 0, "sheep_reproduce": 0.0,
        "wolf_reproduce": 0.0, "steps": 1, "seed": 0,
    })
    model.cpu(mode=mode).run()
    # Both sheep are gone, and one wolf only has eaten.
    assert model.agents_df["id"].to_list() == [2, 3]
    assert model.agents.numpy("energy").tolist() == [9.0 + model.p.wolf_gain, 9.0]
    assert "a wolf must not eat it" in words
    assert "The model leaves it out of ``flock``" in words


# -- Sugarscape ---------------------------------------------------------------

@pytest.mark.slow
def test_the_sugarscape_page_states_what_its_runs_give():
    sugarscape = _example("sugarscape")
    words = _words("sugarscape")
    assert "which has the seed 1 and 100 steps" in words

    def run(model_class=sugarscape.SugarscapeModel, **changed):
        model = model_class({**QUIET, "seed": 1, **changed})
        assert model.p.steps == 100
        return model.run().model

    table = run()
    assert f"In that run {table['agents'][-1]} of the 400 agents are alive" in words
    assert (
        f"the mean vision of the living rises from {table['mean_vision'][0]:.2f} to "
        f"{table['mean_vision'][-1]:.2f} and their mean metabolism falls from "
        f"{table['mean_metabolism'][0]:.2f} to {table['mean_metabolism'][-1]:.2f}."
    ) in words

    agents = table["agents"].to_list()
    assert 400 - agents[24] > 5 * (agents[24] - agents[-1])
    assert "Most deaths come in the first 25 steps" in words

    def alive(**changed):
        return int(run(**changed)["agents"][-1])

    assert f"is full again at each step, and {alive(growback=4)} agents are alive." in words
    assert (
        f'With ``"max_vision": 1`` {alive(max_vision=1)} agents are alive, and with '
        f'``"max_vision": 10`` {alive(max_vision=10)}.'
    ) in words
    assert f'With ``"max_metabolism": 2`` {alive(max_metabolism=2)} agents are alive.' in words
    assert (
        f'Of 1,000 agents (``"n": 1000``) {alive(n=1000)} are alive, and of 100 agents '
        f"{alive(n=100)}."
    ) in words

    died = 400 - alive()
    model = sugarscape.SugarscapeModel({**QUIET, "seed": 1, "replacement": True})
    table = model.run().model
    came = model.agents_df["id"].max() - 399
    assert table["agents"].to_list() == [400] * 100 and came > died
    assert (
        'With ``"replacement": True`` there are 400 agents at every step, and '
        f"{came} new agents come during the run. Without the rule {died} agents die: "
        "some of the new agents starve as well."
    ) in words

    (one_hill,) = _code_blocks("sugarscape")
    namespace = {"SugarscapeModel": sugarscape.SugarscapeModel, "np": np}
    exec(one_hill, namespace)
    table = run(namespace["OneHill"])
    assert f"on which {table['agents'][-1]} agents are alive:" in words
    capacity = namespace["OneHill"]({**QUIET}).landscape()
    assert capacity.shape == (50, 50) and capacity[25, 25] == 4 and capacity[0, 0] == 0
    # With growback 4 every cell holds its capacity after each step.
    model = sugarscape.SugarscapeModel({**QUIET, "seed": 1, "growback": 4, "steps": 3})
    model.run()
    np.testing.assert_array_equal(model.sugar, model.capacity)


@pytest.mark.unit
def test_the_sugarscape_page_writes_the_run_as_one_html_file(tmp_path, monkeypatch):
    sugarscape = _example("sugarscape")
    assert "python examples/sugarscape.py --animate sugarscape.html" in _page("sugarscape")
    written = sugarscape.animate(tmp_path / "sugarscape.html", {"size": 10, "n": 20, "steps": 4})
    text = written.read_text(encoding="utf-8")
    assert written == tmp_path / "sugarscape.html" and text.lstrip().startswith("<!")
    assert "Sugarscape" in text
    # The script writes no file unless it is asked to.
    monkeypatch.chdir(tmp_path)
    before = sorted(tmp_path.iterdir())
    sugarscape.main()
    assert sorted(tmp_path.iterdir()) == before
    sugarscape.main(["--animate", str(tmp_path / "asked.html")])
    assert (tmp_path / "asked.html").is_file()


@pytest.mark.unit
def test_the_sugarscape_page_describes_deaths_and_births_as_they_behave():
    sugarscape = _example("sugarscape")
    words = _words("sugarscape")
    seen = []

    class Barren(sugarscape.SugarscapeModel):
        """No sugar grows, and every agent starts with one unit and needs one."""

        def landscape(self):
            return np.zeros((self.p.size, self.p.size), dtype=np.int64)

        def setup(self):
            super().setup()
            self.agents.set(sugar=1, metabolism=1)

        def replace_the_dead(self):
            ids, sugar = self.agents.numpy("id", "sugar")
            seen.append(("dead", len(self.agents), self.agents_df.height, sugar.tolist()))
            super().replace_the_dead()
            # The new agents are noted, their cells are taken, and they are not listed.
            seen.append(("new", len(self.agents), int(self.occupied.sum()), ids.tolist()))

        def update(self):
            super().update()
            seen.append(("update", len(self.agents), sorted(self.agents_df["id"].to_list())))

    model = Barren({**QUIET, "size": 4, "n": 3, "steps": 1, "seed": 0, "replacement": True})
    model.run()
    dead, new, update = seen
    # "the agent is still in self.agents and in the agent table, with no sugar left"
    assert dead == ("dead", 3, 3, [0, 0, 0])
    assert "the agent is still in ``self.agents`` and in the agent table, with no sugar left" in words
    # "Their cells are marked as occupied at once."
    assert new == ("new", 3, 3, [0, 1, 2])
    assert "Their cells are marked as occupied at once." in words
    # "the new agents join self.agents when the step ends, after the dead have
    # left, and get ids that no agent had before"
    assert update == ("update", 3, [3, 4, 5])
    assert (
        "the new agents join ``self.agents`` when the step ends, after the dead have left, "
        "and get ids that no agent had before"
    ) in words
    assert "``update()`` runs after that" in words
    x, y = model.agents.numpy("x", "y")
    assert model.occupied.sum() == 3 and model.occupied[y, x].all()


# -- Virus on a network -------------------------------------------------------

@pytest.mark.unit
def test_the_virus_page_states_what_its_runs_give():
    virus = _example("virus_on_network")
    words = _words("virus_on_network")
    assert "runs of 100 steps with the seeds 0 to 4" in words

    def runs(model_class=virus.VirusOnNetworkModel, seeds=range(5), **changed):
        tables = []
        for seed in seeds:
            model = model_class({**QUIET, "seed": seed, **changed})
            assert model.p.steps == 100
            tables.append(model.run().model)
        return tables

    def most(tables):
        return [int(table["infected"].max()) for table in tables]

    def peak_step(tables):
        return [int(table["t"][table["infected"].arg_max()]) for table in tables]

    def last(tables, column):
        return [int(table[column][-1]) for table in tables]

    usual = runs()
    assert (
        f"at most {_span(most(usual))} of the 200 nodes are infected at the same step, "
        f"and at step 100 no more than one node is infected and "
        f"{_span(last(usual, 'resistant'))} are resistant."
    ) in words
    assert max(last(usual, "infected")) == 1

    tables = runs(gain_resistance=0.0)
    assert last(tables, "resistant") == [0] * 5
    assert f"the virus stays: {_span(last(tables, 'infected'))} nodes are infected at step 100." in words

    peaks = most(runs(seeds=range(100), spread_chance=0.03))
    assert (
        "With the seeds 0 to 99 at most 7 nodes are infected at the same step in "
        f"{sum(peak <= 7 for peak in peaks)} runs, and at most {max(peaks)} in the others."
    ) in words

    assert (
        f'With ``"avg_degree": 1.0`` the network is in small pieces and at most '
        f'{max(most(runs(avg_degree=1.0)))} nodes are infected at the same step; with '
        f'``"avg_degree": 8.0`` at most {_span(most(runs(avg_degree=8.0)))} are.'
    ) in words

    (small_world,) = _code_blocks("virus_on_network")
    namespace = {"VirusOnNetworkModel": virus.VirusOnNetworkModel, "nx": nx}
    exec(small_world, namespace)
    tables = runs(namespace["SmallWorld"])
    assert (
        f"at most {_span(most(tables))} nodes are infected at the same step, and that "
        f"step is between {min(peak_step(tables))} and {max(peak_step(tables))}, where it "
        f"is between {min(peak_step(usual))} and {max(peak_step(usual))} on the random "
        "network."
    ) in words
    graph = namespace["SmallWorld"]({**QUIET, "seed": 0}).make_graph()
    assert graph.number_of_nodes() == 200 and graph.number_of_edges() == 400


@pytest.mark.unit
def test_the_virus_page_describes_the_network_as_it_is():
    virus = _example("virus_on_network")
    model = virus.VirusOnNetworkModel({**QUIET, "n": 40, "seed": 2, "steps": 1})
    model.run()
    graph = model.network.graph
    assert isinstance(graph, nx.Graph)
    busiest = max(graph.nodes, key=graph.degree)
    assert sorted(model.network.get_neighbors(busiest)) == sorted(graph.neighbors(busiest))
    assert graph.degree(busiest) >= 2
