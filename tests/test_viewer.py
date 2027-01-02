"""Tests for ambr.animate: recording, encoding and the HTML player."""

import base64
import html
import json
import re
import runpy
import shutil
import subprocess
import sys
import types
import zlib
from importlib import resources
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

import ambr as am
from ambr.environments import Position
from ambr.viewer import Recording, animate

DTYPES = {"u8": np.uint8, "u16": np.uint16, "u32": np.uint32, "i32": np.int32, "f32": np.float32}


def decode(doc, ref):
    """Decode a blob the way the player does."""
    blob = doc["blobs"][ref]
    raw = base64.b64decode(blob["b64"])
    if blob["z"]:
        raw = zlib.decompress(raw)
    return np.frombuffer(raw, dtype=DTYPES[blob["dtype"]])


def positions(doc, frame):
    q = decode(doc, frame["pos"]).reshape(frame["n"], doc["dims"]).astype(float)
    out = np.empty_like(q)
    for d, (lo, hi) in enumerate(doc["bounds"]):
        out[:, d] = lo + q[:, d] * (hi - lo) / 65535.0
    return out


def play(recording, *actions, webgl=True):
    """What the browser player holds at the start and after each action, from Node.js."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs Node.js")
    job = {"player": str(resources.files("ambr").joinpath("_viewer/player.js")),
           "document": recording.document, "webgl": webgl, "actions": actions}
    run = subprocess.run([node, str(Path(__file__).with_name("viewer_player.js"))],
                         input=json.dumps(job), capture_output=True, encoding="utf-8",
                         timeout=60)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


class Walkers(am.Model):
    def setup(self):
        n = int(self.p.get("n", 6))
        self.add_agents(n, x=np.linspace(0.0, 5.0, n), y=np.linspace(1.0, 2.0, n),
                        kind=np.arange(n) % 3, w=np.linspace(0.0, 1.0, n),
                        flag=np.arange(n) % 2 == 0)

    def step(self):
        self.agents.set(x=self.agents.numpy("x") + 1.0)
        self.record_model("mean_x", float(self.agents.numpy("x").mean()))
        self.record_model("label", "text")


class Lattice(am.Model):
    def setup(self):
        self.add_agents(4, x=np.array([0, 1, 2, 7]), y=np.array([0, 3, 1, 2]))


class OnGrid(am.Model):
    def setup(self):
        self.env = am.GridEnvironment(self, size=(5, 4))
        self.add_agents(3, kind=np.array([0, 1, 1]))
        self.env.add_agent_from_id(0, (0, 0))
        self.env.add_agent_from_id(1, (4, 3))  # agent 2 stays unplaced

    def step(self):
        pass


class InSpace(am.Model):
    def setup(self):
        self.add_agents(3)
        self.space = am.SpaceEnvironment(self, bounds=[(0, 10), (0, 20), (-5, 5)])
        self.space.set_position([0, 1, 2], [[1, 2, 3], [9, 19, -4], [5, 10, 0]])

    def step(self):
        pass


class OnNetwork(am.Model):
    def setup(self):
        self.add_agents(4, value=np.arange(4.0))
        self.net = am.NetworkEnvironment(self, graph=nx.path_graph(4))
        for agent_id, node in [(0, 0), (1, 1), (2, 2), (3, 3)]:
            self.net.move_agent(agent_id, Position((node,), "network"))

    def step(self):
        self.net.add_edge(0, 3, as_node=True)


def test_frames_cover_setup_and_every_step():
    rec = animate(Walkers({"seed": 1}), steps=3)
    doc = rec.document
    assert isinstance(rec, Recording)
    assert [f["t"] for f in doc["frames"]] == [0, 1, 2, 3]
    assert rec.frames == 4 and all(f["n"] == 6 for f in doc["frames"])
    assert doc["dims"] == 2 and doc["grid"] is None
    for f, shift in zip(doc["frames"], range(4)):
        pos = positions(doc, f)
        np.testing.assert_allclose(pos[:, 0], np.linspace(0.0, 5.0, 6) + shift, atol=2e-4)
        np.testing.assert_allclose(pos[:, 1], np.linspace(1.0, 2.0, 6), atol=2e-4)
    assert decode(doc, doc["frames"][0]["ids"]).tolist() == list(range(6))
    assert rec.results["model"].height == 3


def test_every_keeps_the_last_step():
    rec = animate(Walkers({"seed": 1}), steps=5, every=2)
    assert [f["t"] for f in rec.document["frames"]] == [0, 2, 4, 5]
    with pytest.raises(ValueError, match="every"):
        animate(Walkers({"seed": 1}), steps=1, every=0)


def test_a_model_that_has_run_is_not_viewed():
    model = Walkers({"seed": 1})
    model.run(steps=5)
    for steps in (5, 3):
        with pytest.raises(RuntimeError, match="already run to t=5"):
            animate(model, steps=steps)
    assert model._step_observers == []
    # A model that has run part of the way goes on, from the state it is in.
    assert [f["t"] for f in animate(model, steps=9, every=4).document["frames"]] == [5, 8, 9]


def test_unchanged_arrays_are_stored_once():
    doc = animate(Walkers({"seed": 1}), steps=3, color="kind").document
    assert len({f["col"] for f in doc["frames"]}) == 1
    assert len({f["pos"] for f in doc["frames"]}) == 4
    assert len({f["ids"] for f in doc["frames"]}) == 1


def test_small_integer_columns_are_categorical():
    doc = animate(Walkers({"seed": 1}), steps=1, color="kind").document
    assert doc["color"]["kind"] == "categorical"
    assert doc["color"]["labels"] == ["0", "1", "2"]
    assert decode(doc, doc["frames"][0]["col"]).tolist() == [0, 1, 2, 0, 1, 2]


def test_palette_and_labels_name_categories():
    doc = animate(Walkers({"seed": 1}), steps=1, color="kind",
               palette={2: "red", 0: "#00ff00"}, labels={0: "zero"}).document
    spec = doc["color"]
    assert spec["labels"] == ["zero", "1", "2"]
    assert spec["colors"][0] == "#00ff00" and spec["colors"][2] == "red"
    assert spec["colors"][1] not in ("red", "#00ff00")
    listed = animate(Walkers({"seed": 1}), steps=1, color="kind", palette=["red", "tan"]).document
    assert listed["color"]["colors"] == ["red", "tan", "red"]


def test_booleans_and_strings_are_categorical():
    doc = animate(Walkers({"seed": 1}), steps=1, color="flag").document
    assert doc["color"]["labels"] == ["False", "True"]
    assert decode(doc, doc["frames"][0]["col"]).tolist() == [1, 0, 1, 0, 1, 0]
    doc = animate(Walkers({"seed": 1}), steps=1,
               color=lambda df: np.where(df["kind"].to_numpy() == 0, "a", "b")).document
    assert doc["color"]["labels"] == ["a", "b"] and doc["color"]["name"] is None


class Valued(am.Model):
    """Four agents whose column ``v`` holds the parameter ``v``."""

    def setup(self):
        import polars as pl

        self.add_agents(4, x=np.arange(4) * 2.5, y=np.zeros(4))
        self.agents_df = self.agents_df.with_columns(pl.Series("v", self.p.v, strict=False))

    def step(self):
        pass


def colored(values, **options):
    """The legend, color names and colors per agent of a run colored by ``values``."""
    rec = animate(Valued({"seed": 1, "v": values}), steps=2, color="v", **options)
    doc = rec.document
    col = decode(doc, doc["frames"][-1]["col"]).tolist()
    return rec, doc["color"], col


@pytest.mark.parametrize("values, shown", [
    ([0.0, 1.0, 0.0, 1.0], [0, 1, 0, 1]),
    ([False, True, False, True], [0, 1, 0, 1]),
    ([0, 1, 0, 1], [0, 1, 0, 1]),
    ([0, 1, None, 1], [0, 1, 2, 1]),
])
def test_palette_and_label_keys_match_equal_values(values, shown):
    _, spec, col = colored(values, palette={0: "green", 1: "red"}, labels={1: "ill", 0: "well"})
    assert spec["colors"][:2] == ["green", "red"] and spec["labels"][:2] == ["well", "ill"]
    assert col == shown
    _, spec, col = colored(values, palette={True: "red", False: "green"})
    assert spec["colors"][:2] == ["green", "red"] and col == shown


def test_palette_keys_do_not_match_by_their_text():
    _, spec, col = colored(["0", "1", "1", "0"], palette={0: "green", "1": "red"})
    assert spec["labels"] == ["0", "0", "1"]  # the number 0 and the text "0"
    assert [spec["colors"][c] for c in col][1:3] == ["red", "red"]
    assert "green" not in [spec["colors"][c] for c in col]


@pytest.mark.parametrize("values, options, labels, shown", [
    ([1.0, np.nan, 2.0, np.nan], {"palette": {1: "red", 2: "tan"}}, ["1", "2", "missing"],
     [0, 2, 1, 2]),
    ([3, None, 5, None], {}, ["3", "5", "missing"], [0, 2, 1, 2]),
    (["a", None, "b", "a"], {"palette": ["red", "tan"]}, ["a", "b", "missing"], [0, 2, 1, 0]),
    ([True, None, False, True], {}, ["False", "True", "missing"], [1, 2, 0, 1]),
    ([None] * 4, {}, ["missing"], [0, 0, 0, 0]),
])
def test_missing_categories_share_one_gray(values, options, labels, shown):
    rec, spec, col = colored(values, **options)
    assert spec["kind"] == "categorical" and spec["labels"] == labels
    assert spec["colors"][-1] == "#BDBDBD" and spec["colors"].count("#BDBDBD") == 1
    assert col == shown
    played = play(rec)
    drawn = np.reshape(played["states"][0]["colors"], (4, 3)).tolist()
    for value, color in zip(values, drawn):
        assert (color == [0xBD] * 3) == (value is None or value != value)
    assert played["text"].count("missing") == 1


@pytest.mark.parametrize("values, options", [
    ([0.0, np.nan, 5.0, 10.0], {}),
    ([0.0, None, 5.0, 10.0], {"cmap": "magma"}),
    ([0, None, 5, 10], {"cmap": "cividis"}),
])
def test_missing_numbers_are_not_drawn_as_the_smallest(values, options):
    rec, spec, col = colored(values, **options)
    assert spec["kind"] == "continuous" and (spec["vmin"], spec["vmax"]) == (0.0, 10.0)
    assert col == [0, 255, 127, 254] and len(spec["lut"]) == 255
    played = play(rec, ["hover", 2.5, 0.0], ["hover", 5.0, 0.0], ["hover", 7.5, 0.0])
    drawn = np.reshape(played["states"][0]["colors"], (4, 3)).tolist()
    assert drawn[1] == [0xBD] * 3 and [0xBD] * 3 not in (drawn[0], drawn[2], drawn[3])
    assert [s["tip"] for s in played["states"]] == [
        None, "agent 1 · v: missing", "agent 2 · v: ≈5", "agent 3 · v: ≈10"]
    assert played["text"].count("missing") == 1


def test_integers_with_nulls_stay_integers():
    class Many(am.Model):
        def setup(self):
            import polars as pl

            self.add_agents(30, x=np.linspace(0, 1, 30), y=np.zeros(30))
            values = [None if i == 7 else i for i in range(30)]
            self.agents_df = self.agents_df.with_columns(v=pl.Series(values))

    doc = animate(Many({"seed": 1}), steps=1, color="v").document
    assert doc["color"]["kind"] == "continuous"  # more than 10 values
    assert (doc["color"]["vmin"], doc["color"]["vmax"]) == (0.0, 29.0)


def test_missing_cells_are_gray():
    rec = animate(Valued({"seed": 1, "v": [1] * 4}), steps=1,
               cells=lambda m: np.array([[0.0, np.nan], [1.0, 2.0]]))
    cells = rec.document["cells"]["color"]
    assert cells["missing"] == "#BDBDBD" and cells["vmax"] == 2.0
    assert decode(rec.document, rec.document["frames"][0]["cells"]).tolist() == [0, 255, 127, 254]


def test_float_columns_use_a_color_map():
    doc = animate(Walkers({"seed": 1}), steps=1, color="w").document
    spec = doc["color"]
    assert spec["kind"] == "continuous" and len(spec["lut"]) == 256
    assert (spec["vmin"], spec["vmax"]) == (0.0, 1.0)
    assert decode(doc, doc["frames"][0]["col"]).tolist() == [0, 51, 102, 153, 204, 255]
    clipped = animate(Walkers({"seed": 1}), steps=1, color="kind", cmap="magma", vmin=1,
                   vmax=2).document
    assert clipped["color"]["kind"] == "continuous"
    assert decode(clipped, clipped["frames"][0]["col"]).tolist() == [0, 0, 255, 0, 0, 255]
    with pytest.raises(ValueError, match="unknown color map"):
        animate(Walkers({"seed": 1}), steps=1, color="w", cmap="jet")


def test_a_css_color_paints_every_agent():
    doc = animate(Walkers({"seed": 1}), steps=1, color="tomato").document
    assert doc["color"] == {"kind": "constant", "name": None, "colors": ["tomato"]}
    assert "col" not in doc["frames"][0]


COLORS = {"Tomato": (255, 99, 71), "#0af": (0, 170, 255), "#00AAff": (0, 170, 255),
          "rgb(1, 2,3)": (1, 2, 3), "rgba(0%,50%,100%,1)": (0, 128, 255),
          "hsl(120, 100%, 50%)": (0, 255, 0)}
NOT_COLORS = ["welth", "k", "C0", "tab:blue", "transparent", "", "#ff000080", "#ff", "red ",
              "rgb(255 0 0)", "rgb(1.5,2,3)", "RGB(1,2,3)", "hsl(1,2,3)", "oklch(0.7 0.1 200)",
              (1, 0, 0), 3]


@pytest.mark.parametrize("color", NOT_COLORS, ids=repr)
def test_a_color_is_a_column_or_a_color_the_player_draws(color):
    with pytest.raises(ValueError, match="neither an agent column nor a color") as raised:
        animate(Walkers({"seed": 1}), steps=1, color=color)
    assert "'kind', 'w', 'flag'" in str(raised.value)  # it names the columns
    for option in ({"palette": {0: color}}, {"palette": ["red", color]},
                   {"cells_palette": [color]}, {"background": color}):
        with pytest.raises(ValueError, match="which is not a color"):
            animate(Walkers({"seed": 1}), steps=1, color="kind", **option)


def test_the_player_draws_the_colors_that_are_accepted():
    n = len(COLORS)
    rec = animate(Walkers({"seed": 1, "n": n}), steps=1, color=lambda df: df["id"].to_numpy(),
               palette=list(COLORS))
    played = play(rec)
    assert played["errors"] == []  # the player warns about a color it does not know
    assert np.reshape(played["states"][0]["colors"], (n, 3)).tolist() == [
        list(c) for c in COLORS.values()]
    for color in COLORS:
        animate(Walkers({"seed": 1}), steps=1, color=color, background=color)


def test_color_names_are_those_of_the_player():
    from ambr.viewer import _COLOR_NAMES

    text = resources.files("ambr").joinpath("_viewer/player.js").read_text(encoding="utf-8")
    names = re.search(r"\{(aliceblue:\d+(?:,\w+:\d+)*)\}", text).group(1)
    assert _COLOR_NAMES == {entry.split(":")[0] for entry in names.split(",")}


def test_size_column_scales_points():
    doc = animate(Walkers({"seed": 1}), steps=1, size="w").document
    spec = doc["size"]
    assert spec["name"] == "w" and spec["min"] < spec["base"] < spec["max"]
    assert decode(doc, doc["frames"][0]["size"]).tolist() == [0, 51, 102, 153, 204, 255]
    assert animate(Walkers({"seed": 1}), steps=1, size=0.25).document["size"]["base"] == 0.25


def test_integer_coordinates_form_a_lattice():
    doc = animate(Lattice({"seed": 1}), steps=1).document
    assert doc["grid"] == [8, 4] and doc["shape"] == "square" and doc["offset"] == 0.5
    assert doc["bounds"] == [[0.0, 8.0], [0.0, 4.0]]
    free = animate(Lattice({"seed": 1}), steps=1, grid=False).document
    assert free["grid"] is None and free["shape"] == "circle"


def test_grid_environment_positions_and_unplaced_agents():
    rec = animate(OnGrid({"seed": 1}), steps=2, color="kind")
    doc = rec.document
    assert doc["grid"] == [5, 4] and doc["shape"] == "square"
    frame = doc["frames"][-1]
    assert frame["n"] == 2
    assert decode(doc, frame["ids"]).tolist() == [0, 1]
    np.testing.assert_allclose(positions(doc, frame), [[0, 0], [4, 3]], atol=1e-3)


@pytest.mark.parametrize("size, cell", [((3, 4, 5), (1, 2, 3)), ((7,), (3,))])
def test_only_two_dimensional_grids_place_agents(size, cell):
    class Lattice(am.Model):
        def setup(self):
            self.env = am.GridEnvironment(self, size=size)
            self.add_agents(1)
            self.env.add_agent_from_id(0, cell)

    with pytest.raises(ValueError, match=f"2D grids only.*{len(size)} dimensions"):
        animate(Lattice({"seed": 1}), steps=1)

    class Drawn(Lattice):
        def setup(self):
            super().setup()
            self.agents.set(x=[1.0], y=[2.0], z=[3.0])

    assert animate(Drawn({"seed": 1}), steps=1, z="z").document["dims"] == 3


def test_space_environment_in_three_dimensions():
    doc = animate(InSpace({"seed": 1}), steps=1).document
    assert doc["dims"] == 3 and doc["shape"] == "sphere"
    assert doc["bounds"] == [[0.0, 10.0], [0.0, 20.0], [-5.0, 5.0]]
    np.testing.assert_allclose(positions(doc, doc["frames"][0]),
                               [[1, 2, 3], [9, 19, -4], [5, 10, 0]], atol=1e-3)


def test_z_column_gives_a_3d_view():
    class Cube(am.Model):
        def setup(self):
            self.add_agents(2, x=[0.0, 1.0], y=[0.0, 1.0], z=[0.0, 2.0])

    doc = animate(Cube({"seed": 1}), steps=1, z="z", shape="circle").document
    assert doc["dims"] == 3 and doc["shape"] == "circle"
    with pytest.raises(KeyError, match="needs columns"):
        animate(Cube({"seed": 1}), steps=1, z="height")


class Arrivals(am.Model):
    """No agents at setup; two more at steps 2 and 3."""

    def setup(self):
        self.graph = nx.Graph()

    def step(self):
        if self.t > 0:
            self.add_agents(2, x=[0.5 + self.t] * 2, y=[0.5, 7.5], kind=["a", "b"],
                            w=[1.0, 2.0])


@pytest.mark.parametrize("options", [
    {}, {"color": "kind"}, {"color": "w", "size": "w"}, {"color": "tomato"},
    {"color": lambda df: df["w"].to_numpy() > 1}, {"edges": lambda m: m.graph},
    {"cells": lambda m: np.zeros((2, 2))},
], ids=lambda o: "-".join(o) or "plain")
def test_agents_that_appear_after_setup(options):
    doc = animate(Arrivals({"seed": 1}), steps=3, **options).document
    assert [f["n"] for f in doc["frames"]] == [0, 0, 2, 4]
    assert [len(decode(doc, f["pos"])) for f in doc["frames"]] == [0, 0, 4, 8]
    np.testing.assert_allclose(positions(doc, doc["frames"][3]),
                               [[1.5, 0.5], [1.5, 7.5], [2.5, 0.5], [2.5, 7.5]], atol=1e-3)
    if isinstance(options.get("color"), str) and options["color"] == "kind":
        assert doc["color"]["labels"] == ["a", "b"]
        assert decode(doc, doc["frames"][3]["col"]).tolist() == [0, 1, 0, 1]


def test_agents_placed_after_setup():
    class OnGridLater(am.Model):
        def setup(self):
            self.env = am.GridEnvironment(self, size=(5, 4))
            self.add_agents(2)

        def step(self):
            self.env.add_agent_from_id(self.t, (self.t, 1))

    class InSpaceLater(am.Model):
        def setup(self):
            self.env = am.SpaceEnvironment(self, bounds=[(0, 5), (0, 4)])
            self.add_agents(2)

        def step(self):
            self.env.set_position([self.t], [[float(self.t), 1.0]])

    for model in (OnGridLater, InSpaceLater):
        doc = animate(model({"seed": 1}), steps=2).document
        assert [f["n"] for f in doc["frames"]] == [0, 1, 2]
        assert doc["bounds"] == [[0.0, 5.0], [0.0, 4.0]]


class Turnover(am.Model):
    """Agents that move to the right. Step 2 replaces agent 0, step 3 removes all agents, and
    step 5 brings two new ones."""

    def setup(self):
        self.spawn_agents(3, x=[0.5, 1.5, 2.5], y=[0.5, 1.5, 2.5], kind=["a", "b", "c"],
                          w=[0.0, 0.5, 1.0])

    def step(self):
        step = self.t + 1
        if len(self.agents_df):
            self.agents.set(x=self.agents.numpy("x") + 1.0)
        if step == 2:
            self.remove_agents(0)
            self.spawn_agents(1, x=[0.5], y=[3.5], kind=["a"], w=[0.5])
        elif step == 3:
            self.remove_agents(self.agents_df["id"].to_numpy())
        elif step == 5:
            self.spawn_agents(2, x=[0.5, 0.5], y=[0.5, 2.5], kind=["b", "c"], w=[0.0, 1.0])


TURNOVER_IDS = [[0, 1, 2], [0, 1, 2], [1, 2, 3], [], [], [4, 5], [4, 5]]


def chain(model):
    ids = model.agents_df["id"].to_list()
    return list(zip(ids, ids[1:]))


@pytest.mark.parametrize("options", [
    {}, {"color": "kind"}, {"color": "w", "size": "w"}, {"edges": chain},
    {"cells": lambda m: np.zeros((2, 2))}, {"trails": 3, "cues": True, "size": "w"},
], ids=lambda o: "-".join(o) or "plain")
def test_a_population_that_dies_out_and_returns(options):
    rec = animate(Turnover({"seed": 1}), steps=6, **options)
    doc = rec.document
    assert [decode(doc, f["ids"]).tolist() for f in doc["frames"]] == TURNOVER_IDS
    assert [f["n"] for f in doc["frames"]] == [3, 3, 3, 0, 0, 2, 2]
    played = play(rec, *(["show", i] for i in range(7)))
    assert played["errors"] == []
    for f, state in zip(doc["frames"], played["states"][1:]):
        at = np.reshape(state["positions"], (f["n"], 3))
        np.testing.assert_allclose(at[:, :2], positions(doc, f), atol=1e-3)
        assert state["status"].startswith(f"{f['n']} agents")


def trail_lines(state):
    """The trails as sorted lines (x now, x before, y)."""
    ends = np.reshape(state["trails"]["positions"], (-1, 2, 3)).round(2)
    assert (ends[:, 0, 1] == ends[:, 1, 1]).all()
    return sorted((a[0], b[0], a[1]) for a, b in ends.tolist())


def test_trails_join_the_last_positions_of_the_same_agent():
    rec = animate(Turnover({"seed": 1}), steps=6, trails=2)
    played = play(rec, *(["show", i] for i in (1, 2, 3, 4, 5, 6, 2)))
    assert played["errors"] == []
    lines = [trail_lines(s) for s in played["states"]]
    assert lines[0] == []
    assert lines[1] == [(1.5, 0.5, 0.5), (2.5, 1.5, 1.5), (3.5, 2.5, 2.5)]
    # Agent 0 is gone with its trail, and agent 3, which has its row, starts without one.
    assert lines[2] == [(2.5, 1.5, 1.5), (3.5, 2.5, 1.5), (3.5, 2.5, 2.5), (4.5, 3.5, 2.5)]
    assert lines[3] == lines[4] == lines[5] == []
    assert lines[6] == [(1.5, 0.5, 0.5), (1.5, 0.5, 2.5)]
    assert lines[7] == lines[2]  # whichever frame was shown before
    alpha = np.reshape(played["states"][2]["trails"]["colors"], (-1, 2, 4))[:, :, 3]
    assert (alpha[:, 0] > alpha[:, 1]).all()  # each segment fades toward the older end
    assert alpha[0].mean() > alpha[-1].mean()  # older segments are fainter


class Hidden(am.Model):
    """An agent that moves to the right and has no position after step 2."""

    def setup(self):
        self.add_agents(1, x=[0.5], y=[0.5])

    def step(self):
        self.agents.set(x=[np.nan if self.t == 1 else self.t + 1.5])


def test_a_trail_stops_where_the_agent_had_no_position():
    rec = animate(Hidden({"seed": 1}), steps=4, trails=10)
    assert [f["n"] for f in rec.document["frames"]] == [1, 1, 0, 1, 1]
    states = play(rec, ["show", 1], ["show", 3], ["show", 4])["states"]
    assert [trail_lines(s) for s in states] == [[], [(1.5, 0.5, 0.5)], [], [(4.5, 3.5, 0.5)]]


def test_cues_mark_agents_that_enter_and_leave():
    rec = animate(Turnover({"seed": 1}), steps=6, cues=True)
    played = play(rec, *(["show", i] for i in range(1, 7)))
    assert played["errors"] == []
    marks = [{change: np.reshape(at, (-1, 3))[:, :2].round(2).tolist()
              for change, at in state["cues"].items()} for state in played["states"]]
    none = {"entered": [], "left": []}
    assert marks[:2] == [none, none]  # the agents of the first frame are not new
    assert marks[2] == {"entered": [[0.5, 3.5]], "left": [[1.5, 0.5]]}
    assert marks[3] == {"entered": [], "left": [[3.5, 1.5], [4.5, 2.5], [0.5, 3.5]]}
    assert marks[4] == none
    assert marks[5] == {"entered": [[0.5, 0.5], [0.5, 2.5]], "left": []}
    assert marks[6] == none
    assert played["states"][3]["status"] == "0 agents · 0 new · 3 gone"


def test_trails_and_cues_need_recorded_ids():
    rec = animate(Turnover({"seed": 1}), steps=6, trails=2, cues=True)
    for f in rec.document["frames"]:
        del f["ids"]  # as when ids do not fit in 32 bits
    played = play(rec, ["show", 2])
    assert played["errors"] == []
    assert played["states"][1]["trails"] is None and played["states"][1]["cues"] is None
    assert played["states"][1]["status"] == "3 agents"


def test_trails_and_cues_add_no_data():
    plain = animate(Turnover({"seed": 1}), steps=6)
    assert "trails" not in plain.document and "cues" not in plain.document
    off = animate(Turnover({"seed": 1}), steps=6, trails=0, cues=False)
    assert off.document == plain.document and off.html() == plain.html()
    on = animate(Turnover({"seed": 1}), steps=6, trails=5, cues=True)
    assert on.document == {**plain.document, "trails": 5, "cues": True}
    with pytest.raises(ValueError, match="trails must be"):
        animate(Turnover({"seed": 1}), steps=1, trails=-1)


def test_a_model_without_agents():
    class Empty(am.Model):
        def setup(self):
            pass

        def step(self):
            pass

    doc = animate(Empty({"seed": 1}), steps=2, color="kind").document
    assert [f["n"] for f in doc["frames"]] == [0, 0, 0]

    class Unplaced(am.Model):
        def setup(self):
            self.env = am.SpaceEnvironment(self, bounds=[(0, 5), (0, 4), (0, 3)])
            self.add_agents(2)

        def step(self):
            pass

    with pytest.warns(UserWarning, match="no agent had a position"):
        doc = animate(Unplaced({"seed": 1}), steps=1).document
    assert doc["dims"] == 3 and [f["n"] for f in doc["frames"]] == [0, 0]


def test_network_edges_follow_the_graph_and_node_ids():
    rec = animate(OnNetwork({"seed": 1}), steps=1, edges=True, layout="circle", color="value")
    doc = rec.document
    first, last = doc["frames"]
    assert doc["edges"] is True
    pairs = decode(doc, first["edges"]).reshape(-1, 2)
    assert sorted(map(sorted, pairs.tolist())) == [[0, 1], [1, 2], [2, 3]]
    assert len(decode(doc, last["edges"])) == 8
    pos = positions(doc, first)
    assert np.unique(np.round(pos, 3), axis=0).shape[0] == 4  # a circle, no overlaps


class Travellers(am.Model):
    """Three agents on a path of four nodes: agent 0 walks along it, agent 2 stays at node 3,
    where agent 1 is too. A fourth agent has no node."""

    def setup(self):
        self.add_agents(4, value=np.arange(4.0))
        if "at" in self.p:
            self.agents.set(x=[0.0, 1.0, 2.0, 3.0], y=[0.0, 0.0, 1.0, 2.0])
        self.net = am.NetworkEnvironment(self, graph=nx.path_graph(4))
        for agent_id, node in [(0, 0), (1, 3), (2, 3)]:
            self.net.move_agent(agent_id, Position((node,), "network"))

    def step(self):
        self.net.move_agent(0, Position((int(self.t) + 1,), "network"))


def test_agents_move_along_the_network():
    line = {node: (float(node), 0.0) for node in range(4)}
    rec = animate(Travellers({"seed": 1}), steps=3, edges=True, layout=line, color="value")
    doc = rec.document
    for f in doc["frames"]:
        assert decode(doc, f["ids"]).tolist() == [0, 1, 2]  # agent 3 has no node
        assert decode(doc, f["edges"]).reshape(-1, 2).tolist() == [[0, 1], [1, 2], [2, 3]]
        pos = positions(doc, f)
        np.testing.assert_allclose(pos[0, 0], f["t"], atol=0.5)
        # Agents that share a node are next to each other, close to the node.
        shared = pos if f["t"] == 3 else pos[1:]
        assert (np.hypot(shared[:, 0] - 3, shared[:, 1]) < 0.5).all()
        assert len(np.unique(shared.round(3), axis=0)) == len(shared)
        if f["t"] < 3:
            np.testing.assert_allclose(pos[0], [f["t"], 0.0], atol=1e-3)
    # The player draws the whole network, also to the nodes that agents have left.
    for state in play(rec, ["show", 1], ["show", 3])["states"]:
        ends = np.reshape(state["edges"], (3, 2, 3))
        np.testing.assert_allclose(ends[..., 0], [[0, 1], [1, 2], [2, 3]], atol=1e-3)


def test_agents_that_share_a_node_share_its_links():
    rec = animate(Travellers({"seed": 1, "at": "x, y"}), steps=2, edges=True)
    doc = rec.document
    assert doc["nodes"] is None and all(f["n"] == 4 for f in doc["frames"])
    drawn = [decode(doc, f["edges"]).reshape(-1, 2).tolist() for f in doc["frames"]]
    assert drawn == [[], [], [[0, 1], [0, 2]]]  # agent 0 is at node 2 after two steps


def test_nodes_may_have_any_name():
    class Towns(am.Model):
        def setup(self):
            self.graph = nx.Graph([("Ulm", "Bonn"), ("Bonn", (0, 1))])
            self.add_agents(2, node_id=["Ulm", "Bonn"])

        def step(self):
            self.graph.add_edge("Ulm", "Kiel")

    rec = animate(Towns({"seed": 1}), steps=1, edges=lambda m: m.graph)
    doc = rec.document
    assert doc["nodes"]["n"] == 4
    assert [len(decode(doc, f["edges"])) // 2 for f in doc["frames"]] == [2, 3]
    with pytest.raises(ValueError, match="layout has no position for .*Kiel"):
        animate(Towns({"seed": 1}), steps=1, edges=lambda m: m.graph,
             layout={"Ulm": (0, 0), "Bonn": (1, 0), (0, 1): (2, 0)})

    class Unnamed(am.Model):
        def setup(self):
            self.add_agents(4)

        def step(self):
            pass

    for graph in (nx.grid_2d_graph(2, 2), nx.Graph([("a", "b")])):
        with pytest.raises(ValueError, match="node_id column"):
            animate(Unnamed({"seed": 1}), steps=1, edges=graph)


def test_edges_from_a_function_of_the_model():
    def ring(model):
        ids = model.agents_df["id"].to_list()
        return [(a, b) for a, b in zip(ids, ids[1:] + ids[:1])] + [(0, 99)]

    rec = animate(Walkers({"seed": 1, "n": 5}), steps=1, edges=ring)
    pairs = decode(rec.document, rec.document["frames"][0]["edges"]).reshape(-1, 2)
    assert pairs.tolist() == [[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]]  # 99 is not an agent


def test_a_larger_network_is_laid_out_without_scipy(monkeypatch):
    class Bare(am.Model):
        def setup(self):
            self.add_agents(600)
            self.graph = nx.path_graph(600)

    monkeypatch.setitem(sys.modules, "scipy", None)  # "import scipy" fails
    doc = animate(Bare({"seed": 1}), steps=1, edges=lambda m: m.graph).document
    placed = positions(doc, doc["frames"][0])
    np.testing.assert_allclose(np.hypot(placed[:, 0], placed[:, 1]), 1.0, atol=1e-2)  # a circle
    with pytest.raises(ImportError, match="needs SciPy .* layout='circle'"):
        animate(Bare({"seed": 1}), steps=1, edges=lambda m: m.graph, layout="spring")


def test_layout_places_agents_without_coordinates():
    class Bare(am.Model):
        def setup(self):
            self.add_agents(5)
            self.graph = nx.star_graph(4)

    placed = {i: (float(i), float(i % 2)) for i in range(5)}
    doc = animate(Bare({"seed": 1}), steps=1, edges=lambda m: m.graph, layout=placed).document
    np.testing.assert_allclose(positions(doc, doc["frames"][0])[:, 0], np.arange(5),
                               atol=1e-3)
    spring = animate(Bare({"seed": 1}), steps=1, edges=lambda m: m.graph).document
    assert spring["frames"][0]["n"] == 5
    with pytest.raises(ValueError, match="unknown layout"):
        animate(Bare({"seed": 1}), steps=1, edges=lambda m: m.graph, layout="kamada")
    with pytest.raises(KeyError, match="cannot place agents"):
        animate(Bare({"seed": 1}), steps=1)


def test_cell_layer_is_indexed_x_then_y():
    def cells(model):
        return np.arange(12).reshape(3, 4) % 3

    class Field(am.Model):
        def setup(self):
            self.add_agents(1, x=[0], y=[0])

    doc = animate(Field({"seed": 1}), steps=1, cells=cells,
               cells_palette=["red", "tan", "blue"]).document
    assert doc["grid"] == [3, 4]
    assert doc["cells"]["width"] == 3 and doc["cells"]["height"] == 4
    assert doc["cells"]["color"]["colors"] == ["red", "tan", "blue"]
    assert decode(doc, doc["frames"][0]["cells"]).tolist() == (np.arange(12) % 3).tolist()
    with pytest.raises(ValueError, match="does not match the grid"):
        animate(Field({"seed": 1}), steps=1, cells=cells, grid=(4, 4))


class Placed(am.Model):
    """Agents that stay at the parameter ``at``, in columns or in the space ``space``."""

    def setup(self):
        at = np.asarray(self.p.at)
        if "space" in self.p:
            self.add_agents(len(at))
            self.space = am.SpaceEnvironment(self, bounds=self.p.space)
            self.space.set_position(list(range(len(at))), at.tolist())
        else:
            self.add_agents(len(at), x=at[:, 0], y=at[:, 1])
        if "size" in self.p:
            self.grid = am.GridEnvironment(self, size=self.p.size)

    def step(self):
        pass


@pytest.mark.parametrize("params, area, options", [
    # Continuous coordinates, and integer ones below zero, are drawn as they are.
    ({"at": [[0.2, 0.1], [1.9, 0.2], [2.5, 0.9]]}, [[0, 3], [0, 4]], {}),
    ({"at": [[0.2, 0.1], [9.5, 8.5]]}, [[0, 3], [0, 4]], {}),
    ({"at": [[-2, 0], [1, 1]]}, [[0, 3], [0, 4]], {}),
    # Integer coordinates are grid cells.
    ({"at": [[0, 0], [2, 3]]}, [[0, 3], [0, 4]], {}),
    ({"at": [[0, 0], [6, 1]]}, [[0, 3], [0, 4]], {}),
    ({"at": [[0, 0], [2, 3]], "size": (3, 4)}, [[0, 3], [0, 4]], {}),
    ({"at": [[0.2, 0.9], [2.5, 3.5]], "size": (3, 4)}, [[0, 3], [0, 4]], {}),
    # The cells cover the model's space, or the bounds.
    ({"at": [[-9.0, -9.0], [0.0, 0.0], [9.0, 9.0]], "space": [(-10, 10), (-10, 10)]},
     [[-10, 10], [-10, 10]], {}),
    ({"at": [[0.2, 0.1], [9.5, 8.5]]}, [[0, 10], [-5, 10]], {"bounds": [(0, 10), (-5, 10)]}),
])
def test_cells_are_drawn_under_the_agents_without_moving_them(params, area, options):
    params = {"seed": 1, **params}
    at = np.asarray(params["at"], dtype=float)
    on_cells = bool((at == np.round(at)).all() and at.min() >= 0 and "space" not in params)
    if on_cells:
        at = at + 0.5
    cells = {"cells": lambda m: np.arange(12).reshape(3, 4)}
    for extra in ({}, cells):
        rec = animate(Placed(params), steps=1, **options, **extra)
        doc = rec.document
        np.testing.assert_allclose(positions(doc, doc["frames"][0]) + doc["offset"], at,
                                   atol=1e-3)
        assert doc["shape"] == ("square" if on_cells else "circle")
    assert doc["cells"]["bounds"] == area
    for (lo, hi), (a, b) in zip(doc["bounds"], area):  # all cells are in view
        assert lo <= a and b <= hi
    drawn = play(rec)["states"][0]["cells"]
    assert drawn["center"][:2] == pytest.approx(np.mean(area, axis=1))
    assert drawn["size"] == pytest.approx(np.diff(area, axis=1)[:, 0])


def test_cells_need_a_2d_view():
    class Cube(am.Model):
        def setup(self):
            self.add_agents(2, x=[0.0, 1.0], y=[0.0, 1.0], z=[0.0, 2.0])

    with pytest.raises(ValueError, match="this view is 3D"):
        animate(Cube({"seed": 1}), steps=1, z="z", cells=lambda m: np.zeros((2, 2)))


def test_chart_lists_numeric_model_reporters():
    rec = animate(Walkers({"seed": 1}), steps=3)
    chart = rec.document["chart"]
    assert chart["names"] == ["mean_x"] and chart["t"] == [1, 2, 3]
    assert chart["values"][0] == pytest.approx([3.5, 4.5, 5.5])
    assert animate(Walkers({"seed": 1}), steps=1, chart=False).document["chart"] is None
    with pytest.raises(KeyError, match="not in the model table"):
        animate(Walkers({"seed": 1}), steps=1, chart=["missing"])


def test_html_embeds_the_player_and_escapes_the_data():
    rec = animate(Walkers({"seed": 1}), steps=1, title="</script><b>x</b>")
    page = rec.html()
    assert page.count("</script>") == 3
    assert "AmberViewer.mount" in page and "var AmberViewer=" in page
    data = re.search(r'type="application/json">(.*?)</script>', page, re.S).group(1)
    assert json.loads(data)["title"] == "</script><b>x</b>"
    assert "<title>&lt;/script&gt;&lt;b&gt;x&lt;/b&gt;</title>" in page
    frame = rec._repr_html_()
    assert frame.startswith("<iframe srcdoc=") and 'height:602px' in frame
    assert html.unescape(re.search(r'srcdoc="(.*?)"', frame, re.S).group(1)) == page
    assert "Recording 2 frames" in repr(rec)


def test_the_player_draws_what_was_recorded():
    rec = animate(Walkers({"seed": 1}), steps=2, color="kind", palette=["#ff0000", "lime", "blue"])
    played = play(rec, ["show", 2])
    assert played["errors"] == [] and len(played["states"]) == 2
    for state, shift in zip(played["states"], (0, 2)):
        at = np.reshape(state["positions"], (6, 3))
        np.testing.assert_allclose(at[:, 0], np.linspace(0.0, 5.0, 6) + shift, atol=2e-4)
        np.testing.assert_allclose(at[:, 1], np.linspace(1.0, 2.0, 6), atol=2e-4)
        colors = np.reshape(state["colors"], (6, 3))
        assert colors[:3].tolist() == [[255, 0, 0], [0, 255, 0], [0, 0, 255]]


def test_hovering_names_agents_outside_the_area_of_the_first_frame():
    class Spreading(am.Model):
        def setup(self):
            self.add_agents(3, x=[0.1, 0.2, 0.3], y=[0.1, 0.2, 0.1], kind=["a", "b", "c"])

        def step(self):
            self.agents.set(x=[-80.5, 0.2, 90.5], y=[70.5, 0.2, -60.5])

    rec = animate(Spreading({"seed": 1}), steps=1, color="kind")
    played = play(rec, ["hover", 0.1, 0.1], ["show", 1], ["hover", -80.5, 70.5],
                  ["hover", 90.5, -60.5], ["hover", 50.0, 50.0])
    assert played["errors"] == []
    tips = [s["tip"] for s in played["states"]]
    assert tips[3] == "agent 0 · kind: a" and tips[4] == "agent 2 · kind: c"
    assert tips[5] is None


def test_the_page_says_when_the_player_cannot_draw():
    rec = animate(Walkers({"seed": 1}), steps=1)
    played = play(rec, webgl=False)
    assert "needs a browser with WebGL 2" in played["text"] and "Loading" not in played["text"]
    played = play(rec)
    assert "WebGL" not in played["text"] and "Loading" not in played["text"]


@pytest.mark.parametrize("text", ["<!--<script>", "<!--", "</SCRIPT >"])
def test_text_from_the_model_cannot_change_the_page(text):
    class Named(am.Model):
        def setup(self):
            self.add_agents(2, x=[0.0, 1.0], y=[0.0, 1.0], kind=[text, "plain"])

    rec = animate(Named({"seed": 1}), steps=1, color="kind", title=text)
    page = rec.html()
    start = page.index('type="application/json">') + len('type="application/json">')
    data = page[start:page.index("</script>", start)]
    assert "<" not in data
    doc = json.loads(data)
    assert doc["title"] == text and text in doc["color"]["labels"]
    assert html.escape(text) in page[:start]


def test_save_writes_one_file(tmp_path):
    rec = animate(Walkers({"seed": 1}), steps=1)
    out = rec.save(tmp_path / "walk.html")
    assert out.read_text(encoding="utf-8") == rec.html()


EXPORT_MODULES = ("matplotlib", "PIL", "imageio", "imageio_ffmpeg")


def test_html_needs_no_further_packages(tmp_path, monkeypatch):
    for module in EXPORT_MODULES:
        monkeypatch.setitem(sys.modules, module, None)  # importing it fails
    rec = animate(Walkers({"seed": 1}), steps=1)
    for name in ("walk.html", "walk.htm", "walk.HTML", "walk.txt", "walk"):
        assert rec.save(tmp_path / name).read_text(encoding="utf-8") == rec.html()


@pytest.mark.parametrize("name, missing, message", [
    ("walk.gif", "matplotlib", r'needs matplotlib\..* pip install "ambr\[viz\]"'),
    ("walk.GIF", "PIL", r'needs pillow\..* pip install "pillow"'),
    ("walk.mp4", "matplotlib", r'needs matplotlib\..* pip install "ambr\[viz\]"'),
    ("walk.mp4", "imageio", r'needs imageio\..* pip install "imageio\[ffmpeg\]"'),
    ("walk.mp4", "imageio_ffmpeg", r'needs imageio-ffmpeg\..* pip install "imageio\[ffmpeg\]"'),
])
def test_export_names_the_missing_package(tmp_path, monkeypatch, name, missing, message):
    rec = animate(Walkers({"seed": 1}), steps=1)
    for module in EXPORT_MODULES:  # whichever of them are installed
        monkeypatch.setitem(sys.modules, module, types.ModuleType(module))
    monkeypatch.setitem(sys.modules, missing, None)
    with pytest.raises(ImportError, match=message):
        rec.save(tmp_path / name)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("options", [
    {}, {"size": "w", "trails": 3, "cues": True, "title": "$1 to $2"},
    {"z": "w", "trails": 3, "cues": True, "theme": "dark"},
    {"edges": chain, "cells": lambda m: np.full((2, 3), np.nan), "bounds": [(0, 7), (0, 4)]},
], ids=lambda o: "-".join(o) or "plain")
def test_a_gif_shows_every_frame(tmp_path, options):
    pytest.importorskip("matplotlib")
    image = pytest.importorskip("PIL.Image")
    rec = animate(Turnover({"seed": 1}), steps=6, color="rgb(255, 0, 255)", height=201, fps=20,
                  **options)
    with image.open(rec.save(tmp_path / "herd.gif")) as gif:
        assert gif.n_frames == rec.frames and gif.size[1] == 200
        assert gif.info["duration"] == 50 and gif.info["loop"] == 0
        for number, f in enumerate(rec.document["frames"]):
            gif.seek(number)
            red, green, blue = np.moveaxis(np.asarray(gif.convert("RGB"), dtype=int), 2, 0)
            assert ((red > 200) & (green < 60) & (blue > 200)).any() == (f["n"] > 0)


def test_exports_draw_the_trails_and_cues_of_the_player():
    pytest.importorskip("matplotlib")
    from ambr.viewer import _images

    def images(model=Turnover, **options):
        rec = animate(model({"seed": 1}), steps=6, color="black", height=200, **options)
        return np.array([*_images(rec.document)], dtype=int)

    def runs(changed):
        """How many runs of neighbours are true."""
        return int(np.diff(changed, prepend=False).sum() + changed[-1]) // 2

    plain, trails, cues = images(), images(trails=2), images(cues=True)
    drawn = (plain != trails).any(axis=3)
    assert np.flatnonzero(drawn.any(axis=(1, 2))).tolist() == [1, 2, 6]
    # Level lines, one for each agent that was there before: agent 3 has none at step 2.
    assert [runs(rows) for rows in drawn[[1, 2, 6]].any(axis=2)] == [3, 2, 2]
    assert drawn[2].any(axis=1).sum() <= 6
    hidden = (images(Hidden) != images(Hidden, trails=9)).any(axis=3)
    assert runs(hidden[4].any(axis=0)) == 1  # nothing from before the step without a position
    green = [((im[:, :, 1] > im[:, :, 0] + 20) & (im[:, :, 1] > im[:, :, 2])
              & (im[:, :, 1] > 70)).any() for im in cues]
    orange = [((im[:, :, 0] > 120) & (im[:, :, 1] < 150) & (im[:, :, 2] < 90)
               & (im[:, :, 0] > im[:, :, 1] + 20)).any() for im in cues]
    assert np.flatnonzero(green).tolist() == [2, 5]
    assert np.flatnonzero(orange).tolist() == [2, 3]


def test_an_mp4_is_written(tmp_path):
    for module in ("matplotlib", "imageio", "imageio_ffmpeg"):
        pytest.importorskip(module)
    rec = animate(Turnover({"seed": 1}), steps=3, height=120, trails=2, cues=True)
    assert rec.save(tmp_path / "herd.mp4").stat().st_size > 0


def test_exports_read_colors_as_the_player_does():
    pytest.importorskip("matplotlib")
    from ambr.viewer import _rgb

    for color, shown in COLORS.items():
        assert np.multiply(_rgb(color), 255) == pytest.approx(shown, abs=0.5)


def test_options_are_checked():
    with pytest.raises(ValueError, match="theme must be"):
        animate(Walkers({"seed": 1}), steps=1, theme="blue")
    assert animate(Walkers({"seed": 1}), steps=1, theme="dark").document["theme"] == "dark"
    with pytest.raises(ValueError, match="shape must be"):
        animate(Walkers({"seed": 1}), steps=1, shape="star")
    with pytest.raises(ValueError, match="bounds needs 2"):
        animate(Walkers({"seed": 1}), steps=1, bounds=[(0, 1)])
    with pytest.raises(ValueError, match="returned 2 values"):
        animate(Walkers({"seed": 1}), steps=1, color=lambda df: [1, 2])


def test_explicit_bounds_clip_positions():
    doc = animate(Walkers({"seed": 1}), steps=1, bounds=[(0, 2), (0, 2)]).document
    assert doc["bounds"] == [[0.0, 2.0], [0.0, 2.0]]
    assert positions(doc, doc["frames"][0])[:, 0].max() == pytest.approx(2.0)


def test_observer_is_removed_after_a_failed_run():
    class Broken(Walkers):
        def step(self):
            raise ZeroDivisionError("step failed")

    model = Broken({"seed": 1})
    with pytest.raises(ZeroDivisionError):
        animate(model, steps=1)
    assert model._step_observers == []


def test_an_approved_gpu_loop_cannot_be_viewed(monkeypatch):
    model = Walkers({"seed": 1})
    monkeypatch.setattr(model, "_fast_path_is_eligible", lambda *a: True)
    with pytest.raises(RuntimeError, match="optimised GPU loop"):
        animate(model, steps=1)
    assert model._step_observers == []


def test_animate_loads_lazily_and_ships_its_player():
    code = ("import sys, ambr; assert 'ambr.viewer' not in sys.modules; "
            "assert ambr.animate.__module__ == 'ambr.viewer'; "
            "assert 'animate' in dir(ambr) and 'Recording' in dir(ambr)")
    subprocess.run([sys.executable, "-c", code], check=True)
    player = resources.files("ambr").joinpath("_viewer/player.js")
    assert player.is_file()
    text = player.read_text(encoding="utf-8")
    assert text.startswith("var AmberViewer=") and "</script" not in text


def test_docs_example_records_the_forest_fire():
    example = Path(__file__).resolve().parents[1] / "docs" / "viewer_example.py"
    recording = runpy.run_path(str(example))["recording"]
    doc = recording.document
    assert recording.frames == 81 and doc["grid"] == [60, 60]
    assert doc["color"]["labels"] == ["tree", "burning", "burned"]
    assert set(doc["chart"]["names"]) == {"burning", "burned"}


def _trail_segments(state):
    return np.reshape(state["trails"]["positions"], (-1, 2, 3))


def _segment_lengths(segments):
    return np.linalg.norm(segments[:, 0, :2] - segments[:, 1, :2], axis=1)


class LongMove(am.Model):
    """One agent that crosses most of a bounded view in a single step."""

    def setup(self):
        self.add_agents(1, x=[1.0], y=[1.0])

    def step(self):
        self.agents.set(x=[8.0])


class WrapMove(am.Model):
    """One agent that steps across the edge of a periodic grid."""

    def setup(self):
        self.grid = am.GridEnvironment(self, 10, torus=True)
        self.add_agents(1, x=[9.0], y=[4.0])

    def step(self):
        self.agents.set(x=[0.0])


def test_a_long_move_stays_one_trail_when_the_view_does_not_wrap():
    rec = animate(LongMove({"seed": 1}), steps=1, trails=1, bounds=[(0, 10), (0, 10)])
    assert "periodic" not in rec.document
    played = play(rec, ["show", 1])
    assert played["errors"] == []
    segments = _trail_segments(played["states"][1])
    assert len(segments) == 1
    assert _segment_lengths(segments)[0] == pytest.approx(7.0, abs=1e-3)


def test_a_periodic_trail_splits_at_the_configured_edge():
    rec = animate(WrapMove({"seed": 1}), steps=1, trails=1)
    assert rec.document["periodic"] == [True, True]
    plain = animate(WrapMove({"seed": 1}), steps=1, trails=1, periodic=False)
    assert "periodic" not in plain.document
    straight = play(plain, ["show", 1])["states"][1]
    assert len(_trail_segments(straight)) == 1
    assert _segment_lengths(_trail_segments(straight))[0] == pytest.approx(9.0, abs=1e-3)
    played = play(rec, ["show", 1])
    assert played["errors"] == []
    segments = _trail_segments(played["states"][1])
    assert len(segments) == 2
    assert (_segment_lengths(segments) < 2).all()
    xs = np.sort(segments[:, :, 0].ravel())
    assert xs[0] == pytest.approx(0.0, abs=1e-3) and xs[-1] == pytest.approx(10.0, abs=1e-3)


class SeamMove(am.Model):
    """One agent whose step crosses two seams of a 7 by 5 torus."""

    def setup(self):
        self.grid = am.GridEnvironment(self, (7, 5), torus=True)
        self.add_agents(1, x=[6.0], y=[3.0])

    def step(self):
        self.agents.set(x=[0.0], y=[0.0])


def _drawn_segments(segments):
    return [np.round(segment[:, :2], 4).tolist() for segment in segments]


def test_a_trail_splits_at_each_seam_in_crossing_order():
    from ambr.viewer import _trail_ends

    rec = animate(SeamMove({"seed": 1}), steps=1, trails=1)
    assert rec.document["periodic"] == [True, True]
    assert rec.document["bounds"] == [[0.0, 7.0], [0.0, 5.0]]
    pieces = _trail_ends([6.5, 3.5], [0.5, 0.5], rec.document["bounds"], [True, True])
    assert [np.round(point, 4).tolist() for piece in pieces for point in piece] == [
        [6.5, 3.5], [7.0, 4.5], [0.0, 4.5], [0.25, 5.0], [0.25, 0.0], [0.5, 0.5]]
    played = play(rec, ["show", 1])
    assert played["errors"] == []
    # The player joins the newer position back to the older one.
    assert _drawn_segments(_trail_segments(played["states"][1])) == [
        [[0.5, 0.5], [0.25, 0.0]],
        [[0.25, 5.0], [0.0, 4.5]],
        [[7.0, 4.5], [6.5, 3.5]],
    ]


def test_a_trail_through_a_periodic_corner_wraps_both_axes_together():
    from ambr.viewer import _trail_ends

    class Corner(am.Model):
        def setup(self):
            self.add_agents(1, x=[6.0], y=[4.0])

        def step(self):
            self.agents.set(x=[0.0], y=[0.0])

    rec = animate(Corner({"seed": 1}), steps=1, trails=1, periodic=True,
                  bounds=[(0, 7), (0, 5)], grid=False)
    pieces = _trail_ends([6.0, 4.0], [0.0, 0.0], rec.document["bounds"], [True, True])
    assert len(pieces) == 1
    np.testing.assert_allclose(pieces[0][0], [6.0, 4.0])
    np.testing.assert_allclose(pieces[0][1], [7.0, 5.0])
    played = play(rec, ["show", 1])
    assert played["errors"] == []
    assert _drawn_segments(_trail_segments(played["states"][1])) == [[[7.0, 5.0], [6.0, 4.0]]]


def test_a_3d_trail_splits_once_for_each_wrapped_axis():
    from ambr.viewer import _trail_ends

    bounds = [[0.0, 7.0], [0.0, 5.0], [0.0, 4.0]]
    pieces = _trail_ends([6.5, 4.0, 3.2], [0.5, 0.4, 0.2], bounds, [True, True, True])
    assert len(pieces) == 4
    assert [np.round(piece[1], 4).tolist() for piece in pieces] == [
        [7.0, 4.7, 3.7],
        [0.2143, 5.0, 3.9143],
        [0.3, 0.12, 4.0],
        [0.5, 0.4, 0.2],
    ]

    class Volume(am.Model):
        def setup(self):
            self.space = am.SpaceEnvironment(
                self, [(0.0, 7.0), (0.0, 5.0), (0.0, 4.0)], torus=True)
            self.add_agents(1, x=[6.5], y=[4.0], z=[3.2])

        def step(self):
            self.agents.set(x=[0.5], y=[0.4], z=[0.2])

    rec = animate(Volume({"seed": 1}), steps=1, trails=1, z="z",
                  bounds=[(0, 7), (0, 5), (0, 4)])
    assert rec.document["dims"] == 3 and rec.document["periodic"] == [True, True, True]
    played = play(rec, ["show", 1])
    assert played["errors"] == []
    segments = _trail_segments(played["states"][1])
    assert len(segments) == 4


def test_wolf_sheep_trails_split_at_the_wrapped_grid():
    example = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "wolf_sheep.py"))
    model = example["WolfSheepModel"]({"seed": 1, "show_progress": False})
    rec = animate(
        model, steps=24, size=0.35, trails=10, cues=True, periodic=True,
        color=lambda table: np.isin(table["id"].to_numpy(), example["wolf_ids"](model)),
        palette={False: "#3b6fb6", True: "#d9822b"},
        grid=(model.p.size, model.p.size),
        title="Wolf-sheep predation",
    )
    assert rec.document["periodic"] == [True, True]
    played = play(rec, ["show", 14])
    assert played["errors"] == []
    state = played["states"][1]
    assert state["status"] == "151 agents · 5 new · 7 gone"
    segments = _trail_segments(state)
    # A one-cell step is at most a diagonal; a wrap drawn straight across is about 39.
    assert (_segment_lengths(segments) < 2.5).all()
    assert state["cueMinPx"] >= 9 and state["cueOpacity"] >= 0.9
    assert len(state["cues"]["entered"]) == 5 * 3


def test_small_birth_rings_stay_visible_in_the_export():
    pytest.importorskip("matplotlib")
    from ambr.viewer import _images

    example = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "wolf_sheep.py"))
    model = example["WolfSheepModel"]({"seed": 1, "show_progress": False})
    rec = animate(
        model, steps=14, size=0.35, cues=True, height=200,
        color=lambda table: np.isin(table["id"].to_numpy(), example["wolf_ids"](model)),
        palette={False: "#3b6fb6", True: "#d9822b"},
        grid=(model.p.size, model.p.size),
    )
    frame = np.asarray(list(_images(rec.document))[14], dtype=int)
    green = (frame[:, :, 1] > frame[:, :, 0] + 20) & (frame[:, :, 1] > frame[:, :, 2]) & (frame[:, :, 1] > 70)
    assert int(green.sum()) >= 20


def test_a_narrow_export_keeps_the_title_and_the_status_apart():
    pytest.importorskip("matplotlib")
    from ambr.viewer import _images

    rec = animate(Turnover({"seed": 1}), steps=2, height=300, cues=True,
                  title="Population turnover and recovery")
    frame = np.asarray(list(_images(rec.document))[2], dtype=int)
    assert frame.shape[0] == 300 and frame.shape[1] == 400
    # buffer_rgba stores the top of the frame in row 0, so the captions are in the first rows.
    ink = frame.min(axis=2) < 80
    header = ink[:48]
    title_rows = np.flatnonzero(header[:, :40].any(axis=1))
    status_rows = np.flatnonzero(header[:, -40:].any(axis=1))
    assert title_rows.size and status_rows.size
    # The long title and the status do not fit on one line, so the status sits below the title.
    assert title_rows.max() < status_rows.min()
