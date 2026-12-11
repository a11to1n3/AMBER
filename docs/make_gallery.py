#!/usr/bin/env python3
"""Render the pictures of the example gallery and of the README.

Every picture is made by running the model of an example in ``examples/``.
The script imports the example, records the state of its model after every
step, and draws the recorded states with matplotlib::

    python docs/make_gallery.py                  # all pictures
    python docs/make_gallery.py forest_fire      # only the ones named
    python docs/make_gallery.py --small --out /tmp/pictures   # short runs

The pictures are written to ``docs/examples/images/``. ``PICTURES`` lists
them; ``docs/examples/index.rst`` shows each one with the caption given here.

The script needs matplotlib (``pip install "ambr[viz]"``), which installs
Pillow.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import importlib.util
import io
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
IMAGES = ROOT / "docs" / "examples" / "images"


# -- Colours -----------------------------------------------------------------
# The colours that mark states were checked for separation under the common
# forms of colour blindness: blue, orange and aqua, and green beside yellow.
# Green beside orange or red fails that check, so fire is yellow.

SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
AXIS = "#c2c2c2"
GRID = "#e9e9e9"
EMPTY = "#efefef"
GREY = "#b5b5b5"
CHARCOAL = "#3d3d3d"
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
GREEN = "#008a17"
YELLOW = "#f2a600"
# Grown grass, behind the animals of the wolf-sheep picture: a light green
# that differs from EMPTY and from the animals' colours in lightness.
GRASS = "#a6d6ae"
# Sugar per cell, from none to the most: one hue from light to dark.
SUGAR = ("#efefef", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced")

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "axes.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "grid.color": GRID,
    "grid.linewidth": 1.0,
    "lines.linewidth": 2.0,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
}


# -- Model runs ---------------------------------------------------------------
# One entry per model: the parameters of the run in the pictures, and those
# of a short run that ``--small`` uses to try the script out.

RUNS = {
    "forest_fire": {
        "full": {"size": 64, "tree_density": 0.62, "steps": 200, "seed": 2},
        "small": {"size": 16, "tree_density": 0.62, "steps": 30, "seed": 2},
    },
    "segregation": {
        "full": {"grid_size": 32, "n": 820, "want_similar": 0.5, "steps": 16, "seed": 1},
        "small": {"grid_size": 10, "n": 70, "want_similar": 0.5, "steps": 3, "seed": 1},
    },
    "flocking": {
        "full": {"population": 200, "size": 80, "steps": 105, "seed": 1},
        "small": {"population": 30, "size": 40, "steps": 10, "seed": 1},
    },
    "virus_spread": {
        "full": {
            "n": 300, "steps": 120, "seed": 1, "world_size": 100,
            "infection_radius": 6.0, "transmission_rate": 0.2,
            "recovery_time": 14, "movement_speed": 2.0, "initial_infected": 5,
        },
        "small": {
            "n": 40, "steps": 10, "seed": 2, "world_size": 40,
            "infection_radius": 5.0, "transmission_rate": 0.15,
            "recovery_time": 5, "movement_speed": 2.0, "initial_infected": 3,
        },
    },
    "button_network": {
        "full": {"n": 300, "steps": 400, "seed": 0},
        "small": {"n": 40, "steps": 60, "seed": 0},
    },
    "game_of_life": {
        "full": {"width": 64, "height": 64, "density": 0.3, "steps": 90, "seed": 3},
        "small": {"width": 16, "height": 16, "density": 0.3, "steps": 8, "seed": 3},
    },
    "wolf_sheep": {
        "full": {
            "size": 40, "sheep": 120, "wolves": 25, "grass_regrowth": 20,
            "steps": 300, "seed": 1,
        },
        "small": {
            "size": 12, "sheep": 30, "wolves": 6, "grass_regrowth": 8,
            "steps": 12, "seed": 1,
        },
    },
    "sugarscape": {
        "full": {"size": 50, "n": 400, "steps": 100, "seed": 1},
        "small": {"size": 20, "n": 40, "steps": 8, "seed": 1},
    },
    "virus_on_network": {
        "full": {
            "n": 200, "avg_degree": 4.0, "initial_infected": 3, "spread_chance": 0.15,
            "check_frequency": 0.4, "recovery_chance": 0.3, "gain_resistance": 0.4,
            "steps": 100, "seed": 1,
        },
        "small": {
            "n": 30, "avg_degree": 3.0, "initial_infected": 2, "spread_chance": 0.3,
            "check_frequency": 0.4, "recovery_chance": 0.3, "gain_resistance": 0.4,
            "steps": 8, "seed": 1,
        },
    },
}


def _parameters(model: str, small: bool) -> dict:
    return {**RUNS[model]["small" if small else "full"], "show_progress": False}


def _example(name: str):
    """Import ``examples/<name>.py`` as a module."""
    module_name = f"amber_example_{name}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@functools.lru_cache(maxsize=None)
def run_wealth() -> Tuple[np.ndarray, np.ndarray]:
    """The share of the richest tenth at every step, and each agent's coins."""
    cells = json.loads((EXAMPLES / "quickstart.ipynb").read_text(encoding="utf-8"))["cells"]
    code = next("".join(cell["source"]) for cell in cells if cell.get("id") == "example")
    namespace = {"__name__": "quickstart"}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(code, "quickstart.ipynb", "exec"), namespace)
    results = namespace["results"]
    return results.model["richest_share"].to_numpy(), results.agents["wealth"].to_numpy()


@functools.lru_cache(maxsize=None)
def run_forest_fire(small: bool) -> List[np.ndarray]:
    """One grid per step: -1 no tree, 0 tree, 1 burning, 2 burned."""
    example = _example("forest_fire_simulation")
    parameters = _parameters("forest_fire", small)
    size = parameters["size"]
    states: List[np.ndarray] = []

    class Recorded(example.ForestFireModel):
        def record(self):
            grid = np.full((size, size), -1, dtype=np.int8)
            grid[self.agents.numpy("y"), self.agents.numpy("x")] = self.agents.numpy("condition")
            states.append(grid)

        def setup(self):
            super().setup()
            self.record()

        def update(self):
            super().update()
            self.record()

    Recorded(parameters).run()
    burning = [step for step, grid in enumerate(states) if (grid == 1).any()]
    return states[: burning[-1] + 2] if burning else states[:1]


@functools.lru_cache(maxsize=None)
def run_segregation(small: bool) -> List[np.ndarray]:
    """One grid per step: -1 empty, 0 and 1 the two groups."""
    example = _example("schelling_vectorized")
    parameters = _parameters("segregation", small)
    side = parameters["grid_size"]
    states: List[np.ndarray] = []

    class Recorded(example.SchellingModel):
        def record(self):
            x, y, group = self.agents.numpy("x", "y", "group")
            grid = np.full((side, side), -1, dtype=np.int8)
            grid[y, x] = group
            states.append(grid)

        def setup(self):
            super().setup()
            self.record()

        def update(self):
            super().update()
            self.record()

    Recorded(parameters).run()
    return states


@functools.lru_cache(maxsize=None)
def run_flocking(small: bool) -> Tuple[float, List[np.ndarray]]:
    """The width of the world, and per step one row ``x, y, vx, vy`` per boid."""
    example = _example("flocking_simulation")
    parameters = _parameters("flocking", small)
    states: List[np.ndarray] = []

    class Recorded(example.BoidsModel):
        def record(self):
            states.append(
                np.column_stack([self.agents.numpy(c) for c in ("x", "y", "vx", "vy")])
            )

        def setup(self):
            super().setup()
            self.record()

        def update(self):
            super().update()
            self.record()

    Recorded(parameters).run()
    return float(parameters["size"]), states


@functools.lru_cache(maxsize=None)
def run_virus_spread(small: bool):
    """Per step the positions and the states ``S``, ``I``, ``R``; and the counts."""
    example = _example("virus_spread_simulation")
    states: List[Tuple[np.ndarray, np.ndarray]] = []

    def record(model):
        states.append((np.array(model.agent_positions), np.array(model.agent_statuses)))

    model = example.VirusSpreadModel(
        {**_parameters("virus_spread", small), "fps": 0}, update_callback=record
    )
    model.run()
    counts = np.array(
        [model.susceptible_history, model.infected_history, model.recovered_history]
    )
    return float(model.p["world_size"]), states, counts[:, : len(states)]


@functools.lru_cache(maxsize=None)
def run_button_network(small: bool):
    """The share of buttons in the largest cluster per thread, and the graph."""
    example = _example("button_network_simulation")
    model = example.ButtonModel(_parameters("button_network", small))
    results = model.run()
    return results.model["giant_frac"].to_numpy(), model.graph


@functools.lru_cache(maxsize=None)
def run_game_of_life(small: bool) -> List[np.ndarray]:
    """One grid per step: True where a cell is alive."""
    example = _example("game_of_life")
    states: List[np.ndarray] = []

    class Recorded(example.LifeModel):
        def setup(self):
            super().setup()
            states.append(self.grid().copy())

        def update(self):
            states.append(self.grid().copy())

    Recorded(_parameters("game_of_life", small)).run()
    return states


@functools.lru_cache(maxsize=None)
def run_wolf_sheep(small: bool):
    """Per step the grown grass and the cells of the sheep and of the wolves; and the counts."""
    example = _example("wolf_sheep")
    states: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    class Recorded(example.WolfSheepModel):
        def record(self):
            cells = [
                np.column_stack(self.agents.of_type(kind).numpy("x", "y"))
                for kind in (example.Sheep, example.Wolf)
            ]
            states.append((self.regrow == 0, *cells))

        def setup(self):
            super().setup()
            self.record()

        def update(self):
            super().update()
            self.record()

    Recorded(_parameters("wolf_sheep", small)).run()
    counts = np.array([[len(sheep), len(wolves)] for _, sheep, wolves in states]).T
    return states, counts


@functools.lru_cache(maxsize=None)
def run_sugarscape(small: bool):
    """Per step the sugar of every cell and the cells of the living agents."""
    example = _example("sugarscape")
    states: List[Tuple[np.ndarray, np.ndarray]] = []

    class Recorded(example.SugarscapeModel):
        def record(self):
            states.append(
                (self.sugar.copy(), np.column_stack(self.living().numpy("x", "y")))
            )

        def setup(self):
            super().setup()
            self.record()

        def update(self):
            super().update()
            self.record()

    Recorded(_parameters("sugarscape", small)).run()
    return states


@functools.lru_cache(maxsize=None)
def run_virus_on_network(small: bool):
    """The network, the state of every node per step, and the three counts."""
    example = _example("virus_on_network")
    states: List[np.ndarray] = []

    class Recorded(example.VirusOnNetworkModel):
        def setup(self):
            super().setup()
            states.append(self.agents.numpy("state").copy())

        def update(self):
            super().update()
            states.append(self.agents.numpy("state").copy())

    model = Recorded(_parameters("virus_on_network", small))
    model.run()
    codes = (example.SUSCEPTIBLE, example.INFECTED, example.RESISTANT)
    counts = np.array([[(state == code).sum() for state in states] for code in codes])
    return model.network.graph, states, counts


# -- Drawing ------------------------------------------------------------------

def _figure(width: int, height: int, dpi: int = 100):
    """A figure of ``width`` by ``height`` pixels, drawn without a window."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    return figure, FigureCanvasAgg(figure)


def _square(figure, left: int, bottom: int, side: int):
    """Axes ``side`` pixels wide and high, placed by the pixel.

    A grid of cells then maps every cell to a whole number of pixels.
    """
    width, height = figure.get_size_inches() * figure.dpi
    return figure.add_axes([left / width, bottom / height, side / width, side / height])


def _pixels(canvas) -> np.ndarray:
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3].copy()


def _colours(names: Sequence[str]) -> np.ndarray:
    from matplotlib.colors import to_rgb

    return np.array([to_rgb(name) for name in names])


def _titles(ax, title: str):
    """Put ``title`` at the left; return the text at the right, for the step."""
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK, pad=7)
    return ax.set_title("", loc="right", fontsize=9, color=INK_2, pad=7)


def _key(ax, entries: Sequence[Tuple[str, str]]) -> None:
    """A row of colour patches with their names below ``ax``."""
    from matplotlib.patches import Patch

    ax.legend(
        handles=[Patch(facecolor=colour, edgecolor="none", label=name) for name, colour in entries],
        loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=len(entries),
        frameon=False, fontsize=9, labelcolor=INK_2, handlelength=0.8,
        handleheight=0.8, handletextpad=0.4, columnspacing=1.3, borderaxespad=0.3,
    )


def _no_axes(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _chart_axes(ax) -> None:
    ax.grid(True, axis="y")
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)


def forest_fire_panel(ax, states) -> Callable[[int], None]:
    colours = (_colours([EMPTY, GREEN, YELLOW, CHARCOAL]) * 255).astype(np.uint8)
    image = ax.imshow(colours[states[0] + 1], interpolation="nearest", origin="lower")
    _no_axes(ax)
    step = _titles(ax, "Forest fire")
    _key(ax, [("tree", GREEN), ("burning", YELLOW), ("burned", CHARCOAL)])

    def update(i: int) -> None:
        image.set_data(colours[states[i] + 1])
        step.set_text(f"step {i}")

    return update


def segregation_panel(ax, states) -> Callable[[int], None]:
    side = states[0].shape[0]
    colours = _colours([EMPTY, BLUE, ORANGE])
    ax.set_xlim(-0.5, side - 0.5)
    ax.set_ylim(-0.5, side - 0.5)
    ax.set_aspect("equal")
    _no_axes(ax)
    step = _titles(ax, "Segregation")
    _key(ax, [("group A", BLUE), ("group B", ORANGE)])
    # Square markers a little smaller than a cell, so the surface shows between.
    ax.apply_aspect()
    figure = ax.get_figure()
    cell = ax.get_window_extent().width / side
    points = max(cell - 1.5, 1.0) * 72.0 / figure.dpi
    ys, xs = np.mgrid[0:side, 0:side]
    marks = ax.scatter(
        xs.ravel(), ys.ravel(), s=points ** 2, marker="s", linewidths=0,
        c=colours[states[0].ravel() + 1],
    )

    def update(i: int) -> None:
        marks.set_facecolors(colours[states[i].ravel() + 1])
        step.set_text(f"step {i}")

    return update


def flocking_panel(ax, width: float, states) -> Callable[[int], None]:
    def unit(state):
        speed = np.maximum(np.hypot(state[:, 2], state[:, 3]), 1e-12)
        return state[:, 2] / speed, state[:, 3] / speed

    ax.set_xlim(0, width)
    ax.set_ylim(0, width)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
    step = _titles(ax, "Flocking")
    u, v = unit(states[0])
    arrows = ax.quiver(
        states[0][:, 0], states[0][:, 1], u, v, angles="xy", scale_units="xy",
        scale=1.0 / (0.035 * width), pivot="mid", color=BLUE, width=0.007,
        headwidth=4.5, headlength=5.0, headaxislength=4.5,
    )

    def update(i: int) -> None:
        arrows.set_offsets(states[i][:, :2])
        arrows.set_UVC(*unit(states[i]))
        step.set_text(f"step {i}")

    return update


VIRUS_STATES = (("susceptible", "S", BLUE), ("infected", "I", ORANGE), ("recovered", "R", AQUA))


def virus_spread_panels(ax_world, ax_counts, width, states, counts) -> Callable[[int], None]:
    colour_of = {code: colour for _, code, colour in VIRUS_STATES}

    def colours(i):
        return [colour_of[code] for code in states[i][1]]

    ax_world.set_xlim(0, width)
    ax_world.set_ylim(0, width)
    ax_world.set_aspect("equal")
    ax_world.set_xticks([])
    ax_world.set_yticks([])
    for spine in ax_world.spines.values():
        spine.set_visible(True)
    step = _titles(ax_world, "Virus spread")
    _key(ax_world, [(name, colour) for name, _, colour in VIRUS_STATES])
    people = ax_world.scatter(
        states[0][0][:, 0], states[0][0][:, 1], s=26, c=colours(0),
        edgecolors=SURFACE, linewidths=0.8,
    )

    _chart_axes(ax_counts)
    ax_counts.set_title("People in each state", loc="left", fontsize=10, color=INK, pad=7)
    ax_counts.set_xlim(0, len(states) - 1)
    ax_counts.set_ylim(0, counts.sum(axis=0).max() * 1.02)
    ax_counts.set_xlabel("step")
    lines = [ax_counts.plot([], [], color=colour)[0] for _, _, colour in VIRUS_STATES]

    def update(i: int) -> None:
        people.set_offsets(states[i][0])
        people.set_facecolors(colours(i))
        for line, row in zip(lines, counts):
            line.set_data(np.arange(i + 1), row[: i + 1])
        step.set_text(f"step {i}")

    return update


def game_of_life_panel(ax, states) -> Callable[[int], None]:
    colours = (_colours([EMPTY, BLUE]) * 255).astype(np.uint8)
    image = ax.imshow(
        colours[states[0].astype(np.int8)], interpolation="nearest", origin="lower"
    )
    _no_axes(ax)
    step = _titles(ax, "Game of Life")
    _key(ax, [("live cell", BLUE)])

    def update(i: int) -> None:
        image.set_data(colours[states[i].astype(np.int8)])
        step.set_text(f"step {i}")

    return update


def _count_chart(ax, title: str, steps: int, top: float) -> None:
    """Axes for the counts of a model at steps 0 to ``steps``."""
    _chart_axes(ax)
    ax.set_title(title, loc="left", fontsize=10, color=INK, pad=7)
    ax.set_xlim(0, steps)
    ax.set_ylim(0, top * 1.04)
    ax.set_xlabel("step")


def _dots(ax, cells, colour: str, size: float = 20):
    """One dot per row of ``cells``, with a ring in the colour of the surface."""
    return ax.scatter(
        cells[:, 0], cells[:, 1], s=size, c=colour, edgecolors=SURFACE, linewidths=0.6
    )


def wolf_sheep_panels(ax_world, ax_counts, states, counts) -> Callable[[int], None]:
    ground = (_colours([EMPTY, GRASS]) * 255).astype(np.uint8)
    image = ax_world.imshow(
        ground[states[0][0].astype(np.int8)], interpolation="nearest", origin="lower"
    )
    _no_axes(ax_world)
    step = _titles(ax_world, "Wolf-sheep predation")
    _key(ax_world, [("sheep", BLUE), ("wolf", ORANGE), ("grass", GRASS)])
    sheep = _dots(ax_world, states[0][1], BLUE)
    wolves = _dots(ax_world, states[0][2], ORANGE)

    _count_chart(ax_counts, "Sheep and wolves", len(states) - 1, counts.max())
    lines = [ax_counts.plot([], [], color=colour)[0] for colour in (BLUE, ORANGE)]

    def update(i: int) -> None:
        grass, sheep_cells, wolf_cells = states[i]
        image.set_data(ground[grass.astype(np.int8)])
        sheep.set_offsets(sheep_cells)
        wolves.set_offsets(wolf_cells)
        for line, row in zip(lines, counts):
            line.set_data(np.arange(i + 1), row[: i + 1])
        step.set_text(f"step {i}")

    return update


def sugarscape_panels(ax_world, ax_counts, states) -> Callable[[int], None]:
    levels = (_colours(SUGAR) * 255).astype(np.uint8)
    image = ax_world.imshow(
        levels[np.minimum(states[0][0], len(SUGAR) - 1)], interpolation="nearest",
        origin="lower",
    )
    _no_axes(ax_world)
    step = _titles(ax_world, "Sugarscape")
    _key(ax_world, [("agent", ORANGE), ("no sugar", SUGAR[0]), ("most sugar", SUGAR[-1])])
    agents = _dots(ax_world, states[0][1], ORANGE, size=14)

    alive = np.array([len(cells) for _, cells in states])
    _count_chart(ax_counts, "Agents alive", len(states) - 1, alive.max())
    line = ax_counts.plot([], [], color=ORANGE)[0]

    def update(i: int) -> None:
        sugar, cells = states[i]
        image.set_data(levels[np.minimum(sugar, len(SUGAR) - 1)])
        agents.set_offsets(cells)
        line.set_data(np.arange(i + 1), alive[: i + 1])
        step.set_text(f"step {i}")

    return update


NETWORK_STATES = (("susceptible", BLUE), ("infected", ORANGE), ("resistant", AQUA))


def _network_layout(graph) -> dict:
    """A place for every node: the largest cluster in the middle, the rest around it."""
    import networkx as nx

    clusters = sorted(nx.connected_components(graph), key=len, reverse=True)
    layout = nx.spring_layout(graph.subgraph(clusters[0]), seed=4, k=0.3, iterations=300)
    others = [node for cluster in clusters[1:] for node in sorted(cluster)]
    reach = 1.08 * max(float(np.linalg.norm(list(layout.values()), axis=1).max()), 1e-9)
    for place, node in enumerate(others):
        angle = 2.0 * np.pi * place / max(len(others), 1)
        layout[node] = np.array([reach * np.cos(angle), reach * np.sin(angle)])
    return layout


def virus_on_network_panels(ax_world, ax_counts, graph, states, counts) -> Callable[[int], None]:
    from matplotlib.collections import LineCollection

    colours = _colours([colour for _, colour in NETWORK_STATES])
    layout = _network_layout(graph)
    places = np.array([layout[node] for node in range(graph.number_of_nodes())])
    _no_axes(ax_world)
    ax_world.set_aspect("equal")
    reach = 1.06 * float(np.abs(places).max())
    ax_world.set_xlim(-reach, reach)
    ax_world.set_ylim(-reach, reach)
    step = _titles(ax_world, "Virus on a network")
    _key(ax_world, NETWORK_STATES)
    ax_world.add_collection(
        LineCollection([(places[a], places[b]) for a, b in graph.edges], colors=AXIS, linewidths=0.7)
    )
    nodes = ax_world.scatter(
        places[:, 0], places[:, 1], s=24, c=colours[states[0]], edgecolors=SURFACE,
        linewidths=0.7, zorder=3,
    )

    _count_chart(ax_counts, "Nodes in each state", len(states) - 1, counts.sum(axis=0).max())
    lines = [ax_counts.plot([], [], color=colour)[0] for _, colour in NETWORK_STATES]

    def update(i: int) -> None:
        nodes.set_facecolors(colours[states[i]])
        for line, row in zip(lines, counts):
            line.set_data(np.arange(i + 1), row[: i + 1])
        step.set_text(f"step {i}")

    return update


# -- GIF files ----------------------------------------------------------------

def _palette(frames: Sequence[np.ndarray], keep: Sequence[str], size: int) -> np.ndarray:
    """At most ``size`` colours for ``frames``; those in ``keep`` are exact."""
    from PIL import Image

    exact = (_colours(list(keep)) * 255).round().astype(np.uint8)
    sample = list(frames[:: max(1, len(frames) // 8)]) + [frames[-1]]
    mosaic = Image.fromarray(np.concatenate(sample, axis=1))
    cut = mosaic.quantize(colors=size - len(exact), method=0, dither=0)
    rest = np.array(cut.getpalette(), dtype=np.uint8).reshape(-1, 3)[: size - len(exact)]
    colours: List[Tuple[int, int, int]] = []
    for colour in list(map(tuple, exact)) + list(map(tuple, rest)):
        if colour not in colours:
            colours.append(colour)
    return np.array(colours, dtype=np.uint8)


def _indices(frame: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """For every pixel of ``frame``, the index of the nearest palette colour."""
    flat = frame.reshape(-1, 3).astype(np.uint32)
    codes = (flat[:, 0] << 16) | (flat[:, 1] << 8) | flat[:, 2]
    unique, inverse = np.unique(codes, return_inverse=True)
    rgb = np.stack([unique >> 16, (unique >> 8) & 255, unique & 255], axis=1).astype(np.int64)
    distance = ((rgb[:, None, :] - palette[None, :, :].astype(np.int64)) ** 2).sum(axis=2)
    return distance.argmin(axis=1)[inverse].reshape(frame.shape[:2]).astype(np.uint8)


def write_gif(
    path: Path,
    frames: Sequence[np.ndarray],
    durations: Sequence[int],
    keep: Sequence[str],
    colours: int = 31,
) -> None:
    """Write RGB ``frames`` as a looping GIF, each shown for its duration in ms.

    All frames share one table of ``colours`` colours and one more entry for
    "transparent". A pixel that keeps its colour from one frame to the next is
    stored as transparent, which keeps files of mostly still pictures small.
    """
    from PIL import Image

    palette = _palette(frames, keep, colours)
    transparent = len(palette)
    table = np.zeros((colours + 1, 3), dtype=np.uint8)
    table[: len(palette)] = palette
    indexed = [_indices(frame, palette) for frame in frames]
    stored = [indexed[0]]
    for before, after in zip(indexed, indexed[1:]):
        stored.append(np.where(after == before, transparent, after).astype(np.uint8))
    height, width = stored[0].shape
    images = []
    for array in stored:
        image = Image.frombytes("P", (width, height), array.tobytes())
        image.putpalette(table.tobytes())
        images.append(image)
    images[0].save(
        path, save_all=True, append_images=images[1:], duration=list(durations),
        loop=0, transparency=transparent, disposal=1, optimize=False,
    )


def _animate(
    path: Path, canvas, update, shown: Sequence[int], keep, frame=100, hold=2500, colours=31
) -> None:
    """Draw the figure once per entry of ``shown`` and write the frames."""
    frames = []
    for index in shown:
        update(index)
        frames.append(_pixels(canvas))
    write_gif(path, frames, [frame] * (len(frames) - 1) + [hold], keep, colours)


def _spread(states: int, frames: int) -> List[int]:
    """``frames`` state indices from the first state to the last, evenly."""
    if frames < 2 or states < 2:
        return [0] * max(frames, 1)
    return [round(i * (states - 1) / (frames - 1)) for i in range(frames)]


# -- The pictures -------------------------------------------------------------

def render_wealth(path: Path, small: bool) -> None:
    share, wealth = run_wealth()
    figure, canvas = _figure(1200, 460, dpi=160)
    left, right = figure.subplots(1, 2)
    figure.subplots_adjust(left=0.07, right=0.975, top=0.87, bottom=0.17, wspace=0.22)

    _chart_axes(left)
    steps = np.arange(1, len(share) + 1)
    left.plot(steps, share * 100, color=BLUE)
    left.plot(
        steps[-1], share[-1] * 100, "o", color=BLUE, markersize=8,
        markeredgecolor=SURFACE, markeredgewidth=2, clip_on=False,
    )
    left.annotate(
        f"{share[-1]:.0%}", (steps[-1], share[-1] * 100), xytext=(-6, 9),
        textcoords="offset points", ha="right", color=INK, fontsize=10,
    )
    left.set_xlim(0, len(share))
    left.set_ylim(0, max(40.0, float(share.max()) * 115))
    left.yaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    left.set_xlabel("step")
    left.set_title(
        "Share of all coins owned by the richest 10%", loc="left", fontsize=10,
        fontweight="bold", color=INK, pad=8,
    )

    _chart_axes(right)
    top = int(wealth.max())
    width = max(1, int(np.ceil((top + 1) / 22)))
    edges = np.arange(0, top + width + 1, width)
    right.hist(wealth, bins=edges, color=BLUE, rwidth=0.78)
    right.set_xlim(0, edges[-1])
    right.set_xlabel("coins")
    right.set_ylabel("agents")
    right.set_title(
        f"Coins per agent after step {len(share)}", loc="left", fontsize=10,
        fontweight="bold", color=INK, pad=8,
    )
    figure.savefig(path, dpi=160)


def render_forest_fire(path: Path, small: bool) -> None:
    states = run_forest_fire(small)
    figure, canvas = _figure(408, 450)
    update = forest_fire_panel(_square(figure, 12, 38, 384), states)
    shown = _spread(len(states), min(len(states), 8 if small else 64))
    _animate(path, canvas, update, shown, [EMPTY, GREEN, YELLOW, CHARCOAL])


def render_segregation(path: Path, small: bool) -> None:
    states = run_segregation(small)
    figure, canvas = _figure(408, 450)
    update = segregation_panel(_square(figure, 12, 38, 384), states)
    _animate(path, canvas, update, range(len(states)), [EMPTY, BLUE, ORANGE], frame=400)


def render_flocking(path: Path, small: bool) -> None:
    width, states = run_flocking(small)
    figure, canvas = _figure(344, 360)
    update = flocking_panel(_square(figure, 12, 12, 320), width, states)
    shown = _spread(len(states), min(len(states), 8 if small else 51))
    _animate(path, canvas, update, shown, [BLUE], frame=110, colours=15)


def render_virus_spread(path: Path, small: bool) -> None:
    width, states, counts = run_virus_spread(small)
    figure, canvas = _figure(720, 380)
    world = _square(figure, 12, 44, 304)
    chart = figure.add_axes([0.52, 0.17, 0.455, 0.735])
    update = virus_spread_panels(world, chart, width, states, counts)
    shown = _spread(len(states), min(len(states), 8 if small else 41))
    _animate(path, canvas, update, shown, [BLUE, ORANGE, AQUA], frame=150)


def render_button_network(path: Path, small: bool) -> None:
    import networkx as nx

    share, graph = run_button_network(small)
    buttons = graph.number_of_nodes()
    figure, canvas = _figure(1200, 480, dpi=160)
    left, right = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1.15, 1.0]})
    figure.subplots_adjust(left=0.07, right=0.99, top=0.87, bottom=0.17, wspace=0.06)

    _chart_axes(left)
    threads = np.arange(1, len(share) + 1) / buttons
    left.plot(threads, share * 100, color=BLUE)
    left.plot(
        threads[-1], share[-1] * 100, "o", color=BLUE, markersize=8,
        markeredgecolor=SURFACE, markeredgewidth=2, clip_on=False,
    )
    left.annotate(
        f"{share[-1]:.0%}", (threads[-1], share[-1] * 100), xytext=(-9, 5),
        textcoords="offset points", ha="right", va="bottom", color=INK, fontsize=10,
    )
    left.axvline(0.5, color=INK_2, linewidth=1.5, dashes=(6, 4))
    left.annotate(
        "one thread per two buttons", (0.5, 108), xytext=(5, -3),
        textcoords="offset points", va="top", color=INK_2, fontsize=9,
    )
    left.set_xlim(0, threads[-1])
    left.set_ylim(0, 108)
    left.set_yticks([0, 20, 40, 60, 80, 100])
    left.yaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    left.set_xlabel("threads per button")
    left.set_title(
        "Share of buttons in the largest cluster", loc="left", fontsize=10,
        fontweight="bold", color=INK, pad=8,
    )

    clusters = sorted(nx.connected_components(graph), key=len, reverse=True)
    largest = clusters[0]
    layout = nx.spring_layout(
        graph.subgraph(largest), seed=4, k=0.5, iterations=500
    )
    # The other buttons go on a circle around it, cluster by cluster.
    others = [node for cluster in clusters[1:] for node in sorted(cluster)]
    reach = 1.12 * max(float(np.linalg.norm(list(layout.values()), axis=1).max()), 1e-9)
    for place, node in enumerate(others):
        angle = 2.0 * np.pi * place / max(len(others), 1)
        layout[node] = np.array([reach * np.cos(angle), reach * np.sin(angle)])
    _no_axes(right)
    right.set_aspect("equal")
    nx.draw_networkx_edges(graph, layout, ax=right, edge_color=AXIS, width=0.7)
    for nodes, colour in ((set(graph) - largest, GREY), (largest, BLUE)):
        nx.draw_networkx_nodes(
            graph, layout, ax=right, nodelist=sorted(nodes), node_size=11,
            node_color=colour, linewidths=0.5, edgecolors=SURFACE,
        )
    right.set_title(
        f"The buttons after {len(share)} threads", loc="left", fontsize=10,
        fontweight="bold", color=INK, pad=8,
    )
    _key(right, [("largest cluster", BLUE), ("other buttons", GREY)])
    figure.savefig(path, dpi=160)


def render_game_of_life(path: Path, small: bool) -> None:
    states = run_game_of_life(small)
    figure, canvas = _figure(408, 450)
    update = game_of_life_panel(_square(figure, 12, 38, 384), states)
    _animate(path, canvas, update, range(len(states)), [EMPTY, BLUE], colours=15)


def _world_and_chart(side: int):
    """A figure with a square of ``side`` pixels for the world and a chart beside it."""
    height = side + 76
    figure, canvas = _figure(720, height)
    world = _square(figure, 12, 44, side)
    chart = figure.add_axes([0.535, 64 / height, 0.44, (side - 24) / height])
    return canvas, world, chart


def render_wolf_sheep(path: Path, small: bool) -> None:
    states, counts = run_wolf_sheep(small)
    canvas, world, chart = _world_and_chart(320)
    update = wolf_sheep_panels(world, chart, states, counts)
    shown = _spread(len(states), min(len(states), 8 if small else 61))
    _animate(path, canvas, update, shown, [EMPTY, GRASS, BLUE, ORANGE], frame=140)


def render_sugarscape(path: Path, small: bool) -> None:
    states = run_sugarscape(small)
    canvas, world, chart = _world_and_chart(300)
    update = sugarscape_panels(world, chart, states)
    shown = _spread(len(states), min(len(states), 8 if small else 51))
    _animate(path, canvas, update, shown, [*SUGAR, ORANGE], frame=140)


def render_virus_on_network(path: Path, small: bool) -> None:
    graph, states, counts = run_virus_on_network(small)
    canvas, world, chart = _world_and_chart(304)
    update = virus_on_network_panels(world, chart, graph, states, counts)
    shown = _spread(len(states), min(len(states), 8 if small else 51))
    _animate(path, canvas, update, shown, [BLUE, ORANGE, AQUA], frame=150)


def render_models(path: Path, small: bool) -> None:
    """Three models side by side, for the README and the docs home page."""
    forest = run_forest_fire(small)
    groups = run_segregation(small)
    width, boids = run_flocking(small)
    figure, canvas = _figure(840, 330)
    axes = [_square(figure, left, 42, 256) for left in (12, 292, 572)]
    updates = (
        forest_fire_panel(axes[0], forest),
        segregation_panel(axes[1], groups),
        flocking_panel(axes[2], width, boids),
    )
    count = 8 if small else 51
    shown = [_spread(len(states), count) for states in (forest, groups, boids)]

    def update(i: int) -> None:
        for panel, indices in zip(updates, shown):
            panel(indices[i])

    keep = [EMPTY, GREEN, YELLOW, CHARCOAL, BLUE, ORANGE]
    frames = []
    for i in range(count):
        update(i)
        frames.append(_pixels(canvas))
    write_gif(path, frames, [110] * (count - 1) + [2500], keep)


@dataclass(frozen=True)
class Picture:
    """One picture: its file, the examples it runs, and what it shows."""

    name: str
    file: str
    sources: Tuple[str, ...]
    caption: str
    render: Callable[[Path, bool], None]


def _full(model: str) -> dict:
    return RUNS[model]["full"]


PICTURES: Tuple[Picture, ...] = (
    Picture(
        "models", "models.gif",
        ("forest_fire_simulation.py", "schelling_vectorized.py", "flocking_simulation.py"),
        "Three of the example models, each drawn from the states that AMBER recorded.",
        render_models,
    ),
    Picture(
        "wealth", "wealth.png", ("quickstart.ipynb",),
        "1,000 agents and 200 steps, as in the quickstart.",
        render_wealth,
    ),
    Picture(
        "forest_fire", "forest_fire.gif", ("forest_fire_simulation.py",),
        "A grid of {size} by {size} cells, {tree_density:.0%} of them with a tree.".format(
            **_full("forest_fire")
        ),
        render_forest_fire,
    ),
    Picture(
        "segregation", "segregation.gif", ("schelling_vectorized.py",),
        "{n} households on a grid of {grid_size} by {grid_size} cells; a household "
        "moves when fewer than {want_similar:.0%} of its neighbours are of its group.".format(
            **_full("segregation")
        ),
        render_segregation,
    ),
    Picture(
        "flocking", "flocking.gif", ("flocking_simulation.py",),
        "{population} boids and {steps} steps in a square world; near an edge a boid "
        "steers back in.".format(
            **_full("flocking")
        ),
        render_flocking,
    ),
    Picture(
        "virus_spread", "virus_spread.gif", ("virus_spread_simulation.py",),
        "{n} people, {initial_infected} of them infected at the start; an infected "
        "person recovers after {recovery_time} steps.".format(**_full("virus_spread")),
        render_virus_spread,
    ),
    Picture(
        "button_network", "button_network.png", ("button_network_simulation.py",),
        "{n} buttons and {steps} threads, each thread between two random buttons.".format(
            **_full("button_network")
        ),
        render_button_network,
    ),
    Picture(
        "game_of_life", "game_of_life.gif", ("game_of_life.py",),
        "A grid of {width} by {height} cells that wraps around at its edges; at the "
        "start {density:.0%} of the cells are alive.".format(**_full("game_of_life")),
        render_game_of_life,
    ),
    Picture(
        "wolf_sheep", "wolf_sheep.gif", ("wolf_sheep.py",),
        "{sheep} sheep and {wolves} wolves at the start, on a grid of {size} by {size} "
        "cells; eaten grass is grown again after {grass_regrowth} steps.".format(
            **_full("wolf_sheep")
        ),
        render_wolf_sheep,
    ),
    Picture(
        "sugarscape", "sugarscape.gif", ("sugarscape.py",),
        "{n} agents at the start, on a grid of {size} by {size} cells with two hills "
        "of sugar.".format(**_full("sugarscape")),
        render_sugarscape,
    ),
    Picture(
        "virus_on_network", "virus_on_network.gif", ("virus_on_network.py",),
        "{n} nodes with {avg_degree:.0f} links each on average; {initial_infected} "
        "nodes are infected at the start.".format(**_full("virus_on_network")),
        render_virus_on_network,
    ),
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "names", nargs="*", metavar="picture",
        help="pictures to render (default: all): " + ", ".join(p.name for p in PICTURES),
    )
    parser.add_argument("--out", type=Path, default=IMAGES, help="folder to write to")
    parser.add_argument(
        "--small", action="store_true",
        help="short runs of small models, to try the script out",
    )
    args = parser.parse_args(argv)

    known = {picture.name for picture in PICTURES}
    unknown = sorted(set(args.names) - known)
    if unknown:
        parser.error("unknown picture: " + ", ".join(unknown))

    import matplotlib

    args.out.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context(STYLE):
        for picture in PICTURES:
            if args.names and picture.name not in args.names:
                continue
            path = args.out / picture.file
            picture.render(path, args.small)
            print(f"{picture.file}: {path.stat().st_size / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    # Run the models with the ambr of this tree, whichever one is installed.
    sys.path.insert(0, str(ROOT / "src"))
    raise SystemExit(main())
