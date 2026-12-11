"""Game of Life, wolf-sheep, Sugarscape and the virus on a network.

Each of the four example models runs, gives the same result twice for one
seed, and follows its rules: every test of a rule compares a run with a
count made in plain Python or NumPy next to the model.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

import ambr as am

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def _example(name: str):
    """Import ``examples/<name>.py`` as a module of its own."""
    key = f"_classic_models_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, EXAMPLES / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


def _table(model, *columns):
    """The named columns of every row of the agent table, as arrays."""
    frame = model.agents_df
    return tuple(frame[name].to_numpy().copy() for name in columns)


MODELS = {
    "game_of_life": ("LifeModel", {"width": 24, "height": 16, "steps": 30}),
    "wolf_sheep": ("WolfSheepModel", {"size": 15, "sheep": 40, "wolves": 12, "steps": 40}),
    "sugarscape": ("SugarscapeModel", {"size": 20, "n": 60, "steps": 30}),
    "virus_on_network": ("VirusOnNetworkModel", {"n": 80, "steps": 40}),
}


# -- All four -----------------------------------------------------------------

@pytest.mark.unit
@pytest.mark.parametrize("name", sorted(MODELS))
def test_a_model_gives_the_same_result_twice_for_one_seed(name):
    model_class = getattr(_example(name), MODELS[name][0])

    def run(seed):
        model = model_class({**MODELS[name][1], "seed": seed, "show_progress": False})
        results = model.run()
        return results.model, model.agents_df

    first, second, other = run(7), run(7), run(8)
    assert first[0].height == MODELS[name][1]["steps"]
    assert first[0].equals(second[0])
    assert first[1].equals(second[1])
    assert not (first[0].equals(other[0]) and first[1].equals(other[1]))


@pytest.mark.unit
@pytest.mark.parametrize("name", sorted(MODELS))
def test_a_script_runs_with_its_default_parameters(name, capsys):
    _example(name).main()
    printed = capsys.readouterr().out
    assert "'t':" in printed


# -- Game of Life -------------------------------------------------------------

def _life_one_by_one(alive: np.ndarray, torus: bool) -> np.ndarray:
    """The next grid, with the neighbours of each cell counted in a loop."""
    height, width = alive.shape
    after = np.zeros_like(alive)
    for y in range(height):
        for x in range(width):
            near = 0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if (dx, dy) == (0, 0):
                        continue
                    a, b = x + dx, y + dy
                    if torus:
                        near += alive[b % height, a % width]
                    elif 0 <= a < width and 0 <= b < height:
                        near += alive[b, a]
            after[y, x] = near == 3 or (alive[y, x] and near == 2)
    return after


def _life_grids(parameters):
    """Run the Game of Life; return the model, the grid at the start and after every step."""
    life = _example("game_of_life")
    grids = []

    class Recorded(life.LifeModel):
        def setup(self):
            super().setup()
            grids.append(self.grid().copy())

        def update(self):
            grids.append(self.grid().copy())

    model = Recorded({"show_progress": False, **parameters})
    results = model.run()
    return model, results, grids


@pytest.mark.unit
@pytest.mark.parametrize("torus", [True, False])
def test_life_matches_a_cell_by_cell_count_for_50_steps(torus):
    # The grid is not square, so that a mix-up of x and y would show.
    model, results, grids = _life_grids(
        {"width": 23, "height": 17, "density": 0.35, "torus": torus, "steps": 50, "seed": 4}
    )
    assert len(grids) == 51
    assert grids[0].shape == (17, 23) and 100 < grids[0].sum() < 180
    expected = grids[0]
    changed = 0
    for grid in grids[1:]:
        changed += int((grid != expected).any())
        expected = _life_one_by_one(expected, torus)
        np.testing.assert_array_equal(grid, expected)
    assert changed > 40
    assert results.model["alive"].to_list() == [int(grid.sum()) for grid in grids[1:]]

    # The rows of the table are the cells of the grid, row by row.
    x, y, alive = _table(model, "x", "y", "alive")
    np.testing.assert_array_equal(x, np.tile(np.arange(23), 17))
    np.testing.assert_array_equal(y, np.repeat(np.arange(17), 23))
    np.testing.assert_array_equal(alive.reshape(17, 23), grids[-1])


@pytest.mark.unit
@pytest.mark.parametrize("torus", [True, False])
def test_a_blinker_has_period_two(torus):
    across = [(1, 2), (2, 2), (3, 2)]
    _, results, grids = _life_grids(
        {"width": 5, "height": 5, "cells": across, "torus": torus, "steps": 6}
    )
    flat = np.zeros((5, 5), dtype=bool)
    flat[2, 1:4] = True
    upright = np.zeros((5, 5), dtype=bool)
    upright[1:4, 2] = True
    for step, grid in enumerate(grids):
        np.testing.assert_array_equal(grid, upright if step % 2 else flat)
    assert results.model["alive"].to_list() == [3] * 6


@pytest.mark.unit
def test_a_glider_moves_one_cell_down_and_right_every_four_steps():
    glider = [(1, 0), (2, 1), (0, 2), (1, 2), (2, 2)]
    _, _, grids = _life_grids(
        {"width": 9, "height": 7, "cells": glider, "torus": True, "steps": 40}
    )
    for step in range(0, 37, 4):
        assert not np.array_equal(grids[step + 2], grids[step])
        np.testing.assert_array_equal(
            grids[step + 4], np.roll(grids[step], (1, 1), axis=(0, 1))
        )
    # Without the torus the glider runs into the bottom edge and ends as a
    # block of four cells there.
    _, _, bounded = _life_grids(
        {"width": 9, "height": 7, "cells": glider, "torus": False, "steps": 40}
    )
    block = np.zeros((7, 9), dtype=bool)
    block[5:7, 5:7] = True
    np.testing.assert_array_equal(bounded[-1], block)
    np.testing.assert_array_equal(bounded[-2], block)


@pytest.mark.unit
def test_live_neighbours_counts_the_cells_beyond_an_edge_as_asked():
    life = _example("game_of_life")
    alive = np.zeros((4, 6), dtype=bool)
    alive[0, 0] = alive[3, 5] = alive[0, 5] = True
    wrapped = life.live_neighbours(alive, torus=True)
    bounded = life.live_neighbours(alive, torus=False)
    # (0, 0), (5, 0) and (5, 3) touch each other only around the edges.
    assert wrapped[0, 0] == 2 and bounded[0, 0] == 0
    assert wrapped[3, 5] == 2 and bounded[3, 5] == 0
    assert wrapped[0, 5] == 2 and bounded[0, 5] == 0
    assert wrapped.sum() == 3 * 8 and bounded.sum() == 3 + 3 + 3


# -- Wolf-sheep ---------------------------------------------------------------

WOLF_SHEEP = {
    "size": 16, "sheep": 60, "wolves": 8, "grass_regrowth": 6, "steps": 40, "seed": 5,
}
ANIMAL_COLUMNS = ("id", "kind", "alive", "x", "y", "energy")


def _wolf_sheep_run(monkeypatch, parameters):
    """Run wolf-sheep and keep a log of it.

    Returns the model, its results, the agent table at the start and after
    every step, ``regrow`` at the same times, and per step the ids of the
    animals whose ``step`` was called, in the order of the calls.
    """
    wolf_sheep = _example("wolf_sheep")
    acted, tables, grass = [], [], []

    def logged(step):
        def wrapper(self):
            # A dead animal has left the list and has alive set to False.
            assert self.alive is True, f"{self.kind} {self.id} acts after it died"
            assert self in self.model.agents, f"{self.kind} {self.id} acts outside the list"
            acted[-1].append(self.id)
            step(self)
        return wrapper

    monkeypatch.setattr(wolf_sheep.Sheep, "step", logged(wolf_sheep.Sheep.step))
    monkeypatch.setattr(wolf_sheep.Wolf, "step", logged(wolf_sheep.Wolf.step))

    class Recorded(wolf_sheep.WolfSheepModel):
        def note(self):
            tables.append(_table(self, *ANIMAL_COLUMNS))
            grass.append(self.regrow.copy())

        def setup(self):
            super().setup()
            self.note()

        def step(self):
            acted.append([])
            super().step()

        def update(self):
            super().update()
            self.note()

    model = Recorded({"show_progress": False, **parameters})
    results = model.run()
    return model, results, tables, grass, acted


@pytest.mark.unit
def test_wolf_sheep_calls_every_living_animal_once_and_no_dead_one(monkeypatch):
    _, _, tables, _, acted = _wolf_sheep_run(monkeypatch, WOLF_SHEEP)
    died_in_a_sweep = False
    for (ids0, kind0, alive0, *_), (ids1, _, alive1, *_), calls in zip(
        tables, tables[1:], acted
    ):
        assert len(calls) == len(set(calls)), "an animal acted twice in a step"
        sheep = set(ids0[alive0 & (kind0 == "sheep")].tolist())
        wolves = set(ids0[alive0 & (kind0 == "wolf")].tolist())
        after = dict(zip(ids1.tolist(), alive1.tolist()))
        # Every sheep alive at the start acts; a wolf acts after all sheep.
        first_wolf = next((i for i, a in enumerate(calls) if a in wolves), len(calls))
        assert set(calls[:first_wolf]) == sheep
        assert set(calls[first_wolf:]) == wolves
        # The young of a step have no row at its start and do not act in it.
        assert set(calls) <= set(ids0.tolist())
        died_in_a_sweep = died_in_a_sweep or any(not after[a] for a in calls)
    assert died_in_a_sweep


@pytest.mark.unit
def test_wolf_sheep_records_the_number_of_living_animals(monkeypatch):
    model, results, tables, grass, _ = _wolf_sheep_run(monkeypatch, WOLF_SHEEP)
    counts = results.model
    assert counts.height == 40
    for row, (_, kind, alive, *_), regrow in zip(
        counts.iter_rows(named=True), tables[1:], grass[1:]
    ):
        assert row["sheep"] == int((alive & (kind == "sheep")).sum())
        assert row["wolves"] == int((alive & (kind == "wolf")).sum())
        assert row["grass"] == int((regrow == 0).sum())
    assert counts["sheep"].min() > 20 and counts["wolves"].min() > 4
    assert counts["wolves"].max() > 16
    # The agent list holds the living animals; the table also has the dead.
    ids, _, alive, *_ = tables[-1]
    assert sorted(agent.id for agent in model.agents) == ids[alive].tolist()
    assert len(tables[0][0]) == 68 and tables[0][2].all()
    assert len(ids) > 150 and 40 < alive.sum() < 100


@pytest.mark.unit
def test_wolf_sheep_animals_walk_eat_breed_and_die_by_the_rules(monkeypatch):
    size, regrowth = WOLF_SHEEP["size"], WOLF_SHEEP["grass_regrowth"]
    _, _, tables, grass, _ = _wolf_sheep_run(monkeypatch, WOLF_SHEEP)
    eaten_total = born_total = starved_total = 0
    for before, after, regrow0, regrow1 in zip(tables, tables[1:], grass, grass[1:]):
        ids0, kind0, alive0, x0, y0, energy0 = before
        ids1, kind1, alive1, x1, y1, energy1 = after
        n = len(ids0)
        # A row is never taken out, and the rows of a step's young follow.
        np.testing.assert_array_equal(ids1[:n], ids0)
        np.testing.assert_array_equal(kind1[:n], kind0)
        young = np.arange(len(ids1)) >= n
        assert alive1[young].all() or (kind1[young & ~alive1] == "sheep").all()
        born_total += int(young.sum())

        was_alive = np.zeros(len(ids1), dtype=bool)
        was_alive[:n] = alive0
        assert not (alive1[:n] & ~alive0).any(), "a dead animal is alive again"

        # Every animal that was alive walked to one of the eight cells around.
        dx = (x1[:n] - x0 + 1) % size - 1
        dy = (y1[:n] - y0 + 1) % size - 1
        moved = (np.abs(dx) <= 1) & (np.abs(dy) <= 1) & ((dx != 0) | (dy != 0))
        assert moved[alive0].all()
        # A dead animal keeps the row it had when it died.
        dead = ~alive0
        np.testing.assert_array_equal(x1[:n][dead], x0[dead])
        np.testing.assert_array_equal(energy1[:n][dead], energy0[dead])

        # Whoever is alive has energy left; who starved had less than none.
        assert (energy1[alive1] >= 0).all()
        died = was_alive & ~alive1
        starved = died & (energy1 < 0)
        eaten = (died & (energy1 >= 0)) | (young & ~alive1)
        assert (kind1[eaten] == "sheep").all(), "a wolf died with energy left"
        starved_total += int(starved.sum())
        eaten_total += int(eaten.sum())

        # A sheep is eaten by a wolf that walked to its cell, one sheep a wolf.
        wolves_at = {}
        for cell in zip(x1[was_alive & (kind1 == "wolf")], y1[was_alive & (kind1 == "wolf")]):
            wolves_at[cell] = wolves_at.get(cell, 0) + 1
        sheep_eaten_at = {}
        for cell in zip(x1[eaten], y1[eaten]):
            sheep_eaten_at[cell] = sheep_eaten_at.get(cell, 0) + 1
        for cell, count in sheep_eaten_at.items():
            assert count <= wolves_at.get(cell, 0), f"{count} sheep eaten at {cell}"
        # And a wolf eats when there is a sheep on its cell: none is left over
        # on a cell that has more wolves than sheep were eaten there.
        sheep_left = alive1 & (kind1 == "sheep")
        left = set(zip(x1[sheep_left], y1[sheep_left]))
        for cell, count in wolves_at.items():
            if sheep_eaten_at.get(cell, 0) < count:
                assert cell not in left, f"a wolf at {cell} left a sheep"

        # Grass: eaten where a sheep found it grown, and one step nearer to
        # grown everywhere else.
        sheep_cells = np.zeros((size, size), dtype=bool)
        acting = was_alive & (kind1 == "sheep")
        sheep_cells[y1[acting], x1[acting]] = True
        grazed = sheep_cells & (regrow0 == 0)
        np.testing.assert_array_equal(regrow1[grazed], regrowth - 1)
        np.testing.assert_array_equal(regrow1[~grazed], np.maximum(regrow0[~grazed] - 1, 0))
    assert eaten_total > 20 and born_total > 40 and starved_total > 10


@pytest.mark.unit
def test_wolf_sheep_young_get_half_of_the_energy_and_the_cell_of_a_parent(monkeypatch):
    _, _, tables, _, _ = _wolf_sheep_run(
        monkeypatch, {**WOLF_SHEEP, "sheep_reproduce": 0.5, "wolves": 0, "steps": 6}
    )
    born = 0
    for before, after in zip(tables, tables[1:]):
        n = len(before[0])
        ids, kind, alive, x, y, energy = after
        parents = {
            (a, b, e) for a, b, e, live in zip(x[:n], y[:n], energy[:n], alive[:n]) if live
        }
        for a, b, e in zip(x[n:], y[n:], energy[n:]):
            # The parent halved its energy and gave the young as much.
            assert (a, b, e) in parents
            born += 1
        assert (kind[n:] == "sheep").all()
    assert born > 50


@pytest.mark.unit
def test_wolf_sheep_counts_no_animal_when_all_have_died(monkeypatch):
    # Wolves without sheep starve: no wolf has more than 2 * wolf_gain energy.
    model, results, tables, _, acted = _wolf_sheep_run(
        monkeypatch,
        {"size": 8, "sheep": 0, "wolves": 9, "wolf_gain": 2.0, "wolf_reproduce": 0.0,
         "steps": 9, "seed": 2},
    )
    wolves = results.model["wolves"].to_list()
    assert wolves[0] > 0 and wolves[4:] == [0] * 5
    assert results.model["sheep"].to_list() == [0] * 9
    assert sorted(wolves, reverse=True) == wolves
    assert [len(calls) for calls in acted] == [9] + wolves[:-1]
    # The rows of the nine wolves are still in the table.
    assert len(tables[-1][0]) == 9 and not tables[-1][2].any()
    assert list(model.agents) == []


@pytest.mark.unit
def test_wolf_sheep_without_wolves_and_births_only_loses_sheep(monkeypatch):
    _, results, tables, _, _ = _wolf_sheep_run(
        monkeypatch, {**WOLF_SHEEP, "wolves": 0, "sheep_reproduce": 0.0}
    )
    sheep = results.model["sheep"].to_list()
    assert sorted(sheep, reverse=True) == sheep and sheep[-1] < 60
    assert results.model["wolves"].to_list() == [0] * 40
    assert all(len(table[0]) == 60 for table in tables)
    # Nobody eats the sheep: one dies only when its energy is below zero.
    _, _, alive, _, _, energy = tables[-1]
    assert (energy[~alive] < 0).all() and (energy[alive] >= 0).all()


@pytest.mark.unit
def test_wolf_sheep_runs_without_animals():
    wolf_sheep = _example("wolf_sheep")
    model = wolf_sheep.WolfSheepModel(
        {"size": 8, "sheep": 0, "wolves": 0, "grass_regrowth": 5, "steps": 6,
         "show_progress": False}
    )
    table = model.run().model
    assert table["sheep"].to_list() == table["wolves"].to_list() == [0] * 6
    # All grass is grown after as many steps as it takes.
    assert table["grass"].to_list()[4:] == [64, 64]


# -- Sugarscape ---------------------------------------------------------------

SUGAR = {"size": 16, "n": 70, "steps": 25, "seed": 3}
FORAGER_COLUMNS = ("alive", "x", "y", "vision", "metabolism", "sugar", "harvest")


def _sugarscape_run(parameters, model_class=None):
    """Run Sugarscape and keep a log of it.

    Returns the model, its results, the agent table at the start and after
    every step, and per step the sugar on the grid before the agents act,
    after they have acted, and after it has grown back.
    """
    sugarscape = _example("sugarscape")
    tables, grids = [], []

    class Recorded(model_class or sugarscape.SugarscapeModel):
        def setup(self):
            super().setup()
            tables.append(_table(self, *FORAGER_COLUMNS))

        def step(self):
            grids.append([self.sugar.copy()])
            super().step()

        def grow_back(self):
            grids[-1].append(self.sugar.copy())
            super().grow_back()
            grids[-1].append(self.sugar.copy())

        def update(self):
            super().update()
            tables.append(_table(self, *FORAGER_COLUMNS))

    model = Recorded({"show_progress": False, **parameters})
    results = model.run()
    return model, results, tables, grids


@pytest.mark.unit
def test_sugarscape_harvest_is_the_sugar_that_left_the_grid():
    model, results, tables, grids = _sugarscape_run(SUGAR)
    assert len(grids) == 25
    harvested_total = 0
    for before, after, (start, moved, grown) in zip(tables, tables[1:], grids):
        alive0, _, _, _, metabolism, sugar0, _ = before
        alive1, x1, y1, _, _, sugar1, harvest = after
        # What the agents that acted took is what the grid lost.
        taken = int(harvest[alive0].sum())
        assert taken == int(start.sum() - moved.sum())
        assert (harvest[alive0] >= 0).all()
        harvested_total += taken
        # Each agent's stock: plus its harvest, minus its metabolism.
        np.testing.assert_array_equal(
            sugar1[alive0], sugar0[alive0] + harvest[alive0] - metabolism[alive0]
        )
        # An agent with nothing left is dead, and the dead stay as they were.
        np.testing.assert_array_equal(alive1, alive0 & (sugar1 > 0))
        np.testing.assert_array_equal(sugar1[~alive0], sugar0[~alive0])
        # A cell with an agent on it was emptied, and no other cell lost sugar.
        stood = np.zeros_like(start, dtype=bool)
        stood[y1[alive0], x1[alive0]] = True
        assert (moved[stood] == 0).all()
        np.testing.assert_array_equal(moved[~stood], start[~stood])
        # Then every cell grows back by one unit, up to its capacity.
        np.testing.assert_array_equal(grown, np.minimum(moved + 1, model.capacity))
    assert harvested_total > 500
    assert results.model["sugar_on_grid"].to_list() == [int(g[2].sum()) for g in grids]


@pytest.mark.unit
def test_sugarscape_agents_move_within_sight_and_never_share_a_cell():
    size = SUGAR["size"]
    model, results, tables, _ = _sugarscape_run(SUGAR)
    moved_once = died_once = False
    for before, after in zip(tables, tables[1:]):
        alive0, x0, y0, vision, *_ = before
        alive1, x1, y1, *_ = after
        cells = (y1 * size + x1)[alive1]
        assert len(set(cells.tolist())) == len(cells), "two agents share a cell"
        # Along the row or along the column, as far as the agent sees.
        dx = np.minimum((x1 - x0) % size, (x0 - x1) % size)
        dy = np.minimum((y1 - y0) % size, (y0 - y1) % size)
        assert ((dx == 0) | (dy == 0))[alive0].all()
        assert ((dx + dy) <= vision)[alive0].all()
        assert ((dx + dy) == 0)[~alive0].all()
        moved_once = moved_once or bool((dx + dy)[alive0].any())
        died_once = died_once or bool((alive0 & ~alive1).any())
    assert moved_once and died_once

    alive, x, y, vision, metabolism, _, _ = tables[-1]
    occupied = np.zeros((size, size), dtype=bool)
    occupied[y[alive], x[alive]] = True
    np.testing.assert_array_equal(model.occupied, occupied)
    assert sorted(agent.id for agent in model.agents) == np.flatnonzero(alive).tolist()
    last = results.model.row(-1, named=True)
    assert last["agents"] == int(alive.sum()) < 70
    assert last["mean_vision"] == pytest.approx(vision[alive].mean())
    assert last["mean_metabolism"] == pytest.approx(metabolism[alive].mean())


def _staged(capacity, agents):
    """A Sugarscape with a given landscape and agents ``(x, y, vision)``.

    Every agent has a metabolism of 1 and so much sugar that it stays alive.
    """
    sugarscape = _example("sugarscape")
    capacity = np.array(capacity)

    class Staged(sugarscape.SugarscapeModel):
        def landscape(self):
            return capacity.copy()

        def setup(self):
            super().setup()
            x, y, vision = (np.array(column) for column in zip(*agents))
            self.agents.set(x=x, y=y, vision=vision, metabolism=1, sugar=50)
            self.occupied[:] = False
            self.occupied[y, x] = True

    model, _, tables, _ = _sugarscape_run(
        {"size": len(capacity), "n": len(agents), "steps": 1, "seed": 0}, Staged
    )
    _, x, y, _, _, _, harvest = tables[-1]
    return list(zip(x.tolist(), y.tolist(), harvest.tolist())), model


@pytest.mark.unit
@pytest.mark.parametrize("seed_cells, vision, expected", [
    # The richest cell in sight, two cells to the east.
    ({(6, 4): 3, (5, 4): 1, (4, 3): 2}, 2, (6, 4, 3)),
    # A richer cell three cells away is out of sight.
    ({(6, 4): 3, (4, 1): 4}, 2, (6, 4, 3)),
    # ... and in sight for an agent that sees three cells.
    ({(6, 4): 3, (4, 1): 4}, 3, (4, 1, 4)),
    # Of two cells with the most sugar, the nearer one.
    ({(6, 4): 3, (4, 5): 3}, 2, (4, 5, 3)),
    # A cell on the diagonal is not in sight.
    ({(5, 5): 4, (3, 4): 1}, 2, (3, 4, 1)),
    # No cell in sight has more than the agent's own: it stays.
    ({(4, 4): 2, (5, 4): 2, (4, 2): 1}, 2, (4, 4, 2)),
])
def test_a_forager_moves_to_the_richest_free_cell_in_sight(seed_cells, vision, expected):
    capacity = np.zeros((9, 9), dtype=np.int64)
    for (x, y), sugar in seed_cells.items():
        capacity[y, x] = sugar
    (after,), model = _staged(capacity, [(4, 4, vision)])
    assert after == expected
    assert model.sugar[expected[1], expected[0]] == min(1, capacity[expected[1], expected[0]])


@pytest.mark.unit
def test_a_forager_sees_around_the_edge_of_the_grid():
    capacity = np.zeros((9, 9), dtype=np.int64)
    capacity[4, 8] = 3   # two cells west of (1, 4), around the edge
    capacity[0, 1] = 2   # four cells north of (1, 4): out of sight
    (after,), _ = _staged(capacity, [(1, 4, 2)])
    assert after == (8, 4, 3)


@pytest.mark.unit
def test_a_forager_takes_the_next_best_cell_when_the_best_is_taken():
    capacity = np.zeros((9, 9), dtype=np.int64)
    capacity[4, 6] = 4
    capacity[4, 3] = 2
    # The second agent stands on the best cell and stays: it sees none better.
    after, model = _staged(capacity, [(4, 4, 2), (6, 4, 1)])
    assert after == [(3, 4, 2), (6, 4, 4)]
    assert model.occupied.sum() == 2 and model.occupied[4, 3] and model.occupied[4, 6]


@pytest.mark.unit
def test_sugar_hills_has_two_summits_and_bare_corners():
    sugarscape = _example("sugarscape")
    capacity = sugarscape.sugar_hills(50)
    assert capacity.shape == (50, 50)
    assert capacity.min() == 0 and capacity.max() == 4
    assert capacity[15, 15] == 4 and capacity[35, 35] == 4
    assert capacity[0, 49] == 0 and capacity[49, 0] == 0
    # Both summits are on the diagonal, so the landscape is its own transpose.
    np.testing.assert_array_equal(capacity, capacity.T)
    # One unit less for every five cells from the nearer summit.
    y, x = np.mgrid[0:50, 0:50]
    distance = np.minimum(np.hypot(x - 15, y - 15), np.hypot(x - 35, y - 35))
    np.testing.assert_array_equal(capacity, np.maximum(4 - distance // 5, 0))

    model = sugarscape.SugarscapeModel({"size": 4, "n": 17, "show_progress": False})
    with pytest.raises(ValueError, match="exceeds grid capacity 16"):
        model.run()


@pytest.mark.unit
def test_sugarscape_records_no_agent_when_all_have_starved():
    sugarscape = _example("sugarscape")

    class Barren(sugarscape.SugarscapeModel):
        def landscape(self):
            return np.zeros((self.p.size, self.p.size), dtype=np.int64)

    model, results, tables, _ = _sugarscape_run(
        {"size": 6, "n": 10, "steps": 28, "seed": 1}, Barren
    )
    agents = results.model["agents"].to_list()
    # Nobody starts with more than 25 units, and each step costs at least one.
    assert agents[0] <= 10 and agents[24:] == [0] * 4
    assert sorted(agents, reverse=True) == agents
    assert results.model["mean_vision"][-1] == 0.0
    assert len(tables[-1][0]) == 10 and not tables[-1][0].any()
    assert not model.occupied.any() and list(model.agents) == []


@pytest.mark.unit
def test_sugarscape_runs_without_agents():
    sugarscape = _example("sugarscape")
    model = sugarscape.SugarscapeModel(
        {"size": 10, "n": 0, "steps": 3, "show_progress": False}
    )
    table = model.run().model
    assert table["agents"].to_list() == [0] * 3
    assert table["mean_vision"].to_list() == table["mean_metabolism"].to_list() == [0.0] * 3
    assert table["sugar_on_grid"].to_list() == [int(model.capacity.sum())] * 3


# -- Virus on a network -------------------------------------------------------

VIRUS = {"n": 120, "avg_degree": 4.0, "initial_infected": 4, "steps": 60, "seed": 6}


def _virus_run(parameters, graph=None):
    """Run the virus model; return it, its results and the states at the start and after every step."""
    virus = _example("virus_on_network")
    states = []

    class Recorded(virus.VirusOnNetworkModel):
        def make_graph(self):
            return super().make_graph() if graph is None else graph

        def setup(self):
            super().setup()
            states.append(self.agents.numpy("state").copy())

        def update(self):
            super().update()
            states.append(self.agents.numpy("state").copy())

    model = Recorded({"show_progress": False, **parameters})
    results = model.run()
    return virus, model, results, states


@pytest.mark.unit
def test_virus_state_counts_add_up_to_the_number_of_nodes_at_every_step():
    virus, model, results, states = _virus_run(VIRUS)
    counts = results.model
    assert counts.height == 60
    for row, state in zip(counts.iter_rows(named=True), states[1:]):
        assert row["susceptible"] + row["infected"] + row["resistant"] == 120
        assert row["susceptible"] == int((state == virus.SUSCEPTIBLE).sum())
        assert row["infected"] == int((state == virus.INFECTED).sum())
        assert row["resistant"] == int((state == virus.RESISTANT).sum())
    assert int((states[0] == virus.INFECTED).sum()) == 4
    assert int((states[0] == virus.SUSCEPTIBLE).sum()) == 116
    assert counts["infected"].max() > 20 and counts["resistant"][-1] > 20


@pytest.mark.unit
def test_virus_passes_only_along_a_link_from_an_infected_node():
    virus, model, _, states = _virus_run(VIRUS)
    graph = model.network.graph
    assert isinstance(model.network, am.NetworkEnvironment)
    assert graph.number_of_nodes() == 120
    np.testing.assert_array_equal(model.agents.numpy("node_id"), np.arange(120))
    well, ill, immune = virus.SUSCEPTIBLE, virus.INFECTED, virus.RESISTANT
    caught = cleared = gained = 0
    for before, after in zip(states, states[1:]):
        for node in np.flatnonzero((before == well) & (after == ill)):
            assert any(before[other] == ill for other in graph.neighbors(node))
            caught += 1
        # The only changes: a node catches the virus, gets rid of it, or
        # gets rid of it and becomes resistant.
        changed = before != after
        pairs = set(zip(before[changed].tolist(), after[changed].tolist()))
        assert pairs <= {(well, ill), (ill, well), (ill, immune)}
        cleared += int(((before == ill) & (after == well)).sum())
        gained += int(((before == ill) & (after == immune)).sum())
    assert caught > 30 and cleared > 10 and gained > 10

    # Every link is there once per direction.
    links = set(zip(model.source.tolist(), model.target.tolist()))
    assert len(links) == len(model.source) == 2 * graph.number_of_edges()
    assert links == {(a, b) for a, b in graph.edges} | {(b, a) for a, b in graph.edges}


@pytest.mark.unit
def test_virus_reaches_the_nodes_one_link_further_at_each_step_when_it_always_passes():
    graph = nx.erdos_renyi_graph(90, 0.03, seed=11)
    virus, _, results, states = _virus_run(
        {"n": 90, "initial_infected": 2, "spread_chance": 1.0, "check_frequency": 0.0,
         "steps": 12, "seed": 9},
        graph,
    )
    seeds = np.flatnonzero(states[0] == virus.INFECTED).tolist()
    assert len(seeds) == 2
    distance = np.full(90, np.inf)
    for seed in seeds:
        for node, far in nx.single_source_shortest_path_length(graph, seed).items():
            distance[node] = min(distance[node], far)
    grew = 0
    for step, state in enumerate(states):
        np.testing.assert_array_equal(state == virus.INFECTED, distance <= step)
        grew += int(step > 0 and (state != states[step - 1]).any())
    assert grew >= 4
    # A node that no path joins to an infected one stays susceptible.
    assert np.isinf(distance).any()
    assert results.model["susceptible"][-1] == int(np.isinf(distance).sum())


@pytest.mark.unit
def test_virus_infects_nobody_when_it_never_passes():
    virus, _, results, states = _virus_run({**VIRUS, "spread_chance": 0.0})
    infected = results.model["infected"].to_list()
    assert sorted(infected, reverse=True) == infected and infected[-1] < 4
    seeds = states[0] == virus.INFECTED
    for state in states:
        assert (state[~seeds] == virus.SUSCEPTIBLE).all()


@pytest.mark.unit
@pytest.mark.parametrize("gain_resistance, end", [(1.0, "RESISTANT"), (0.0, "SUSCEPTIBLE")])
def test_virus_checks_clear_every_infected_node_when_they_always_work(gain_resistance, end):
    virus, _, results, states = _virus_run(
        {**VIRUS, "initial_infected": 30, "spread_chance": 0.0, "check_frequency": 1.0,
         "recovery_chance": 1.0, "gain_resistance": gain_resistance, "steps": 2}
    )
    seeds = states[0] == virus.INFECTED
    assert seeds.sum() == 30
    assert (states[1][seeds] == getattr(virus, end)).all()
    assert results.model["infected"].to_list() == [0, 0]


@pytest.mark.unit
def test_virus_runs_on_a_network_without_links():
    virus, model, results, _ = _virus_run(
        {"n": 12, "initial_infected": 3, "spread_chance": 1.0, "check_frequency": 0.0,
         "steps": 3, "seed": 1},
        nx.empty_graph(12),
    )
    assert len(model.source) == len(model.target) == 0
    assert results.model["infected"].to_list() == [3, 3, 3]
