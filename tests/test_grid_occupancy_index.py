"""GridEnvironment's occupancy index gives the answers of a scan of the agent table.

``ScanGrid`` has the occupancy helpers as reads and writes of the agent
table: each call reads the ``id`` and ``grid_position`` columns, and each
placement rewrites the column at once. The tests give one model with a
``GridEnvironment`` and one with a ``ScanGrid`` the same calls and compare
every answer and error, the positions the agents read, the state of the
random generator and the agent tables.
"""

import copy
import gc
import importlib.util
import pickle
import random
import warnings
import weakref
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import polars as pl
import pytest

import ambr as am
import ambr.environments as environments
from ambr.environments import GridEnvironment, Position, _GridWrites, _with_object_values
from ambr.population import Population


class ScanGrid(GridEnvironment):
    """The occupancy helpers as scans of the agent table."""

    def empty_positions(self) -> List[Tuple[int, int]]:
        occupied = set()
        if hasattr(self, 'df') and not self.df.is_empty() and 'grid_position' in self.df.columns:
            if self.df['grid_position'].dtype == pl.Object:
                occupied = {
                    tuple(p) if isinstance(p, list) else p
                    for p in self.df['grid_position'].to_list()
                    if p is not None
                }
            else:
                occupied = set(
                    tuple(p) if isinstance(p, list) else p
                    for p in self.df['grid_position'].to_list()
                    if p is not None
                )
        return [pos for pos in self.positions if pos not in occupied]

    def get_random_empty_cell(self) -> Optional[Tuple[int, ...]]:
        empty = self.empty_positions()
        if not empty:
            return None
        rng = getattr(self.model, 'rng', None) or np.random.default_rng()
        return empty[int(rng.integers(0, len(empty)))]

    def get_agent_at_pos(self, pos) -> Optional[int]:
        pos = self._normalize_pos(pos)
        if self.df.is_empty() or 'grid_position' not in self.df.columns:
            return None
        for aid, p in zip(self.df['id'].to_list(), self.df['grid_position'].to_list()):
            if p is None:
                continue
            if self._normalize_pos(p) == pos:
                return int(aid)
        return None

    def add_agent_from_id(self, agent_id: int, pos) -> None:
        pos = self._normalize_pos(pos)
        if not self.is_valid_position(pos):
            raise ValueError(f"invalid grid position {pos!r}")
        occupant = self.get_agent_at_pos(pos)
        if occupant is not None and occupant != agent_id:
            raise ValueError(f"position {pos} already occupied by agent {occupant}")
        self._ensure_grid_position_column()
        if self.df.is_empty() or agent_id not in self.df['id'].to_list():
            raise KeyError(f"agent {agent_id} not in model population")
        self.df = _with_object_values(self.df, 'grid_position', {int(agent_id): pos})

    def add_agent(self, agent, pos) -> None:
        agent_id = getattr(agent, 'id', agent)
        self.add_agent_from_id(int(agent_id), pos)

    def remove_agent_from_pos(self, pos) -> Optional[int]:
        pos = self._normalize_pos(pos)
        agent_id = self.get_agent_at_pos(pos)
        if agent_id is None:
            return None
        self.df = _with_object_values(self.df, 'grid_position', {int(agent_id): None})
        return agent_id

    def get_empty_cells_in_radius(self, pos, radius: int) -> List[Tuple]:
        pos = self._normalize_pos(pos)
        radius = int(radius)
        empty = self.empty_positions()
        out = []
        for cell in empty:
            if cell == pos:
                continue
            if max(abs(a - b) for a, b in zip(cell, pos)) <= radius:
                out.append(cell)
        return out

    def move_agent(self, agent_id: int, new_position: Position) -> None:
        if new_position.topology_type != 'grid':
            raise ValueError("Position must be of type 'grid'")
        if len(new_position.coordinates) != len(self.dimensions):
            raise ValueError("Position dimensions don't match grid dimensions")
        coords = list(new_position.coordinates)
        for i, (coord, dim) in enumerate(zip(coords, self.dimensions)):
            if not (0 <= coord < dim):
                if not self.torus:
                    raise ValueError("Position out of bounds")
                coords[i] = coord % dim
        if hasattr(self, 'df') and not self.df.is_empty():
            self.df = _with_object_values(self.df, 'grid_position',
                                          {int(agent_id): tuple(coords)})


class Walker(am.Agent):
    def setup(self):
        self.kind = "walker"


class GridModel(am.Model):
    def setup(self):
        pass


class Side:
    """A model with its grids, of one grid class."""

    def __init__(self, grid_class, size, seed, agents, agent_class, torus, grids):
        self.model = GridModel({"show_progress": False, "seed": seed})
        self.model.grids = [grid_class(self.model, size=size, torus=torus) for _ in range(grids)]
        if agents:
            if agent_class is None:
                self.model.add_agents(agents)
            else:
                self.model.add_agents(agents, agent_class=agent_class)

    def grid(self, number=0):
        return self.model.grids[number]


def outcome(call, side):
    try:
        return "returned", call(side)
    except (Exception, pl.exceptions.PanicException) as error:  # the same error is the same answer
        return type(error).__name__, str(error)


def table_of(side):
    frame = side.model.agents_df
    return [(name, str(frame[name].dtype), frame[name].to_list()) for name in frame.columns]


class Twin:
    """A ``GridEnvironment`` model and a ``ScanGrid`` model that get the same calls."""

    def __init__(self, size=(5, 4), seed=0, agents=8, agent_class=Walker, torus=False, grids=1,
                 subclass=lambda grid_class: grid_class):
        self.size = size
        arguments = (size, seed, agents, agent_class, torus, grids)
        self.fast = Side(subclass(GridEnvironment), *arguments)
        self.scan = Side(subclass(ScanGrid), *arguments)
        self.log: List[str] = []

    def same(self, call, note=""):
        if note:
            self.log.append(note)
        fast = outcome(call, self.fast)
        scan = outcome(call, self.scan)
        assert fast == scan, "\n".join(self.log[-12:] + [f"index: {fast!r}", f"scans: {scan!r}"])
        return fast

    def ids(self):
        return self.scan.model.population.data["id"].to_list()

    def check(self, table=False, grid=0):
        cells = self.fast.grid(grid).positions
        self.same(lambda side: [side.grid(grid).get_agent_at_pos(cell) for cell in cells], "lookups")
        self.same(lambda side: side.grid(grid).empty_positions(), "empty positions")
        self.same(lambda side: [agent.grid_position for agent in side.model.agents], "agent reads")
        if table:
            self.same(table_of, "tables")

    def indexed(self, grid=0):
        """Whether the helpers answer from the index now. The call counts as a helper call."""
        self.scan.grid(grid).df
        return self.fast.grid(grid)._occupancy() is not None


# --- random sequences of calls -------------------------------------------------


def a_cell(rng, size):
    return tuple(rng.randrange(n) for n in size)


def a_position(rng, size):
    cell = a_cell(rng, size)
    roll = rng.random()
    if roll < 0.80:
        return cell
    if roll < 0.86:
        return list(cell)
    if roll < 0.90:
        return tuple(float(value) for value in cell)
    if roll < 0.94:
        return (cell[0], size[1] + rng.randrange(3))
    if roll < 0.97:
        return (-1, cell[1])
    return cell + (0,)


def some_cells(rng, size, count, odd=False):
    """A cell or None for each of ``count`` agents; with ``odd``, also values no cell equals."""
    cells = []
    for _ in range(count):
        roll = rng.random()
        if roll < 0.35:
            cells.append(None)
        elif odd and roll < 0.42:
            cells.append(rng.choice([(1.5, 2), (0, 1, 2), (9, 9), (2.0, 1.0), (True, 0), ("a", 1)]))
        elif cells and roll < 0.45:
            cells.append(rng.choice(cells))  # a cell two agents share, or None again
        else:
            cells.append(a_cell(rng, size))
    return cells


def an_id(rng, ids):
    roll = rng.random()
    if not ids or roll < 0.05:
        return 10 ** 6
    agent_id = rng.choice(ids)
    if roll < 0.09:
        return np.int64(agent_id)
    if roll < 0.11:
        return float(agent_id)
    return agent_id


def helper_call(rng, twin, grid):
    """One occupancy-helper call with random arguments, for both sides."""
    size = twin.size
    ids = twin.ids()
    name = rng.choices(
        ["place", "place_agent", "remove", "lookup", "empty", "random", "near", "move"],
        [25, 4, 14, 8, 3, 10, 8, 10],
    )[0]
    if name == "place":
        agent_id, position = an_id(rng, ids), a_position(rng, size)
        return f"place {agent_id!r} {position!r}", lambda side: side.grid(grid).add_agent_from_id(agent_id, position)
    if name == "place_agent":
        agent_id, position = rng.choice(ids) if ids else 0, a_position(rng, size)
        return (f"place agent {agent_id} {position!r}",
                lambda side: side.grid(grid).add_agent(side.model.agents.by_id(agent_id), position))
    if name == "remove":
        position = a_position(rng, size)
        return f"remove {position!r}", lambda side: side.grid(grid).remove_agent_from_pos(position)
    if name == "lookup":
        position = rng.choice([a_position(rng, size), None, "ab"])
        return f"lookup {position!r}", lambda side: side.grid(grid).get_agent_at_pos(position)
    if name == "empty":
        return "empty", lambda side: side.grid(grid).empty_positions()
    if name == "random":
        return "random", lambda side: (side.grid(grid).get_random_empty_cell(),
                                       str(side.model.rng.bit_generator.state))
    if name == "near":
        position = rng.choice([a_position(rng, size), a_position(rng, size), None, (2,)])
        radius = rng.choice([-1, 0, 1, 1, 2, 2.0, 7])
        return (f"near {position!r} {radius!r}",
                lambda side: side.grid(grid).get_empty_cells_in_radius(position, radius))
    agent_id = an_id(rng, ids)
    coordinates = rng.choice([a_cell(rng, size), a_cell(rng, size), (size[0] + 1, -2), (0.5, 1), (1,)])
    kind = rng.choice(["grid", "grid", "grid", "grid", "space"])
    return (f"move {agent_id!r} {coordinates!r} {kind}",
            lambda side: side.grid(grid).move_agent(agent_id, Position(kind, coordinates)))


def object_column(cells):
    return pl.Series("grid_position", cells, dtype=pl.Object)


def plain(value):
    """``value``, with the cell of a list column as its type and a list."""
    return (str(value.dtype), value.to_list()) if isinstance(value, pl.Series) else value


def population_call(rng, twin, cells, objects):
    """One read or change of the agent table through ``model.population`` itself."""
    ids = twin.ids()
    agent_id = an_id(rng, ids)
    cell = a_cell(rng, twin.size)
    some = rng.sample(ids, rng.randrange(1, len(ids) + 1)) if ids else []
    score = rng.randrange(10)
    calls = {
        "data": lambda population: population.data["id"].to_list(),
        "data = ": lambda population: setattr(
            population, "data", population.data.with_columns(object_column(cells))),
        "data = score": lambda population: setattr(
            population, "data", population.data.with_columns(pl.lit(score).alias("score"))),
        "batch_update": lambda population: population.batch_update({"grid_position": cells}),
        "batch_update score": lambda population: population.batch_update({"score": [score] * len(ids)}),
        "set_agent_value": lambda population: population.set_agent_value(
            agent_id, "grid_position", cell),
        "set_agent_value score": lambda population: population.set_agent_value(
            agent_id, "score", score),
        "batch_update_by_ids": lambda population: population.batch_update_by_ids(
            some, {"grid_position": [cell] * len(some)}),
        "batch_update_by_ids score": lambda population: population.batch_update_by_ids(
            some, {"score": [score] * len(some)}),
        "add_agent": lambda population: population.add_agent(agent_id, grid_position=cell),
        "add_agent without a position": lambda population: population.add_agent(agent_id),
        "batch_add_agents": lambda population: population.batch_add_agents(
            2, grid_position=[cell, None]),
        "get_agent_value": lambda population: plain(population.get_agent_value(
            agent_id, "grid_position")),
        "batch_update where": lambda population: population.batch_update(
            {"score": score}, selector=pl.col("grid_position").is_null()),
        "replace_frame": lambda population: population.replace_frame(
            population.data.with_columns(object_column(cells))),
    }
    adds = {"add_agent", "add_agent without a position", "batch_add_agents"}
    if objects:
        # A row added through the population has no agent object.
        for name in adds:
            del calls[name]
    name = rng.choice(sorted(calls))
    call = calls[name]

    def through_population(side):
        model = side.model
        # The population holds the table, not the pending writes. A helper
        # call of the grid that scans applies the pending writes of every
        # column, and the grid with the index leaves those of other columns
        # pending, so both apply them here.
        others = [column for column in model._pending_writes if column != "grid_position"]
        if others:
            model._flush_pending_writes(columns=others)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            try:
                return call(model.population)
            finally:
                if name in adds:
                    model._bump_id_version(appended=True)  # as Model.add_agent does
    return f"population.{name} {agent_id} {cell} {some} {cells}", through_population


def outside_write(rng, twin, objects):
    """One change of the agent table that no occupancy helper makes."""
    size = twin.size
    ids = twin.ids()
    count = len(ids)
    names = ["set", "set_series", "at_set", "add_rows", "assign", "assign_env", "in_place", "read",
             "other_column", "population"]
    weights = [3, 3, 4, 5, 4, 3, 4, 6, 3, 8]
    if objects:
        names += ["add_one", "add_objects"] + (["attribute", "other_attribute"] if ids else [])
        weights += [3, 2] + ([14, 5] if ids else [])
    else:
        names += ["drop_row", "reorder", "odd_cells"]
        weights += [4, 3, 3]
    name = rng.choices(names, weights)[0]
    cells = some_cells(rng, size, count)
    if name == "set":
        return f"agents.set {cells}", lambda side: side.model.agents.set(grid_position=cells)
    if name == "set_series":
        def set_series(side):
            side.model.agents.grid_position = object_column(cells)
        return f"agents.grid_position = {cells}", set_series
    if name == "at_set":
        chosen = rng.sample(ids, rng.randrange(1, count + 1)) if ids else []
        values = [a_cell(rng, size) for _ in chosen]
        return (f"agents.at{chosen}.set {values}",
                lambda side: side.model.agents.at[chosen].set(grid_position=values))
    if name == "add_rows":
        extra = rng.randrange(1, 4)
        return f"add_agents {extra}", lambda side: len(side.model.add_agents(extra))
    if name == "add_objects":
        extra = rng.randrange(1, 3)
        return (f"add_agents {extra} Walker",
                lambda side: len(side.model.add_agents(extra, agent_class=Walker)))
    if name == "add_one":
        new_id = max(ids, default=-1) + 1
        return f"add_agent {new_id}", lambda side: side.model.add_agent(Walker(side.model, new_id))
    if name == "assign":
        def assign(side):
            side.model.agents_df = side.model.agents_df.with_columns(object_column(cells))
        return f"agents_df = {cells}", assign
    if name == "assign_env":
        def assign_env(side):
            side.grid().df = side.grid().df.with_columns(object_column(cells))
        return f"grid.df = {cells}", assign_env
    if name == "in_place":
        def in_place(side):
            frame = side.model.agents_df
            if "grid_position" in frame.columns:
                frame.replace_column(frame.get_column_index("grid_position"), object_column(cells))
            else:
                frame.insert_column(frame.width, object_column(cells))
        return f"replace_column {cells}", in_place
    if name == "read":
        return "agents_df", table_of
    if name == "other_column":
        values = [rng.randrange(10) for _ in ids]
        return f"agents.set score {values}", lambda side: side.model.agents.set(score=values)
    if name == "population":
        return population_call(rng, twin, cells, objects)
    if name == "attribute":
        agent_id = rng.choice(ids)
        value = rng.choice([a_cell(rng, size), a_cell(rng, size), a_cell(rng, size), None,
                            list(a_cell(rng, size))])
        def write(side):
            side.model.agents.by_id(agent_id).grid_position = value
        return f"agent {agent_id}.grid_position = {value!r}", write
    if name == "other_attribute":
        agent_id = rng.choice(ids)
        def write_kind(side):
            side.model.agents.by_id(agent_id).kind = "mover"
        return f"agent {agent_id}.kind", write_kind
    if name == "drop_row":
        agent_id = rng.choice(ids) if ids else 0
        def drop(side):
            side.model.agents_df = side.model.agents_df.filter(pl.col("id") != agent_id)
        return f"drop row {agent_id}", drop
    if name == "reorder":
        order = list(range(count))
        rng.shuffle(order)
        def reorder(side):
            frame = side.model.agents_df
            rows = {name: [frame[name].to_list()[row] for row in order] for name in frame.columns}
            side.model.agents_df = pl.DataFrame([
                pl.Series(name, values, dtype=frame.schema[name]) for name, values in rows.items()
            ])
        return f"reorder {order}", reorder
    odd = some_cells(rng, size, count, odd=True)
    def assign_odd(side):
        side.model.agents_df = side.model.agents_df.with_columns(object_column(odd))
    return f"agents_df = {odd}", assign_odd


def run_random_calls(seed, objects, steps=140, grids=1, torus=False, outside=0.25):
    rng = random.Random(seed)
    twin = Twin(seed=seed, agents=rng.randrange(0, 10), agent_class=Walker if objects else None,
                torus=torus, grids=grids)
    for _ in range(steps):
        if rng.random() < outside:
            note, call = outside_write(rng, twin, objects)
        else:
            note, call = helper_call(rng, twin, rng.randrange(grids))
        twin.same(call, note)
        if rng.random() < 0.4:
            twin.check(table=rng.random() < 0.3, grid=rng.randrange(grids))
    twin.check(table=True)
    return twin


@pytest.mark.parametrize("seed", range(40))
def test_random_calls_with_agent_objects_match_table_scans(seed):
    run_random_calls(seed, objects=True)


@pytest.mark.parametrize("seed", range(40))
def test_random_calls_on_a_table_without_agent_objects_match_table_scans(seed):
    run_random_calls(1000 + seed, objects=False)


@pytest.mark.parametrize("seed", range(10))
def test_random_helper_calls_alone_match_table_scans(seed):
    twin = run_random_calls(2000 + seed, objects=True, steps=200, outside=0.0)
    assert twin.indexed()


@pytest.mark.parametrize("seed", range(10))
def test_random_calls_on_a_torus_match_table_scans(seed):
    run_random_calls(3000 + seed, objects=True, torus=True)


@pytest.mark.parametrize("seed", range(10))
def test_random_calls_on_two_grids_of_one_model_match_table_scans(seed):
    run_random_calls(4000 + seed, objects=True, grids=2)


# --- each way the column changes without the grid --------------------------------


def placed_twin(agents=6, agent_class=Walker):
    """A twin whose agents stand on the diagonal, with the index in use."""
    twin = Twin(size=(6, 6), agents=agents, agent_class=agent_class)
    for agent_id in range(agents):
        twin.same(lambda side: side.grid().add_agent_from_id(agent_id, (agent_id, agent_id)))
    twin.check()
    assert twin.indexed()
    return twin


def test_a_placement_is_in_the_table_when_it_is_read():
    twin = placed_twin()
    twin.same(lambda side: side.grid().add_agent_from_id(2, (0, 5)))
    twin.same(lambda side: side.grid().remove_agent_from_pos((3, 3)))
    frame = twin.fast.model.agents_df
    assert frame["grid_position"].dtype == pl.Object
    assert frame["grid_position"].to_list() == [(0, 0), (1, 1), (0, 5), None, (4, 4), (5, 5)]
    twin.check(table=True)


def test_an_agent_reads_its_queued_position():
    twin = placed_twin()
    twin.check(table=True)
    twin.fast.grid().add_agent_from_id(1, (0, 3))
    assert twin.fast.model._pending_writes["grid_position"] == {1: (0, 3)}
    assert twin.fast.model.population._data["grid_position"][1] == (1, 1)
    assert twin.fast.model.agents.by_id(1).grid_position == (0, 3)
    assert twin.fast.model.agents.by_id(0).grid_position == (0, 0)
    assert twin.fast.model._pending_writes["grid_position"] == {1: (0, 3)}  # still queued


@pytest.mark.parametrize("value", [(0, 5), None, [0, 5]])
def test_an_agent_attribute_write_is_in_the_table_after_the_next_helper_call(value):
    twin = placed_twin()
    def write(side):
        side.model.agents.by_id(1).grid_position = value
    twin.same(write)
    assert twin.fast.model._pending_writes["grid_position"][1] == value
    twin.same(lambda side: side.grid().get_agent_at_pos((1, 1)))
    for side in (twin.fast, twin.scan):
        assert "grid_position" not in side.model._pending_writes
    twin.same(lambda side: [agent.grid_position for agent in side.model.agents])
    twin.same(lambda side: side.grid().get_agent_at_pos((0, 5)))
    twin.same(lambda side: side.grid().add_agent_from_id(4, (1, 1)))
    twin.check(table=True)


@pytest.mark.parametrize("value", [(0, 5), None])
def test_an_attribute_write_after_queued_placements_gives_the_scanned_column(value):
    twin = placed_twin()
    twin.same(lambda side: side.grid().add_agent_from_id(2, (2, 5)))
    twin.same(lambda side: side.grid().remove_agent_from_pos((3, 3)))
    def write(side):
        side.model.agents.by_id(4).grid_position = value
    twin.same(write)
    twin.same(lambda side: side.grid().get_agent_at_pos((2, 5)))
    twin.check(table=True)  # the same column type as when each placement was written at once


def test_a_whole_column_write_is_seen():
    twin = placed_twin()
    cells = [(5, 0), None, (4, 0), (4, 0), None, (0, 0)]
    twin.same(lambda side: side.model.agents.set(grid_position=cells))
    twin.check(table=True)
    twin.same(lambda side: side.grid().add_agent_from_id(1, (3, 3)))
    twin.check(table=True)


def test_positions_written_by_other_code_do_not_build_the_index_again(monkeypatch):
    twin = placed_twin()
    builds = count_calls(monkeypatch, environments._Occupancy, "__init__")
    for agent_id in range(6):
        twin.same(lambda side: setattr(side.model.agents.by_id(agent_id), "grid_position",
                                       side.grid().get_random_empty_cell()))
        twin.check(table=agent_id % 2 == 0)
    twin.same(lambda side: setattr(side.model.agents.by_id(1), "grid_position", None))
    twin.same(lambda side: side.grid().get_empty_cells_in_radius((1, 1), 2))
    twin.same(lambda side: side.model.agents.at[[2, 3]].set(grid_position=[(0, 0), (0, 0)]))
    twin.check(table=True)
    assert twin.indexed() and not builds


CHANGED_CELLS = {
    "a cell that another agent leaves": {1: (2, 2), 2: (1, 1)},
    "a cell that two agents share": {5: (0, 0), 1: (0, 0)},
    "no cell": {0: None, 5: None},
    "a cell as floats": {1: (3.0, 5.0)},
    "a cell outside the grid": {2: (9, 9), 3: (0.5, 0)},
    "a list": {1: [0, 5]},
    "a string": {1: "ab"},
    "a position that cannot be hashed": {0: (0, 5), 1: ([1], 2)},
    "a cell for every agent": {n: (n, 5 - n) for n in range(6)},
}


@pytest.mark.parametrize("name", sorted(CHANGED_CELLS))
@pytest.mark.parametrize("agent_class", [Walker, None])
def test_positions_of_any_kind_written_by_other_code_are_seen(name, agent_class):
    twin = placed_twin(agent_class=agent_class)
    twin.same(lambda side: side.grid().get_random_empty_cell())
    cells = [CHANGED_CELLS[name].get(n, (n, n)) for n in range(6)]
    def assign(side):
        side.model.agents_df = side.model.agents_df.with_columns(object_column(cells))
    twin.same(assign)
    for _ in range(2):
        twin.same(lambda side: [side.grid().get_agent_at_pos(c) for c in side.grid().positions])
        twin.same(lambda side: side.grid().empty_positions())
        twin.same(lambda side: side.grid().get_random_empty_cell())
        twin.same(lambda side: side.grid().get_empty_cells_in_radius((1, 1), 1))
        twin.same(lambda side: side.grid().add_agent_from_id(4, (1, 3)))
        twin.same(lambda side: side.grid().remove_agent_from_pos((0, 0)))
        twin.same(table_of)


def test_a_large_table_whose_positions_change_is_seen():
    twin = Twin(size=(30, 30), agents=400)
    cells = random.Random(1).sample(twin.fast.grid().positions, 400)
    for count in (400, 30, 300):
        cells[:count] = random.Random(count).sample(twin.fast.grid().positions, count)
        twin.same(lambda side: side.model.agents.set(grid_position=cells))
        twin.check(table=True)
        twin.same(lambda side: side.grid().get_random_empty_cell())
        twin.same(lambda side: side.grid().move_agent(7, Position((29, 29), "grid")))


def test_added_agents_are_read_without_building_the_index_again(monkeypatch):
    twin = placed_twin()
    builds = count_calls(monkeypatch, environments._Occupancy, "__init__")
    def add(side):
        side.model.add_agent(Walker(side.model, 6))
        side.model.add_agents(2)
    twin.same(add)
    twin.same(lambda side: side.grid().get_agent_at_pos((0, 0)))
    twin.same(lambda side: side.grid().add_agent_from_id(6, (0, 5)))
    twin.same(lambda side: side.grid().add_agent_from_id(8, (0, 4)))
    twin.same(lambda side: side.grid().add_agent_from_id(9, (0, 3)))
    twin.check(table=True)
    assert builds == []


def test_added_agents_with_positions_are_seen():
    twin = placed_twin(agent_class=None)
    twin.same(lambda side: len(side.model.add_agents(2, grid_position=object_column([(0, 5), None]))))
    twin.check(table=True)
    twin.same(lambda side: side.grid().add_agent_from_id(7, (0, 5)))
    twin.check(table=True)


def test_removed_rows_are_seen():
    twin = placed_twin(agent_class=None)
    def drop(side):
        side.model.agents_df = side.model.agents_df.filter(pl.col("id") != 2)
    twin.same(drop)
    twin.same(lambda side: side.grid().get_agent_at_pos((2, 2)))
    twin.same(lambda side: side.grid().add_agent_from_id(2, (2, 2)))
    twin.check(table=True)


@pytest.mark.parametrize("through", ["model", "grid"])
def test_an_assigned_table_is_seen(through):
    twin = placed_twin()
    twin.same(lambda side: side.grid().add_agent_from_id(0, (5, 0)))  # queued, then replaced
    cells = [(1, 0), (2, 0), None, (3, 0), (3, 0), None]
    def assign(side):
        owner = side.model if through == "model" else side.grid()
        name = "agents_df" if through == "model" else "df"
        setattr(owner, name, getattr(owner, name).with_columns(object_column(cells)))
    twin.same(assign)
    twin.check(table=True)
    assert twin.indexed()


def held_frame_twin():
    twin = placed_twin()
    frames = {id(side): side.model.agents_df for side in (twin.fast, twin.scan)}
    return twin, frames


def replace_cells(frame, cells):
    frame.replace_column(frame.get_column_index("grid_position"), object_column(cells))


CELLS = [(5, 0), (0, 0), None, (4, 0), (4, 0), None]


def test_a_helper_call_puts_a_copy_in_place_of_a_table_that_was_handed_out():
    twin, frames = held_frame_twin()
    model, held = twin.fast.model, frames[id(twin.fast)]
    assert model.population.data is held
    assert twin.fast.grid().get_agent_at_pos((0, 0)) == 0
    assert model.population.data is not held
    assert model.population.data["grid_position"].to_list() == held["grid_position"].to_list()
    replace_cells(held, CELLS)  # no longer the model's table
    assert twin.fast.grid().get_agent_at_pos((0, 0)) == 0
    assert twin.fast.grid().get_agent_at_pos((5, 0)) is None
    assert model.agents.by_id(0).grid_position == (0, 0)
    assert model.agents_df["grid_position"].to_list() == [(n, n) for n in range(6)]


def test_a_table_changed_in_place_right_after_it_is_read_is_seen():
    twin = placed_twin()
    twin.same(lambda side: replace_cells(side.model.agents_df, CELLS))
    assert twin.same(lambda side: side.grid().get_agent_at_pos((0, 0))) == ("returned", 1)
    twin.check(table=True)


def test_a_placement_puts_a_new_table_in_place_of_a_held_one():
    twin, frames = held_frame_twin()
    twin.same(lambda side: side.grid().add_agent_from_id(0, (0, 5)))
    for side in (twin.fast, twin.scan):
        assert side.model.population.data is not frames[id(side)]
    twin.same(lambda side: replace_cells(frames[id(side)], CELLS))  # reaches neither model
    assert twin.same(lambda side: side.grid().get_agent_at_pos((0, 5))) == ("returned", 0)
    twin.check(table=True)


def test_ids_replaced_in_a_table_right_after_it_is_read_are_seen():
    twin = placed_twin()
    def renumber(side):
        frame = side.model.agents_df
        frame.replace_column(frame.get_column_index("id"), pl.Series("id", [5, 4, 3, 2, 1, 0]))
    twin.same(renumber)
    assert twin.same(lambda side: side.grid().get_agent_at_pos((0, 0))) == ("returned", 5)


def test_rows_added_to_a_table_in_place_are_seen():
    twin = placed_twin(agent_class=None)
    def stack(side):
        frame = side.model.agents_df
        row = frame.head(1).with_columns(pl.Series("id", [6]), object_column([(0, 5)]))
        frame.vstack(row, in_place=True)
    twin.same(stack)
    assert twin.same(lambda side: side.grid().get_agent_at_pos((0, 5))) == ("returned", 6)
    twin.check(table=True)


ROWS_ADDED_IN_PLACE = {
    "a position that is a list": ([6], [[0, 5]]),
    "a position that is a string": ([6], ["ab"]),
    "a position that cannot be hashed": ([6], [([0], 5)]),
    "an id the table has": ([2], [(0, 5)]),
    "no position": ([6, 7], [None, None]),
}


@pytest.mark.parametrize("name", sorted(ROWS_ADDED_IN_PLACE))
def test_rows_of_any_kind_added_to_a_table_in_place_are_seen(name):
    ids, cells = ROWS_ADDED_IN_PLACE[name]
    twin = placed_twin(agent_class=None)
    twin.same(lambda side: side.grid().add_agent_from_id(1, (0, 3)))
    def stack(side):
        frame = side.model.agents_df
        rows = frame.head(len(ids)).with_columns(pl.Series("id", ids), object_column(cells))
        frame.vstack(rows, in_place=True)
    twin.same(stack)
    twin.check(table=True)
    twin.same(lambda side: side.grid().add_agent_from_id(4, (0, 4)))
    twin.same(lambda side: side.grid().remove_agent_from_pos((0, 5)))
    twin.check(table=True)


POPULATION_CALLS = {
    "data": lambda population, cells: population.data.height,
    "data = positions": lambda population, cells: setattr(
        population, "data", population.data.with_columns(object_column(cells))),
    "data = another column": lambda population, cells: setattr(
        population, "data", population.data.with_columns(pl.lit(1).alias("score"))),
    "replace_frame": lambda population, cells: population.replace_frame(
        population.data.with_columns(object_column(cells))),
    "batch_update positions": lambda population, cells: population.batch_update(
        {"grid_position": cells}),
    "batch_update ids": lambda population, cells: population.batch_update(
        {"id": [10, 11, 12, 13, 14, 15]}),
    "batch_update_by_ids": lambda population, cells: population.batch_update_by_ids(
        [1, 3], {"kind": ["a", "b"]}),
    "set_agent_value id": lambda population, cells: population.set_agent_value(2, "id", 40),
    "set_agent_value position": lambda population, cells: population.set_agent_value(
        2, "grid_position", None),
    "add_agent with an id the table has": lambda population, cells: population.add_agent(1),
    "add_agent": lambda population, cells: population.add_agent(9),
    "add_agent with a position": lambda population, cells: population.add_agent(
        9, grid_position=(0, 5)),
    "batch_add_agents": lambda population, cells: population.batch_add_agents(2),
    "batch_add_agents with positions": lambda population, cells: population.batch_add_agents(
        2, grid_position=[(0, 5), None]),
    "get_agent_value": lambda population, cells: population.get_agent_value(1, "grid_position"),
    "batch_update where": lambda population, cells: population.batch_update(
        {"step": 7}, selector=pl.col("grid_position").is_null()),
}


# Ids and rows changed through the population leave the model's agent objects
# and its id caches as they were; these calls run on a table without objects.
BEHIND_THE_MODEL = {
    "batch_update ids", "set_agent_value id", "add_agent with an id the table has",
    "add_agent with a position", "batch_add_agents with positions",
}


@pytest.mark.parametrize("name, agent_class", [
    (name, agent_class)
    for name in sorted(POPULATION_CALLS)
    for agent_class in (Walker, None)
    if agent_class is None or name not in BEHIND_THE_MODEL
])
def test_code_that_uses_the_population_itself_finds_the_queued_placements(name, agent_class):
    twin = placed_twin(agent_class=agent_class)
    twin.same(lambda side: side.grid().add_agent_from_id(1, (0, 3)))
    twin.same(lambda side: side.grid().remove_agent_from_pos((5, 5)))
    queued = twin.fast.model._pending_writes["grid_position"]
    assert queued[1] == (0, 3) and queued[5] is None
    cells = [(0, 0), None, (1, 1), (2, 2), None, (3, 3)]

    def call(side):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            return POPULATION_CALLS[name](side.model.population, cells)
    twin.same(call, name)
    twin.same(lambda side: side.model.population.data["grid_position"].to_list(), "the table")
    twin.check(table=True)
    twin.same(lambda side: side.grid().add_agent_from_id(4, (0, 4)))
    twin.same(lambda side: side.grid().get_random_empty_cell())
    twin.check(table=True)


def test_the_table_read_from_the_population_has_the_queued_placements(monkeypatch):
    twin = placed_twin()
    builds = count_calls(monkeypatch, environments._Occupancy, "__init__")
    grid, model = twin.fast.grid(), twin.fast.model
    assert model.agents_df["grid_position"][1] == (1, 1)
    grid.add_agent_from_id(1, (0, 3))
    assert model.population._data["grid_position"][1] == (1, 1)
    assert model.population.data["grid_position"][1] == (0, 3)
    assert "grid_position" not in model._pending_writes
    grid.add_agent_from_id(2, (0, 4))
    model.agents.by_id(3).grid_position = (0, 5)
    assert model.population.data["grid_position"].to_list()[2:4] == [(0, 4), (3, 3)]
    assert model._pending_writes["grid_position"] == {3: (0, 5)}  # the agent's write stays queued
    assert grid.get_agent_at_pos((0, 5)) == 3 and grid.get_agent_at_pos((0, 4)) == 2
    assert not builds  # the reads of the table, and the agent's write, kept the index


@pytest.mark.parametrize("copier", [copy.copy, copy.deepcopy])
def test_a_copy_of_the_population_has_the_queued_placements_and_the_model_keeps_them(copier):
    twin = placed_twin(agents=3)
    twin.same(lambda side: side.grid().add_agent_from_id(1, (0, 3)))
    copies = {}

    def take(side):
        copies[id(side)] = copier(side.model.population)
        return copies[id(side)].data["grid_position"].to_list()
    assert twin.same(take) == ("returned", [(0, 0), (0, 3), (2, 2)])
    twin.same(lambda side: side.grid().add_agent_from_id(2, (0, 4)))
    twin.same(write(0, "kind", "mover"))
    assert twin.same(lambda side: copies[id(side)].data["grid_position"].to_list()) == (
        "returned", [(0, 0), (0, 3), (2, 2)])
    twin.check(table=True)


def test_a_helper_call_leaves_the_pending_writes_of_other_columns_pending():
    twin = placed_twin()
    def write_and_place(side):
        side.model.agents.by_id(2).kind = "mover"
        side.grid().add_agent_from_id(1, (0, 3))
        return side.model._pending_writes.get("kind")
    assert twin.fast.grid().get_agent_at_pos((0, 3)) is None
    assert write_and_place(twin.fast) == {2: "mover"}
    assert write_and_place(twin.scan) is None  # the grid that scans has applied it
    twin.check(table=True)


def test_a_column_first_written_before_a_helper_call_reads_as_none_on_the_other_agents():
    twin = placed_twin()
    assert twin.same(lambda side: side.model.agents.by_id(3).note)[0] == "AttributeError"
    twin.same(write(2, "note", "x"))
    twin.same(lambda side: side.grid().add_agent_from_id(1, (0, 3)))
    assert twin.same(lambda side: side.model.agents.by_id(3).note) == ("returned", None)
    twin.same(write(3, "tag", 1))
    twin.same(look)
    twin.same(write(3, "note", "y"))
    twin.same(look)
    assert twin.fast.model._pending_writes["note"] == {3: "y"}  # no new column: it waits
    twin.check(table=True)


# Columns that take an agent's value only in a join of the table with the
# values: the column's values, and the value.
JOINED = {"of no type": ([None] * 6, None), "of dicts": ([{"a": 1}] * 6, {"a": 2})}


@pytest.mark.parametrize("name", sorted(JOINED))
def test_writes_before_and_after_a_helper_call_are_all_stored(name):
    values, value = JOINED[name]
    twin = placed_twin()
    twin.same(lambda side: side.model.agents.set(note=values))
    twin.check(table=True)
    for call in (write(2, "note", value), look, write(1, "grid_position", (0, 5)),
                 write(3, "grid_position", None), write(4, "kind", None)):
        twin.same(call)
    twin.same(table_of)
    frame = twin.fast.model.agents_df
    assert frame["note"].to_list()[2] == value
    assert frame["grid_position"].to_list() == [[0, 0], [0, 5], [2, 2], None, [4, 4], [5, 5]]
    assert frame["kind"].to_list() == ["walker"] * 4 + [None, "walker"]


BIG = 2 ** 60 + 1


def write(agent_id, column, value):
    return lambda side: setattr(side.model.agents.by_id(agent_id), column, value)


def look(side):
    return side.grid().get_agent_at_pos((0, 0))


def read(side):
    return side.model.agents_df.height


def loaded_twin():
    """A placed twin whose ``load`` column takes no fraction: no type holds both values exactly."""
    twin = placed_twin()
    twin.same(lambda side: side.model.agents.set(
        load=[BIG] * 6, score=[0] * 6, flag=[True] * 6))
    twin.same(look)
    return twin


def new_row(side, agent_id, **values):
    side.model.population.add_agent(agent_id, **values)
    side.model._bump_id_version()


# Reads and changes of the table through the population.
AFTER_A_HELPER_CALL = {
    "a read": lambda side: side.model.population.data["score"].to_list(),
    "a read of one value": lambda side: side.model.population.get_agent_value(1, "score"),
    "a new value": lambda side: side.model.population.set_agent_value(1, "score", 9),
    "a new column": lambda side: side.model.population.batch_update({"score": [9] * 6}),
    "a new column where": lambda side: side.model.population.batch_update(
        {"flag": False}, selector=pl.col("score") > 5),
    "new values by id": lambda side: side.model.population.batch_update_by_ids(
        [1, 2], {"score": [9, 10]}),
    "a new table": lambda side: setattr(
        side.model.population, "data", side.model.population.data.with_columns(score=pl.lit(3))),
    "a new table through the model": lambda side: setattr(
        side.model, "agents_df", side.model.population.data.with_columns(flag=pl.lit(False))),
    "a row for an id with a write": lambda side: new_row(side, 50, score=9),
    "a row that only the new values leave room for": lambda side: new_row(side, 60, load=2.5),
    "rows that only the new values leave room for": lambda side: len(side.model.add_agents(
        2, agent_class=Walker, load=2.5)),
    "a copy": lambda side: copy.copy(side.model.population).data["score"].to_list(),
}


@pytest.mark.parametrize("name", sorted(AFTER_A_HELPER_CALL))
def test_the_population_has_the_writes_made_before_a_helper_call(name):
    twin = loaded_twin()
    twin.same(lambda side: setattr(Walker(side.model, 50), "score", 4))
    for agent_id in range(6):
        twin.same(write(agent_id, "load", agent_id))
    for agent_id in (1, 2, 3):
        twin.same(write(agent_id, "score", 7))
    twin.same(look)
    twin.same(write(2, "score", 8))
    assert twin.same(AFTER_A_HELPER_CALL[name])[0] == "returned"
    twin.same(lambda side: side.model.population._data["score"].to_list())
    twin.check(table=True)


@pytest.mark.parametrize("agents", [10, 80])  # 80: the loop is a sweep that holds the columns
def test_the_population_has_the_writes_a_loop_of_agents_made_before_a_helper_call(agents):
    class Reader(am.Agent):
        def step(self):
            self.score = 7
            self.model.grid.get_random_empty_cell()
            self.score = 8
            if self.id == 5:
                self.model.seen = self.model.population.data["score"].to_list()
                self.model.population.batch_update({"score": [9] * agents})

    model = GridModel({"show_progress": False, "seed": 1})
    model.grid = GridEnvironment(model, size=20)
    model.add_agents(agents, agent_class=Reader, score=0)
    model.grid.add_agent_from_id(0, (0, 0))
    model.agents.step()
    assert model.seen == [8] * 5 + [7] + [0] * (agents - 6)
    assert model.agents_df["score"].to_list() == [9] * 5 + [8] * (agents - 5)


# Calls that end with a read of the table, which raises: the last write is refused.
REFUSED = {
    "after placements": [
        lambda side: side.grid().add_agent_from_id(1, (0, 3)),
        lambda side: side.grid().move_agent(2, Position((0, 4), "grid")),
        lambda side: side.grid().remove_agent_from_pos((5, 5)),
        write(1, "load", 2.5), read],
    "after writes that a placement left waiting": [
        write(2, "score", 5), write(3, "kind", "mover"),
        lambda side: side.grid().add_agent_from_id(1, (0, 3)),
        write(1, "load", 2.5), read],
    "after writes that a lookup left waiting": [
        write(2, "score", 5), look, write(3, "score", 2.5), look, write(1, "load", 2.5), read],
    "after writes since the last helper call": [
        write(2, "score", 5), look, write(3, "score", 6), write(3, "kind", "mover"),
        write(1, "load", 2.5), read],
    "with a position that the agent wrote": [
        lambda side: side.grid().add_agent_from_id(1, (0, 3)), write(2, "score", 5), look,
        write(4, "grid_position", (0, 5)), write(1, "load", 2.5), read],
    "after a write to another agent of the column": [
        write(2, "load", 7), look, write(1, "load", 2.5), read],
    "to a value that waited at an earlier lookup": [
        write(1, "load", 7), look, write(1, "load", 8), look, write(1, "load", 2.5), read],
    "of another kind to a value that waited at an earlier lookup": [
        write(1, "flag", False), look, write(1, "flag", {"a": 1}), read],
    "after a second write to another value": [
        write(2, "score", 5), look, write(2, "score", 6), write(1, "load", 2.5), read],
    "of another kind": [
        lambda side: side.grid().add_agent_from_id(1, (0, 3)), write(1, "flag", {"a": 1}), read],
    "after a read of one column": [
        write(2, "score", 5), write(2, "kind", "mover"), look,
        lambda side: side.model.agents.score.to_list(),
        write(3, "score", 6), write(1, "load", 2.5), read],
    "with a position that the agent wrote after the placements were read": [
        lambda side: side.grid().add_agent_from_id(1, (0, 3)), write(2, "score", 5), look,
        lambda side: side.model.population.data["grid_position"].to_list(),
        write(4, "grid_position", (0, 5)), write(1, "load", 2.5), read],
    "at the next helper call": [
        lambda side: side.grid().add_agent_from_id(1, (0, 3)), write(2, "score", 5), look,
        write(4, "grid_position", (0, 5)), write(1, "load", 2.5), look],
}


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_a_refused_write_leaves_what_a_grid_that_scans_leaves(name):
    twin = loaded_twin()
    *calls, last = REFUSED[name]
    for call in calls:
        twin.same(call)
    assert twin.same(last)[0] != "returned"
    twin.check(table=True)
    twin.same(lambda side: side.grid().add_agent_from_id(3, (1, 5)))
    twin.check(table=True)


@pytest.mark.parametrize("calls", [1, 2])
def test_a_write_that_the_values_before_a_helper_call_make_room_for_is_stored(calls):
    twin = loaded_twin()
    for agent_id in range(6):
        twin.same(write(agent_id, "load", agent_id))
    for _ in range(calls):
        twin.same(look)
        twin.same(write(calls, "load", 2.5))
        twin.same(write(calls, "score", calls))
    assert twin.same(read)[0] == "returned"
    twin.check(table=True)
    assert twin.fast.model.agents_df["load"].to_list()[calls] == 2.5


def test_a_refused_write_is_the_only_one_lost_among_those_a_helper_call_left_waiting():
    twin = loaded_twin()
    model, grid = twin.fast.model, twin.fast.grid()
    for agent_id in range(6):
        agent = model.agents.by_id(agent_id)
        agent.load = 2.5 if agent_id == 3 else agent_id
        agent.score = 10 + agent_id
        grid.move_agent(agent_id, Position((0, agent_id), "grid"))
    model.agents.by_id(5).kind = "mover"
    with pytest.raises(TypeError, match="load"):
        model.agents_df
    frame = model.agents_df
    assert frame["load"].to_list() == [0, 1, 2, BIG, 4, 5]
    assert frame["score"].to_list() == [10, 11, 12, 13, 14, 15]
    assert frame["grid_position"].to_list() == [(0, n) for n in range(6)]
    # Written after the last helper call; the error is an earlier write's.
    assert frame["kind"].to_list() == ["walker"] * 5 + ["mover"]


@pytest.mark.parametrize("agents", [10, 80])  # 80: the loop is a sweep that holds the columns
def test_a_refused_write_leaves_the_placements_and_the_waiting_writes_of_a_loop_of_agents(agents):
    class Porter(am.Agent):
        def step(self):
            self.score = self.score + 1
            self.model.grid.add_agent_from_id(self.id, (self.id % 20, 10 + self.id // 20))

    model = GridModel({"show_progress": False, "seed": 1})
    model.grid = GridEnvironment(model, size=20)
    model.add_agents(agents, agent_class=Porter, score=0, load=BIG)
    model.agents.step()
    model.agents.by_id(4).load = 2.5
    with pytest.raises(TypeError, match="load"):
        model.agents_df
    assert model.agents_df["score"].to_list() == [1] * agents
    assert model.agents_df["grid_position"].to_list() == [
        (n % 20, 10 + n // 20) for n in range(agents)]
    assert model.grid.get_agent_at_pos((4, 10)) == 4


@pytest.mark.parametrize("agents", [10, 80])
def test_a_refused_write_leaves_the_value_that_a_loop_of_agents_wrote_before_it(agents):
    class Porter(am.Agent):
        def step(self):
            self.score = self.id
            if self.id == agents - 1:
                self.load = 7
            self.model.grid.add_agent_from_id(self.id, (self.id % 20, self.id // 20))
            if self.id == agents - 1:
                self.load = 2.5

    model = GridModel({"show_progress": False, "seed": 1})
    model.grid = GridEnvironment(model, size=20)
    model.add_agents(agents, agent_class=Porter, score=0, load=BIG)
    model.agents.step()
    with pytest.raises(TypeError, match="load"):
        model.agents_df
    assert model.agents_df["load"].to_list() == [BIG] * (agents - 1) + [7]
    assert model.agents_df["score"].to_list() == list(range(agents))


def test_a_table_that_refuses_many_writes_is_tried_a_limited_number_of_times(monkeypatch):
    model = GridModel({"show_progress": False, "seed": 1})
    grid = GridEnvironment(model, size=40)
    model.add_agents(500, agent_class=Walker, load=BIG)
    grid.add_agent_from_id(0, (0, 0))
    assert grid.get_agent_at_pos((0, 0)) == 0
    for agent in model.agents:
        agent.load = 2.5
    grid.add_agent_from_id(1, (0, 1))
    applied = count_calls(monkeypatch, am.Model, "_apply_pending_writes")
    with pytest.raises(TypeError, match="load"):
        model.agents_df
    assert len(applied) <= 110
    assert model.agents_df["grid_position"].to_list()[:3] == [(0, 0), (0, 1), None]


@pytest.mark.parametrize("seed", range(20))
def test_random_calls_with_refused_writes_match_table_scans(seed):
    rng = random.Random(6000 + seed)
    twin = Twin(seed=seed, agents=8)
    twin.same(lambda side: side.model.agents.set(load=[BIG] * 8, score=[0] * 8))
    for _ in range(120):
        roll = rng.random()
        agent_id = rng.randrange(8)
        if roll < 0.5:
            note, call = helper_call(rng, twin, 0)
        elif roll < 0.8:
            column = rng.choice(["score", "kind", "load"])
            value = rng.choice("abc") if column == "kind" else rng.randrange(9)
            note, call = f"{agent_id}.{column} = {value}", write(agent_id, column, value)
        elif roll < 0.83:
            value = rng.randrange(9)
            note, call = f"population: {agent_id}.score = {value}", lambda side: (
                side.model.population.set_agent_value(agent_id, "score", value))
        elif roll < 0.86:
            note, call = "a read of the population", lambda side: (
                side.model.population.data["score"].to_list())
        elif roll < 0.92:
            twin.same(write(agent_id, "load", 2.5), f"{agent_id}.load = 2.5")
            note, call = "a read that raises", read
        else:
            note, call = "a read", read
        twin.same(call, note)
    twin.check(table=True)


def test_a_model_that_drops_its_pending_writes_drops_the_queued_placements():
    twin = placed_twin()
    def drop(side):
        frame = side.model.agents_df
        side.grid().add_agent_from_id(1, (0, 3))
        side.model.agents_df = frame
        return side.model.population.data["grid_position"].to_list()
    assert twin.same(drop)[1][1] == (1, 1)
    twin.check(table=True)


def test_agents_that_share_a_cell_are_found_in_row_order():
    twin = placed_twin()
    for agent_id in (4, 2, 3):
        twin.same(lambda side: side.grid().move_agent(agent_id, Position((0, 0), "grid")))
        assert twin.same(lambda side: side.grid().get_agent_at_pos((0, 0))) == ("returned", 0)
    twin.same(lambda side: side.grid().move_agent(0, Position((5, 0), "grid")))
    assert twin.same(lambda side: side.grid().get_agent_at_pos((0, 0))) == ("returned", 2)
    twin.same(lambda side: side.grid().remove_agent_from_pos((0, 0)))
    assert twin.same(lambda side: side.grid().get_agent_at_pos((0, 0))) == ("returned", 3)
    twin.check(table=True)


ODD_ARGUMENTS = {
    "a lookup at a position that cannot be hashed":
        lambda grid: grid.get_agent_at_pos(([1], 2)),
    "a placement at a position that cannot be hashed":
        lambda grid: grid.add_agent_from_id(1, ([1], 2)),
    "a removal at a position that cannot be hashed":
        lambda grid: grid.remove_agent_from_pos(([1], 2)),
    "a move to a position that cannot be hashed":
        lambda grid: grid.move_agent(1, Position(([1], 2), "grid")),
    "a move of a NumPy id": lambda grid: grid.move_agent(np.int64(1), Position((0, 3), "grid")),
    "a move of a float id": lambda grid: grid.move_agent(1.0, Position((0, 3), "grid")),
    "a move of an id the table lacks": lambda grid: grid.move_agent(77, Position((0, 3), "grid")),
    "a placement of a NumPy id": lambda grid: grid.add_agent_from_id(np.int64(1), (0, 3)),
    "a placement of a float id": lambda grid: grid.add_agent_from_id(1.0, (0, 3)),
    "a placement of an id the table lacks": lambda grid: grid.add_agent_from_id(77, (0, 3)),
    "a placement on a taken cell": lambda grid: grid.add_agent_from_id(1, (2, 2)),
    "a placement outside the grid": lambda grid: grid.add_agent_from_id(1, (9, 9)),
    "empty cells around a position of floats": lambda grid: grid.get_empty_cells_in_radius((1.0, 1.0), 1),
    "empty cells around a position outside the grid": lambda grid: grid.get_empty_cells_in_radius((9, 9), 4),
}


@pytest.mark.parametrize("name", sorted(ODD_ARGUMENTS))
def test_odd_arguments_get_the_answer_of_a_table_scan(name):
    twin = placed_twin()
    twin.same(lambda side: ODD_ARGUMENTS[name](side.grid()), name)
    twin.check(table=True)


def test_a_table_is_compared_once_after_each_read(monkeypatch):
    twin = placed_twin()
    compared = count_calls(monkeypatch, environments._Occupancy, "matches")
    twin.fast.model.agents_df["id"].sum()
    for cell in twin.fast.grid().positions:
        twin.same(lambda side: side.grid().get_agent_at_pos(cell))
    assert len(compared) == 1
    held = twin.fast.model.agents_df
    for cell in twin.fast.grid().positions:
        twin.same(lambda side: side.grid().get_agent_at_pos(cell))
    assert len(compared) == 2 and held is not twin.fast.model.population._data


IRREGULAR = {
    "ids that repeat": lambda frame: frame.with_columns(pl.Series("id", [0, 1, 1, 3, 4, 4])),
    "float ids": lambda frame: frame.with_columns(pl.col("id").cast(pl.Float64)),
    "string ids": lambda frame: frame.with_columns(pl.col("id").cast(pl.String)),
    "a position that is a string": lambda frame: frame.with_columns(
        object_column([(0, 0), "ab", None, (3, 3), (4, 4), (5, 5)])),
    "a position that cannot be hashed": lambda frame: frame.with_columns(
        object_column([(0, 0), ([1], 1), None, (3, 3), (4, 4), (5, 5)])),
    "a string column": lambda frame: frame.with_columns(
        pl.Series("grid_position", ["a", None, "b", "c", None, "d"])),
    "no position column": lambda frame: frame.drop("grid_position"),
    "no rows": lambda frame: frame.clear(),
}


@pytest.mark.parametrize("name", sorted(IRREGULAR))
def test_tables_the_index_does_not_hold_are_scanned(name):
    twin = placed_twin(agent_class=None)
    def assign(side):
        side.model.agents_df = IRREGULAR[name](side.model.agents_df)
    twin.same(assign)
    calls = [
        lambda side: side.grid().get_agent_at_pos((0, 0)),
        lambda side: side.grid().get_agent_at_pos((1, 1)),
        lambda side: side.grid().empty_positions(),
        lambda side: side.grid().get_random_empty_cell(),
        lambda side: side.grid().get_empty_cells_in_radius((1, 1), 1),
        lambda side: side.grid().add_agent_from_id(1, (2, 5)),
        lambda side: side.grid().add_agent_from_id(3, (0, 0)),
        lambda side: side.grid().remove_agent_from_pos((4, 4)),
        lambda side: side.grid().move_agent(4, Position("grid", (1, 5))),
        lambda side: side.grid().get_agent_at_pos((2, 5)),
        table_of,
    ]
    for call in calls:
        twin.same(call)


def test_a_grid_class_without_a_hash_scans_the_table():
    class Unhashable(GridEnvironment):
        __hash__ = None

    model = GridModel({"show_progress": False, "seed": 3})
    model.add_agents(3, agent_class=Walker)
    grid = Unhashable(model, size=3)
    grid.add_agent_from_id(1, (2, 2))
    grid.add_agent_from_id(0, (0, 1))
    assert grid._occupancy() is None
    assert grid.get_agent_at_pos((2, 2)) == 1
    assert grid.remove_agent_from_pos((0, 1)) == 0
    assert len(grid.empty_positions()) == 8
    assert model.agents_df["grid_position"].to_list() == [None, (2, 2), None]


def without_walls(grid_class):
    class Walled(grid_class):
        @property
        def positions(self):
            return [cell for cell in super().positions if sum(cell) % 3]
    return Walled


def with_closed_cells(grid_class):
    class Closed(grid_class):
        def empty_positions(self):
            return [cell for cell in super().empty_positions() if cell[0] != 1]
    return Closed


def with_a_post(grid_class):
    class Posted(grid_class):
        def get_agent_at_pos(self, pos):
            return 99 if tuple(pos or ()) == (1, 1) else super().get_agent_at_pos(pos)
    return Posted


def that_wraps(grid_class):
    class Wrapped(grid_class):
        def _normalize_pos(self, pos):
            pos = super()._normalize_pos(pos)
            return pos and tuple(value % 3 for value in pos)
    return Wrapped


def that_hides_an_agent(grid_class):
    class Hiding(grid_class):
        @property
        def df(self):
            return GridEnvironment.df.fget(self).filter(pl.col("id") != 2)

        @df.setter
        def df(self, frame):
            GridEnvironment.df.fset(self, frame)
    return Hiding


def that_starts_at_the_origin(grid_class):
    class Origin(grid_class):
        def _ensure_grid_position_column(self):
            if "grid_position" not in self.df.columns:
                self.df = self.df.with_columns(object_column([(0, 0)] * self.df.height))
    return Origin


OVERRIDES = [without_walls, with_closed_cells, with_a_post, that_wraps, that_hides_an_agent,
             that_starts_at_the_origin]


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("subclass", OVERRIDES)
def test_a_grid_class_that_replaces_what_a_scan_uses_gets_what_it_says(subclass, seed):
    rng = random.Random(seed)
    twin = Twin(agents=6, seed=seed, subclass=subclass,
                agent_class=None if subclass is that_hides_an_agent else Walker)
    for agent_id in range(5):
        twin.same(lambda side: side.grid().add_agent_from_id(agent_id, (agent_id, agent_id % 4)))
    twin.same(lambda side: side.grid().get_random_empty_cell())
    for _ in range(40):
        note, call = helper_call(rng, twin, 0)
        twin.same(call, note)
    twin.same(table_of, "tables")
    assert not twin.indexed()


def test_a_grid_with_a_method_of_its_own_gets_what_it_says():
    twin = placed_twin()
    for side in (twin.fast, twin.scan):
        side.grid().empty_positions = lambda: [(0, 5)]
    assert twin.same(lambda side: side.grid().get_random_empty_cell()) == ("returned", (0, 5))
    assert twin.same(lambda side: side.grid().get_empty_cells_in_radius((1, 1), 1)) == ("returned", [])
    for side in (twin.fast, twin.scan):
        del side.grid().empty_positions
    twin.check(table=True)
    assert twin.indexed()


def test_a_grid_class_that_replaces_other_methods_answers_from_the_index():
    moves = []

    class Counting(GridEnvironment):
        def move_agent(self, agent_id, new_position):
            moves.append(agent_id)
            super().move_agent(agent_id, new_position)

        def is_valid_position(self, position):
            return super().is_valid_position(position) and position != (2, 2)

        def get_random_empty_cell(self):
            return super().get_random_empty_cell()

    model = GridModel({"show_progress": False, "seed": 3})
    model.add_agents(3, agent_class=Walker)
    grid = Counting(model, size=3)
    grid.add_agent_from_id(0, grid.get_random_empty_cell())
    grid.move_agent(1, Position((1, 1), "grid"))
    assert moves == [1] and grid.get_agent_at_pos((1, 1)) == 1
    with pytest.raises(ValueError, match="invalid grid position"):
        grid.add_agent_from_id(2, (2, 2))
    assert grid._occupancy() is not None
    assert model._pending_writes["grid_position"][1] == (1, 1)


@pytest.mark.parametrize("size", [(4, 0), (3,), (2, 3, 2), 4])
def test_grids_of_other_shapes_match_table_scans(size):
    rng = random.Random(7)
    twin = Twin(size=size, agents=5)
    shape = twin.fast.grid().dimensions
    for _ in range(60):
        agent_id = rng.randrange(5)
        position = tuple(rng.randrange(max(n, 1)) for n in shape)
        twin.same(lambda side: side.grid().add_agent_from_id(agent_id, position))
        twin.same(lambda side: side.grid().get_random_empty_cell())
        twin.same(lambda side: side.grid().get_empty_cells_in_radius(position, 1))
        other = tuple(rng.randrange(max(n, 1)) for n in shape)
        twin.same(lambda side: side.grid().remove_agent_from_pos(other))
    twin.check(table=True)


class Movers(am.Model):
    grid_class = GridEnvironment

    def setup(self):
        self.grid = self.grid_class(self, size=6)
        self.add_agents(10, agent_class=Walker)
        for agent in self.agents:
            self.grid.add_agent_from_id(agent.id, self.grid.get_random_empty_cell())

    def step(self):
        for agent in self.agents:
            near = self.grid.get_empty_cells_in_radius(agent.grid_position, 1)
            if near:
                self.grid.remove_agent_from_pos(agent.grid_position)
                self.grid.add_agent_from_id(agent.id, near[int(self.rng.integers(0, len(near)))])
                agent.kind = "mover"

    def update(self):
        self.record_model("placed", sum(self.grid.get_agent_at_pos(cell) is not None
                                        for cell in self.grid.positions))


class ScanMovers(Movers):
    grid_class = ScanGrid


@pytest.mark.parametrize("contract", ["off", "check"])
def test_a_model_run_gives_the_table_of_a_run_with_table_scans(contract):
    results = []
    for model_class in (Movers, ScanMovers):
        model = model_class({"steps": 4, "seed": 3, "show_progress": False})
        result = model.run(contract=contract)
        frame = model.agents_df
        results.append((frame["grid_position"].to_list(), str(frame["grid_position"].dtype),
                        frame["kind"].to_list(), result["model"]["placed"].to_list()))
    assert results[0] == results[1]
    assert results[0][3] == [10] * len(results[0][3])


# --- the pending writes of the helpers --------------------------------------------


class Stopping(GridModel):
    """A model whose agents rewrite an attribute in a sweep, and whose second step raises."""

    class Rewriter(am.Agent):
        def step(self):
            self.score = self.score
            self.model.grid.get_agent_at_pos((0, 0))

    def setup(self):
        self.grid = GridEnvironment(self, size=20)
        self.add_agents(80, agent_class=self.Rewriter, score=1)
        for agent in self.agents:
            self.grid.add_agent_from_id(agent.id, (agent.id % 20, agent.id // 20))

    def step(self):
        self.agents.step()
        if self.t:
            raise RuntimeError("stop")


def test_a_model_whose_run_raised_is_freed():
    model = Stopping({"show_progress": False, "steps": 3})
    with pytest.raises(RuntimeError, match="stop"):
        model.run()
    left = weakref.ref(model)
    del model
    gc.collect()
    assert left() is None


def test_other_code_changes_only_its_own_pending_entries():
    writes = _GridWrites()
    dict.__setitem__(writes, 1, (0, 0))  # as the helpers queue a placement
    dict.__setitem__(writes, 2, (1, 1))
    assert not writes.changed
    assert writes.pop(7, "none") == "none" and writes.pop(1) == (0, 0)
    del writes[2]
    assert dict(writes) == {1: (0, 0), 2: (1, 1)} and not writes.changed
    with pytest.raises(KeyError):
        writes.pop(7)
    with pytest.raises(KeyError):
        del writes[7]
    with pytest.raises(KeyError):
        writes.popitem()
    writes[2] = (3, 3)
    writes.update({4: None})
    writes |= {5: (2, 2)}
    assert writes.setdefault(6, (4, 4)) == (4, 4) and writes.setdefault(6, None) == (4, 4)
    assert writes.changed
    assert writes.moves == {1: (0, 0), 2: (1, 1)}
    assert writes.others == {2: (3, 3), 4: None, 5: (2, 2), 6: (4, 4)}
    assert dict(writes) == {1: (0, 0), 2: (3, 3), 4: None, 5: (2, 2), 6: (4, 4)}
    assert writes.pop(2) == (3, 3)
    del writes[4]
    assert writes.popitem() == (6, (4, 4))
    assert dict(writes) == {1: (0, 0), 2: (1, 1), 5: (2, 2)}
    writes.clear()
    assert dict(writes) == {1: (0, 0), 2: (1, 1)} and writes.others == {}


@pytest.mark.parametrize("copier", [copy.deepcopy, lambda writes: pickle.loads(pickle.dumps(writes))])
def test_a_copy_of_the_pending_writes_keeps_both_parts(copier):
    writes = _GridWrites()
    dict.__setitem__(writes, 1, (0, 0))
    plain = copier(writes)
    assert type(plain) is _GridWrites and dict(plain) == {1: (0, 0)} and not plain.changed
    writes[1] = None
    writes[3] = (2, 2)
    parted = copier(writes)
    assert dict(parted) == {1: None, 3: (2, 2)}
    assert parted.moves == {1: (0, 0)} and parted.others == {1: None, 3: (2, 2)}


# --- the change counts of the population -------------------------------------------


def test_change_counts_rise_with_the_writes_that_may_change_a_column():
    model = GridModel({"show_progress": False, "seed": 0})
    model.add_agents(4, agent_class=Walker, score=[1, 2, 3, 4])
    population = model.population
    assert type(population) is Population
    watched = population._change_count("score"), population._change_count("id")
    assert watched == (0, 0)

    def counts():
        return population._change_count("score"), population._change_count("id")

    model.agents.set(other=[1.0, 2.0, 3.0, 4.0])
    model.add_agents(2, agent_class=Walker, score=[5, 6])
    model.add_agent(Walker(model, 6))
    assert len(model.agents_df) == 7
    assert counts() == (0, 0)  # another column, and rows after the ones the table had
    model.agents.set(score=[4, 3, 2, 1, 0, 0, 0])
    assert counts() == (1, 0)
    model.agents.at[[1, 2]].set(score=[7, 7])
    assert counts()[0] > 1
    before = counts()
    model.agents_df = model.agents_df.filter(pl.col("id") != 3)
    after = counts()
    assert after[0] > before[0] and after[1] > before[1]
    model.agents_df = model.agents_df
    assert counts()[0] > after[0] and counts()[1] > after[1]


# --- how the work grows ---------------------------------------------------------------


def count_calls(monkeypatch, owner, name):
    calls = []
    original = getattr(owner, name)

    def counted(*args, **kwargs):
        calls.append(name)
        return original(*args, **kwargs)

    static = isinstance(vars(owner).get(name), staticmethod)
    monkeypatch.setattr(owner, name, staticmethod(counted) if static else counted)
    return calls


def segregation_model(agents):
    path = Path(__file__).resolve().parents[1] / "examples" / "smac_calibration_advanced.py"
    spec = importlib.util.spec_from_file_location("smac_advanced_for_grid_index", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    side = int(np.ceil(np.sqrt(agents / 0.6)))
    return module.SegregationModel({
        "grid_size": side,
        "density": agents / side ** 2,
        "agent_type_distribution": "binary",
        "type_A_fraction": 0.5,
        "base_tolerance": 0.5,
        "base_mobility": 0.5,
        "neighborhood_radius": 1,
        "search_radius": 2,
        "max_location_evaluations": 5,
        "steps": 2,
        "seed": 1,
        "show_progress": False,
    })


WHOLE_COLUMN_WORK = [
    (environments._Occupancy, "__init__"),          # the index is built
    (environments._Occupancy, "matches"),           # the table is compared with it
    (environments._Occupancy, "reread"),            # it takes over the table's positions
    (environments, "_with_object_values"),          # a placement is written at once
    (GridEnvironment, "_ensure_grid_position_column"),
    (GridEnvironment, "_keep_table"),
    (_GridWrites, "_moved"),                        # the queued placements are written
]


def whole_column_work(monkeypatch, run):
    """How often ``run()`` did each piece of work that passes over a whole column."""
    with monkeypatch.context() as patch:
        calls = [count_calls(patch, owner, name) for owner, name in WHOLE_COLUMN_WORK]
        run()
    return [len(group) for group in calls]


class Crowd(am.Model):
    """Agents that look around, move with the helpers and write an attribute, each step."""

    def setup(self):
        self.grid = GridEnvironment(self, size=int(np.ceil(np.sqrt(2 * self.p["agents"]))))
        self.add_agents(self.p["agents"], agent_class=Walker)
        for agent in self.agents:
            self.grid.add_agent_from_id(agent.id, self.grid.get_random_empty_cell())

    def step(self):
        grid = self.grid
        for agent in self.agents:
            position = agent.grid_position
            neighbours = sum(grid.get_agent_at_pos(cell) is not None
                             for cell in grid.get_neighbors(position, radius=1))
            near = grid.get_empty_cells_in_radius(position, 1)
            if near and neighbours < 3:
                grid.remove_agent_from_pos(position)
                grid.add_agent_from_id(agent.id, near[int(self.rng.integers(0, len(near)))])
                agent.kind = "mover"

    def update(self):
        self.record_model("movers", int((self.agents_df["kind"] == "mover").sum()))


def test_whole_column_work_of_the_helpers_does_not_grow_with_the_agents(monkeypatch):
    work = {}
    for agents in (50, 400):
        model = Crowd({"agents": agents, "steps": 3, "seed": 5, "show_progress": False})
        work[agents] = whole_column_work(monkeypatch, model.run)
        assert model.agents_df["grid_position"].null_count() == 0
        assert int((model.agents_df["kind"] == "mover").sum()) > agents // 4
    assert work[50] == work[400]
    # The index is built before and after the first placement makes the
    # column. update() reads the table after each step: that writes the
    # queued placements (3 times), and the first helper call of the next
    # step compares the table and puts a copy in its place (2 times).
    assert work[50] == [2, 2, 1, 1, 1, 4, 3]


def test_the_segregation_example_builds_and_compares_the_index_no_more_often_with_more_agents(monkeypatch):
    work = {}
    for agents in (60, 240):
        model = segregation_model(agents)
        work[agents] = whole_column_work(monkeypatch, model.run)
        placed = model.agents_df["grid_position"].null_count()
        assert placed == 0 and len(model.agents_df) > agents * 0.9
    # The example writes one agent's satisfaction to the table after each
    # agent's turn, which also writes the placement queued in that turn: the
    # last count grows with the agents that moved, the others do not grow.
    assert work[60][:-1] == work[240][:-1]
    assert sum(work[60][:-1]) <= 20
    moves = int(model.agents_df["moves"].sum())
    assert work[240][-1] <= moves + 6
