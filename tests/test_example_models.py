"""The example models of the gallery follow the rules their pages state."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def _example(name: str):
    """Import ``examples/<name>.py`` as a module of its own."""
    key = f"_example_models_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, EXAMPLES / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


def _recorded(model_class, parameters, columns):
    """Run a model; return it and the named columns at the start and after every step."""
    rows = []

    class Recorded(model_class):
        def setup(self):
            super().setup()
            rows.append(tuple(self.agents.numpy(c).copy() for c in columns))

        def update(self):
            super().update()
            rows.append(tuple(self.agents.numpy(c).copy() for c in columns))

    model = Recorded({"show_progress": False, **parameters})
    model.run()
    return model, rows


def _shares_one_by_one(x, y, group, size):
    """The share of neighbours of the same group, counted household by household."""
    where = {(int(a), int(b)): int(g) for a, b, g in zip(x, y, group)}
    shares = []
    for a, b, g in zip(x, y, group):
        near = [
            where[(a + dx, b + dy)]
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            if (dx, dy) != (0, 0) and (a + dx, b + dy) in where
        ]
        shares.append(sum(1 for other in near if other == g) / len(near) if near else 1.0)
    return np.array(shares)


# -- Both versions of Schelling's model ---------------------------------------

def _schelling(name, size, n, **parameters):
    """The model class of ``name``, and parameters for ``n`` households."""
    if name == "schelling_vectorized":
        return _example(name).SchellingModel, {"grid_size": size, "n": n, **parameters}
    density = n / size ** 2
    return _example(name).SegregationModel, {"size": size, "density": density, **parameters}


@pytest.mark.unit
@pytest.mark.parametrize("name", ["schelling_vectorized", "segregation_model"])
def test_schelling_households_start_in_random_cells_with_random_groups(name):
    count = np.zeros((2, 16))
    for seed in range(80):
        model_class, parameters = _schelling(name, 4, 8, steps=1, seed=seed)
        _, rows = _recorded(model_class, parameters, ("x", "y", "group"))
        x, y, group = rows[0]
        count[group, 4 * y + x] += 1
    # A cell holds a household of a given group in 20 of the 80 runs on average.
    assert count.min() > 5 and count.max() < 38, count


@pytest.mark.unit
@pytest.mark.parametrize("name", ["schelling_vectorized", "segregation_model"])
def test_a_schelling_household_moves_to_any_empty_cell(name):
    # One household that is never happy, on a grid of 2 by 2 cells.
    model_class, parameters = _schelling(name, 2, 1, want_similar=2.0, steps=240, seed=0)
    _, rows = _recorded(model_class, parameters, ("x", "y"))
    cells = [int(2 * y[0] + x[0]) for x, y in rows]
    moves = np.zeros((4, 4))
    np.add.at(moves, (cells[:-1], cells[1:]), 1)
    assert np.all(moves.diagonal() == 0)
    # Each of the other 12 moves happens 20 times on average.
    moves = moves[~np.eye(4, dtype=bool)]
    assert moves.min() > 5 and moves.max() < 38, moves


# -- Schelling's model as column operations -----------------------------------

@pytest.mark.unit
@pytest.mark.parametrize("size, n, n_groups", [
    (1, 1, 2), (2, 4, 2), (3, 1, 2), (5, 12, 2), (6, 36, 2), (7, 30, 3), (12, 100, 4),
])
def test_share_similar_counts_the_neighbours_of_every_household(size, n, n_groups):
    schelling = _example("schelling_vectorized")
    rng = np.random.default_rng(size * 100 + n)
    cells = rng.permutation(size * size)[:n]
    x, y = cells % size, cells // size
    group = rng.integers(0, n_groups, size=n)
    np.testing.assert_allclose(
        schelling.share_similar(x, y, group, size, n_groups),
        _shares_one_by_one(x, y, group, size),
        rtol=0, atol=1e-15,
    )


@pytest.mark.unit
def test_schelling_moves_the_unhappy_households_to_cells_that_were_empty():
    schelling = _example("schelling_vectorized")
    size, n, want = 12, 80, 0.5
    _, rows = _recorded(
        schelling.SchellingModel,
        {"grid_size": size, "n": n, "want_similar": want, "steps": 8, "seed": 3},
        ("x", "y", "group", "happy"),
    )
    assert len(rows) == 9
    moved_once = False
    for (x0, y0, group0, happy0), (x1, y1, group1, happy1) in zip(rows, rows[1:]):
        before, after = y0 * size + x0, y1 * size + x1
        assert len(set(after.tolist())) == n, "two households share a cell"
        np.testing.assert_array_equal(group1, group0)
        moved = after != before
        # There are more empty cells than unhappy households, so all of them move.
        assert (~happy0).sum() <= size * size - n
        np.testing.assert_array_equal(moved, ~happy0)
        assert not set(after[moved].tolist()) & set(before.tolist())
        np.testing.assert_array_equal(
            happy1, _shares_one_by_one(x1, y1, group1, size) >= want
        )
        moved_once = moved_once or bool(moved.any())
    assert moved_once
    np.testing.assert_array_equal(
        rows[0][3], _shares_one_by_one(*rows[0][:3], size) >= want
    )


@pytest.mark.unit
def test_schelling_moves_no_more_households_than_there_are_empty_cells():
    schelling = _example("schelling_vectorized")
    size = 6
    n = size * size - 2
    # Nobody is happy unless all neighbours are of its group, so nearly all want to move.
    _, rows = _recorded(
        schelling.SchellingModel,
        {"grid_size": size, "n": n, "want_similar": 1.0, "steps": 5, "seed": 0},
        ("x", "y", "happy"),
    )
    for (x0, y0, happy0), (x1, y1, _) in zip(rows, rows[1:]):
        before, after = y0 * size + x0, y1 * size + x1
        assert (~happy0).sum() > 2
        assert int((after != before).sum()) == 2
        assert len(set(after.tolist())) == n


@pytest.mark.unit
def test_schelling_picks_the_households_that_move_at_random_when_cells_are_few():
    schelling = _example("schelling_vectorized")
    # Eight households that are never happy, and one empty cell: one moves per step.
    _, rows = _recorded(
        schelling.SchellingModel,
        {"grid_size": 3, "n": 8, "want_similar": 2.0, "steps": 320, "seed": 0},
        ("x", "y"),
    )
    cells = np.array([3 * y + x for x, y in rows])
    moved = cells[1:] != cells[:-1]
    assert np.all(moved.sum(axis=1) == 1)
    # A household moves 40 times on average.
    moves = moved.sum(axis=0)
    assert moves.min() > 15 and moves.max() < 70, moves


@pytest.mark.unit
def test_schelling_refuses_more_households_than_cells():
    schelling = _example("schelling_vectorized")
    model = schelling.SchellingModel(
        {"grid_size": 4, "n": 17, "steps": 1, "show_progress": False}
    )
    with pytest.raises(ValueError, match="exceeds grid capacity 16"):
        model.run()


# -- Schelling's model with a method per household ----------------------------

@pytest.mark.unit
@pytest.mark.parametrize("n_groups", [2, 3])
def test_segregation_keeps_its_board_and_its_table_the_same(n_groups):
    segregation = _example("segregation_model")
    schelling = _example("schelling_vectorized")
    size, want = 10, 0.4
    model, rows = _recorded(
        segregation.SegregationModel,
        {"size": size, "density": 0.7, "n_groups": n_groups, "want_similar": want,
         "steps": 6, "seed": 2},
        ("x", "y", "group", "happy", "share_similar"),
    )
    n = int(size * size * 0.7)
    moved_once = False
    for (x0, y0, _, happy0, _), (x1, y1, group1, happy1, share1) in zip(rows, rows[1:]):
        before, after = y0 * size + x0, y1 * size + x1
        assert len(set(after.tolist())) == n, "two households share a cell"
        np.testing.assert_array_equal(after != before, ~happy0)
        np.testing.assert_allclose(
            share1, schelling.share_similar(x1, y1, group1, size, n_groups), atol=1e-15
        )
        np.testing.assert_array_equal(happy1, share1 >= want)
        moved_once = moved_once or bool((after != before).any())
    assert moved_once

    x, y, group = rows[-1][:3]
    board = np.full((size + 2, size + 2), segregation.EMPTY)
    board[y + 1, x + 1] = group
    np.testing.assert_array_equal(model.board, board)
    cells = set(zip(x.tolist(), y.tolist()))
    assert len(model.empty) == size * size - n
    assert set(model.empty) == {
        (a, b) for a in range(size) for b in range(size)
    } - cells


@pytest.mark.unit
def test_segregation_moves_the_households_in_a_random_order(monkeypatch):
    segregation = _example("segregation_model")
    order = []

    class Logged(segregation.Household):
        def move(self):
            order.append(self.id)
            super().move()

    monkeypatch.setattr(segregation, "Household", Logged)
    # Eight households that are never happy, so all of them move at every step.
    model_class, parameters = _schelling(
        "segregation_model", 4, 8, want_similar=2.0, steps=160, seed=0
    )
    _recorded(model_class, parameters, ("x",))
    steps = np.array(order).reshape(160, 8)
    assert np.all(np.sort(steps, axis=1) == np.arange(8))
    # A household is the first to move in 20 steps on average.
    first = np.bincount(steps[:, 0], minlength=8)
    assert first.min() > 5 and first.max() < 38, first


@pytest.mark.unit
@pytest.mark.parametrize("name", ["schelling_vectorized.py", "segregation_model.py"])
def test_the_schelling_examples_do_not_search_the_table_for_every_household(name):
    """Each of these calls reads the whole agent table, so a step would take
    time that grows with the square of the number of households."""
    text = (EXAMPLES / name).read_text(encoding="utf-8")
    for call in (
        "get_agent_at_pos", "get_random_empty_cell", "empty_positions",
        "add_agent_from_id", "remove_agent_from_pos", "agents_df.filter", "by_id(",
    ):
        assert call not in text, f"{name} calls {call}"


# -- Flocking on the tensor lane ----------------------------------------------

@pytest.mark.unit
def test_a_boid_is_steered_only_by_the_boids_within_its_radius():
    flocking = _example("flocking_tensor")
    rng = np.random.default_rng(4)
    # Boids 0 to 5 are within a radius of 3 of each other, boid 6 is far from all.
    x = np.append(10.0 + rng.random(6), 60.0)
    y = np.append(10.0 + rng.random(6), 60.0)
    vx, vy = rng.normal(size=7), rng.normal(size=7)
    weights = (0.03, 0.15, 0.3)
    ax, ay = flocking.boids_forces_vectorized(x, y, vx, vy, 100.0, 3.0, *weights)
    assert ax[6] == 0.0 and ay[6] == 0.0
    assert np.all(ax[:6] != 0.0)

    moved_x, moved_vx = x.copy(), vx.copy()
    moved_x[6], moved_vx[6] = 40.0, 9.0
    bx, by = flocking.boids_forces_vectorized(moved_x, y, moved_vx, vy, 100.0, 3.0, *weights)
    np.testing.assert_array_equal(bx[:6], ax[:6])
    np.testing.assert_array_equal(by[:6], ay[:6])

    # The world wraps around: a boid at 99.5 is within 3 of a boid at 0.5.
    edge = flocking.boids_forces_vectorized(
        np.array([99.5, 0.5]), np.array([5.0, 5.0]), np.zeros(2), np.zeros(2),
        100.0, 3.0, 1.0, 0.0, 0.0,
    )
    np.testing.assert_allclose(edge[0], [1.0, -1.0])


@pytest.mark.unit
@pytest.mark.parametrize("world", [30.0, 400.0])
def test_boid_forces_match_the_loop_for_dense_and_sparse_flocks(world):
    flocking = _example("flocking_tensor")
    rng = np.random.default_rng(int(world))
    n = 40
    x, y = rng.random(n) * world, rng.random(n) * world
    vx, vy = rng.normal(size=n), rng.normal(size=n)
    args = (x, y, vx, vy, world, 8.0, 0.03, 0.15, 0.3)
    fast = flocking.boids_forces_vectorized(*args)
    slow = flocking.boids_forces_loop(*args)
    np.testing.assert_allclose(fast[0], slow[0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(fast[1], slow[1], rtol=1e-10, atol=1e-12)
    alone = int((fast[0] == 0.0).sum())
    assert alone == 0 if world == 30.0 else alone > 5


@pytest.mark.unit
def test_boids_end_up_heading_the_same_way_without_falling_into_one_point():
    flocking = _example("flocking_tensor")
    _, rows = _recorded(
        flocking.FlockingModel, {"steps": 200, "seed": 1}, ("x", "y", "vx", "vy")
    )

    def heading_together(vx, vy):
        return np.hypot(vx.mean(), vy.mean()) / np.hypot(vx, vy).mean()

    assert heading_together(*rows[0][2:]) < 0.3
    assert heading_together(*rows[-1][2:]) > 0.9

    x, y, vx, vy = rows[-1]
    dx, dy = x[None] - x[:, None], y[None] - y[:, None]
    dx -= 100.0 * np.round(dx / 100.0)
    dy -= 100.0 * np.round(dy / 100.0)
    distance = np.hypot(dx, dy)
    np.fill_diagonal(distance, np.inf)
    assert np.median(distance.min(axis=1)) > 2.0

    for _, _, vx, vy in rows[1:]:
        speed = np.hypot(vx, vy)
        assert speed.min() >= 1.0 - 1e-9 and speed.max() <= 2.0 + 1e-9


@pytest.mark.unit
def test_a_boid_that_leaves_at_one_edge_comes_back_at_the_opposite_edge():
    flocking = _example("flocking_tensor")
    width = 20.0
    _, rows = _recorded(
        flocking.FlockingModel,
        {"n_agents": 20, "width": width, "radius": 4.0, "steps": 60, "seed": 0},
        ("x", "y", "vx", "vy"),
    )
    crossed = [0, 0]
    for before, after in zip(rows, rows[1:]):
        for axis in (0, 1):
            moved = before[axis] + after[axis + 2]
            np.testing.assert_allclose(after[axis], moved % width, atol=1e-9)
            crossed[axis] += int(((moved < 0.0) | (moved >= width)).sum())
    assert min(crossed) > 0


# -- Virus spread -------------------------------------------------------------

VIRUS = {
    "n": 120, "steps": 30, "seed": 3, "world_size": 40, "infection_radius": 4.0,
    "movement_speed": 2.0, "recovery_time": 6, "initial_infected": 4, "fps": 0,
}
VIRUS_COLUMNS = ("x", "y", "status", "infection_time")


@pytest.mark.unit
def test_virus_infects_every_susceptible_person_in_reach_when_the_rate_is_one():
    virus = _example("virus_spread_simulation")
    model, rows = _recorded(
        virus.VirusSpreadModel, {**VIRUS, "transmission_rate": 1.0}, VIRUS_COLUMNS
    )
    well, ill, over = virus.SUSCEPTIBLE, virus.INFECTED, virus.RECOVERED
    assert (rows[0][2] == ill).sum() == 4 and (rows[0][2] == well).sum() == 116
    caught_once = False
    for (x0, y0, status0, time0), (x1, y1, status1, time1) in zip(rows, rows[1:]):
        infected = status0 == ill
        # People move first, and the virus passes at the new positions.
        squared = (x1[:, None] - x1[None, infected]) ** 2 + (
            y1[:, None] - y1[None, infected]
        ) ** 2
        in_reach = (status0 == well) & (squared <= 16.0).any(axis=1)
        np.testing.assert_array_equal((status0 == well) & (status1 == ill), in_reach)
        np.testing.assert_array_equal(time1, time0 + infected)
        np.testing.assert_array_equal(
            (status1 == over) & infected, infected & (time0 + 1 >= 6)
        )
        assert np.all((status1 == status0) | (status1 == status0 + 1))
        # An infected person moves half as far as the others.
        reach = np.where(infected, 1.0, 2.0)
        assert np.all(np.abs(x1 - x0) <= reach) and np.all(np.abs(y1 - y0) <= reach)
        assert x1.min() >= 0.0 and x1.max() <= 40.0
        assert y1.min() >= 0.0 and y1.max() <= 40.0
        caught_once = caught_once or bool(in_reach.any())
    assert caught_once
    for status, history in (
        (well, model.susceptible_history), (ill, model.infected_history),
        (over, model.recovered_history),
    ):
        assert history == [int((row[2] == status).sum()) for row in rows]


@pytest.mark.unit
def test_virus_infects_nobody_when_the_rate_is_zero():
    virus = _example("virus_spread_simulation")
    model = virus.VirusSpreadModel(
        {**VIRUS, "transmission_rate": 0.0, "show_progress": False}
    )
    model.run()
    # The four people infected at the start recover at the sixth step.
    assert model.infected_history == [4] * 6 + [0] * 25
    assert model.recovered_history == [0] * 6 + [4] * 25
    assert model.susceptible_history == [116] * 31


@pytest.mark.unit
def test_virus_people_are_rows_of_the_agent_table():
    virus = _example("virus_spread_simulation")
    model = virus.VirusSpreadModel(
        {**VIRUS, "transmission_rate": 0.3, "show_progress": False}
    )
    model.run()
    table = model.agents_df
    assert table.height == 120
    assert set(VIRUS_COLUMNS) <= set(table.columns)
    assert model.agent_positions == list(
        zip(table["x"].to_list(), table["y"].to_list())
    )
    letters = {virus.SUSCEPTIBLE: "S", virus.INFECTED: "I", virus.RECOVERED: "R"}
    assert model.agent_statuses == [letters[s] for s in table["status"].to_list()]
    assert not hasattr(model, "agent_objects")

    model.reset()
    assert model.t == 0
    assert (model.susceptible_history, model.infected_history) == ([116], [4])
    assert model.recovered_history == [0] and model.step_history == [0]
    assert model.agents_df.height == 120
    assert model.agents_df["infection_time"].sum() == 0
    model.run_step()
    assert model.t == 1 and model.step_history == [0, 1]

    # A reset before the first step leaves the people to setup().
    fresh = virus.VirusSpreadModel(
        {**VIRUS, "transmission_rate": 0.3, "show_progress": False}
    )
    fresh.reset()
    assert fresh.step_history == []
    fresh.run_step()
    assert fresh.step_history == [0, 1] and fresh.agents_df.height == 120


@pytest.mark.unit
def test_virus_people_move_the_same_way_in_every_direction():
    virus = _example("virus_spread_simulation")
    _, rows = _recorded(
        virus.VirusSpreadModel,
        {"n": 2000, "steps": 1, "seed": 0, "world_size": 1000, "movement_speed": 2.0,
         "initial_infected": 1000, "transmission_rate": 0.0, "recovery_time": 9, "fps": 0},
        ("x", "y", "status"),
    )
    (x0, y0, status, *_), (x1, y1, *_) = rows
    # People next to an edge of the square cannot move past it.
    inside = np.all([x0 > 2.0, x0 < 998.0, y0 > 2.0, y0 < 998.0], axis=0)
    for state, reach in ((virus.SUSCEPTIBLE, 2.0), (virus.INFECTED, 1.0)):
        who = inside & (status == state)
        for moved in (x1 - x0, y1 - y0):
            share = moved[who] / reach
            assert -1.0 - 1e-9 <= share.min() < -0.95 and 0.95 < share.max() <= 1.0 + 1e-9
            assert abs(share.mean()) < 0.08


@pytest.mark.unit
@pytest.mark.parametrize("carriers", [1, 3])
def test_every_infected_person_in_reach_passes_the_virus_with_the_given_probability(carriers):
    virus = _example("virus_spread_simulation")
    rate, n = 0.3, 3000
    # Everyone is within reach of everyone else.
    _, rows = _recorded(
        virus.VirusSpreadModel,
        {"n": n + carriers, "steps": 1, "seed": 0, "world_size": 1, "infection_radius": 10.0,
         "initial_infected": carriers, "transmission_rate": rate, "recovery_time": 9, "fps": 0},
        ("status",),
    )
    caught = int((rows[1][0] == virus.INFECTED).sum()) - carriers
    assert abs(caught / n - (1 - (1 - rate) ** carriers)) < 0.04
