"""Environment position columns: created before agents, and on Polars 0.20."""

import networkx as nx
import numpy as np

import ambr as am
from ambr.environments import Position


def _model():
    return am.Model({"seed": 1, "show_progress": False})


def test_space_created_before_its_agents_records_positions():
    m = _model()
    space = am.SpaceEnvironment(m, bounds=[(0, 10), (0, 10)])
    m.add_agents(3)
    assert space.get_neighbors(0, radius=100.0) == []
    assert space.get_distance(0, 1) == float("inf")

    space.set_position([0, 2], [[1.0, 1.0], [4.0, 5.0]])
    ids, pos = space.positions_array()
    assert ids.tolist() == [0, 2]
    np.testing.assert_allclose(pos, [[1.0, 1.0], [4.0, 5.0]])
    assert space.get_distance(0, 2) == 5.0
    assert space.get_neighbors(0, radius=5.0) == [0, 2]
    assert space.get_neighbors(1, radius=100.0) == []  # unplaced agent

    space.move_agent(1, Position((1.0, 2.0), "space"))
    assert space.get_neighbors(0, radius=1.5) == [0, 1]


def test_unplaced_agents_are_left_out_of_positions():
    m = _model()
    m.add_agents(4)
    space = am.SpaceEnvironment(m, bounds=[(0, 1), (0, 1)])
    space.set_position([1, 3], [[0.5, 0.5], [0.25, 0.75]])
    ids, pos = space.positions_array()
    assert ids.tolist() == [1, 3] and pos.shape == (2, 2)


def test_network_created_before_its_agents_places_them():
    m = _model()
    net = am.NetworkEnvironment(m, graph=nx.path_graph(3))
    m.add_agents(3)
    assert net.get_neighbors(0) == []  # no agent is placed yet
    for agent_id in range(3):
        net.move_agent(agent_id, Position((agent_id,), "network"))
    assert sorted(net.get_neighbors(1)) == [0, 2]
    assert m.agents_df["node_id"].to_list() == [0, 1, 2]


def test_grid_moves_and_removals_keep_other_positions():
    m = _model()
    grid = am.GridEnvironment(m, size=(4, 4))
    m.add_agents(3)
    grid.add_agent_from_id(0, (0, 0))
    grid.add_agent_from_id(1, (1, 1))
    grid.move_agent(1, Position((2, 3), "grid"))
    assert m.agents_df["grid_position"].to_list() == [(0, 0), (2, 3), None]
    assert grid.remove_agent_from_pos((0, 0)) == 0
    assert m.agents_df["grid_position"].to_list() == [None, (2, 3), None]
    assert grid.get_agent_at_pos((2, 3)) == 1


def test_agents_added_after_placement_start_unplaced():
    m = _model()
    grid = am.GridEnvironment(m, size=(3, 3))
    m.add_agents(2)
    grid.add_agent_from_id(1, (2, 2))
    m.add_agents(2)
    m.add_agent(am.Agent(m, 4))
    assert m.agents_df["grid_position"].to_list() == [None, (2, 2), None, None, None]
