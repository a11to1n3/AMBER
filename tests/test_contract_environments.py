"""Tests for environment-state instrumentation in ``contract="check"``."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

import ambr as am
from ambr.contract import ContractViolationError
from ambr.environments import GridEnvironment, NetworkEnvironment, Position, SpaceEnvironment
from ambr.network import Network
from ambr.results import RunResults

ROOT = Path(__file__).resolve().parents[1]


def _params(**extra):
    base = {"steps": 1, "seed": 11, "show_progress": False}
    base.update(extra)
    return base


# --- GridEnvironment -------------------------------------------------------


def test_grid_cell_claim_write_write_race_is_detected():
    class Claimer(am.Agent):
        def step(self):
            self.model.grid.move_agent(self.id, Position((2, 2), "grid"))

    class Model(am.Model):
        def setup(self):
            self.grid = GridEnvironment(self, size=5)
            self.add_agents(2, agent_class=Claimer)
            self.grid.add_agent_from_id(0, (0, 0))
            self.grid.add_agent_from_id(1, (4, 4))

        def step(self):
            self.activate_agents("sequential")

    res = Model(_params()).run(contract="check")
    cert = res["contract"][0]
    assert not cert.ok
    env_viols = cert.environment_violations()
    match = [
        v for v in env_viols
        if v.env_kind == "grid" and v.target_key == ("cell", (2, 2)) and v.kind == "activation_race"
    ]
    assert match
    assert set(match[0].ids) == {0, 1}
    assert match[0].agent_id == 1


def test_grid_read_after_move_neighbor_and_occupancy_queries():
    class MoverReader(am.Agent):
        def step(self):
            if self.id == 0:
                self.model.grid.move_agent(0, Position((1, 2), "grid"))
            else:
                _ = self.model.grid.get_neighbors(1, radius=1)

    class Model(am.Model):
        def setup(self):
            self.grid = GridEnvironment(self, size=5)
            self.add_agents(2, agent_class=MoverReader)
            self.grid.add_agent_from_id(0, (0, 0))
            self.grid.add_agent_from_id(1, (2, 2))

        def step(self):
            self.activate_agents("sequential")

    cert = Model(_params()).run(contract="check")["contract"][0]
    assert not cert.ok
    match = [
        v for v in cert.environment_violations()
        if v.env_kind == "grid" and v.target_key == ("cell", (1, 2))
    ]
    assert match
    assert match[0].agent_id == 1
    assert "read-after-write" in match[0].detail

    class OccupancyReader(am.Agent):
        def step(self):
            if self.id == 0:
                self.model.grid.move_agent(0, Position((3, 3), "grid"))
            else:
                _ = self.model.grid.get_random_empty_cell()
                _ = self.model.grid.empty_positions()
                _ = self.model.grid.get_agent_at_pos((3, 3))
                _ = self.model.grid.get_empty_cells_in_radius((3, 2), 1)

    class OccModel(am.Model):
        def setup(self):
            self.grid = GridEnvironment(self, size=5)
            self.add_agents(2, agent_class=OccupancyReader)
            self.grid.add_agent_from_id(0, (0, 0))
            self.grid.add_agent_from_id(1, (4, 4))

        def step(self):
            self.activate_agents("sequential")

    occ_cert = OccModel(_params()).run(contract="check")["contract"][0]
    occ_targets = {v.target_key for v in occ_cert.environment_violations()}
    assert ("occupancy", "*") in occ_targets
    assert ("cell", (3, 3)) in occ_targets


def test_grid_remove_and_unswept_conflicts():
    class UnsweptRawModel(am.Model):
        def setup(self):
            self.grid = GridEnvironment(self, size=5)
            self.add_agents(2)
            self.grid.add_agent_from_id(0, (0, 0))
            self.grid.add_agent_from_id(1, (1, 1))

        def step(self):
            self.grid.remove_agent_from_pos((0, 0))
            _ = self.grid.get_agent_at_pos((0, 0))
            self.grid.add_agent_from_id(1, (2, 2))
            self.grid.move_agent(0, Position((2, 2), "grid"))

    cert = UnsweptRawModel(_params()).run(contract="check")["contract"][0]
    assert not cert.ok
    kinds_targets = {(v.kind, v.env_kind, v.target_key) for v in cert.environment_violations()}
    assert ("read_after_write", "grid", ("cell", (0, 0))) in kinds_targets
    assert ("duplicate_write", "grid", ("cell", (2, 2))) in kinds_targets


def test_grid_disjoint_moves_cyclic_swap_and_pure_geometry_are_clean():
    class CyclicModel(am.Model):
        def setup(self):
            self.grid = GridEnvironment(self, size=6)
            self.add_agents(2, wealth=[10, 20])
            self.grid.add_agent_from_id(0, (0, 0))
            self.grid.add_agent_from_id(1, (5, 5))

        def step(self):
            # Pure geometry calls do not emit env events.
            _ = self.grid.get_neighbors((0, 0), include_diagonal=True)
            _ = self.grid.get_distance((0, 0), (5, 5))
            # Cyclic vacate + claim with no intervening reads is clean.
            self.grid.move_agent(0, Position((5, 5), "grid"))
            self.grid.move_agent(1, Position((0, 0), "grid"))

    res = CyclicModel(_params()).run(contract="check")
    assert res["contract"][0].clean

    # Reading grid position does not taint unrelated column writes.
    class UnrelatedModel(am.Model):
        def setup(self):
            self.grid = GridEnvironment(self, size=6)
            self.add_agents(2, wealth=[1, 2])
            self.grid.add_agent_from_id(0, (0, 0))
            self.grid.add_agent_from_id(1, (5, 5))

        def step(self):
            _ = self.grid.get_neighbors(0, radius=1)
            self.agents.wealth = self.agents.wealth + 1

    unrel = UnrelatedModel(_params()).run(contract="check")
    assert unrel["contract"][0].clean


# --- SpaceEnvironment ------------------------------------------------------


def test_space_read_after_move_and_same_agent_write_conflicts():
    class SpaceMoverReader(am.Agent):
        def step(self):
            if self.id == 0:
                self.model.space.move_agent(0, Position((1.0, 1.0), "space"))
            else:
                _ = self.model.space.get_neighbors(1, radius=2.0)

    class Model(am.Model):
        def setup(self):
            self.space = SpaceEnvironment(self, bounds=[(0.0, 10.0), (0.0, 10.0)])
            self.add_agents(2, agent_class=SpaceMoverReader)
            self.space.set_position([0, 1], [[0.0, 0.0], [1.5, 1.5]])

        def step(self):
            self.activate_agents("sequential")

    cert = Model(_params()).run(contract="check")["contract"][0]
    assert not cert.ok
    assert any(
        v.env_kind == "space" and v.target_key == ("positions", "*")
        for v in cert.environment_violations()
    )

    class DoubleMoveUnswept(am.Model):
        def setup(self):
            self.space = SpaceEnvironment(self, bounds=[(0.0, 10.0), (0.0, 10.0)])
            self.add_agents(2)
            self.space.set_position([0, 1], [[0.0, 0.0], [1.0, 1.0]])

        def step(self):
            self.space.set_position([0], [[2.0, 2.0]])
            self.space.move_agent(0, Position((3.0, 3.0), "space"))
            _ = self.space.positions_array()

    unswept_cert = DoubleMoveUnswept(_params()).run(contract="check")["contract"][0]
    kt = {(v.kind, v.env_kind, v.target_key) for v in unswept_cert.environment_violations()}
    assert ("duplicate_write", "space", ("agent", 0)) in kt
    assert ("read_after_write", "space", ("positions", "*")) in kt


def test_space_staged_and_coordinate_distance_are_clean():
    class StagedSpace(am.Model):
        def setup(self):
            self.space = SpaceEnvironment(self, bounds=[(0.0, 10.0), (0.0, 10.0)])
            self.add_agents(4)
            self.space.set_position(np.arange(4), np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]))

        def step(self):
            _ = self.space.get_distance((0.0, 0.0), (1.0, 1.0))
            ids, pos = self.space.positions_array()
            self.space.set_position(ids, np.clip(pos + 0.1, 0.0, 10.0))

    assert StagedSpace(_params()).run(contract="check")["contract"][0].clean


# --- NetworkEnvironment & CSR Network -------------------------------------


def test_network_env_edges_nodes_attrs_and_move_conflicts():
    class NetRacer(am.Agent):
        def step(self):
            if self.id == 0:
                self.model.net.add_edge(0, 2, as_node=True)
                self.model.net.set_node_attr(0, "label", "infected", as_node=True)
            else:
                _ = self.model.net.get_neighbors(0, as_node=True)
                _ = self.model.net.get_degree(0, as_node=True)
                _ = self.model.net.edges
                _ = self.model.net.get_node_attr(0, "label", as_node=True)

    class Model(am.Model):
        def setup(self):
            g = nx.path_graph(4)
            self.net = NetworkEnvironment(self, g)
            self.add_agents(2, agent_class=NetRacer, node_id=[0, 1])

        def step(self):
            self.activate_agents("sequential")

    cert = Model(_params()).run(contract="check")["contract"][0]
    assert not cert.ok
    targets = {v.target_key for v in cert.environment_violations() if v.env_kind == "network"}
    assert ("adj", 0) in targets
    assert ("edges", "*") in targets
    assert ("node_attr", (0, "label")) in targets

    class NodeAttrWAW(am.Model):
        def setup(self):
            self.net = NetworkEnvironment(self, nx.path_graph(3))
            self.add_agents(2, node_id=[0, 1])

        def step(self):
            self.net.add_node(9, tag="a")
            _ = self.net.nodes
            self.net.set_node_attr(0, "tag", "x", as_node=True)
            self.net.set_node_attr(0, "tag", "y", as_node=True)
            self.net.move_agent(0, Position((2,), "network"))
            _ = self.net.get_neighbors(1)

    waw_cert = NodeAttrWAW(_params()).run(contract="check")["contract"][0]
    kt = {(v.kind, v.env_kind, v.target_key) for v in waw_cert.environment_violations()}
    assert ("read_after_write", "network", ("nodes", "*")) in kt
    assert ("duplicate_write", "network", ("node_attr", (0, "tag"))) in kt
    assert ("read_after_write", "network", ("node_agents", 2)) in kt


def test_network_env_disjoint_edges_to_same_hub_without_reader_are_clean():
    class HubBuilder(am.Model):
        def setup(self):
            g = nx.Graph()
            g.add_nodes_from([0, 1, 2])
            self.net = NetworkEnvironment(self, g)
            self.add_agents(3, node_id=[0, 1, 2])

        def step(self):
            self.net.add_edge(0, 1, as_node=True)
            self.net.add_edge(0, 2, as_node=True)

    assert HubBuilder(_params()).run(contract="check")["contract"][0].clean


def test_csr_network_edge_conflicts_and_staged_clean():
    class CSRRacer(am.Model):
        def setup(self):
            self.add_agents(4, score=np.ones(4, dtype=np.int64))
            self.net = Network(self, [0, 1], [1, 2])

        def step(self):
            self.net.add_edges([2], [3])
            self.net.add_edges([2], [3])
            _ = self.net.neighbors(2)
            _ = self.net.count()
            _ = self.net.sum("score")

    cert = CSRRacer(_params()).run(contract="check")["contract"][0]
    kt = {(v.kind, v.env_kind, v.target_key) for v in cert.environment_violations()}
    assert ("duplicate_write", "network", ("edge", (2, 3))) in kt
    assert ("read_after_write", "network", ("adj", 2)) in kt
    assert ("read_after_write", "network", ("topology", "*")) in kt

    class CSRStaged(am.Model):
        def setup(self):
            self.add_agents(4, score=np.ones(4, dtype=np.int64))
            self.net = Network(self, [0, 1], [1, 2])

        def step(self):
            nbr_sum = self.net.sum("score")
            _ = self.net.neighbors(0)
            self.net.add_edges([2], [3])
            self.agents.set(score=nbr_sum.astype(np.int64))

    assert CSRStaged(_params()).run(contract="check")["contract"][0].clean


# --- modes, parity, serialization -----------------------------------------


def test_env_contract_modes_parity_and_serialization(tmp_path: Path):
    class Claimer(am.Agent):
        def step(self):
            self.model.grid.move_agent(self.id, Position((2, 2), "grid"))

    class Model(am.Model):
        def setup(self):
            self.grid = GridEnvironment(self, size=5)
            self.add_agents(2, agent_class=Claimer)
            self.grid.add_agent_from_id(0, (0, 0))
            self.grid.add_agent_from_id(1, (4, 4))

        def step(self):
            self.activate_agents("sequential")

    off_model = Model(_params())
    off_res = off_model.run(contract="off")
    assert off_model.contract_certificates == []

    chk_res = Model(_params()).run(contract="check")
    assert chk_res.agents.schema == off_res.agents.schema
    assert chk_res.agents.to_dict(as_series=False) == off_res.agents.to_dict(as_series=False)
    cert = chk_res["contract"][0]
    assert any("GridEnvironment" in item for item in cert.observed_scope)
    assert any("NetworkEnvironment.graph" in item for item in cert.assumptions)

    dest = tmp_path / "env_contract"
    RunResults({"contract": [cert], "info": {"steps": 1}}).save(dest)
    loaded = RunResults.load(dest)["contract"][0]
    env_payload = [v for v in loaded["violations"] if v["env_kind"] is not None]
    assert env_payload
    assert env_payload[0]["env_kind"] == "grid"
    assert env_payload[0]["target_key"] == ["cell", [2, 2]]
    assert env_payload[0]["agent_id"] in (0, 1)

    with pytest.raises(ContractViolationError):
        Model(_params()).run(contract="raise")

    with pytest.warns(UserWarning, match="activation_race"):
        Model(_params()).run(contract="warn")


def test_external_model_contract_benchmark_smoke():
    path = ROOT / "benchmarks" / "run_contract_external_benchmark.py"
    spec = importlib.util.spec_from_file_location("run_contract_external_benchmark", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    report = mod.run_benchmark(n_agents=36, steps=3, repeats=1, seed=7)
    s = report["summary"]
    assert s["tp"] == 5, report["cases"]
    assert s["tn"] == 5, report["cases"]
    assert s["fp"] == 0, report["cases"]
    assert s["fn"] == 0, report["cases"]
    assert s["precision"] == 1.0
    assert s["recall"] == 1.0
