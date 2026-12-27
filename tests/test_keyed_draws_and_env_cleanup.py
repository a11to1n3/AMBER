"""Tests for public vectorized keyed draws (#236) and environment cleanup hooks (#244)."""

from __future__ import annotations

import copy

import networkx as nx
import numpy as np
import polars as pl
import pytest

import ambr as am
from ambr import GPU_AVAILABLE, compare_modes, execution, to_host
from ambr.environments import GridEnvironment, NetworkEnvironment, Position, SpaceEnvironment
from ambr.network import Network
from ambr.population import Population

needs_gpu = pytest.mark.skipif(not GPU_AVAILABLE, reason="requires CuPy and a CUDA device")


def _emulate_gpu(monkeypatch):
    monkeypatch.setattr(execution, "require_gpu", lambda: None)
    monkeypatch.setattr(execution, "get_array_module", lambda _: np)
    monkeypatch.setattr(execution, "to_device", np.copy)
    monkeypatch.setattr(execution, "to_host", np.copy)
    monkeypatch.setattr(execution, "make_device_rng", np.random.default_rng)
    monkeypatch.setattr(execution, "synchronize", lambda: None)


@pytest.fixture(params=["cpu", "emulated", pytest.param("gpu", marks=needs_gpu)])
def device(request, monkeypatch):
    if request.param != "emulated":
        return request.param
    _emulate_gpu(monkeypatch)
    return "gpu"


# ---------------------------------------------------------------------------
# #236: Public vectorized keyed draws (view.draw(event, index=0))
# ---------------------------------------------------------------------------


def test_view_draw_matches_agent_draw_bit_for_bit(device):
    recorded_oop: dict[tuple[int, str, int], float] = {}
    recorded_vec: dict[tuple[int, str, int], float] = {}

    class Drawer(am.Agent):
        def step(self):
            recorded_oop[(self.id, "earn", 0)] = self.draw("earn")
            recorded_oop[(self.id, "earn", 2)] = self.draw("earn", index=2)
            recorded_oop[(self.id, "move", 0)] = self.draw("move")

    class OOPModel(am.Model):
        def setup(self):
            self.add_agents(8, agent_class=Drawer, energy=1)

        def step_oop(self):
            self.activate_agents("random")
            if self.t == 0:
                self.remove_agents(ids=[1, 4, 6])

    class VecModel(am.Model):
        def setup(self):
            self.add_agents(8, energy=np.ones(8, dtype=np.int64))

        def step_vectorized(self):
            ids = np.asarray(to_host(self.agents.array("id")), dtype=np.int64).tolist()
            d0 = np.asarray(to_host(self.agents.draw("earn")), dtype=np.float64)
            d2 = np.asarray(to_host(self.agents.draw("earn", 2)), dtype=np.float64)
            dm = np.asarray(to_host(self.agents.draw("move", index=0)), dtype=np.float64)
            assert d0.dtype == np.float64
            assert bool(np.all((d0 >= 0.0) & (d0 < 1.0)))
            for aid, v0, v2, vm in zip(ids, d0.tolist(), d2.tolist(), dm.tolist()):
                recorded_vec[(aid, "earn", 0)] = v0
                recorded_vec[(aid, "earn", 2)] = v2
                recorded_vec[(aid, "move", 0)] = vm
            if self.t == 0:
                # Non-contiguous IDs on step 1 test post-removal parity.
                self.remove_agents(ids=[1, 4, 6])

    OOPModel({"seed": 42, "show_progress": False}).run(steps=2, mode="oop")
    VecModel({"seed": 42, "show_progress": False}).run(steps=2, device=device)

    assert recorded_vec == recorded_oop


def test_view_draw_filtered_scatter_empty_and_validation(device):
    class Harness(am.Model):
        def setup(self):
            self.add_agents(6, group=np.array([0, 1, 0, 1, 0, 1], dtype=np.int64))

        def step_vectorized(self):
            full = np.asarray(to_host(self.agents.draw("evt")), dtype=np.float64)
            sub_view = self.agents.where(pl.col("group") == 1)
            sub = np.asarray(to_host(sub_view.draw("evt")), dtype=np.float64)
            assert np.array_equal(sub, full[[1, 3, 5]])

            scat = np.asarray(to_host(self.agents.at[[4, 2, 4]].draw("evt")), dtype=np.float64)
            assert np.array_equal(scat, full[[4, 2, 4]])

            empty_sub = self.agents.where(pl.col("group") == 99)
            empty_draws = to_host(empty_sub.draw("evt"))
            assert empty_draws.shape == (0,)
            assert empty_draws.dtype == np.float64

            self.remove_agents(mask=np.ones(len(self.agents), dtype=bool))
            self.flush_population_changes()
            extinct = to_host(self.agents.draw("evt"))
            assert extinct.shape == (0,)
            assert extinct.dtype == np.float64

    m = Harness({"seed": 7, "show_progress": False})
    m.run(steps=1, device=device)

    with pytest.raises(ValueError, match="non-empty string"):
        m.agents.draw("")
    with pytest.raises(ValueError, match="non-empty string"):
        m.agents.draw(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bool"):
        m.agents.draw("evt", index=True)
    with pytest.raises(TypeError):
        m.agents.draw("evt", index=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative"):
        m.agents.draw("evt", index=-1)


@pytest.mark.parametrize("use_real_gpu", [False, pytest.param(True, marks=needs_gpu)])
def test_view_draw_preserves_gpu_device_residency(monkeypatch, use_real_gpu):
    if not use_real_gpu:
        _emulate_gpu(monkeypatch)

    orig_replace = Population.replace_frame
    orig_sync = execution.sync_all_device_columns
    state = {"after_setup": False, "in_run_step": False}
    counts = {"in_step_replace": 0, "in_step_sync": 0, "after_setup_replace": 0}

    def spy_replace(self, df, columns=None, *, changed=None):
        if state["after_setup"]:
            counts["after_setup_replace"] += 1
        if state["in_run_step"]:
            counts["in_step_replace"] += 1
        return orig_replace(self, df, columns, changed=changed)

    def spy_sync(model, *, dirty_only=False):
        if state["in_run_step"]:
            counts["in_step_sync"] += 1
        return orig_sync(model, dirty_only=dirty_only)

    class ResidentDrawBirthDeath(am.Model):
        def setup(self):
            self.add_agents(12, energy=np.full(12, 2, dtype=np.int64))
            state["after_setup"] = True

        def run_step(self):
            state["in_run_step"] = True
            try:
                return super().run_step()
            finally:
                state["in_run_step"] = False

        def step_vectorized(self):
            if len(self.agents) == 0:
                return
            u_die = self.agents.draw("die")
            u_birth = self.agents.draw("birth")
            self.agents.energy = self.agents.energy - 1
            dying = u_die < 0.35
            self.remove_agents(mask=dying)
            n_births = int(to_host((u_birth < 0.45).sum()).item())
            if n_births > 0:
                self.spawn_agents(n_births, energy=2)

    cpu_res = ResidentDrawBirthDeath({"seed": 19, "show_progress": False}).run(steps=6, device="cpu")

    state["after_setup"] = False
    state["in_run_step"] = False
    counts["in_step_replace"] = 0
    counts["in_step_sync"] = 0
    counts["after_setup_replace"] = 0
    monkeypatch.setattr(Population, "replace_frame", spy_replace)
    monkeypatch.setattr(execution, "sync_all_device_columns", spy_sync)
    monkeypatch.setattr("ambr.model.sync_all_device_columns", spy_sync)
    gpu_res = ResidentDrawBirthDeath({"seed": 19, "show_progress": False}).run(steps=6, device="gpu")

    assert counts == {"in_step_replace": 0, "in_step_sync": 0, "after_setup_replace": 1}
    assert gpu_res.agents.equals(cpu_res.agents)


def test_compare_modes_using_public_agents_draw(monkeypatch):
    class DrawerAgent(am.Agent):
        def setup(self):
            self.energy = 2

        def step(self):
            if self.draw("die") < 0.3:
                self.model.remove_agents(self)
                return
            self.energy = self.energy - 1
            if self.draw("birth") < 0.4:
                self.model.spawn_agents(1, energy=3)

    class DualDrawModel(am.Model):
        def setup(self):
            n = int(self.p.n)
            if self.mode == "oop":
                self.add_agents(n, agent_class=DrawerAgent, energy=np.full(n, 2, dtype=np.int64))
            else:
                self.add_agents(n, energy=np.full(n, 2, dtype=np.int64))

        def step_oop(self):
            self.activate_agents("random")

        def step_vectorized(self):
            if len(self.agents) == 0:
                return
            u_die = self.agents.draw("die")
            u_birth = self.agents.draw("birth")
            dying = u_die < 0.3
            survivors = ~dying
            self.agents.energy = self.agents.energy - 1
            self.remove_agents(mask=dying)
            n_births = int(to_host((u_birth[survivors] < 0.4).sum()).item())
            if n_births > 0:
                self.spawn_agents(n_births, energy=3)

    _emulate_gpu(monkeypatch)
    monkeypatch.setattr("ambr.compare.GPU_AVAILABLE", True)
    report = compare_modes(
        DualDrawModel,
        {"n": 14, "steps": 5},
        against=[
            {"name": "vectorized", "device": "cpu", "mode": "vectorized"},
            {"name": "emulated_gpu", "device": "gpu", "mode": "vectorized"},
        ],
        reference="oop",
    )
    assert report.agree, report.describe()


def test_contract_check_clean_with_vectorized_agents_draw():
    class DrawCheckModel(am.Model):
        def setup(self):
            self.add_agents(6, energy=np.full(6, 3, dtype=np.int64))

        def step_vectorized(self):
            u = self.agents.draw("step_draw")
            self.agents.energy = self.agents.energy - 1
            self.remove_agents(mask=u < 0.25)

    res = DrawCheckModel({"seed": 5, "show_progress": False}).run(steps=2, contract="check")
    cert = res["contract"][0]
    assert cert.ok
    assert cert.clean
    assert all(v.kind != "premise_p3_violation" for v in cert.violations)


# ---------------------------------------------------------------------------
# #244: Environment & Network auto-cleanup hooks on Model.remove_agents()
# ---------------------------------------------------------------------------


def test_grid_environment_auto_cleanup_and_direct_remove():
    class GridPopModel(am.Model):
        def setup(self):
            self.grid = GridEnvironment(self, size=(4, 4))
            self.add_agents(4, energy=np.array([1, 2, 3, 4], dtype=np.int64))
            for i in range(4):
                self.grid.add_agent_from_id(i, (i, 0))

        def step_vectorized(self):
            if self.t == 0:
                # Queue a move for agent 1 and remove agent 1 in the same step.
                self.grid.move_agent(1, Position((1, 2), "grid"))
                self.remove_agents(ids=[0, 1])

    m = GridPopModel({"seed": 1, "show_progress": False})
    res = m.run(steps=1, contract="check")
    cert = res["contract"][0]
    assert cert.ok
    assert cert.clean
    assert cert.environment_violations() == []
    assert m.grid.get_agent_at_pos((0, 0)) is None
    assert m.grid.get_agent_at_pos((1, 0)) is None
    assert m.grid.get_agent_at_pos((1, 2)) is None
    assert m.grid.get_agent_at_pos((2, 0)) == 2
    assert len(m.grid.empty_positions()) == 14
    assert 0 not in m.grid.get_neighbors((1, 0))

    # Direct bulk remove_agents is idempotent.
    assert m.grid.remove_agents([2, 2, 999]) == 1
    assert m.grid.get_agent_at_pos((2, 0)) is None
    assert m.grid.remove_agents([2, 999]) == 0


def test_space_environment_auto_cleanup_and_direct_remove():
    class SpacePopModel(am.Model):
        def setup(self):
            self.add_agents(4, energy=np.ones(4, dtype=np.int64))
            self.space = SpaceEnvironment(self, bounds=[(0.0, 10.0), (0.0, 10.0)])
            self.space.set_position([0, 1, 2, 3], [[1, 1], [1.2, 1], [5, 5], [5.2, 5]])

        def step_vectorized(self):
            if self.t == 0:
                self.remove_agents(mask=[True, False, False, True])

    m = SpacePopModel({"seed": 2, "show_progress": False})
    res = m.run(steps=1, contract="check")
    cert = res["contract"][0]
    assert cert.ok and cert.clean
    assert cert.environment_violations() == []
    ids, pos = m.space.positions_array()
    assert ids.tolist() == [1, 2]
    assert pos.shape == (2, 2)
    assert m.space.get_neighbors(1, radius=1.0) == [1]
    assert m.space.get_distance(0, 1) == float("inf")

    assert m.space.remove_agents([1, 1, 99]) == 1
    assert m.space.remove_agents([1, 99]) == 0
    ids, _ = m.space.positions_array()
    assert ids.tolist() == [2]


def test_network_environment_auto_cleanup_and_remove_nodes():
    class NetEnvPopModel(am.Model):
        def setup(self):
            self.add_agents(4, energy=np.ones(4, dtype=np.int64))
            g = nx.path_graph(4)
            self.net_env = NetworkEnvironment(self, g)
            self.agents.node_id = np.array([0, 1, 2, 3], dtype=np.int64)

        def step_vectorized(self):
            if self.t == 0:
                self.remove_agents(ids=[0, 2])

    m = NetEnvPopModel({"seed": 3, "show_progress": False})
    res = m.run(steps=1, contract="check")
    cert = res["contract"][0]
    assert cert.ok and cert.clean
    assert cert.environment_violations() == []
    # Shared graph nodes preserved by default.
    assert sorted(m.net_env.nodes) == [0, 1, 2, 3]
    assert m.net_env.get_neighbors(1) == []
    assert m.net_env.get_degree(1) == 2

    # Direct remove_agents unplaces without dropping nodes by default.
    assert m.net_env.remove_agents([1, 1, 99]) == 1
    assert sorted(m.net_env.nodes) == [0, 1, 2, 3]
    assert m.agents_df.filter(pl.col("id") == 1)["node_id"].item() is None

    # remove_nodes=True drops occupied nodes too.
    assert m.net_env.remove_agents([3], remove_nodes=True) == 1
    assert 3 not in m.net_env.nodes


def test_csr_network_auto_cleanup_and_direct_remove(device):
    class CSRPopModel(am.Model):
        def setup(self):
            self.add_agents(5, val=np.array([1, 2, 3, 4, 5], dtype=np.int64))
            self.net = Network(self, [0, 1, 2, 3], [1, 2, 3, 4])

        def step_vectorized(self):
            if self.t == 0:
                self.remove_agents(ids=[2])

    m = CSRPopModel({"seed": 4, "show_progress": False})
    res = m.run(steps=1, device=device, contract="check")
    cert = res["contract"][0]
    assert cert.ok and cert.clean
    assert cert.environment_violations() == []
    # Edges (1,2) and (2,3) pruned; (0,1) and (3,4) remain.
    assert m.net.num_edges == 2
    assert sorted(m.net.to_networkx().edges()) == [(0, 1), (3, 4)]
    assert m.net.neighbors(1) == [0]
    assert m.net.neighbors(3) == [4]
    sums = np.asarray(to_host(m.net.sum("val")))
    assert sums.tolist() == [2, 1, 5, 4]

    # Direct remove_agents is idempotent.
    assert m.net.remove_agents([0, 0, 99]) == 1
    assert m.net.num_edges == 1
    assert m.net.remove_agents([0, 99]) == 0


def test_compare_modes_with_grid_and_deaths():
    class Mover(am.Agent):
        def setup(self):
            self.energy = 2

        def step(self):
            if self.draw("die") < 0.4:
                self.model.remove_agents(self)
                return
            self.energy = self.energy - 1

    class GridCompare(am.Model):
        def setup(self):
            self.grid = GridEnvironment(self, size=(5, 5))
            n = int(self.p.n)
            if self.mode == "oop":
                self.add_agents(n, agent_class=Mover, energy=np.full(n, 2, dtype=np.int64))
            else:
                self.add_agents(n, energy=np.full(n, 2, dtype=np.int64))
            for i in range(n):
                self.grid.add_agent_from_id(i, (i % 5, i // 5))

        def step_oop(self):
            self.activate_agents("random")

        def step_vectorized(self):
            if len(self.agents) == 0:
                return
            dying = self.agents.draw("die") < 0.4
            self.agents.energy = self.agents.energy - 1
            self.remove_agents(mask=dying)

    report = compare_modes(
        GridCompare,
        {"n": 10, "steps": 3},
        against=["vectorized"],
        reference="oop",
        state=lambda m: {"empty": sorted(m.grid.empty_positions())},
    )
    assert report.agree, report.describe()


def test_unhashable_grid_environment_cleanup_and_deepcopy():
    class UnhashableGrid(GridEnvironment):
        __hash__ = None

    class UnhashableModel(am.Model):
        def setup(self):
            self.grid = UnhashableGrid(self, size=(4, 4))
            self.add_agents(3, energy=np.array([1, 2, 3], dtype=np.int64))
            self.grid.add_agent_from_id(0, (0, 0))
            self.grid.add_agent_from_id(1, (1, 1))
            self.grid.add_agent_from_id(2, (2, 2))

    m = UnhashableModel({"seed": 5, "show_progress": False})
    m.setup()
    copied = copy.deepcopy(m)

    m.remove_agents(ids=[1])
    assert m.agents_df["id"].to_list() == [0, 2]
    assert m.agents_df["grid_position"].to_list() == [(0, 0), (2, 2)]
    assert m.grid.get_agent_at_pos((1, 1)) is None

    # The deep copy tracks its own unhashable environment instance.
    copied.remove_agents(ids=[0])
    assert copied.agents_df["id"].to_list() == [1, 2]
    assert copied.agents_df["grid_position"].to_list() == [(1, 1), (2, 2)]
    assert copied.grid.get_agent_at_pos((0, 0)) is None


def test_view_draw_column_not_shadowed_by_keyed_draw():
    m = am.Model({"seed": 11, "show_progress": False})
    m.add_agents(3, agent_class=am.Agent, draw=[10, 20, 30])

    assert m.agents.draw.to_list() == [10, 20, 30]
    assert m.agents.where(pl.col("draw") >= 20).draw.to_list() == [20, 30]
    assert m.agents.at[[2, 0]].draw.to_list() == [30, 10]
    assert m.agents.numpy("draw").tolist() == [10, 20, 30]

    m.agents.draw = [1, 2, 3]
    assert m.agents.draw.to_list() == [1, 2, 3]

    # A model without a ``draw`` column uses the keyed draw method.
    plain = am.Model({"seed": 11, "show_progress": False})
    plain.add_agents(2, agent_class=am.Agent)
    arr = plain.agents.draw("move")
    assert arr.dtype == np.float64 and arr.shape == (2,)
    assert arr.tolist() == [a.draw("move") for a in plain.agents]
