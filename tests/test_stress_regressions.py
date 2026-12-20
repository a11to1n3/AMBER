"""Stress and regression tests covering core exports, GPU ops, RNG parity, and edge cases."""

from __future__ import annotations

import math
import subprocess
import sys

import networkx as nx
import numpy as np
import polars as pl
import pytest

import ambr as am


def test_public_exports_include_viewer_and_lazy_imports():
    assert "animate" in am.__all__
    assert "Recording" in am.__all__
    missing = [name for name in am.__all__ if not hasattr(am, name)]
    assert not missing, f"Missing __all__ attributes: {missing}"

    code = (
        "import sys, ambr\n"
        "assert 'ambr.viz' not in sys.modules\n"
        "assert 'ambr.viewer' not in sys.modules\n"
        "assert 'mesa' not in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_array_kernel_model_cpu_device_info():
    class Drift(am.ArrayKernelModel):
        def init_state(self, xp, n, rng, p):
            return {"x": rng.random(n, dtype=xp.float32)}

        def step_state(self, xp, state, rng, p):
            state["x"] = state["x"] + 0.01
            return state

        def metrics(self, xp, state):
            return {"mean_x": float(am.to_host(state["x"].mean()))}

    res = Drift({"n": 64, "steps": 2, "seed": 1}).run(prefer_gpu=False)
    assert res.info["array_module"] == "numpy"
    assert res.info["device"] == "cpu"


def test_keyed_device_rng_choice_tuple_size_numpy():
    from ambr.gpu import make_keyed_device_rng

    rng = make_keyed_device_rng(seed=123, xp=np)
    rng.begin_step(5)
    rng.set_agent_keys(None)

    got = rng.choice(10, size=(3, 4))
    assert got.shape == (3, 4)
    assert int(got.min()) >= 0 and int(got.max()) < 10

    uniq = rng.choice(10, size=(2, 3), replace=False)
    assert uniq.shape == (2, 3)
    assert np.unique(uniq).size == 6

    empty = rng.choice(10, size=(0, 3))
    assert empty.shape == (0, 3)

    pool = np.arange(100, 110)
    empty_pool = rng.choice(pool, size=(0, 2))
    assert empty_pool.shape == (0, 2)

    with pytest.raises(ValueError, match="cannot sample"):
        rng.choice(4, size=(2, 3), replace=False)


def test_autobatch_big_int_comparison_and_subset_fallback(monkeypatch):
    monkeypatch.setattr("ambr._auto_batch._interpreter_instrumented", lambda: False)

    class BigCmpAgent(am.Agent):
        def setup(self):
            self.big = (1 << 53) + 1 if self.id == 10 else 10
            self.eq = False

        def step(self):
            self.eq = self.big == 9007199254740992.0

    class BigCmpModel(am.Model):
        def setup(self):
            self.add_agents(80, agent_class=BigCmpAgent)

        def step(self):
            self.agents.step()

    batched = BigCmpModel({"steps": 1, "seed": 1, "show_progress": False}).run(auto_batch=True)
    loop = BigCmpModel({"steps": 1, "seed": 1, "show_progress": False}).run(auto_batch=False)
    assert batched.agents.sort("id").equals(loop.agents.sort("id"))
    assert batched.info["auto_batch"]["batches"] == 0
    assert any(fb["kind"] == "column_data" for fb in batched.info["auto_batch"]["fallbacks"])

    class IncAgent(am.Agent):
        def setup(self):
            self.x = self.id

        def step(self):
            self.x += 1

    class SubsetModel(am.Model):
        def setup(self):
            self.add_agents(100, agent_class=IncAgent)

        def step(self):
            self.agents.where(self.agents.x >= 10).step()

    sub = SubsetModel({"steps": 1, "seed": 1, "show_progress": False}).run(auto_batch=True)
    assert any(fb["kind"] == "agent_selection" for fb in sub.info["auto_batch"]["fallbacks"])


def test_device_column_numpy_backed_operations():
    from ambr.device_columns import DeviceColumn

    class _FakeEx:
        def __init__(self, cols):
            self.exposed_frame = None
            self.device_columns = cols

    class _FakeModel:
        def __init__(self, cols):
            self._ex = _FakeEx(cols)

        def _contract_record_borrow(self, name):
            pass

    from unittest.mock import patch

    cols = {
        "w": np.array([1, 2, 3, 4], dtype=np.int64),
        "f": np.array([1.0, 3.0, 5.0, 7.0], dtype=np.float64),
        "empty": np.array([], dtype=np.float64),
    }
    m = _FakeModel(cols)
    with patch("ambr.device_columns.active_execution", return_value=m._ex):
        w = DeviceColumn(m, "w")
        f = DeviceColumn(m, "f")
        empty = DeviceColumn(m, "empty")

        assert len(w) == 4
        assert w.min() == 1 and w.max() == 4
        assert w.sum() == 10 and w.mean() == 2.5
        assert f.std() == pytest.approx(math.sqrt(20 / 3))
        assert w.to_list() == [1, 2, 3, 4]
        assert empty.sum() == 0
        assert empty.mean() is None
        assert empty.min() is None
        assert empty.max() is None
        assert empty.std() is None
        assert np.array_equal((w + 1), np.array([2, 3, 4, 5]))
        assert np.array_equal((10 - w), np.array([9, 8, 7, 6]))
        assert np.array_equal((w * 2), np.array([2, 4, 6, 8]))
        assert np.array_equal((w + f), np.array([2.0, 5.0, 8.0, 11.0]))
        assert np.array_equal((w < f), np.array([False, True, True, True]))
        assert np.array_equal(((w > 1) & (w < 4)), np.array([False, True, True, False]))
        assert np.array_equal(((w == 1) | (w == 4)), np.array([True, False, False, True]))
        assert np.array_equal((-w), np.array([-1, -2, -3, -4]))
        assert np.array_equal(abs(-w), np.array([1, 2, 3, 4]))
        assert np.array_equal((w + pl.Series([10, 10, 10, 10])), np.array([11, 12, 13, 14]))


def test_mesa_columns_rollback_and_empty():
    mesa = pytest.importorskip("mesa")
    from ambr.mesa import columns

    class _Agent(mesa.Agent):
        def __init__(self, model, w):
            super().__init__(model)
            self.w = w

    class _Model(mesa.Model):
        def __init__(self):
            super().__init__(rng=1)
            for i in range(6):
                _Agent(self, i)

    m = _Model()
    before = [a.w for a in m.agents]
    with pytest.raises(RuntimeError, match="abort"):
        with columns(m.agents, "w") as a:
            a.w = a.w + 100
            raise RuntimeError("abort")
    assert [a.w for a in m.agents] == before

    with columns([], "w") as a:
        assert len(a) == 0


@pytest.mark.skipif(not am.GPU_AVAILABLE, reason="requires CUDA + CuPy")
def test_gpu_device_column_ops_and_reductions():
    class GpuColModel(am.Model):
        def setup(self):
            self.add_agents(
                64,
                w=np.arange(64, dtype=np.int64),
                f=np.linspace(0.0, 6.3, 64),
            )

        def step_vectorized(self):
            w, f = self.agents.w, self.agents.f
            assert w.min() == 0 and w.max() == 63 and w.sum() == 63 * 32
            assert f.std() is not None and f.std() > 0
            assert len(w.to_list()) == 64
            self.agents.w = w + 1
            self.agents.w = self.agents.w - 1
            self.agents.f = (f * 2.0) - 1.0
            mask = (self.agents.w >= 10) & (self.agents.w < 20)
            assert len(self.agents.where(mask)) == 10
            assert int((self.agents.w >= self.agents.f).sum()) >= 0

    res = GpuColModel({"steps": 2, "seed": 1, "show_progress": False}).gpu().run()
    assert res.info["device"] == "gpu"
    assert res.agents["w"].sum() == 63 * 32


@pytest.mark.skipif(not am.GPU_AVAILABLE, reason="requires CUDA + CuPy")
def test_gpu_keyed_device_rng_tuple_choice_parity():
    import cupy as cp
    from ambr.gpu import make_keyed_device_rng

    r_np = make_keyed_device_rng(seed=99, xp=np)
    r_cp = make_keyed_device_rng(seed=99, xp=cp)
    for step in (0, 1):
        r_np.begin_step(step)
        r_cp.begin_step(step)
        r_np.set_agent_keys(None)
        r_cp.set_agent_keys(None)
        assert np.array_equal(r_np.choice(12, size=(3, 4)), cp.asnumpy(r_cp.choice(12, size=(3, 4))))
        assert np.array_equal(
            r_np.choice(12, size=(2, 3), replace=False),
            cp.asnumpy(r_cp.choice(12, size=(2, 3), replace=False)),
        )
        assert cp.asnumpy(r_cp.choice(12, size=(0, 3))).shape == (0, 3)

    ids = np.arange(30, dtype=np.int64)
    r_np.begin_step(2)
    r_cp.begin_step(2)
    r_np.set_agent_keys(ids)
    r_cp.set_agent_keys(cp.asarray(ids))
    assert np.array_equal(
        r_np.choice(30, size=(2, 3), replace=False),
        cp.asnumpy(r_cp.choice(30, size=(2, 3), replace=False)),
    )


@pytest.mark.skipif(not am.GPU_AVAILABLE, reason="requires CUDA + CuPy")
def test_gpu_scatter_add_and_max_all_dtypes():
    import cupy as cp
    from ambr.gpu import scatter_add, scatter_max

    rng = np.random.default_rng(7)
    idx = rng.integers(0, 10, size=200, dtype=np.int64)
    dtypes = [
        np.int8, np.int16, np.int32, np.int64,
        np.uint8, np.uint16, np.uint32, np.uint64,
        np.float32, np.float64,
    ]
    for dt in dtypes:
        if np.issubdtype(dt, np.floating):
            base_np = np.array([1.0, -2.5, 0.0, -0.0, np.nan, np.inf, -np.inf, 3.0, 4.0, 5.0], dtype=dt)
            vals_np = rng.normal(size=200).astype(dt)
            vals_np[5] = np.nan
        else:
            base_np = np.arange(10, dtype=dt)
            vals_np = rng.integers(0, 3, size=200).astype(dt)

        a_np = base_np.copy()
        a_cp = cp.asarray(base_np.copy())
        scatter_add(a_np, idx, vals_np)
        scatter_add(a_cp, cp.asarray(idx), cp.asarray(vals_np))
        got = cp.asnumpy(a_cp)
        if np.issubdtype(dt, np.floating):
            assert np.allclose(a_np, got, rtol=1e-5, atol=1e-5, equal_nan=True), f"scatter_add {dt}"
        else:
            assert np.array_equal(a_np, got), f"scatter_add {dt}"

        m_np = base_np.copy()
        m_cp = cp.asarray(base_np.copy())
        scatter_max(m_np, idx, vals_np)
        scatter_max(m_cp, cp.asarray(idx), cp.asarray(vals_np))
        got_m = cp.asnumpy(m_cp)
        if np.issubdtype(dt, np.floating):
            assert np.array_equal(m_np, got_m, equal_nan=True), f"scatter_max {dt}"
        else:
            assert np.array_equal(m_np, got_m), f"scatter_max {dt}"


@pytest.mark.skipif(not am.GPU_AVAILABLE, reason="requires CUDA + CuPy")
def test_gpu_network_and_memory_parity():
    class NetModel(am.Model):
        def setup(self):
            self.add_agents(20, x=np.arange(20, dtype=np.float64))
            g = nx.DiGraph()
            g.add_weighted_edges_from([(0, 1, 2.0), (1, 0, -1.0), (0, 0, 0.5), (2, 1, 3.0)])
            for i in range(3, 20):
                g.add_node(i)
            self.net = am.Network.from_networkx(self, g, weight="weight")

        def step(self):
            self.agents.set(s_out=self.net.sum("x", direction="out"))

    nc = NetModel({"steps": 2, "seed": 1, "show_progress": False}).cpu(mode="vectorized").run()
    ng = NetModel({"steps": 2, "seed": 1, "show_progress": False}).gpu().run()
    assert np.array_equal(
        nc.agents.sort("id")["s_out"].to_numpy(),
        ng.agents.sort("id")["s_out"].to_numpy(),
    )

    class MemModel(am.Model):
        def setup(self):
            self.add_agents(80, price=np.arange(80, dtype=np.float64))
            self.hist = am.Memory(self, "hist", window=3, dtype=pl.Float64)

        def step(self):
            self.hist.push("price")
            self.agents.price = self.agents.price + 1.0

    mc = MemModel({"steps": 4, "seed": 1, "show_progress": False}).cpu().run()
    mg = MemModel({"steps": 4, "seed": 1, "show_progress": False}).gpu().run()
    assert mc.agents.sort("id")["hist"].to_list() == mg.agents.sort("id")["hist"].to_list()


def test_grid_position_object_column_partial_write():
    class GridAgent(am.Agent):
        pass

    class GridModel(am.Model):
        def setup(self):
            self.grid = am.GridEnvironment(self, size=(5, 3))
            self.add_agents(4, agent_class=GridAgent, tag=0)
            for i, a in enumerate(self.agents):
                self.grid.add_agent(a, (i, 0))

        def step(self):
            # Updating a subset of an Object column via set() or attribute
            # assignment must preserve the Object dtype and Python tuple values.
            self.agents.at[[0]].set(grid_position=[(4, 2)], tag=[7])
            assert self.agents_df.schema["grid_position"] == pl.Object
            assert self.agents_df.filter(pl.col("id") == 0)["grid_position"].to_list() == [(4, 2)]
            assert isinstance(self.agents_df.filter(pl.col("id") == 0)["grid_position"].to_list()[0], tuple)
            assert self.grid.get_agent_at_pos((4, 2)) == 0
            assert self.grid.get_agent_at_pos((0, 0)) is None
            assert self.grid.get_agent_at_pos((1, 0)) == 1
            assert self.agents_df.filter(pl.col("id") == 0)["tag"].to_list() == [7]

            self.agents.at[[1]].grid_position = (3, 1)
            assert self.agents_df.schema["grid_position"] == pl.Object
            assert self.grid.get_agent_at_pos((3, 1)) == 1
            assert self.grid.get_agent_at_pos((1, 0)) is None

            self.agents.at[[0]].set(grid_position=[None])
            assert self.agents_df.schema["grid_position"] == pl.Object
            assert self.grid.get_agent_at_pos((4, 2)) is None

    GridModel({"steps": 1, "seed": 1, "show_progress": False}).run()


@pytest.mark.skipif(not am.GPU_AVAILABLE, reason="requires CUDA + CuPy")
def test_gpu_fused_random_walk_float32_and_float64():
    import cupy as cp
    from ambr.gpu import make_device_rng
    from ambr.gpu_kernels import fused_random_walk

    dr1 = make_device_rng(1)
    dr2 = make_device_rng(2)
    for dt in (np.float32, np.float64):
        x = cp.full(500, 0.5, dtype=dt)
        y = cp.full(500, 0.5, dtype=dt)
        dx = dr1.normal(0, 0.2, size=500)
        dy = dr2.normal(0, 0.2, size=500)
        ox, oy = fused_random_walk(x, y, dx, dy, 0.0, 1.0)
        assert ox.dtype == dt and oy.dtype == dt
        assert float(ox.min()) >= 0.0 and float(ox.max()) <= 1.0
        assert float(oy.min()) >= 0.0 and float(oy.max()) <= 1.0

