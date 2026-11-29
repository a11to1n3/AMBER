"""Column writes accept device (CuPy) arrays on every write route.

Host write paths used to accept lists and NumPy arrays only, so a CuPy array
was treated as one scalar: every row received the whole array (an Object
column) or the write failed. The same model runs on CPU with NumPy arrays,
which checks that host behaviour is unchanged.
"""

from datetime import datetime

import numpy as np
import polars as pl
import pytest

import ambr as am
from ambr import GPU_AVAILABLE, get_array_module, to_host
from ambr.gpu import host_value
from ambr.tensor_lane import TensorLane

ROUTES = ("assign", "set", "subview", "subview_half", "commit", "scalar", "commit0d", "lane_result")
KINDS = ("bool", "int64", "float64")
# Narrow dtypes: a 0-d value of these kinds must not widen to Int64/Float64.
NARROW_KINDS = ("int32", "float32", "int16", "uint8")
DTYPE_NAMES = {
    "bool": "Boolean",
    "int64": "Int64",
    "float64": "Float64",
    "int32": "Int32",
    "float32": "Float32",
    "int16": "Int16",
    "uint8": "UInt8",
}
DEVICES = [
    "cpu",
    pytest.param("gpu", marks=pytest.mark.skipif(not GPU_AVAILABLE, reason="needs CuPy and a CUDA device")),
]
N = 6


def _value(w, step, kind):
    """The value written at ``step`` (0-based): differs between steps."""
    if kind == "bool":
        return w > step + 1
    return (w * (step + 2)).astype(kind)


def _reduce(v):
    """A 0-d value of ``v``'s dtype (NumPy scalar on CPU, 0-d array on GPU)."""
    return v.any() if v.dtype == bool else v.sum(dtype=v.dtype)


class Writer(am.Model):
    """Writes column ``c`` through one route each step and reads it back."""

    def setup(self):
        kind = self.p.kind
        self.seen = []
        self.add_agents(N, c=np.zeros(N, dtype=kind), w=np.arange(N, dtype=np.int64))

    def step_vectorized(self):
        route, kind = self.p.route, self.p.kind
        self.seen.append(np.asarray(to_host(self.agents.array("c"))).copy())
        w = self.agents.array("w")
        v = _value(w, self.t, kind)
        if route == "assign":
            self.agents.c = v
        elif route == "set":
            self.agents.set(c=v)
        elif route == "subview":
            self.agents.where(self.agents.w >= 0).c = v
        elif route == "subview_half":
            self.agents.where(self.agents.w >= 3).c = v[3:]
        elif route == "commit":
            self.agents.commit(c=v)
        elif route == "scalar":
            self.agents.c = _reduce(v)
        elif route == "commit0d":
            self.agents.commit(c=_reduce(v))
        elif route == "lane_result":
            TensorLane(self, ["c"], prefer_array=False).write_result("c", v)


def _expected(route, kind, step):
    w = np.arange(N, dtype=np.int64)
    v = _value(w, step, kind)
    if route in ("scalar", "commit0d"):
        return np.full(N, _reduce(v), dtype=kind)
    if route == "subview_half":
        out = np.zeros(N, dtype=kind)  # rows outside the view keep their initial value
        out[3:] = v[3:]
        return out
    return v


ROUTE_KINDS = [(route, kind) for route in ROUTES for kind in KINDS] + [
    (route, kind) for route in ("scalar", "commit0d") for kind in NARROW_KINDS
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("route", "kind"), ROUTE_KINDS)
def test_column_writes_keep_one_value_per_agent(route, kind, device):
    model = Writer({"seed": 1, "route": route, "kind": kind})
    (model.gpu() if device == "gpu" else model.cpu(mode="vectorized")).run(steps=2)
    frame = model.agents_df
    assert str(frame.schema["c"]) == DTYPE_NAMES[kind]
    np.testing.assert_array_equal(frame["c"].to_numpy(), _expected(route, kind, 1))
    # The step-2 read sees the step-1 write on the device as well as on the host.
    np.testing.assert_array_equal(model.seen[1], _expected(route, kind, 0))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", KINDS)
def test_add_agents_accepts_device_arrays(kind, device):
    xp = get_array_module(prefer_gpu=(device == "gpu"))

    class Adder(am.Model):
        def setup(self):
            self.add_agents(N, c=xp.arange(N).astype(kind), w=np.arange(N, dtype=np.int64))

    model = Adder({"seed": 1})
    (model.gpu() if device == "gpu" else model.cpu(mode="vectorized")).run(steps=0)
    frame = model.agents_df
    assert str(frame.schema["c"]) == DTYPE_NAMES[kind]
    np.testing.assert_array_equal(frame["c"].to_numpy(), np.arange(N).astype(kind))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", KINDS + NARROW_KINDS)
def test_agent_object_scalar_write_keeps_column_dtype(kind, device):
    xp = get_array_module(prefer_gpu=(device == "gpu"))

    class Obj(am.Model):
        def setup(self):
            self.add_agents(N, agent_class=am.Agent, c=np.zeros(N, dtype=kind))

        def step(self):
            total = _reduce(xp.arange(N).astype(kind))
            for agent in self.agents:
                agent.c = total

    model = Obj({"seed": 1})
    (model.gpu() if device == "gpu" else model.cpu()).run(steps=1)
    frame = model.agents_df
    assert str(frame.schema["c"]) == DTYPE_NAMES[kind]
    expected = _reduce(np.arange(N).astype(kind))
    np.testing.assert_array_equal(frame["c"].to_numpy(), np.full(N, expected, dtype=kind))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", NARROW_KINDS)
@pytest.mark.parametrize("route", ["assign", "commit"])
def test_0d_value_to_new_column_keeps_dtype(route, kind, device):
    xp = get_array_module(prefer_gpu=(device == "gpu"))

    class NewColumn(am.Model):
        def setup(self):
            self.add_agents(N, w=np.arange(N))

        def step_vectorized(self):
            total = _reduce(xp.arange(N).astype(kind))
            if route == "assign":
                self.agents.c = total
            else:
                self.agents.commit(c=total)

    model = NewColumn({"seed": 1})
    (model.gpu() if device == "gpu" else model.cpu(mode="vectorized")).run(steps=1)
    frame = model.agents_df
    assert str(frame.schema["c"]) == DTYPE_NAMES[kind]
    expected = _reduce(np.arange(N).astype(kind))
    np.testing.assert_array_equal(frame["c"].to_numpy(), np.full(N, expected, dtype=kind))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("prefer_array", [True, False])
def test_tensor_lane_commit_accepts_device_arrays(prefer_array, device):
    xp = get_array_module(prefer_gpu=(device == "gpu"))

    class Lane(am.Model):
        def setup(self):
            self.add_agents(N, a=np.zeros(N), b=np.zeros(N))

        def step_vectorized(self):
            lane = TensorLane(self, ["a", "b"], prefer_array=prefer_array)
            lane.commit(xp.stack([xp.arange(N) * 1.0, xp.arange(N) * 2.0], axis=1))
            lane.unpack()

    model = Lane({"seed": 1})
    (model.gpu() if device == "gpu" else model.cpu(mode="vectorized")).run(steps=1)
    frame = model.agents_df
    np.testing.assert_array_equal(frame["a"].to_numpy(), np.arange(N) * 1.0)
    np.testing.assert_array_equal(frame["b"].to_numpy(), np.arange(N) * 2.0)


def test_commit_broadcasts_scalars_and_keeps_arrays_and_lists():
    class Committer(am.Model):
        def setup(self):
            self.add_agents(N, s=np.zeros(N), z=np.zeros(N), a=np.zeros(N), li=np.zeros(N))

        def step_vectorized(self):
            self.agents.commit(
                s=3.5, z=np.asarray(2.0), a=np.arange(N) * 1.0, li=[float(i) for i in range(N)]
            )

    model = Committer({"seed": 1})
    model.cpu(mode="vectorized").run(steps=1)
    frame = model.agents_df
    np.testing.assert_array_equal(frame["s"].to_numpy(), np.full(N, 3.5))
    np.testing.assert_array_equal(frame["z"].to_numpy(), np.full(N, 2.0))
    np.testing.assert_array_equal(frame["a"].to_numpy(), np.arange(N) * 1.0)
    np.testing.assert_array_equal(frame["li"].to_numpy(), np.arange(N) * 1.0)


@pytest.mark.parametrize(
    "value",
    [None, datetime(2020, 1, 2), {"k": 1}, 2**70],
    ids=["none", "datetime", "dict", "int-above-int64"],
)
def test_commit_scalar_to_new_column_infers_dtype_as_assignment(value):
    frames = {}
    for route in ("commit", "assign"):

        class NewColumn(am.Model):
            def setup(self):
                self.add_agents(N, w=np.arange(N))

            def step_vectorized(self):
                if route == "commit":
                    self.agents.commit(c=value)
                else:
                    self.agents.c = value

        model = NewColumn({"seed": 1})
        model.cpu(mode="vectorized").run(steps=1)
        frames[route] = model.agents_df
    dtype = frames["commit"].schema["c"]
    assert dtype != pl.Object
    assert dtype == frames["assign"].schema["c"]
    assert frames["commit"]["c"].to_list() == [value] * N


@pytest.mark.parametrize("kind", NARROW_KINDS)
def test_commit_0d_numpy_to_new_column_keeps_dtype(kind):
    class NewColumn(am.Model):
        def setup(self):
            self.add_agents(N, w=np.arange(N))

        def step_vectorized(self):
            self.agents.commit(c=np.asarray(3, dtype=kind), d=np.asarray(3, dtype=kind)[()])

    model = NewColumn({"seed": 1})
    model.cpu(mode="vectorized").run(steps=1)
    frame = model.agents_df
    assert str(frame.schema["c"]) == str(frame.schema["d"]) == DTYPE_NAMES[kind]
    np.testing.assert_array_equal(frame["c"].to_numpy(), np.full(N, 3, dtype=kind))


def test_host_value_leaves_host_values_unchanged():
    array = np.arange(3)
    assert host_value(array) is array
    assert host_value([1, 2]) == [1, 2]
    assert host_value(5) == 5
    assert host_value(None) is None


@pytest.mark.parametrize("kind,value", [
    ("int64", 4), ("int32", 4), ("uint8", 4), ("float32", 1.5), ("float64", 2.5), ("bool", True),
])
def test_host_value_unwraps_zero_d_numpy_arrays(kind, value):
    scalar = host_value(np.asarray(value, dtype=kind))
    assert isinstance(scalar, np.generic) and not isinstance(scalar, np.ndarray)
    assert scalar.dtype == np.dtype(kind) and scalar == value


def _zero_d(kind):
    return np.asarray(True if kind == "bool" else 3, dtype=kind)


class ZeroDNumpyWriter(am.Model):
    """Writes a 0-d NumPy array to column ``c`` through one vectorized route."""

    def setup(self):
        self.add_agents(N, c=np.zeros(N, dtype=self.p.kind), w=np.arange(N, dtype=np.int64))

    def step_vectorized(self):
        value = _zero_d(self.p.kind)
        if self.p.route == "assign":
            self.agents.c = value
        elif self.p.route == "set":
            self.agents.set(c=value)
        elif self.p.route == "subview":
            self.agents.where(self.agents.w >= 0).c = value


class ZeroDNumpyAgentWriter(am.Model):
    """Writes a 0-d NumPy array to column ``c`` through agent objects."""

    def setup(self):
        self.add_agents(N, agent_class=am.Agent, c=np.zeros(N, dtype=self.p.kind))

    def step(self):
        for agent in self.agents:
            agent.c = _zero_d(self.p.kind)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", KINDS + NARROW_KINDS)
@pytest.mark.parametrize("route", ["assign", "set", "subview", "agent"])
def test_zero_d_numpy_value_is_written_to_every_row(route, kind, device):
    if route == "agent":
        model = ZeroDNumpyAgentWriter({"seed": 1, "kind": kind})
        (model.gpu() if device == "gpu" else model.cpu()).run(steps=1)
    else:
        model = ZeroDNumpyWriter({"seed": 1, "kind": kind, "route": route})
        (model.gpu() if device == "gpu" else model.cpu(mode="vectorized")).run(steps=1)
    frame = model.agents_df
    assert str(frame.schema["c"]) == DTYPE_NAMES[kind]
    np.testing.assert_array_equal(frame["c"].to_numpy(), np.full(N, _zero_d(kind), dtype=kind))


@pytest.mark.skipif(not GPU_AVAILABLE, reason="needs CuPy and a CUDA device")
def test_host_value_copies_device_arrays():
    import cupy as cp

    out = host_value(cp.arange(4))
    assert isinstance(out, np.ndarray) and out.tolist() == [0, 1, 2, 3]
    # A 0-d array becomes a NumPy scalar of the same dtype, as under cpu().
    for kind, value in (("int64", 7), ("int32", 7), ("float32", 1.5), ("uint8", 3), ("bool", True)):
        scalar = host_value(cp.asarray(value, dtype=kind))
        assert isinstance(scalar, np.generic) and not isinstance(scalar, np.ndarray)
        assert scalar.dtype == np.dtype(kind) and scalar == value


class _ScalarRacer(am.Agent):
    """Every agent writes a 0-d value to agent 0's ``c``: a write race."""

    def step(self):
        xp = get_array_module(prefer_gpu=self.model.p.device == "gpu")
        self.model.agents.by_id(0).c = xp.asarray(self.id % 2)


class _ScalarRaceModel(am.Model):
    def setup(self):
        self.add_agents(12, agent_class=_ScalarRacer, c=np.zeros(12, dtype=np.int64))

    def step(self):
        self.agents.step()


def _race_summary(device):
    model = _ScalarRaceModel({"seed": 1, "device": device, "show_progress": False})
    runner = model.gpu() if device == "gpu" else model.cpu()
    cert = runner.run(steps=1, contract="check")["contract"][0]
    return [
        (v.ids, v.divergence_witness)
        for v in cert.violations
        if v.kind == "activation_race"
    ]


@pytest.mark.skipif(not GPU_AVAILABLE, reason="needs CuPy and a CUDA device")
def test_monitor_sees_the_host_value_of_a_device_scalar_write():
    # The race check chooses replays by the written values; a CuPy scalar must
    # count as its value, as the NumPy scalar does under cpu().
    assert _race_summary("gpu") == _race_summary("cpu")
