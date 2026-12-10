"""Column writes follow one type rule on CPU and GPU, and None stores nulls.

Each case writes one value through one route and checks the resulting column
dtype and values. The same expectations hold on CPU and, when CuPy and a CUDA
device are available, on GPU, where the column starts device-resident. A later
device write in the same step checks that the device copy stays consistent.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import ambr as am
from ambr import GPU_AVAILABLE

DEVICES = [
    "cpu",
    pytest.param("gpu", marks=pytest.mark.skipif(not GPU_AVAILABLE, reason="needs CuPy and a CUDA device")),
]
N = 4


def _whole(column, value):
    return lambda agents: setattr(agents, column, value)


def _view(column, value):
    return lambda agents: setattr(agents.where(agents.w >= 2), column, value)


# label -> (column, write, expected dtype, expected values after the step)
CASES = {
    # A whole-column write keeps the column dtype when every value converts
    # exactly, and otherwise gives the column the value's dtype.
    "uint8 column <- 300": ("u8", _whole("u8", 300), "Int64", [300] * N),
    "uint8 column <- 7": ("u8", _whole("u8", 7), "UInt8", [7] * N),
    "int64 column <- 2.5": ("i64", _whole("i64", 2.5), "Float64", [2.5] * N),
    "int64 column <- 2.0": ("i64", _whole("i64", 2.0), "Int64", [2] * N),
    "float64 column <- 0": ("f64", _whole("f64", 0), "Float64", [0.0] * N),
    "float32 column <- 0.5": ("f32", _whole("f32", 0.5), "Float32", [0.5] * N),
    "float32 column <- 0.1": ("f32", _whole("f32", 0.1), "Float64", [0.1] * N),
    "int64 column <- 7": ("i64", _whole("i64", 7), "Int64", [7] * N),
    "float64 column <- 1.5": ("f64", _whole("f64", 1.5), "Float64", [1.5] * N),
    "bool column <- 1": ("b", _whole("b", 1), "Boolean", [True] * N),
    "bool column <- 2": ("b", _whole("b", 2), "Int64", [2] * N),
    "int64 column <- '1'": ("i64", _whole("i64", "1"), "String", ["1"] * N),
    # None stores nulls and keeps the column dtype.
    "int64 column <- None": ("i64", _whole("i64", None), "Int64", [None] * N),
    "int64 column <- [None, 5, 6, 7]": ("i64", _whole("i64", [None, 5, 6, 7]), "Int64", [None, 5, 6, 7]),
    "int64 view <- None": ("i64", _view("i64", None), "Int64", [0, 1, None, None]),
    "float64 view <- None": ("f64", _view("f64", None), "Float64", [0.0, 1.0, None, None]),
    "bool view <- None": ("b", _view("b", None), "Boolean", [False, False, None, None]),
    "string view <- None": ("s", _view("s", None), "String", ["a", "b", None, None]),
    # A view write keeps the column dtype when every value converts exactly,
    # and otherwise widens the column; it never truncates or wraps around.
    "int64 view <- [None, 2.5]": ("i64", _view("i64", [None, 2.5]), "Float64", [0.0, 1.0, None, 2.5]),
    "int64 view <- [3.5, 2.5]": ("i64", _view("i64", [3.5, 2.5]), "Float64", [0.0, 1.0, 3.5, 2.5]),
    "int64 view <- [3.0, 2.0]": ("i64", _view("i64", [3.0, 2.0]), "Int64", [0, 1, 3, 2]),
    "int64 view <- 9": ("i64", _view("i64", 9), "Int64", [0, 1, 9, 9]),
    "uint8 view <- 300": ("u8", _view("u8", 300), "Int64", [0, 0, 300, 300]),
}


class _Writer(am.Model):
    def setup(self):
        self.add_agents(
            N,
            u8=np.zeros(N, dtype=np.uint8),
            i64=np.arange(N, dtype=np.int64),
            f64=np.arange(N, dtype=np.float64),
            f32=np.zeros(N, dtype=np.float32),
            b=np.zeros(N, dtype=bool),
            s=["a", "b", "c", "d"],
            w=np.arange(N, dtype=np.int64),
        )

    def step_vectorized(self):
        CASES[self.p.case][1](self.agents)
        # A device write after the assignment, in the same step.
        self.agents.marker = self.agents.array("w") + 10


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", list(CASES))
def test_column_write_gives_the_same_column_on_cpu_and_gpu(case, device):
    column, _write, dtype, expected = CASES[case]
    model = _Writer({"case": case, "steps": 1, "seed": 1, "show_progress": False})
    (model.gpu() if device == "gpu" else model.cpu(mode="vectorized")).run()
    frame = model.agents_df.sort("id")
    assert str(frame.schema[column]) == dtype
    assert frame[column].to_list() == expected
    assert frame["marker"].to_list() == [10, 11, 12, 13]


@pytest.mark.parametrize("device", DEVICES)
def test_a_column_with_nulls_keeps_working_in_later_steps(device):
    class Model(am.Model):
        def setup(self):
            self.add_agents(N, x=np.arange(N, dtype=np.float64), w=np.arange(N, dtype=np.int64))

        def step_vectorized(self):
            if self.t == 0:
                self.agents.where(self.agents.w >= 2).x = None
            else:
                self.agents.x = self.agents.x.fill_null(-1.0) + 1.0

    model = Model({"steps": 2, "seed": 1, "show_progress": False})
    (model.gpu() if device == "gpu" else model.cpu(mode="vectorized")).run()
    assert model.agents_df.sort("id")["x"].to_list() == [1.0, 2.0, 0.0, 0.0]


def _run(model_class, device, steps=1):
    model = model_class({"steps": steps, "seed": 1, "show_progress": False})
    (model.gpu() if device == "gpu" else model.cpu(mode="vectorized")).run()
    return model.agents_df.sort("id")


def _stepwise(writes, **columns):
    """A model whose step ``t`` applies ``writes[t]`` to its agents."""

    class Model(am.Model):
        def setup(self):
            self.add_agents(N, w=np.arange(N, dtype=np.int64), **{k: v.copy() for k, v in columns.items()})

        def step_vectorized(self):
            writes[self.t](self.agents)

    return Model


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("route", ["view", "at", "scatter_add"])
def test_a_column_holding_nulls_keeps_its_dtype_and_nulls_in_later_writes(route, device):
    later = {
        "view": lambda a: setattr(a.where(a.w == 0), "k", 5),
        "at": lambda a: setattr(a.at[[0]], "k", 5),
        "scatter_add": lambda a: a.at[[0, 0]].scatter_add(k=1),
    }[route]
    model = _stepwise(
        [lambda a: setattr(a.where(a.w >= 2), "k", None), later],
        k=np.arange(N, dtype=np.int64),
    )
    frame = _run(model, device, steps=2)
    assert str(frame.schema["k"]) == "Int64"
    expected_first = 5 if route != "scatter_add" else 2
    assert frame["k"].to_list() == [expected_first, 1, None, None]


@pytest.mark.parametrize("device", DEVICES)
def test_a_view_write_that_does_not_fit_widens_instead_of_wrapping(device):
    model = _stepwise([lambda a: setattr(a.where(a.w >= 2), "u8", [7, 300])], u8=np.zeros(N, dtype=np.uint8))
    frame = _run(model, device)
    assert str(frame.schema["u8"]) == "Int64"
    assert frame["u8"].to_list() == [0, 0, 7, 300]


@pytest.mark.parametrize("device", DEVICES)
def test_scatter_add_of_a_float_into_an_integer_column_gives_float64(device):
    model = _stepwise([lambda a: a.at[[0, 1, 1]].scatter_add(k=1.5)], k=np.arange(N, dtype=np.int64))
    frame = _run(model, device)
    assert str(frame.schema["k"]) == "Float64"
    assert frame["k"].to_list() == [1.5, 4.0, 2.0, 3.0]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("route", ["view", "whole"])
def test_set_with_none_stores_nulls_and_keeps_the_dtype(route, device):
    write = (
        (lambda a: a.where(a.w >= 2).set(k=None)) if route == "view" else (lambda a: a.set(k=None))
    )
    model = _stepwise([write], k=np.arange(N, dtype=np.int64))
    frame = _run(model, device)
    assert str(frame.schema["k"]) == "Int64"
    assert frame["k"].to_list() == ([0, 1, None, None] if route == "view" else [None] * N)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("value", "dtype", "expected"),
    [(2.5, "Float64", [0.0, 1.0, 2.5, 2.5]), (2.0, "Int64", [0, 1, 2, 2])],
)
def test_set_on_a_view_follows_the_same_rule_as_assignment(value, dtype, expected, device):
    model = _stepwise([lambda a: a.where(a.w >= 2).set(k=value)], k=np.arange(N, dtype=np.int64))
    frame = _run(model, device)
    assert str(frame.schema["k"]) == dtype
    assert frame["k"].to_list() == expected


@pytest.mark.parametrize("device", DEVICES)
def test_scatter_max_of_a_float_into_an_integer_column_gives_float64(device):
    model = _stepwise([lambda a: a.at[[0, 1]].scatter_max(k=1.5)], k=np.zeros(N, dtype=np.int64))
    frame = _run(model, device)
    assert str(frame.schema["k"]) == "Float64"
    assert frame["k"].to_list() == [1.5, 1.5, 0.0, 0.0]


@pytest.mark.parametrize("device", DEVICES)
def test_copying_one_column_into_another_writes_its_values(device):
    model = _stepwise([lambda a: setattr(a, "k", a.w)], k=np.zeros(N, dtype=np.int64))
    frame = _run(model, device)
    assert str(frame.schema["k"]) == "Int64"
    assert frame["k"].to_list() == [0, 1, 2, 3]


@pytest.mark.parametrize("device", DEVICES)
def test_a_value_beyond_int64_gives_an_int128_column(device):
    model = _stepwise([lambda a: setattr(a, "k", 2**70)], k=np.zeros(N, dtype=np.int64))
    frame = _run(model, device)
    assert str(frame.schema["k"]) == "Int128"
    assert frame["k"].to_list() == [2**70] * N


@pytest.mark.skipif(not GPU_AVAILABLE, reason="needs CuPy and a CUDA device")
def test_a_column_released_for_nulls_returns_to_the_device():
    import cupy as cp

    seen = []

    def read(a):
        seen.append(type(a.array("x")).__module__.split(".")[0])
        a.x = a.array("x") + cp.ones(N)

    model = _stepwise(
        [
            lambda a: setattr(a.where(a.w >= 2), "x", None),
            lambda a: setattr(a, "x", a.x.fill_null(0.0)),
            read,
        ],
        x=np.arange(N, dtype=np.float64),
    )
    frame = _run(model, "gpu", steps=3)
    assert seen == ["cupy"]
    assert frame["x"].to_list() == [1.0, 2.0, 1.0, 1.0]


_BIG = np.array([2**53 + 1, 2**53 + 3, 0, 0], dtype=np.int64)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "write",
    [
        lambda a: setattr(a.where(a.w >= 2), "k", 2.5),
        lambda a: a.at[[3]].scatter_add(k=0.5),
        lambda a: a.at[[3]].scatter_max(k=0.5),
        lambda a: a.where(a.w >= 2).set(k=2.5),
        lambda a: a.where(a.w >= 2).set(k=pl.lit(2.5)),
        lambda a: a.set(k=pl.when(pl.col("w") >= 2).then(pl.lit(2.5))),
        lambda a: setattr(a, "k", pl.when(pl.col("w") >= 2).then(pl.col("k") + 0.5)),
    ],
    ids=["view", "scatter_add", "scatter_max", "set", "view expression", "expression", "attribute expression"],
)
def test_a_partial_write_that_would_round_existing_values_raises(write, device):
    model = _stepwise([write], k=_BIG)
    with pytest.raises(TypeError, match="'k'"):
        _run(model, device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "write",
    [
        lambda a: setattr(a.where(a.w >= 2), "d", 5),
        lambda a: a.where(a.w >= 2).set(d=pl.lit(5)),
        lambda a: a.set(d=pl.when(pl.col("w") >= 2).then(pl.lit(5))),
    ],
    ids=["view", "view expression", "expression"],
)
def test_an_integer_written_into_a_datetime_column_raises(write, device):
    import datetime as _dt

    model = _stepwise([write], d=np.array([_dt.datetime(2020, 1, 1)] * N))
    with pytest.raises(TypeError, match="'d'"):
        _run(model, device)


@pytest.mark.parametrize("device", DEVICES)
def test_a_coarser_datetime_written_into_a_finer_column_keeps_its_unit(device):
    import datetime as _dt
    import polars as pl

    class Model(am.Model):
        def setup(self):
            self.add_agents(N, w=np.arange(N, dtype=np.int64))
            self.agents.d = pl.Series([_dt.datetime(2020, 1, 1, 0, 0, 0, 123)] * N)

        def step_vectorized(self):
            self.agents.where(self.agents.w >= 2).d = pl.Series(
                [_dt.datetime(2021, 1, 1)] * 2, dtype=pl.Datetime("ms")
            )

    frame = _run(Model, device)
    assert str(frame.schema["d"]) == "Datetime(time_unit='us', time_zone=None)"
    assert frame["d"][0].microsecond == 123


@pytest.mark.parametrize("device", DEVICES)
def test_scatter_add_keeps_the_column_type_when_the_result_fits(device):
    model = _stepwise([lambda a: a.at[[0, 1]].scatter_add(k=1)], k=np.zeros(N, dtype=np.int32))
    frame = _run(model, device)
    assert str(frame.schema["k"]) == "Int32"
    assert frame["k"].to_list() == [1, 1, 0, 0]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("column", "value", "dtype", "expected"),
    [
        ("u8", 5, "UInt8", [5] * N),
        ("b", 1, "Boolean", [True] * N),
        ("i64", 0.0, "Int64", [0] * N),
        ("f32", 0.5, "Float32", [0.5] * N),
        ("i64", 2.5, "Float64", [2.5] * N),
    ],
)
def test_agent_attribute_writes_follow_the_same_rule(column, value, dtype, expected, device):
    class Person(am.Agent):
        def step(self):
            setattr(self, column, value)

    class Model(am.Model):
        def setup(self):
            self.add_agents(
                N,
                agent_class=Person,
                u8=np.zeros(N, dtype=np.uint8),
                b=np.zeros(N, dtype=bool),
                i64=np.arange(N, dtype=np.int64),
                f32=np.zeros(N, dtype=np.float32),
            )

        def step(self):
            self.agents.step()

    model = Model({"steps": 1, "seed": 1, "show_progress": False})
    (model.gpu() if device == "gpu" else model.cpu(mode="oop")).run()
    frame = model.agents_df.sort("id")
    assert str(frame.schema[column]) == dtype
    assert frame[column].to_list() == expected


@pytest.mark.skipif(not GPU_AVAILABLE, reason="needs CuPy and a CUDA device")
@pytest.mark.parametrize(
    ("column", "dtype", "value"),
    [("f32", "int32", 2**31 - 1), ("f64", "int64", 2**63 - 1), ("f64", "uint64", 2**64 - 1)],
)
def test_a_gpu_whole_column_write_does_not_round_integers_into_floats(column, dtype, value):
    import cupy as cp

    model = _stepwise(
        [lambda a: setattr(a, column, cp.full(N, value, dtype=dtype))],
        f32=np.zeros(N, dtype=np.float32),
        f64=np.zeros(N, dtype=np.float64),
    )
    frame = _run(model, "gpu")
    assert frame[column].to_list() == [value] * N
