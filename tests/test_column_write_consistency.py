"""Column assignment gives the same column on CPU and GPU, and None stores nulls.

Each case writes one value through one route and checks the resulting column
dtype and values. The same expectations hold on CPU and, when CuPy and a CUDA
device are available, on GPU, where the column starts device-resident. A later
device write in the same step checks that the device copy stays consistent.
"""

from __future__ import annotations

import numpy as np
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
    # Whole-column assignment takes the value's dtype on both devices.
    "uint8 column <- 300": ("u8", _whole("u8", 300), "Int64", [300] * N),
    "int64 column <- 2.5": ("i64", _whole("i64", 2.5), "Float64", [2.5] * N),
    "float64 column <- 0": ("f64", _whole("f64", 0), "Int64", [0] * N),
    "float32 column <- 0.5": ("f32", _whole("f32", 0.5), "Float64", [0.5] * N),
    "int64 column <- 7": ("i64", _whole("i64", 7), "Int64", [7] * N),
    "float64 column <- 1.5": ("f64", _whole("f64", 1.5), "Float64", [1.5] * N),
    # None stores nulls and keeps the column dtype.
    "int64 column <- None": ("i64", _whole("i64", None), "Int64", [None] * N),
    "int64 column <- [None, 5, 6, 7]": ("i64", _whole("i64", [None, 5, 6, 7]), "Int64", [None, 5, 6, 7]),
    "int64 view <- None": ("i64", _view("i64", None), "Int64", [0, 1, None, None]),
    "float64 view <- None": ("f64", _view("f64", None), "Float64", [0.0, 1.0, None, None]),
    "bool view <- None": ("b", _view("b", None), "Boolean", [False, False, None, None]),
    "string view <- None": ("s", _view("s", None), "String", ["a", "b", None, None]),
    # A view write keeps the column dtype with or without nulls.
    "int64 view <- [None, 2.5]": ("i64", _view("i64", [None, 2.5]), "Int64", [0, 1, None, 2]),
    "int64 view <- [3.5, 2.5]": ("i64", _view("i64", [3.5, 2.5]), "Int64", [0, 1, 3, 2]),
    "int64 view <- 9": ("i64", _view("i64", 9), "Int64", [0, 1, 9, 9]),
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
