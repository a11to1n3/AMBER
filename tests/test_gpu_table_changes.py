"""A GPU run gives the agent table of the CPU run when the table itself changes.

The device holds copies of the numeric columns. New agents, a replaced table
and flags that a batched agent method sets have to reach the copies or the
host table before the next read. The tests with a ``device`` run the same
model on the CPU, with NumPy arrays in place of the device ("emulated"), and
on the GPU where CuPy finds one.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import ambr as am
from ambr.gpu import GPU_AVAILABLE, _order_keys, _ordered_values, scatter_add, to_host

needs_gpu = pytest.mark.skipif(not GPU_AVAILABLE, reason="requires CuPy and a CUDA device")
# NumPy 1.21 and 1.22 shuffle a read-only array without an error.
numpy_checks_read_only = pytest.mark.skipif(
    tuple(int(n) for n in np.__version__.split(".")[:2]) < (1, 23), reason="requires NumPy 1.23"
)


def _emulate(monkeypatch):
    from ambr import execution

    monkeypatch.setattr(execution, "require_gpu", lambda: None)
    monkeypatch.setattr(execution, "get_array_module", lambda _: np)
    monkeypatch.setattr(execution, "to_device", np.copy)
    monkeypatch.setattr(execution, "to_host", np.copy)
    monkeypatch.setattr(execution, "make_device_rng", np.random.default_rng)
    monkeypatch.setattr(execution, "synchronize", lambda: None)


@pytest.fixture(params=["cpu", "emulated", pytest.param("gpu", marks=needs_gpu)])
def device(request, monkeypatch):
    monkeypatch.setattr("ambr._auto_batch.gettrace", lambda: None)  # batch under coverage too
    if request.param != "emulated":
        return request.param
    _emulate(monkeypatch)
    return "gpu"


class Person(am.Agent):
    def recover(self):
        self.days = self.days - 1
        self.infected = self.days > 0


def run(device, step, steps=2, agent_class=None, columns=None, end=None):
    """What ``step(model)`` returned in each step, and the final table."""
    seen = []

    class Steps(am.Model):
        def setup(self):
            first = {"x": [0.0, 1.0, 2.0, 3.0], "k": [3, 2, 1, 0]} if columns is None else columns
            count = max((len(v) for v in first.values() if isinstance(v, (list, np.ndarray))), default=0)
            self.add_agents(count, agent_class=agent_class, **first)

        def step(self):
            value = step(self)
            seen.append(to_host(value).tolist() if hasattr(value, "shape") else value)

    model = Steps({"seed": 1, "show_progress": False})
    model.run(steps, device=device)
    return seen, model.agents_df


@pytest.mark.parametrize("agent_class", [None, am.Agent])
def test_agents_added_during_a_run_are_in_the_columns(device, agent_class):
    def step(model):
        model.agents.x = model.agents.array("x") + 1
        model.add_agents(2, agent_class=agent_class, x=9.0, k=1)
        assert float(model.agents.x.sum()) == float(model.agents.array("x").sum())
        model.agents.at[[0, 5]].scatter_add(x=0.5)
        return model.agents.array("x")

    seen, table = run(device, step, agent_class=agent_class)
    assert seen == [[1.5, 2, 3, 4, 9, 9.5], [3.0, 3, 4, 5, 10, 11, 9, 9]]
    assert table["x"].to_list() == seen[-1] and table["k"].to_list() == [3, 2, 1, 0, 1, 1, 1, 1]


def test_a_value_that_new_agents_lack_is_missing(device):
    def step(model):
        model.add_agents(1, x=9.0)
        return [None if value != value else value for value in to_host(model.agents.array("k")).tolist()]

    seen, table = run(device, step, steps=1)
    assert seen == [[3, 2, 1, 0, None]]
    assert table["k"].to_list() == seen[0] and table["k"].dtype == pl.Int64


def test_the_first_agent_objects_can_appear_during_a_run(device):
    def step(model):
        if model.t == 0:
            model.add_agents(100, agent_class=Person, days=np.arange(100) % 3 + 1, infected=True)
        model.agents.recover()
        return int(model.agents.infected.sum())

    seen, table = run(device, step, steps=4, columns={})
    assert seen == [66, 33, 0, 0]
    assert table["infected"].sum() == 0 and table["days"].min() == -3


@pytest.mark.parametrize("replace, expected", [
    (lambda table: table.reverse(), [3.0, 2.0, 1.0, 0.0]),
    (lambda table: table.sort("k"), [3.0, 2.0, 1.0, 0.0]),
    (lambda table: table.filter(pl.col("x") > 1), [2.0, 3.0]),
    (lambda table: table.with_columns(pl.col("x") * 10), [0.0, 10.0, 20.0, 30.0]),
    (lambda table: table.with_columns(pl.col("x").cast(pl.Int64)), [0, 1, 2, 3]),
])
def test_a_replaced_table_gives_the_columns(device, replace, expected):
    def step(model):
        model.agents_df = replace(model.agents_df)
        before = to_host(model.agents.array("x")).tolist()
        model.agents.x = model.agents.array("x") + 1
        return before

    seen, table = run(device, step, steps=1)
    assert seen == [expected]
    assert table["x"].to_list() == [value + 1 for value in expected]
    assert table["k"].to_list() == [3 - i for i in table["id"].to_list()]


def test_a_table_kept_from_before_a_write_takes_the_write_back(device):
    def step(model):
        kept = model.agents_df
        model.agents.x = model.agents.array("x") + 7
        model.agents_df = kept
        return model.agents.array("x")

    assert run(device, step)[0] == [[0.0, 1.0, 2.0, 3.0]] * 2


def test_a_column_without_values_keeps_its_type(device):
    table = run(device, lambda model: model.add_agents(0, x=[]) and None, columns={"x": []})[1]
    assert table["x"].dtype == pl.Null


@pytest.mark.parametrize("read", [
    lambda agents: agents.infected.sum(),
    lambda agents: agents.array("infected").sum(),
    lambda agents: agents.numpy("infected").sum(),
    lambda agents: agents.at[list(range(100))].infected.sum(),
    lambda agents: agents.of_type(Person).infected.sum(),
    lambda agents: len(agents.where(agents.infected)),
    lambda agents: len(agents.where(pl.col("infected"))),
    lambda agents: (agents.where(agents.infected).array("days") > 0).sum(),
])
def test_flags_set_by_a_batched_method_are_read_at_once(device, read):
    def step(model):
        model.agents.recover()
        count = int(read(model.agents))
        if model.t % 2:  # the agent objects take the values after a read of the column
            assert sum(agent.infected for agent in model.agents) == count
        return count

    columns = {"days": np.arange(100) % 5 + 1, "infected": True}
    assert run(device, step, steps=5, agent_class=Person, columns=columns)[0] == [80, 60, 40, 20, 0]


def test_a_run_stops_when_nobody_is_infected(device):
    """The example of :meth:`ambr.Model.stop`."""
    class Ward(am.Model):
        def setup(self):
            self.add_agents(100, agent_class=Person, days=np.arange(100) % 5 + 1, infected=True)

        def step(self):
            self.agents.recover()

        def update(self):
            self.record_model("infected", int(self.agents.infected.sum()))
            if self.agents.infected.sum() == 0:
                self.stop()

    results = Ward({"seed": 1, "show_progress": False}).run(20, device=device)
    assert results.info["steps"] == 5 and results.info["auto_batch"]["batches"] == 5
    assert results.model["infected"].to_list() == [80, 60, 40, 20, 0]


@pytest.mark.parametrize("name", ["id", "x"])
@pytest.mark.parametrize("device", [pytest.param("cpu", marks=numpy_checks_read_only), pytest.param("gpu", marks=needs_gpu)])
def test_a_column_is_not_shuffled_in_place(device, name):
    """Shuffled ids would give the agents each other's values."""
    def step(model):
        for part in (slice(None), slice(1, 3)):
            with pytest.raises(ValueError):
                model.rng.shuffle(model.agents.array(name)[part])
            with pytest.raises(ValueError):
                model.rng.permuted(model.agents.array(name)[part], out=model.agents.array(name)[part])
        mixed = model.rng.permutation(model.agents.array(name))
        model.rng.shuffle(mixed)
        return sorted(to_host(mixed).tolist())

    seen, table = run(device, step, steps=1)
    assert seen == [[0, 1, 2, 3]]
    assert table["id"].to_list() == table["x"].to_list() == [0, 1, 2, 3]


# -- Reductions ------------------------------------------------------------------

TYPES = ["float64", "float32", "float16", "int64", "uint64", "int32", "uint32", "int16", "uint16", "int8", "uint8"]


def _values(rng, dtype, count):
    if np.dtype(dtype).kind == "f":
        values = rng.normal(0, 10, count).astype(dtype)
        values[:5] = [np.nan, np.inf, -np.inf, 0.0, -0.0]
        return rng.permutation(values)
    limits = np.iinfo(dtype)
    return rng.integers(limits.min, limits.max, count, dtype=dtype, endpoint=True)


@pytest.mark.parametrize("dtype", TYPES)
def test_order_keys_have_the_order_of_the_values(dtype):
    values = _values(np.random.default_rng(1), dtype, 1_000)
    keys = _order_keys(np, values)
    assert keys.dtype == np.uint64
    ordered = values[np.argsort(keys, kind="stable")]
    assert np.array_equal(ordered, np.sort(values), equal_nan=ordered.dtype.kind == "f")
    back = _ordered_values(np, keys, values.dtype)
    assert back.dtype == values.dtype and np.array_equal(back, values, equal_nan=back.dtype.kind == "f")


@needs_gpu
@pytest.mark.parametrize("dtype", TYPES)
def test_device_reductions_equal_those_of_numpy(dtype):
    import cupy as cp

    from ambr.gpu import scatter_max

    rng = np.random.default_rng(2)
    base, values = _values(rng, dtype, 50), _values(rng, dtype, 200)
    at = rng.integers(0, 50, 200)
    highest, mine = base.copy(), cp.asarray(base)
    np.maximum.at(highest, at, values)
    scatter_max(mine, at, cp.asarray(values))
    assert np.array_equal(mine.get(), highest, equal_nan=base.dtype.kind == "f")
    if base.dtype.kind == "f":  # sums without rounding
        base, values = np.arange(50, dtype=dtype), (np.arange(200) % 8 / 8).astype(dtype)
    total, mine = base.copy(), cp.asarray(base)
    np.add.at(total, at, values)
    assert scatter_add(mine, at, cp.asarray(values)) is mine
    assert mine.dtype == base.dtype and np.array_equal(mine.get(), total)
    one_each = scatter_add(cp.zeros(3, dtype=dtype), [0, 0, 2], 1)
    assert one_each.get().tolist() == [2, 0, 1]


def test_scatter_max_keeps_double_precision(device):
    third = 1 / 3

    def step(model):
        ids = model.xp.asarray([0, 0, 1])
        model.agents.at[ids].scatter_max(x=model.xp.asarray([0.1, third, 0.5]))
        return model.agents.array("x")

    assert run(device, step)[0] == [[third, 1.0, 2.0, 3.0]] * 2


# -- Random sequences --------------------------------------------------------------


def _random_step(model, rng):
    agents, objects = model.agents, model.agents.agent_type
    choice = int(rng.integers(13 if objects is None else 15))
    count = int(rng.integers(0, 4))
    if choice == 0:
        model.add_agents(count, agent_class=objects, x=rng.random(count), k=rng.integers(0, 9, count), b=True)
    elif choice == 1:
        model.add_agents(1, agent_class=objects, x=float(rng.random()))
    elif choice == 2:
        agents.x = agents.array("x") * 2 + 1
    elif choice == 3:
        agents.b = agents.array("x") > float(rng.random() * 3)
    elif choice == 4:
        agents.where(pl.col("x") > float(rng.random() * 2)).x = float(rng.random())
    elif choice == 5:
        agents.where(pl.col("k") > int(rng.integers(6))).b = bool(rng.integers(2))
    elif choice == 6:
        agents.where(pl.col("k") == int(rng.integers(6))).x = None
    elif choice == 7:
        agents.x, agents.b = pl.col("x").fill_null(0.25), pl.col("b").fill_null(False)
    elif choice == 8:
        agents.x = pl.col("x") + pl.col("k").fill_null(1)
    elif choice == 9:
        agents.at[rng.choice(agents.ids.to_numpy(), 5)].scatter_add(x=0.5, k=2, new=1)
    elif choice == 10:
        agents.at[agents.array("id")[: len(agents) // 2 + 1]].scatter_max(x=1.75)
    elif choice == 11:
        model.agents_df = model.agents_df.with_columns(x=pl.col("x") * 2, other=pl.lit(1.5))
    elif choice == 12 and objects is None:
        model.agents_df = model.agents_df.filter(pl.col("x").is_null() | (pl.col("x") < 90)).sort("x", "id")
    elif choice == 13:
        agents.grow()
    elif choice == 14:
        agents.leave()


class Grower(am.Agent):
    def grow(self):
        self.x = self.x + 1.5
        self.b = self.x > 4

    def leave(self):
        if self.k is not None and self.k % 7 == 6:
            self.remove()


@pytest.mark.parametrize("agent_class, count", [(None, 12), (Grower, 12), (Grower, 80)])
@pytest.mark.parametrize("emulated", [True, pytest.param(False, marks=needs_gpu)])
@pytest.mark.filterwarnings("ignore:invalid value encountered in maximum")
def test_random_changes_give_the_same_table_on_both_devices(emulated, agent_class, count, monkeypatch):
    monkeypatch.setattr("ambr._auto_batch.gettrace", lambda: None)
    if emulated:
        _emulate(monkeypatch)

    def trace(seed, device):
        tables = []

        class Changes(am.Model):
            def setup(self):
                self.draws = np.random.default_rng(seed)
                self.add_agents(count, agent_class=agent_class, x=self.draws.random(count),
                                k=self.draws.integers(0, 9, count), b=False)

            def step(self):
                for _ in range(int(self.draws.integers(1, 5))):
                    state = self.draws.bit_generator.state
                    try:
                        _random_step(self, self.draws)
                    except Exception as error:  # the same on both devices
                        tables.append(type(error).__name__)
                        self.draws.bit_generator.state = state
                        self.draws.random()
                columns = {name: to_host(self.agents.array(name)).tolist() for name in ("id", "x", "k", "b")}
                tables.append(repr(columns).replace("nan", "None"))
                if self.draws.integers(2):
                    tables.append(repr(self.agents_df.to_dict(as_series=False)))

        model = Changes({"seed": seed, "show_progress": False})
        model.run(6, device=device)
        return [*tables, repr(model.agents_df.to_dict(as_series=False)), model.agents_df.dtypes]

    for seed in range(40):
        assert trace(seed, "gpu") == trace(seed, "cpu"), seed
