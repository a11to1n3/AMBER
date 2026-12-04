"""ambr.Memory: fixed-window agent memory stored as one array column."""

import math

import numpy as np
import polars as pl
import pytest

import ambr as am
from ambr.gpu import GPU_AVAILABLE, to_host

PARAMS = {"steps": 1, "seed": 3, "show_progress": False}


@pytest.fixture(autouse=True)
def disable_debugger_detection(monkeypatch):
    # Coverage uses the same tracing API as debuggers, and agent calls run in
    # the Python loop under a tracer. Test the path a model takes without one.
    monkeypatch.setattr("ambr._auto_batch.gettrace", lambda: None)


class _Plain(am.Model):
    def setup(self):
        self.add_agents(self.p.get("n", 5), **self.p.get("columns", {}))


def _model(n=5, **columns):
    model = _Plain({**PARAMS, "n": n, "columns": columns})
    model.setup()
    return model


def _same(left, right):
    """Equal value for value; floats bit for bit, NaN included."""
    left, right = np.asarray(to_host(left)), np.asarray(right)
    if left.shape != right.shape or left.dtype.kind != right.dtype.kind:
        return False
    if left.dtype.kind == "f":
        return left.astype(np.float64).view(np.int64).tolist() == right.astype(np.float64).view(np.int64).tolist()
    return left.tolist() == right.tolist()


def _reference(cells, dtype_is_float=True):
    """Python statistics over each cell's stored values, oldest first."""
    out = {"count": [], "sum": [], "mean": [], "min": [], "max": [], "last": []}
    for cell in cells:
        values = [v for v in (cell or []) if v is not None]
        total = 0.0 if dtype_is_float else 0
        for value in values:
            total += value
        out["count"].append(len(values))
        out["sum"].append(total)
        out["mean"].append(total / len(values) if values else math.nan)
        out["min"].append(min(values) if values else math.nan)
        out["max"].append(max(values) if values else math.nan)
        out["last"].append(values[-1] if values else math.nan)
    return out


# --- declaring a memory ------------------------------------------------------

def test_a_memory_adds_an_empty_array_column():
    model = _model()
    memory = am.Memory(model, "prices", 3)
    assert (memory.name, memory.window, memory.dtype) == ("prices", 3, pl.Float64)
    frame = model.agents_df
    assert frame.schema["prices"] == pl.Array(pl.Float64, 3)
    assert frame["prices"].to_list() == [[None, None, None]] * 5
    assert memory.count().tolist() == [0] * 5
    assert "Memory('prices', window=3" in repr(memory)


@pytest.mark.parametrize("name", ["id", "step", "_hidden", "not a name", 3])
def test_a_memory_needs_an_ordinary_column_name(name):
    with pytest.raises(ValueError):
        am.Memory(_model(), name, 3)


@pytest.mark.parametrize("window", [0, -1, 2.5, True])
def test_a_memory_needs_a_positive_integer_window(window):
    with pytest.raises(ValueError):
        am.Memory(_model(), "m", window)


@pytest.mark.parametrize("dtype", [pl.Float32, pl.UInt64, pl.Boolean, pl.String])
def test_a_memory_takes_float64_or_an_integer_type(dtype):
    with pytest.raises(TypeError):
        am.Memory(_model(), "m", 3, dtype=dtype)


def test_redeclaring_a_memory_must_match():
    model = _model()
    first = am.Memory(model, "m", 3)
    second = am.Memory(model, "m", 3)
    first.push(1.0)
    assert second.count().tolist() == [1] * 5
    with pytest.raises(ValueError):
        am.Memory(model, "m", 4)


def test_an_existing_column_of_lists_becomes_the_memory():
    model = _model(3, m=[[1.0, 2.0], [None, 3.0], None])
    memory = am.Memory(model, "m", 2)
    assert model.agents_df.schema["m"] == pl.Array(pl.Float64, 2)
    assert memory.sum().tolist() == [3.0, 3.0, 0.0]
    with pytest.raises(TypeError):
        am.Memory(_model(2, other=[1.0, 2.0]), "other", 2)
    with pytest.raises(TypeError):
        am.Memory(_model(2, other=[[1.5, 1.0], [2.0, 2.0]]), "other", 2, dtype=pl.Int64)


def test_agents_added_later_start_empty():
    model = _Plain({**PARAMS, "n": 0})
    model.setup()
    memory = am.Memory(model, "m", 2)
    model.add_agents(2)
    memory.push([1.0, 2.0])
    model.add_agents(1)
    assert model.agents_df.schema["m"] == pl.Array(pl.Float64, 2)
    assert model.agents_df["m"].to_list() == [[None, 1.0], [None, 2.0], [None, None]]


# --- vectorized pushes and statistics ----------------------------------------

def test_push_shifts_out_the_oldest_value():
    model = _model(2)
    memory = am.Memory(model, "m", 3)
    for k in range(4):
        memory.push([float(k), float(10 * k)])
    assert model.agents_df["m"].to_list() == [[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]]
    assert memory.count().tolist() == [3, 3]


def test_a_window_of_one_keeps_the_last_value():
    model = _model(2)
    memory = am.Memory(model, "m", 1, dtype=pl.Int32)
    memory.push(4)
    memory.push(np.array([5, 6]))
    assert model.agents_df["m"].to_list() == [[5], [6]]


def test_push_takes_a_column_scalar_series_or_selection():
    model = _model(4, x=[1, 2, 3, 4])
    memory = am.Memory(model, "m", 3, dtype=pl.Int64)
    memory.push("x")
    memory.push(7, where=np.array([True, False, True, False]))
    memory.push(pl.Series([0, 0, 0, 1]), where=pl.Series([False, False, False, True]))
    assert model.agents_df["m"].to_list() == [
        [None, 1, 7], [None, None, 2], [None, 3, 7], [None, 4, 1],
    ]


def test_clear_empties_all_or_selected_memories():
    model = _model(3)
    memory = am.Memory(model, "m", 2)
    memory.push(1.0)
    memory.clear(where=np.array([False, True, False]))
    assert memory.count().tolist() == [1, 0, 1]
    memory.clear()
    assert memory.count().tolist() == [0, 0, 0]


def test_statistics_match_python_over_the_stored_values():
    rng = np.random.default_rng(5)
    model = _model(40)
    memory = am.Memory(model, "m", 5)
    for _ in range(7):
        memory.push(rng.normal(size=40) * 1e8, where=rng.random(40) < 0.6)
    cells = model.agents_df["m"].to_list()
    want = _reference(cells)
    assert memory.count().tolist() == want["count"]
    assert _same(memory.sum(), np.array(want["sum"]))
    assert _same(memory.mean(), np.array(want["mean"]))
    assert _same(memory.min(), np.array(want["min"]))
    assert _same(memory.max(), np.array(want["max"]))
    assert _same(memory.last(), np.array(want["last"]))
    assert _same(memory.mean(empty=-1.0), np.array([v if c else -1.0 for v, c in zip(want["mean"], want["count"])]))


def test_float_sums_add_one_value_at_a_time():
    model = _model(1)
    memory = am.Memory(model, "m", 3)
    for value in (1e16, 1.0, -1e16):
        memory.push(value)
    assert memory.sum().tolist() == [0.0]  # math.fsum would give 1.0
    assert math.fsum([1e16, 1.0, -1e16]) == 1.0


def test_min_and_max_follow_python_for_nan_and_signed_zero():
    model = _model(3)
    memory = am.Memory(model, "m", 3)
    rows = [[math.nan, 1.0, 0.5], [0.0, -0.0, 2.0], [1.0, math.nan, -1.0]]
    for slot in range(3):
        memory.push([row[slot] for row in rows])
    assert _same(memory.min(), np.array([min(row) for row in rows]))
    assert _same(memory.max(), np.array([max(row) for row in rows]))


def test_integer_memories_are_exact():
    model = _model(2)
    memory = am.Memory(model, "m", 3, dtype=pl.Int64)
    big = 2 ** 62
    memory.push([big, 1])
    memory.push([big, 2])
    with pytest.raises(OverflowError):
        memory.sum()
    memory.push([-big, 3])
    assert memory.sum().tolist() == [big, 6]
    assert memory.sum().dtype == np.int64
    mean = memory.mean()
    assert mean.tolist() == [big / 3, 2.0]
    assert memory.min().tolist() == [-big, 1] and memory.max().tolist() == [big, 3]


def test_integer_statistics_need_an_integer_empty_for_empty_memories():
    model = _model(2)
    memory = am.Memory(model, "m", 2, dtype=pl.Int16)
    memory.push(np.array([3, 4]), where=np.array([True, False]))
    with pytest.raises(ValueError):
        memory.min()
    assert memory.min(empty=-1).tolist() == [3, -1]
    assert memory.last(empty=0).tolist() == [3, 0]
    assert math.isnan(memory.mean()[1])


def test_pushed_values_must_convert_exactly():
    model = _model(2, x=[0.5, 1.0])
    ints = am.Memory(model, "ints", 2, dtype=pl.Int8)
    floats = am.Memory(model, "floats", 2)
    with pytest.raises(TypeError):
        ints.push("x")
    with pytest.raises(TypeError):
        ints.push(300)
    with pytest.raises(TypeError):
        floats.push(2 ** 53 + 1)
    with pytest.raises(TypeError):
        floats.push(["a", "b"])
    with pytest.raises(ValueError):
        floats.push([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        floats.push(pl.Series([1.0, None]))
    with pytest.raises(ValueError):
        floats.push(1.0, where=[1, 0])
    with pytest.raises(ValueError):
        floats.push("ints")
    with pytest.raises(KeyError):
        floats.push("missing")
    ints.push(True)
    floats.push(np.array([2 ** 53, -3]))
    assert ints.count().tolist() == [1, 1] and floats.last().tolist() == [2.0 ** 53, -3.0]


# --- agent methods ------------------------------------------------------------

class _Trader(am.Agent):
    def step(self):
        self.prices.push(self.price)
        self.trades.push(1)


class _Market(am.Model):
    def setup(self):
        n = self.p["n"]
        self.add_agents(n, agent_class=_Trader, price=self.rng.normal(size=n) * 10)
        self.prices = am.Memory(self, "prices", 4)
        self.trades = am.Memory(self, "trades", 3, dtype=pl.Int8)

    def step(self):
        self.agents.step()
        self.agents.price = self.agents.array("price") * 1.5 + self.prices.mean(empty=0.0)


def test_agent_memory_reads_and_pushes_one_agent():
    model = _Market({**PARAMS, "n": 3, "steps": 2})
    model.run()
    agent = model.agents.by_id(1)
    cell = model.agents_df["prices"].to_list()[1]
    values = [v for v in cell if v is not None]
    assert agent.prices == values and agent.prices.to_list() == values
    assert len(agent.prices) == 2 and list(agent.prices) == values and agent.prices[-1] == values[-1]
    assert agent.prices.sum() == values[0] + values[1]
    assert agent.prices.mean() == (values[0] + values[1]) / 2
    assert agent.prices.min() == min(values) and agent.prices.max() == max(values)
    assert agent.prices.last() == values[-1]
    assert agent.trades.sum() == 2 and type(agent.trades.sum()) is int
    assert "AgentMemory('prices'" in repr(agent.prices)
    agent.prices.clear()
    assert not agent.prices and agent.prices.mean() != agent.prices.mean()
    assert agent.prices.min() is None and agent.prices.last(empty=0.0) == 0.0
    assert model.agents_df["prices"].to_list()[1] == [None] * 4


def test_agent_memory_statistics_equal_the_vectorized_ones():
    model = _Market({**PARAMS, "n": 30, "steps": 5})
    model.run()
    agents = model.agents
    for name in ("sum", "mean", "min", "max", "last"):
        vectorized = getattr(model.prices, name)()
        per_agent = [getattr(agent.prices, name)() for agent in agents]
        assert _same(vectorized, np.array(per_agent, dtype=np.float64)), name
    assert model.trades.sum().tolist() == [agent.trades.sum() for agent in agents]


def test_assigning_a_memory_attribute_is_refused():
    model = _Market({**PARAMS, "n": 2, "steps": 1})
    model.setup()
    agent = model.agents.by_id(0)
    with pytest.raises(TypeError, match="push"):
        agent.prices = [1.0]
    with pytest.raises(TypeError):
        agent.trades.push(0.5)
    with pytest.raises(TypeError):
        agent.trades.push(None)
    with pytest.raises(AttributeError):
        agent.prices.window = 3


def test_agent_pushes_keep_the_array_type_and_pending_writes():
    model = _Market({**PARAMS, "n": 2, "steps": 1})
    model.setup()
    agent = model.agents.by_id(0)
    agent.prices.push(1.0)
    agent.prices.push(2.0)
    assert agent.prices == [1.0, 2.0]
    assert model.agents_df.schema["prices"] == pl.Array(pl.Float64, 4)
    assert model.agents_df["prices"].to_list()[0] == [None, None, 1.0, 2.0]


class _Remembering(am.Agent):
    def setup(self):
        self.history.push(float(self.id))


class _SetupPushes(am.Model):
    def setup(self):
        self.history = am.Memory(self, "history", 2)
        self.add_agents(3, agent_class=_Remembering)


def test_pushes_during_agent_setup_reach_the_table():
    model = _SetupPushes(PARAMS)
    model.setup()
    assert model.agents_df.schema["history"] == pl.Array(pl.Float64, 2)
    assert model.agents_df["history"].to_list() == [[None, 0.0], [None, 1.0], [None, 2.0]]


# --- batched agent pushes ------------------------------------------------------

def _market_pair(n=200, steps=6, **run):
    batched = _Market({**PARAMS, "n": n, "steps": steps})
    batched_results = batched.run(**run)
    loop = _Market({**PARAMS, "n": n, "steps": steps})
    loop.run(auto_batch=False)
    return batched, batched_results, loop


def test_methods_that_only_push_run_as_one_batch():
    batched, results, loop = _market_pair()
    info = results.info["auto_batch"]
    assert info["batches"] == 6 and info["agent_calls"] == 6 * 200 and not info["fallbacks"]
    assert batched.agents_df.equals(loop.agents_df)


class _Overflowing(am.Agent):
    def step(self):
        self.counts.push(self.value)


class _OverflowModel(am.Model):
    def setup(self):
        self.add_agents(100, agent_class=_Overflowing, value=[1] * 99 + [1000])
        self.counts = am.Memory(self, "counts", 2, dtype=pl.Int8)

    def step(self):
        self.agents.step()


def test_a_push_the_memory_cannot_hold_raises_from_the_loop():
    model = _OverflowModel({**PARAMS, "steps": 1})
    with pytest.raises(TypeError):
        model.run()
    # The loop stopped at the last agent, as without batching.
    assert model.agents_df["counts"].to_list()[:99] == [[None, 1]] * 99
    assert model.agents_df["counts"].to_list()[99] == [None, None]


def test_push_on_an_attribute_that_is_not_a_memory_stays_in_the_loop():
    class Agent(am.Agent):
        def step(self):
            self.notes.push(self.x)

    class Model(am.Model):
        def setup(self):
            self.add_agents(80, agent_class=Agent, x=1.0)

        def step(self):
            self.agents.step()

    model = Model({**PARAMS, "steps": 1})
    with pytest.raises(AttributeError):
        model.run()
    reasons = [entry["reason"] for entry in model._auto_batch_fallbacks.values()]
    assert any("not an ambr.Memory" in reason for reason in reasons)


def test_push_of_a_computed_value_names_the_batched_push_form():
    class Agent(am.Agent):
        def step(self):
            self.prices.push(self.price * 2)

    class Model(am.Model):
        def setup(self):
            self.add_agents(80, agent_class=Agent, price=1.0)
            self.prices = am.Memory(self, "prices", 3)

        def step(self):
            self.agents.step()

    model = Model({**PARAMS, "steps": 1})
    results = model.run()
    reason = results.info["auto_batch"]["fallbacks"][0]["reason"]
    assert reason.startswith("The method calls self.prices.push().")
    assert "self.prices.push(self.price)" in reason
    assert model.prices.last().tolist() == [2.0] * 80


# --- population changes and contract replay -----------------------------------

def test_removing_agents_keeps_the_others_memories():
    model = _model(4)
    memory = am.Memory(model, "m", 2)
    memory.push([1.0, 2.0, 3.0, 4.0])
    model.agents_df = model.agents_df.filter(pl.col("id") != 1)
    memory.push(9.0)
    assert model.agents_df["m"].to_list() == [[1.0, 9.0], [3.0, 9.0], [4.0, 9.0]]


class _Logger(am.Agent):
    def step(self):
        self.model.agents.by_id(0).log.push(self.id)


class _LogRace(am.Model):
    def setup(self):
        self.add_agents(3, agent_class=_Logger)
        self.log = am.Memory(self, "log", 2, dtype=pl.Int64)

    def step(self):
        self.agents.step()


def test_replay_finds_order_dependent_pushes():
    params = {**PARAMS, "steps": 2, "seed": 7}
    plain = _LogRace(params)
    plain.run(contract="off")
    checked = _LogRace(params)
    results = checked.run(contract="check")
    races = [
        violation
        for cert in results["contract"]
        for violation in cert.violations
        if violation.kind == "activation_race"
    ]
    assert races and all(race.divergence_witness is not None for race in races)
    assert checked.agents_df.equals(plain.agents_df)
    assert checked.agents_df["log"].to_list()[0] == [1, 2]


def test_own_pushes_under_contract_checking_have_no_race():
    model = _Market({**PARAMS, "n": 5, "steps": 2})
    results = model.run(contract="check")
    assert not [v for cert in results["contract"] for v in cert.violations if v.kind == "activation_race"]


# --- GPU -------------------------------------------------------------------------

def _numpy_stand_in(monkeypatch):
    from ambr import execution

    monkeypatch.setattr(execution, "require_gpu", lambda: None)
    monkeypatch.setattr(execution, "get_array_module", lambda _: np)
    monkeypatch.setattr(execution, "to_device", np.copy)
    monkeypatch.setattr(execution, "to_host", np.copy)
    monkeypatch.setattr(execution, "make_device_rng", np.random.default_rng)
    monkeypatch.setattr(execution, "synchronize", lambda: None)


class _VectorMarket(am.Model):
    def setup(self):
        n = self.p["n"]
        self.add_agents(n, price=self.rng.normal(size=n) * 10)
        self.prices = am.Memory(self, "prices", 4)
        self.seen = []

    def step(self):
        self.prices.push("price")
        mean = self.prices.mean(empty=0.0)
        self.agents.price = self.agents.array("price") * 0.5 + mean
        if self.t == 2:
            # A host read in the middle of the run sees the memory.
            self.seen.append(self.agents.prices.to_list())


def test_a_gpu_run_keeps_the_memory_on_the_device_until_a_host_read(monkeypatch):
    cpu = _VectorMarket({**PARAMS, "n": 20, "steps": 4})
    cpu.run()
    _numpy_stand_in(monkeypatch)
    gpu = _VectorMarket({**PARAMS, "n": 20, "steps": 4})
    gpu.gpu().run()
    assert gpu.agents_df.equals(cpu.agents_df)
    assert gpu.seen == cpu.seen


def test_a_gpu_run_batches_agent_pushes(monkeypatch):
    loop = _Market({**PARAMS, "n": 100, "steps": 4})
    loop.run(auto_batch=False)
    _numpy_stand_in(monkeypatch)
    gpu = _Market({**PARAMS, "n": 100, "steps": 4})
    results = gpu.gpu().run()
    assert results.info["auto_batch"]["batches"] == 4
    assert gpu.agents_df.equals(loop.agents_df)


def test_adding_agents_during_a_gpu_run_keeps_device_pushes(monkeypatch):
    _numpy_stand_in(monkeypatch)

    class Growing(am.Model):
        def setup(self):
            self.add_agents(2)
            self.m = am.Memory(self, "m", 2)

        def step(self):
            self.m.push(float(self.t))
            self.add_agents(1)

    model = Growing({**PARAMS, "steps": 2})
    model.gpu().run()
    assert model.agents_df["m"].to_list() == [[0.0, 1.0], [0.0, 1.0], [None, 1.0], [None, None]]


@pytest.mark.skipif(not GPU_AVAILABLE, reason="needs CuPy and a CUDA device")
def test_gpu_statistics_equal_the_cpu_bit_for_bit():
    cpu = _VectorMarket({**PARAMS, "n": 5000, "steps": 6})
    cpu.run()
    gpu = _VectorMarket({**PARAMS, "n": 5000, "steps": 6})
    gpu.gpu().run()
    assert gpu.agents_df.equals(cpu.agents_df)


@pytest.mark.skipif(not GPU_AVAILABLE, reason="needs CuPy and a CUDA device")
def test_gpu_batched_pushes_equal_the_python_loop():
    loop = _Market({**PARAMS, "n": 300, "steps": 5})
    loop.run(auto_batch=False)
    gpu = _Market({**PARAMS, "n": 300, "steps": 5})
    results = gpu.gpu().run()
    assert results.info["auto_batch"]["batches"] == 5
    assert gpu.agents_df.equals(loop.agents_df)


@pytest.mark.skipif(not GPU_AVAILABLE, reason="needs CuPy and a CUDA device")
def test_gpu_memory_statistics_are_cupy_arrays_equal_to_the_cpu():
    import cupy

    rng = np.random.default_rng(11)
    values = [rng.normal(size=64) * 1e6 for _ in range(6)]
    masks = [rng.random(64) < 0.7 for _ in range(6)]
    cpu = _model(64)
    cpu_memory = am.Memory(cpu, "m", 5)
    for value, mask in zip(values, masks):
        cpu_memory.push(value, where=mask)

    class Probe(am.Model):
        def setup(self):
            self.add_agents(64)
            self.m = am.Memory(self, "m", 5)
            self.stats = {}

        def step(self):
            for value, mask in zip(values, masks):
                self.m.push(value, where=mask)
            for name in ("count", "sum", "mean", "min", "max", "last"):
                result = getattr(self.m, name)()
                assert isinstance(result, cupy.ndarray)
                self.stats[name] = result.get()

    probe = Probe({**PARAMS, "steps": 1})
    probe.gpu().run()
    for name, result in probe.stats.items():
        assert _same(result, getattr(cpu_memory, name)()), name
