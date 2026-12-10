"""Values written one by one reach the agent table exactly.

Agents set attributes one at a time, and AMBER writes them to the table
together when it is next read. A list assigned to a view or passed to
``add_agents`` is written the same way. Polars would give such a list one
inferred type and convert the other values to it without a check, so
``2**53 + 1`` next to ``2.5`` was rounded and ``2.5`` after a NumPy integer
became 2. Each value now keeps its value: the values take the inferred type
when it holds them all, and otherwise the first type that holds them all
exactly; TypeError is raised when there is none.
"""

import numpy as np
import polars as pl
import pytest

import ambr as am
import ambr.model
from ambr import _sweep
from ambr._dtypes import written_series

BIG = 2**53 + 1
VALUES = []


class Setter(am.Agent):
    def step(self):
        self.x = VALUES[self.id % len(VALUES)]


def model(n, column, agent_class=None):
    m = am.Model({"seed": 1, "show_progress": False})
    m.add_agents(n, x=column, **({"agent_class": agent_class} if agent_class else {}))
    return m


def by_attribute(values, column):
    VALUES[:] = values
    m = model(len(values), column, Setter)
    for agent in m.agents:
        agent.step()
    return m, len(values)


def by_sweep(values, column):
    """64 copies of the values: enough agents for ``agents.step()`` to sweep.

    The first step writes the column's own values; the second one sweeps.
    """
    if isinstance(column.dtype, pl.List):
        pytest.skip("sweeps hold columns of numbers, Booleans and strings only")
    n = 64 * len(values)
    m = model(n, pl.concat([column] * 64), Setter)
    VALUES[:] = column.to_list()
    m.agents.step()
    m.agents_df
    VALUES[:] = values
    started = []
    begin = _sweep.begin

    def recording(*args, **kwargs):
        sweep = begin(*args, **kwargs)
        started.append(sweep is not None)
        return sweep

    _sweep.begin = recording
    try:
        m.agents.step()
    finally:
        _sweep.begin = begin
    assert started == [True]
    return m, n


def by_view(values, column):
    m = model(len(values), column)
    m.agents.where(pl.col("id") >= 0).x = list(values)
    return m, len(values)


def by_set(values, column):
    m = model(len(values), column)
    m.agents.where(pl.col("id") >= 0).set(x=list(values))
    return m, len(values)


def by_add_agents(values, column):
    m = am.Model({"seed": 1, "show_progress": False})
    m.add_agents(len(values), x=list(values))
    return m, len(values)


def by_new_attribute(values, column):
    VALUES[:] = values
    m = am.Model({"seed": 1, "show_progress": False})
    m.add_agents(len(values), agent_class=Setter, w=1)
    for agent in m.agents:
        agent.step()
    return m, len(values)


ROUTES = [by_attribute, by_sweep, by_view, by_set, by_add_agents, by_new_attribute]


def plain(values):
    return [value.item() if isinstance(value, np.generic) else value for value in values]


@pytest.mark.parametrize("write", ROUTES, ids=lambda f: f.__name__[3:])
@pytest.mark.parametrize(
    "values, column, dtype",
    [
        ([BIG, 4.0], pl.Series([0, 0]), pl.Int64),
        ([np.int64(1), 2.5], pl.Series([0, 0]), pl.Float64),
        ([np.True_, 2.5], pl.Series([0, 0]), pl.Float64),
        ([np.int64(5), None, 2.5], pl.Series([0, 0, 0]), pl.Float64),
        ([1, 2.5], pl.Series([0, 0]), pl.Float64),
        ([[BIG], [4.0]], pl.Series([[0], [0]]), pl.List(pl.Int64)),
        ([[1], [2.5]], pl.Series([[0], [0]]), pl.List(pl.Float64)),
    ],
    ids=[
        "large integer and integral float",
        "fraction after a NumPy integer",
        "fraction after a NumPy Boolean",
        "NumPy integer, None and fraction",
        "integer and fraction",
        "lists with a large integer",
        "lists with a fraction",
    ],
)
def test_values_written_one_by_one_stay_exact(values, column, dtype, write):
    m, n = write(values, column)
    result = m.agents_df.sort("id")["x"]
    assert result.dtype == dtype
    assert result.to_list()[: len(values)] == plain(values)
    assert result.to_list() == plain(values) * (n // len(values))


@pytest.mark.parametrize("write", ROUTES, ids=lambda f: f.__name__[3:])
@pytest.mark.parametrize(
    "values, column",
    [
        ([BIG, 2.5], pl.Series([0, 0])),
        ([2.5, np.int64(BIG)], pl.Series([0, 0])),
        ([[BIG], [2.5]], pl.Series([[0], [0]])),
        ([[BIG, 2.5]], pl.Series([[0]])),
    ],
    ids=["large integer and fraction", "NumPy large integer after a fraction", "lists", "one mixed list"],
)
def test_values_no_type_holds_raise(values, column, write):
    with pytest.raises(TypeError, match="'x'"):
        m, _ = write(values, column)
        m.agents_df  # attribute writes are checked when the table is read


def test_agents_created_one_by_one_keep_their_values():
    m = am.Model({"seed": 1, "show_progress": False})
    first, second = am.Agent(m, 0), am.Agent(m, 1)
    first.x = BIG
    second.x = 4.0
    result = m.agents_df.sort("id")["x"]
    assert result.dtype == pl.Int64 and result.to_list() == [BIG, 4]


def test_the_update_join_fallback_keeps_the_chosen_type(monkeypatch):
    m = model(2, pl.Series([0, BIG]), am.Agent)
    m.agents[0].x = 4.0

    def unavailable(*args, **kwargs):
        raise RuntimeError("no row index")

    monkeypatch.setattr(ambr.model, "resolve_positions", unavailable)
    result = m.agents_df.sort("id")["x"]
    assert result.dtype == pl.Int64 and result.to_list() == [4, BIG]


def test_a_failed_flush_leaves_the_table():
    VALUES[:] = [BIG, 2.5]
    m = model(2, pl.Series([0, 0]), Setter)
    before = m.agents_df
    for agent in m.agents:
        agent.step()
    with pytest.raises(TypeError, match="'x'"):
        m.agents_df
    assert m.agents_df.equals(before)


@pytest.mark.parametrize(
    "values, dtype, expected",
    [
        ([BIG, 4.0], pl.Int64, [BIG, 4]),
        ([np.int64(1), 2.5], pl.Float64, [1.0, 2.5]),
        ([2.5, np.int64(1)], pl.Float64, [2.5, 1.0]),
        ([np.True_, 2.5], pl.Float64, [1.0, 2.5]),
        ([0, 2.5], pl.Float64, [0.0, 2.5]),
        ([True, 2], pl.Int64, [1, 2]),
        ([2**70, 4.0], pl.Float64, [float(2**70), 4.0]),
        ([np.float32(0.5), 1], pl.Float64, [0.5, 1.0]),
        ([1, np.float32(0.5)], pl.Float64, [1.0, 0.5]),
        ([np.float32(0.5), np.float32(1)], pl.Float32, [0.5, 1.0]),
        ([np.int32(1), np.uint8(2)], pl.Int64, [1, 2]),
        ([np.int32(1), 2**40, 2.5], pl.Float64, [1.0, float(2**40), 2.5]),
        ([np.float32(0.5), 0.1, 1], pl.Float64, [0.5, 0.1, 1.0]),
        ([[BIG], None, [4.0]], pl.List(pl.Int64), [[BIG], None, [4]]),
        ([[], [2.5]], pl.List(pl.Float64), [[], [2.5]]),
        ([np.array([1, 2]), np.array([2.5, 3.0])], pl.Array(pl.Float64, 2), [[1.0, 2.0], [2.5, 3.0]]),
        ([BIG, "a"], pl.String, [str(BIG), "a"]),
        ([np.int64(1), 2.5, "a"], pl.String, ["1", "2.5", "a"]),
        ([None, None], pl.Null, [None, None]),
    ],
    ids=[
        "integral float keeps integers",
        "NumPy integer first",
        "NumPy integer last",
        "NumPy Boolean first",
        "integer and fraction",
        "Boolean and integer",
        "power of two beyond 2**53",
        "NumPy float32 first, then an integer",
        "an integer first, then a NumPy float32",
        "NumPy float32 only",
        "NumPy int32 and uint8",
        "NumPy int32 first, then a larger integer",
        "NumPy float32 first, then a float64",
        "lists with null",
        "empty list",
        "NumPy arrays",
        "strings keep Polars' type",
        "strings after a NumPy integer",
        "nulls",
    ],
)
def test_written_series_keeps_each_value(values, dtype, expected):
    series = written_series("x", values)
    assert series.name == "x"
    assert series.dtype == dtype
    assert series.to_list() == expected


def test_written_series_type_does_not_depend_on_the_order_of_the_values():
    # The exact path queues values in the order agents write them, and a
    # Python-loop sweep in the order of the agents.
    import itertools

    pool = [3, 0.5, True, None, 2**60, np.int64(4), np.int32(4), np.uint8(4),
            np.float32(0.5), np.float64(0.25), np.bool_(True)]
    for combo in itertools.combinations(pool, 3):
        types = {str(written_series("x", list(order)).dtype) for order in itertools.permutations(combo)}
        assert len(types) == 1, (combo, types)


def test_written_series_keeps_nan_next_to_integers():
    series = written_series("x", [1, 2.5, float("nan")])
    assert series.dtype == pl.Float64
    assert series[:2].to_list() == [1.0, 2.5] and np.isnan(series[2])


@pytest.mark.parametrize(
    "values",
    [[BIG, 2.5], [2.5, np.int64(BIG)], [2**70 + 1, 1.5], [[BIG], [2.5]], [[BIG, 2.5]], [np.array([BIG]), np.array([2.5])]],
    ids=["integer", "NumPy integer", "beyond Int64", "lists", "one list", "NumPy arrays"],
)
def test_written_series_raises_when_no_type_holds_the_values(values):
    with pytest.raises(TypeError, match="'x'"):
        written_series("x", values)
