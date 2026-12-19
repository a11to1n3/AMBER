"""New agents keep the types and values they are given.

``add_agents`` stores a Polars Series in its own type, as it stores a NumPy
array. When new rows meet an existing column of another type, in
``add_agents`` or ``Population.add_agent``, the column keeps its type if the
new values convert to it exactly, and otherwise takes the first type that
holds the old and the new values exactly, as a write through a view does.
When Boolean, integer, float, datetime or duration values have no such type,
TypeError is raised and the agent table is unchanged.
"""

import datetime as dt
import warnings

import numpy as np
import polars as pl
import pytest

import ambr as am

BIG = 2**53 + 1


class Plain(am.Agent):
    pass


def model():
    return am.Model({"seed": 1, "show_progress": False})


SERIES = {
    "Float32": pl.Series([0.5, 1.5], dtype=pl.Float32),
    "Int32": pl.Series([1, -2], dtype=pl.Int32),
    "UInt8": pl.Series([1, 255], dtype=pl.UInt8),
    "nanosecond datetime": pl.Series([1_000_000_000_000_000_123, 5]).cast(pl.Datetime("ns")),
    "nanosecond duration": pl.Series([123, 5]).cast(pl.Duration("ns")),
    "millisecond datetime in UTC": pl.Series([0, 5]).cast(pl.Datetime("ms", "UTC")),
    "Categorical": pl.Series(["a", "b"], dtype=pl.Categorical),
    "Enum": pl.Series(["a", "b"], dtype=pl.Enum(["a", "b"])),
    "Array": pl.Series([[1, 2], [3, 4]], dtype=pl.Array(pl.Int8, 2)),
    "named": pl.Series("other", [0.5, 1.5], dtype=pl.Float32),
}


@pytest.mark.parametrize("agent_class", [None, Plain], ids=["columns", "agent class"])
@pytest.mark.parametrize("name", list(SERIES))
def test_a_series_keeps_its_type_and_values(name, agent_class):
    series = SERIES[name]
    m = model()
    m.add_agents(2, x=series, **({"agent_class": agent_class} if agent_class else {}))
    stored = m.agents_df["x"]
    assert stored.dtype == series.dtype
    assert stored.to_physical().to_list() == series.to_physical().to_list()


def test_a_later_series_of_the_same_type_keeps_it():
    m = model()
    m.add_agents(2, x=pl.Series([0.5, 1.5], dtype=pl.Float32))
    m.add_agents(2, x=pl.Series([0.25, 2.5], dtype=pl.Float32))
    assert m.agents_df.schema["x"] == pl.Float32
    assert m.agents_df["x"].to_list() == [0.5, 1.5, 0.25, 2.5]


def add_rows(m, how, value):
    if how == "add_agents":
        m.add_agents(2, x=value)
    else:
        m.population.add_agent(int(m.agents_df["id"].max()) + 1, m.t, x=value)


HOW = pytest.mark.parametrize("how", ["add_agents", "add_agent"])


@HOW
@pytest.mark.parametrize(
    "first, second, dtype, values",
    [
        (1, 2.5, pl.Float64, [1.0, 1.0, 2.5]),
        (1, 2.0, pl.Int64, [1, 1, 2]),
        (np.array([1, 1], dtype=np.uint8), 300, pl.Int64, [1, 1, 300]),
        (np.array([1, 1], dtype=np.uint8), -1, pl.Int64, [1, 1, -1]),
        (np.array([0.5, 0.5], dtype=np.float32), 0.1, pl.Float64, [0.5, 0.5, 0.1]),
        (np.array([0.5, 0.5], dtype=np.float32), 0.25, pl.Float32, [0.5, 0.5, 0.25]),
        (True, 2, pl.Int64, [1, 1, 2]),
        (BIG, 1.0, pl.Int64, [BIG, BIG, 1]),
        (1.5, 2, pl.Float64, [1.5, 1.5, 2.0]),
        (1, None, pl.Int64, [1, 1, None]),
        (None, 2.5, pl.Float64, [None, None, 2.5]),
    ],
    ids=["fraction into integers", "integral float into integers", "300 into uint8", "-1 into uint8",
         "0.1 into float32", "0.25 into float32", "2 into booleans", "integral float beside a large integer",
         "integer into floats", "null into integers", "float into nulls"],
)
def test_new_rows_keep_or_widen_the_column_exactly(first, second, dtype, values, how):
    m = model()
    m.add_agents(2, x=first)
    add_rows(m, how, second)
    assert m.agents_df.schema["x"] == dtype
    assert m.agents_df["x"].to_list()[:3] == values


def test_finer_datetimes_widen_the_column_unit():
    m = model()
    m.add_agents(2, x=pl.Series([0, 1]).cast(pl.Datetime("us")))
    m.add_agents(2, x=pl.Series([7, 8]).cast(pl.Datetime("ns")))
    assert m.agents_df.schema["x"] == pl.Datetime("ns")
    assert m.agents_df["x"].to_physical().to_list() == [0, 1000, 7, 8]


@HOW
@pytest.mark.parametrize(
    "first, second",
    [
        (0.5, BIG),
        (BIG, 1.5),
        (pl.Series([DAY := dt.datetime(2020, 1, 1)] * 2), 5),
        (1, DAY),
    ],
    ids=["large integer into fractions", "fraction beside a large integer", "integer into datetimes",
         "datetime into integers"],
)
def test_new_rows_that_no_type_holds_exactly_raise_and_leave_the_table(first, second, how):
    m = model()
    m.add_agents(2, x=first, y=1)
    before = m.population.data.clone()
    with pytest.raises(TypeError, match="'x'"):
        if how == "add_agents":
            m.add_agents(2, x=second, z=1)
        else:
            m.population.add_agent(5, m.t, x=second, z=1)
    assert m.population.data.equals(before)
    assert m.population.data.columns == before.columns


def test_setup_values_of_a_later_call_widen_the_column():
    class Half(am.Agent):
        def setup(self):
            self.x = self.id / 2

    m = model()
    m.add_agents(2, x=1)
    m.add_agents(2, agent_class=Half)
    assert m.agents_df.schema["x"] == pl.Float64
    assert m.agents_df["x"].to_list() == [1.0, 1.0, 1.0, 1.5]


def test_strings_still_turn_a_numeric_column_into_strings_with_a_warning():
    m = model()
    m.add_agents(2, x=1)
    with pytest.warns(UserWarning, match="falling back to String"):
        m.add_agents(2, x="a")
    assert m.agents_df["x"].to_list() == ["1", "1", "a", "a"]


def test_a_string_joins_a_categorical_column():
    m = model()
    m.add_agents(2, x=pl.Series(["a", "b"], dtype=pl.Categorical))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m.add_agents(2, x="c")
    assert m.agents_df.schema["x"] == pl.Categorical
    assert m.agents_df["x"].to_list() == ["a", "b", "c", "c"]


def test_new_columns_follow_the_existing_ones_in_the_order_given():
    m = model()
    m.add_agents(2, x=1)
    names = [f"c{i}" for i in range(12)]
    m.add_agents(2, **{name: i for i, name in enumerate(names)})
    assert m.agents_df.columns == ["id", "step", "x", *names]


ARRAYS = {
    "integers": np.array([1, -2, BIG]),
    "floats": np.array([1.5, np.nan, np.inf]),
    "Booleans": np.array([True, False, True]),
    "every second value": np.arange(6)[::2],
    "reversed": np.arange(3.0)[::-1],
    "small integers": np.arange(3, dtype=np.int32),
    "small floats": np.arange(3, dtype=np.float32),
    "other byte order": np.array([1.0, 2.0, 3.0], dtype=">f8"),
    "text": np.array(["a", "b", "c"]),
    "objects": np.array([1, None, 2], dtype=object),
}


@pytest.mark.parametrize("array", ARRAYS.values(), ids=ARRAYS)
def test_an_array_gives_the_column_that_its_list_gives(array):
    m = model()
    m.add_agents(3, x=array, y=list(array))
    frame = m.agents_df
    assert frame.schema["x"] == frame.schema["y"]
    assert frame["x"].equals(frame["y"].rename("x"))
    assert frame.schema["id"] == frame.schema["step"] == pl.Int64


@pytest.mark.parametrize(
    "value", [1, -(2**63) + 1, 2**63, 1.5, float("nan"), True, None, "a", np.float64(2.5), np.int32(4)]
)
def test_one_value_for_all_gives_the_column_that_its_list_gives(value):
    m = model()
    m.add_agents(3, x=value, y=[value] * 3)
    frame = m.agents_df
    assert frame.schema["x"] == frame.schema["y"]
    assert frame["x"].equals(frame["y"].rename("x"))


@pytest.mark.parametrize("values", [[1, 2, 3], [1.0, 2.0, 3.0], [True, True, True]])
def test_changing_an_array_afterwards_leaves_the_agents_unchanged(values):
    m = model()
    array = np.array(values)
    m.add_agents(3, x=array)
    array[:] = 0
    assert m.agents_df["x"].to_list() == values


@pytest.mark.parametrize("agent_class", [None, am.Agent])
def test_a_negative_number_of_agents_adds_none(agent_class):
    model = am.Model({"seed": 1, "show_progress": False})
    model.add_agents(3, x=1.0)
    options = {} if agent_class is None else {"agent_class": agent_class}
    assert len(model.add_agents(3 - 5, x=2.0, **options)) == 0
    assert model.agents_df["x"].to_list() == [1.0] * 3
    assert len(model.add_agents(1, x=3.0)) == 1 and model.agents_df["id"].to_list() == [0, 1, 2, 3]


def test_new_agents_need_integer_ids_to_follow():
    m = model()
    m.add_agents(2, x=1)
    m.agents_df = m.agents_df.with_columns(pl.col("id") + 0.5)
    with pytest.raises(TypeError, match="float"):
        m.add_agents(2, x=1)
    assert m.agents_df.height == 2
