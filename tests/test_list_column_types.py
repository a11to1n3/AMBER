"""List and Array columns keep every element exact.

Lists and arrays of Boolean, integer, float, datetime and duration values
follow the rule scalar writes follow, element by element: a column keeps its
type when every new element converts to it exactly, and otherwise takes the
first type that holds the old and the new elements exactly; a write that no
type holds raises TypeError. An Array column stays an Array when the new
lists have its width. Each test runs through every way a value reaches the
agent table: ``add_agents``, ``Population.add_agent``, a view assignment,
``set()`` on a view, an agent attribute and a Polars expression.
"""

import warnings

import polars as pl
import pytest

import ambr as am
from ambr._dtypes import exact_cast, null_elements, partial_write_dtype
from ambr.memory import Memory

BIG = 2**53 + 1


def model(column, agent_class=None):
    m = am.Model({"seed": 1, "show_progress": False})
    m.add_agents(3, x=column, **({"agent_class": agent_class} if agent_class else {}))
    return m


def add_agents(m, value):
    m.add_agents(1, x=pl.Series([value]))


def add_agent(m, value):
    m.population.add_agent(10, 0, x=value)


def view(m, value):
    m.agents.where(pl.col("id") == 2).x = [value]


def set_view(m, value):
    m.agents.where(pl.col("id") == 2).set(x=[value])


def attribute(m, value):
    m.agents[2].x = value


def expression(m, value):
    m.agents.set(x=pl.when(pl.col("id") == 2).then(pl.lit(pl.Series([value])).first()))


ROUTES = [add_agents, add_agent, view, set_view, attribute, expression]


def stored(m, write, old, value):
    """The column after ``write``, and the values it must hold."""
    frame = m.agents_df.sort("id")
    expected = old + [value] if write in (add_agents, add_agent) else old[:2] + [value]
    return frame["x"], expected


@pytest.mark.parametrize("write", ROUTES, ids=lambda f: f.__name__)
@pytest.mark.parametrize(
    "column, value, dtype",
    [
        (pl.Series([[1], [2], [3]]), [3.5], pl.List(pl.Float64)),
        (pl.Series([[1], [BIG], [3]]), [4.0], pl.List(pl.Int64)),
        (pl.Series([[1], [2], [3]], dtype=pl.List(pl.UInt8)), [300], pl.List(pl.Int64)),
        (pl.Series([[1], [2], [3]], dtype=pl.List(pl.UInt8)), [-1], pl.List(pl.Int64)),
        (pl.Series([[[1]], [[2]], [[3]]]), [[3.5]], pl.List(pl.List(pl.Float64))),
        (pl.Series([[1, 1], [2, 2], [3, 3]], dtype=pl.Array(pl.Int64, 2)), [1.5, 2.0], pl.Array(pl.Float64, 2)),
        (pl.Series([[1, 1], [2, 2], [3, 3]], dtype=pl.Array(pl.Int64, 2)), [None, 5], pl.Array(pl.Int64, 2)),
        (pl.Series([[1, 1], [2, 2], [3, 3]], dtype=pl.Array(pl.Int64, 2)), [], pl.List(pl.Int64)),
        (pl.Series([[1, 1], [2, 2], [3, 3]], dtype=pl.Array(pl.Int64, 2)), [1, 2, 3], pl.List(pl.Int64)),
    ],
    ids=[
        "fraction into integer lists",
        "integral float into large integer lists",
        "300 into UInt8 lists",
        "-1 into UInt8 lists",
        "fraction into nested integer lists",
        "fraction into an integer array",
        "null element into an integer array",
        "empty list into an array",
        "longer list into an array",
    ],
)
def test_elements_keep_or_widen_the_column_exactly(column, value, dtype, write):
    m = model(column, am.Agent if write is attribute else None)
    old = column.to_list()
    write(m, value)
    result, expected = stored(m, write, old, value)
    assert result.to_list() == expected
    if write is expression and isinstance(column.dtype, pl.Array):
        # Polars gives the expression a List type; it holds every element exactly.
        assert isinstance(result.dtype, pl.List)
    else:
        assert result.dtype == dtype


@pytest.mark.parametrize("write", ROUTES, ids=lambda f: f.__name__)
@pytest.mark.parametrize(
    "column, value",
    [
        (pl.Series([[0.5], [1.5], [2.5]]), [BIG]),
        (pl.Series([[1], [BIG], [3]]), [3.5]),
        (pl.Series([[[1]], [[BIG]], [[3]]]), [[3.5]]),
    ],
    ids=["large integer into float lists", "fraction into large integer lists", "nested"],
)
def test_elements_no_type_holds_raise_and_leave_the_table(column, value, write):
    m = model(column, am.Agent if write is attribute else None)
    before = m.agents_df
    with pytest.raises(TypeError, match="'x'"):
        write(m, value)
        m.agents_df  # an attribute write is checked when the table is read
    if write is not attribute:
        assert m.agents_df.equals(before)


def test_a_null_element_written_into_an_array_stays_null():
    m = model(pl.Series([[1, 1], [2, 2], [3, 3]], dtype=pl.Array(pl.Int64, 2)))
    m.agents.where(pl.col("id") == 2).x = pl.Series([[5, None]], dtype=pl.Array(pl.Int64, 2))
    result = m.agents_df.sort("id")["x"]
    assert result.dtype == pl.Array(pl.Int64, 2)
    assert result.to_list() == [[1, 1], [2, 2], [5, None]]


def test_null_elements_of_an_array_column_survive_a_write_to_other_rows():
    m = model(pl.Series([[1, None], [2, 2], [3, 3]], dtype=pl.Array(pl.Int64, 2)))
    m.agents.where(pl.col("id") == 2).x = pl.Series([[5, 5]], dtype=pl.Array(pl.Int64, 2))
    result = m.agents_df.sort("id")["x"]
    assert result.dtype == pl.Array(pl.Int64, 2)
    assert result.to_list() == [[1, None], [2, 2], [5, 5]]


def test_a_view_write_keeps_the_empty_slots_of_a_memory():
    m = am.Model({"seed": 1, "show_progress": False})
    m.add_agents(3, w=1.0)
    memory = Memory(m, "seen", 3)
    memory.push(pl.Series([1.0, 2.0, 3.0]))
    m.agents.where(pl.col("id") == 2).seen = pl.Series([[4.0, 5.0, 6.0]], dtype=pl.Array(pl.Float64, 3))
    assert m.agents_df.sort("id")["seen"].to_list() == [
        [None, None, 1.0],
        [None, None, 2.0],
        [4.0, 5.0, 6.0],
    ]
    assert list(memory.mean()) == [1.0, 2.0, 5.0]


def test_none_assigned_to_a_list_attribute_is_stored():
    m = model(pl.Series([[1], [2], [3]]), am.Agent)
    m.agents[1].x = None
    assert m.agents_df.sort("id")["x"].to_list() == [[1], None, [3]]


def test_strings_still_turn_numeric_lists_into_string_lists():
    m = model(pl.Series([[1], [2], [3]]))
    m.agents.where(pl.col("id") == 2).x = [["z"]]
    assert m.agents_df.sort("id")["x"].to_list() == [["1"], ["2"], ["z"]]


def test_numbers_still_join_a_string_list_column_as_strings():
    m = model(pl.Series([["a"], ["b"], ["c"]]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.add_agents(1, x=pl.Series([[3.5]]))
    assert m.agents_df.sort("id")["x"].to_list() == [["a"], ["b"], ["c"], ["3.5"]]


@pytest.mark.parametrize(
    "values, dtype, expected",
    [
        (pl.Series([[1.0], [2.0]]), pl.List(pl.Int64), [[1], [2]]),
        (pl.Series([[1.5]]), pl.List(pl.Int64), None),
        (pl.Series([[300]]), pl.List(pl.UInt8), None),
        (pl.Series([[1, 2]]), pl.Array(pl.Int64, 2), [[1, 2]]),
        (pl.Series([[1, 2, 3]]), pl.Array(pl.Int64, 2), None),
        (pl.Series([[1, 2]], dtype=pl.Array(pl.Int64, 2)), pl.Array(pl.Int64, 3), None),
        (pl.Series([[1, 2]], dtype=pl.Array(pl.Int64, 2)), pl.List(pl.Float64), [[1.0, 2.0]]),
        (pl.Series([1]), pl.List(pl.Int64), None),
        (pl.Series([[1]]), pl.Int64, None),
        (pl.Series([[[1.5]]]), pl.List(pl.List(pl.Int64)), None),
    ],
    ids=[
        "integral floats",
        "fraction",
        "out of range",
        "list to array",
        "list longer than the array",
        "array of another width",
        "array to float list",
        "scalar to list",
        "list to scalar",
        "nested fraction",
    ],
)
def test_exact_cast_converts_lists_element_by_element(values, dtype, expected):
    cast = exact_cast(values, dtype)
    if expected is None:
        assert cast is None
    else:
        assert cast.dtype == dtype and cast.to_list() == expected


def test_lists_of_strings_and_lists_of_another_depth_are_not_checked():
    assert partial_write_dtype(pl.Series([[1]]), pl.Series([["z"]]), "x") is None
    assert partial_write_dtype(pl.Series([[1]]), pl.Series([[[1]]]), "x") is None


@pytest.mark.parametrize(
    "values, expected",
    [
        (pl.Series([[1], None]), False),
        (pl.Series([[1], [None]]), True),
        (pl.Series([[[1]], [[None]]]), True),
        (pl.Series([[1, None]], dtype=pl.Array(pl.Int64, 2)), True),
        (pl.Series([1, None]), False),
    ],
    ids=["null list", "null element", "nested null element", "array", "scalars"],
)
def test_null_elements_ignores_null_lists(values, expected):
    assert null_elements(values) is expected
