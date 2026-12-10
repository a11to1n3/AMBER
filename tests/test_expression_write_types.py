"""A Polars expression written to agents never changes a value silently.

Polars gives the written column the supertype of its values and the
expression's. When that type holds the values that rows keep and the new
values exactly, the column takes it, as before. When it would round,
truncate or reinterpret one of them, the column takes the type a write of the
same values through a view gives it, and the write raises TypeError when no
type holds both. Each test runs on a view of every agent (one ``with_columns``)
and on a ``where(...)`` view (ids matched first).
"""

import datetime as dt

import polars as pl
import pytest

import ambr as am
from ambr._dtypes import expression_write_dtype

BIG = 2**53 + 1
DAY = dt.datetime(2020, 1, 1)
FIRST = pl.col("id") == 0


def model(values):
    m = am.Model({"seed": 1, "show_progress": False})
    m.agents_df = pl.DataFrame({"id": [0, 1, 2], "step": [0, 0, 0], "x": values})
    return m


def every_agent(m):
    return m.agents


def first_two(m):
    return m.agents.where(pl.col("id") < 2)


VIEWS = pytest.mark.parametrize("view", [every_agent, first_two], ids=["every agent", "where"])


def column(m):
    return m.agents_df.schema["x"], m.agents_df["x"].to_list()


@VIEWS
def test_an_integral_float_keeps_large_integers_exact(view):
    m = model(pl.Series([1, BIG, 3]))
    view(m).set(x=pl.when(FIRST).then(pl.lit(1.0)))
    assert column(m) == (pl.Int64, [1, BIG, 3])


@VIEWS
@pytest.mark.parametrize(
    "values, expression",
    [
        (pl.Series([1, BIG, 3]), pl.when(FIRST).then(pl.lit(1.5))),
        (pl.Series([1, BIG, 3]), pl.when(FIRST).then(pl.col("x") + 0.5)),
        (pl.Series([1, BIG, 3]), pl.when(FIRST).then(pl.lit(0.25, dtype=pl.Float32))),
        (pl.Series([0.5, 1.5, 2.5]), pl.when(FIRST).then(pl.lit(BIG))),
        (pl.Series([0.5, 1.5, 2.5]), pl.when(FIRST).then(pl.lit(2**63 + 5, dtype=pl.UInt64))),
        (pl.Series([DAY] * 3), pl.when(FIRST).then(pl.lit(5))),
        (pl.Series([DAY] * 3), pl.when(FIRST).then(pl.lit(1.5))),
        (pl.Series([1, 2, 3]), pl.when(FIRST).then(pl.lit(DAY).cast(pl.Datetime("ms")))),
        (pl.Series([0.5, 1.5, 2.5]), pl.when(FIRST).then(pl.lit(DAY))),
    ],
    ids=[
        "fraction into large integers",
        "column plus fraction",
        "float32 into large integers",
        "large integer into fractions",
        "uint64 beyond float64",
        "integer into datetimes",
        "float into datetimes",
        "datetime into integers",
        "datetime into floats",
    ],
)
def test_a_write_that_would_change_a_value_raises_and_leaves_the_table(values, expression, view):
    m = model(values)
    before = m.agents_df.clone()
    with pytest.raises(TypeError, match="'x'"):
        view(m).set(x=expression)
    assert m.agents_df.equals(before)
    with pytest.raises(TypeError, match="'x'"):
        view(m).x = expression


@pytest.mark.parametrize(
    "values, written",
    [
        (pl.Series([1, BIG, 3]), 1.0),
        (pl.Series([1, BIG, 3]), 1.5),
        (pl.Series([0.5, 1.5, 2.5]), BIG),
        (pl.Series([DAY] * 3), 5),
        (pl.Series([1, 2, 3]), DAY),
    ],
)
def test_it_gives_what_a_write_of_the_values_gives_when_polars_would_change_a_value(values, written):
    def outcome(write):
        m = model(values)
        try:
            write(m)
        except TypeError:
            return "TypeError"
        return column(m)

    expression = outcome(lambda m: m.agents.set(x=pl.when(FIRST).then(pl.lit(written))))
    plain = outcome(lambda m: setattr(m.agents.where(FIRST), "x", written))
    assert expression == plain


@pytest.mark.parametrize(
    "values, expression, expected",
    [
        (pl.Series([0.5, 1.5, 2.5]), pl.lit(BIG), (pl.Int64, [BIG] * 3)),
        (pl.Series([0.5, 1.5, 2.5], dtype=pl.Float32), pl.lit(BIG), (pl.Int64, [BIG] * 3)),
        (pl.Series([DAY] * 3), pl.lit(1.5), (pl.Float64, [1.5] * 3)),
        (pl.Series([1, BIG, 3]), pl.lit(0.5), (pl.Float64, [0.5] * 3)),
        (pl.Series([1e300, -1e300, 0.5]), pl.lit(BIG), (pl.Int64, [BIG] * 3)),
        (pl.Series([None, None, BIG]), pl.when(pl.col("x").is_null()).then(pl.lit(0.5)), None),
    ],
    ids=["large integer over floats", "large integer over float32", "float over datetimes",
         "float over large integers", "large integer over floats beyond int64",
         "float into nulls beside a large integer"],
)
def test_a_write_to_every_row_takes_the_expressions_values(values, expression, expected):
    m = model(values)
    if expected is None:
        with pytest.raises(TypeError, match="'x'"):
            m.agents.set(x=expression)
        return
    m.agents.set(x=expression)
    assert column(m) == expected


def polars_result(values, expression):
    frame = pl.DataFrame({"id": [0, 1, 2], "x": values}).with_columns(expression.alias("__new__"))
    return frame.select(
        pl.when(pl.col("__new__").is_not_null()).then(pl.col("__new__")).otherwise(pl.col("x"))
    ).to_series()


@pytest.mark.parametrize(
    "values, expression",
    [
        (pl.Series([1, 2, 3]), pl.when(FIRST).then(pl.lit(1.5))),
        (pl.Series([1, 2, 3]), pl.lit(1.0)),
        (pl.Series([1, 2, 3]), pl.col("x") / 2),
        (pl.Series([0.5, 1.5, 2.5], dtype=pl.Float32), pl.when(FIRST).then(pl.lit(0.1))),
        (pl.Series([1, 2, 3], dtype=pl.UInt8), pl.when(FIRST).then(pl.lit(300))),
        (pl.Series([1, 2, 3], dtype=pl.UInt8), pl.when(FIRST).then(pl.lit(-1))),
        (pl.Series([True, False, True]), pl.when(FIRST).then(pl.lit(2))),
        (pl.Series([DAY] * 3), pl.when(FIRST).then(pl.lit(DAY).cast(pl.Datetime("ms")))),
        (pl.Series([DAY] * 3).cast(pl.Datetime("ms")), pl.when(FIRST).then(pl.lit(DAY).cast(pl.Datetime("ns")))),
        (pl.Series(["a", "b", "c"]), pl.when(FIRST).then(pl.lit("z"))),
        (pl.Series([1, 2, 3]), pl.when(FIRST).then(pl.lit("z"))),
        (pl.Series([None, 2, 3]), pl.lit(None)),
    ],
    ids=["fraction into integers", "integral float", "halves", "float64 into float32", "300 into uint8",
         "-1 into uint8", "2 into booleans", "ms into us datetimes", "ns into ms datetimes", "strings",
         "string into integers", "null"],
)
def test_the_type_polars_gives_is_kept_when_it_holds_every_value(values, expression):
    m = model(values)
    m.agents.set(x=expression)
    expected = polars_result(values, expression)
    assert m.agents_df["x"].dtype == expected.dtype
    assert m.agents_df["x"].to_list() == expected.to_list()


def test_agents_read_the_values_kept_exact():
    class Holder(am.Agent):
        def setup(self):
            self.x = BIG if self.id == 1 else self.id

    m = am.Model({"seed": 1, "show_progress": False})
    m.add_agents(3, agent_class=Holder)
    m.agents.set(x=pl.when(FIRST).then(pl.lit(1.0)))
    assert [agent.x for agent in m.agents] == [1, BIG, 2]


def test_a_failed_write_leaves_what_agents_read():
    class Holder(am.Agent):
        def setup(self):
            self.x = BIG if self.id == 1 else self.id

    m = am.Model({"seed": 1, "show_progress": False})
    m.add_agents(3, agent_class=Holder)
    m.agents[2].x = 7
    with pytest.raises(TypeError, match="'x'"):
        m.agents.set(x=pl.when(FIRST).then(pl.lit(1.5)))
    assert [agent.x for agent in m.agents] == [0, BIG, 7]
    assert m.agents_df["x"].to_list() == [0, BIG, 7]


@pytest.mark.parametrize(
    "column_values, new_values, chosen",
    [
        (pl.Series([1, 2]), pl.Series([None, 3]), pl.Int64),
        (pl.Series(["a", "b"]), pl.Series([None, "c"]), pl.String),
        (pl.Series([1, 2]), pl.Series([None, "c"]), pl.String),
        (pl.Series([1, 2]), pl.Series([None, 1.5]), pl.Float64),
        (pl.Series([1, BIG]), pl.Series([1.0, None]), pl.Float64),
    ],
)
def test_expression_write_dtype_names_a_type_only_when_polars_would_change_a_value(
    column_values, new_values, chosen
):
    dtype = expression_write_dtype(column_values, new_values, chosen, "x")
    changes = column_values.to_list()[1] == BIG
    assert dtype == (pl.Int64 if changes else None)
