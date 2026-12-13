"""Rows that ``add_agent`` holds back give the agent table of rows appended at once.

``Population.add_agent`` holds back a row that fits the table's columns as it
is and appends the held rows together when code next reads or changes the
table. One model here appends every row at once (its ``Population._fits``
answers no for every row); the other holds rows back. The tests give both the
same calls and compare every answer, error and warning, the agents' reads,
the state of the random generator and the agent tables.
"""

import copy
import importlib.util
import math
import random
import re
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import ambr as am
import ambr._sweep as _sweep
import ambr.environments as environments
from ambr.population import Population


class Thing:
    """A value that no column type but Object holds."""

    def __repr__(self):
        return "Thing()"


class Mover(am.Agent):
    def setup(self):
        self.kind = "mover"


class RowModel(am.Model):
    def setup(self):
        pass


SIZE = (6, 5)
NAMES = ("wealth", "kind", "ratio", "alive", "tags", "thing", "extra", "grid_position")


class Side:
    """A model, its grid, and whether its population appends every row at once."""

    def __init__(self, at_once, seed, start):
        self.model = model = RowModel({"show_progress": False, "seed": seed})
        if at_once:
            model.population._fits = lambda row: False
        self.grid = am.GridEnvironment(model, size=SIZE)
        if start == "movers":
            model.add_agents(4, agent_class=Mover, wealth=[3, 1, 4, 1],
                             ratio=[0.5, 1.5, 2.5, 3.5], alive=[True, False, True, True])
        elif start == "rows":
            model.add_agents(4, wealth=[3, 1, 4, 1], kind="row", ratio=0.5, alive=True)


def plain(value):
    """``value`` with frames and columns as names, types and lists."""
    if isinstance(value, pl.DataFrame):
        return [(name, str(value[name].dtype), value[name].to_list()) for name in value.columns]
    if isinstance(value, pl.Series):
        return (str(value.dtype), value.to_list())
    if isinstance(value, (tuple, list)):
        return type(value)(plain(item) for item in value)
    return value


# Polars 1.18 names the type of a column of Python objects in its error text
# with a marker that depends on how the chunks of the column were made.
OBJECT_TYPE = re.compile(r'Object\("object", (?:None|Some\(object-registry\))\)')


def outcome(call, side):
    """What ``call`` returned or raised, and the warnings it gave, as text.

    Text, so that a NaN equals a NaN.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = ("returned", plain(call(side)))
        except (Exception, pl.exceptions.PanicException) as error:
            result = (type(error).__name__, OBJECT_TYPE.sub("Object", str(error)))
    return repr((result, [(warning.category.__name__, str(warning.message)) for warning in caught]))


def read(agent, name):
    try:
        return plain(getattr(agent, name))
    except AttributeError as error:
        return f"AttributeError {error}"


class Twin:
    """A model that holds added rows back and one that appends each at once, given the same calls."""

    def __init__(self, seed=0, start="movers"):
        self.held = Side(False, seed, start)
        self.at_once = Side(True, seed, start)
        self.log = []

    def same(self, call, note=""):
        if note:
            self.log.append(note)
        held = outcome(call, self.held)
        at_once = outcome(call, self.at_once)
        assert held == at_once, "\n".join(self.log[-14:] + [f"held:    {held}", f"at once: {at_once}"])
        return held

    def ids(self):
        """The ids in the table of the model that appends at once, read without a table call."""
        return self.at_once.model.population._data["id"].to_list()

    def waiting(self):
        return len(self.held.model.population._added)

    def check(self, what="sizes"):
        self.same(lambda side: (side.model.population.size, len(side.model.agents)), "sizes")
        if what == "reads":
            self.same(lambda side: [[read(agent, name) for name in NAMES]
                                    for agent in side.model.agents], "agent reads")
        elif what == "ids":
            self.same(lambda side: side.model.agents.ids, "agents.ids")
        elif what == "raw":
            self.same(lambda side: side.model.population.data, "population.data")
        elif what == "table":
            self.same(lambda side: side.model.agents_df, "agents_df")
        elif what == "grid":
            self.same(lambda side: [side.grid.get_agent_at_pos(cell) for cell in side.grid.positions],
                      "lookups")


# --- random sequences of calls -------------------------------------------------


def pick(rng, choices):
    """One of ``choices``, a list of (weight, value or function of the generator)."""
    value = rng.choices([value for _, value in choices], [weight for weight, _ in choices])[0]
    return value(rng) if callable(value) else value


ABSENT = "<absent>"
VALUES = {
    "wealth": [(60, lambda rng: rng.randrange(-5, 50)), (8, None), (6, lambda rng: rng.random()),
               (3, True), (3, 2 ** 70), (3, "rich"), (3, np.int64(3)), (3, np.float32(1.5)),
               (3, -2 ** 63), (3, 2 ** 63 - 1), (2, 2 ** 63), (6, ABSENT)],
    "kind": [(55, lambda rng: rng.choice(["mover", "row", "café", ""])), (10, None), (5, 3),
             (3, "\ud800"), (3, b"raw"), (24, ABSENT)],
    "ratio": [(50, lambda rng: rng.random()), (5, math.nan), (5, math.inf), (10, None), (6, 2),
              (3, True), (3, np.float64(0.25)), (18, ABSENT)],
    "alive": [(55, lambda rng: rng.random() < 0.5), (12, None), (4, 1), (4, "yes"), (25, ABSENT)],
    "tags": [(80, ABSENT), (6, (1, 2)), (5, [1.5]), (4, None), (3, "t"), (2, ())],
    "thing": [(90, ABSENT), (4, lambda rng: Thing()), (3, {"a": 1}), (3, None)],
    "extra": [(94, ABSENT), (3, 7), (3, None)],
    "grid_position": [(95, ABSENT), (2, (1, 1)), (2, None), (1, [0, 2])],
}


FITTING = {
    "Int64": lambda rng: rng.randrange(-5, 50),
    "Float64": lambda rng: rng.random(),
    "String": lambda rng: rng.choice(["mover", "row", "caf\u00e9", ""]),
    "Boolean": lambda rng: rng.random() < 0.5,
}


def some_attributes(rng, twin, plainly):
    """Attribute values of a new agent: with ``plainly``, of the types the columns have now."""
    attributes = {}
    schema = twin.at_once.model.population._data.schema
    for name, choices in VALUES.items():
        if plainly:
            value = FITTING.get(str(schema.get(name)))
            value = ABSENT if value is None or rng.random() < 0.2 else value(rng)
            if value is not ABSENT and rng.random() < 0.08:
                value = None
        else:
            value = pick(rng, choices)
        if value is not ABSENT:
            attributes[name] = value
    return attributes


def new_id(rng, ids):
    following = max((i for i in ids if type(i) is int and abs(i) < 10 ** 9), default=-1) + 1
    roll = rng.random()
    if roll < 0.90:
        return following
    if roll < 0.93:
        return following + rng.randrange(1, 5)
    if roll < 0.95:
        return np.int64(following)
    if roll < 0.97 and ids:
        return rng.choice(ids)  # an id the table has
    if roll < 0.98:
        return -following - 1
    return rng.choice([True, 2.0, "seven", 2 ** 63])


def add_call(rng, twin, place=False, quiet=False):
    """``Model.add_agent`` of a new agent; with ``place``, followed by a random empty cell for it.

    With ``quiet``, mostly an agent whose values fit the columns as they are.
    """
    ids = twin.ids()
    plainly = rng.random() < (0.95 if quiet else 0.7)
    agent_id = max((i for i in ids if type(i) is int and abs(i) < 10 ** 9), default=-1) + 1
    if not plainly:
        agent_id = new_id(rng, ids)
    attributes = some_attributes(rng, twin, plainly)

    def add(side):
        agent = Mover(side.model, agent_id)
        for name, value in attributes.items():
            setattr(agent, name, value)
        side.model.add_agent(agent)
        if place:
            cell = side.grid.get_random_empty_cell()
            return cell, side.grid.add_agent_from_id(agent_id, cell)
    return f"add_agent {agent_id!r} {attributes!r} place={place}", add


# Calls that leave the agent table as it is: agent writes are queued, and the
# grid answers from its index.
QUIET = ["write", "place", "remove", "lookup", "random", "size"]


def other_call(rng, twin, start, quiet=False):
    """One call that is not ``Model.add_agent``; with ``quiet``, one that leaves the table as it is."""
    ids = twin.ids()
    agent_id = rng.choice(ids) if ids and rng.random() < 0.95 else 10 ** 6
    cell = tuple(rng.randrange(n) for n in SIZE)
    if quiet:
        name = rng.choice(QUIET)
    else:
        name = rng.choices(
            ["write", "read", "place", "remove", "lookup", "random", "agents_df", "data",
             "get_agent_data", "set", "at_set", "add_agents", "add_movers", "drop", "population",
             "edit_held", "size"],
            [14, 10, 10, 4, 4, 5, 4, 4, 4, 3, 3, 3, 3, 3, 8, 3, 4],
        )[0]
    if name == "write":
        column = rng.choice(["wealth", "kind", "ratio", "alive", "mood"])
        value = pick(rng, VALUES.get(column, [(1, "calm")])[:2])
        value = None if value is ABSENT else value

        def write(side):
            setattr(side.model.agents.by_id(agent_id), column, value)
        return f"agent {agent_id}.{column} = {value!r}", write
    if name == "read":
        column = rng.choice(NAMES)
        return (f"agent {agent_id}.{column}",
                lambda side: read(side.model.agents.by_id(agent_id), column))
    if name == "place":
        return f"place {agent_id} {cell}", lambda side: side.grid.add_agent_from_id(agent_id, cell)
    if name == "remove":
        return f"remove {cell}", lambda side: side.grid.remove_agent_from_pos(cell)
    if name == "lookup":
        return f"lookup {cell}", lambda side: side.grid.get_agent_at_pos(cell)
    if name == "random":
        return "random", lambda side: (side.grid.get_random_empty_cell(),
                                       str(side.model.rng.bit_generator.state))
    if name == "agents_df":
        return "agents_df", lambda side: side.model.agents_df
    if name == "data":
        return "population.data", lambda side: side.model.population.data
    if name == "get_agent_data":
        return f"get_agent_data {agent_id}", lambda side: side.model.get_agent_data(agent_id)
    if name == "set":
        value = rng.randrange(9)
        return f"agents.set step {value}", lambda side: side.model.agents.set(step=value)
    if name == "at_set":
        some = rng.sample(ids, rng.randrange(1, len(ids) + 1)) if ids else []
        value = rng.random() < 0.5
        return (f"agents.at[{some}].set alive {value}",
                lambda side: side.model.agents.at[some].set(alive=value))
    if name == "add_agents":
        count = rng.randrange(0, 3)
        wealth = [rng.randrange(9) for _ in range(count)]
        return (f"add_agents {count} wealth {wealth}",
                lambda side: side.model.add_agents(count, wealth=wealth, kind="row") and None)
    if name == "add_movers":
        count = rng.randrange(1, 3)
        return (f"add_agents {count} Mover",
                lambda side: side.model.add_agents(count, agent_class=Mover, alive=True) and None)
    if name == "drop":
        def drop(side):
            model = side.model
            frame = model.agents_df
            for agent in [agent for agent in model.agents if agent.id == agent_id]:
                model.agents.remove(agent)
            model.agents_df = frame.filter(pl.col("id") != agent_id)
        return f"drop {agent_id}", drop
    if name == "edit_held":
        other_id = new_id(rng, ids)

        def edit(side):
            # A frame that code holds from before an agent was added is not
            # the model's table: an edit of it in place leaves the model as it is.
            model = side.model
            frame = model.agents_df
            model.add_agent(Mover(model, other_id))
            frame.replace_column(frame.get_column_index("step"),
                                 pl.Series("step", [77] * frame.height))
            return model.population.size
        return f"edit a held frame after add_agent {other_id!r}", edit
    if name == "size":
        return "size", lambda side: (side.model.population.size, len(side.model.agents))
    return population_call(rng, twin, agent_id, cell, start)


def population_call(rng, twin, agent_id, cell, start):
    """One call of ``model.population`` itself."""
    ids = twin.ids()
    wealth = rng.randrange(9)
    attributes = some_attributes(rng, twin, plainly=rng.random() < 0.7)
    calls = {
        "get_agent_value": lambda population: population.get_agent_value(agent_id, "wealth"),
        "batch_update": lambda population: population.batch_update({"step": [wealth] * len(ids)}),
        "batch_update where": lambda population: population.batch_update(
            {"step": wealth}, selector=pl.col("id") >= agent_id),
        "set_agent_value": lambda population: population.set_agent_value(agent_id, "step", wealth),
        "batch_update_by_ids": lambda population: population.batch_update_by_ids(
            [agent_id], {"step": [wealth]}),
        "data =": lambda population: setattr(
            population, "data", population.data.with_columns(pl.lit(wealth).alias("step"))),
        "replace_frame": lambda population: population.replace_frame(
            population.data.with_columns(pl.lit(wealth).alias("step")), ["step"]),
    }
    adds = {}
    if start == "rows":
        # Rows without agent objects.
        added = new_id(rng, ids)
        adds = {
            "add_agent": lambda population: population.add_agent(added, **attributes),
            "add_agent step": lambda population: population.add_agent(added, wealth, **attributes),
            "batch_add_agents": lambda population: population.batch_add_agents(
                2, wealth=[wealth, None], kind="row"),
        }
        calls.update(adds)
    name = rng.choice(sorted(calls))
    call = calls[name]

    def through_population(side):
        model = side.model
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            try:
                return call(model.population)
            finally:
                if name in adds:
                    model._bump_id_version(appended=True)  # as Model.add_agent does
    return f"population.{name} {agent_id} {wealth} {attributes!r}", through_population


CHECKS = ["sizes", "sizes", "sizes", "reads", "ids", "raw", "table", "grid"]


def run_random_calls(seed, start, steps=110, adds=0.55):
    """Give a twin ``steps`` random calls; return it and the most rows that waited at once."""
    rng = random.Random(seed)
    twin = Twin(seed=seed, start=start)
    most = 0
    quiet = 0
    for _ in range(steps):
        # Stretches of calls that leave the table as it is let rows wait.
        if quiet:
            quiet -= 1
        elif rng.random() < 0.12:
            quiet = rng.randrange(4, 25)
        if rng.random() < adds:
            note, call = add_call(rng, twin, place=rng.random() < 0.5, quiet=bool(quiet))
        else:
            note, call = other_call(rng, twin, start, quiet=bool(quiet))
        twin.same(call, note)
        most = max(most, twin.waiting())
        twin.check(rng.choice(CHECKS) if not quiet and rng.random() < 0.25 else "sizes")
    for what in ("reads", "ids", "grid", "raw", "table"):
        twin.check(what)
    assert twin.waiting() == 0
    return twin, most


@pytest.mark.parametrize("seed", range(40))
def test_random_calls_with_agent_objects_give_the_table_of_rows_appended_at_once(seed):
    run_random_calls(seed, "movers")


@pytest.mark.parametrize("seed", range(25))
def test_random_calls_from_an_empty_model_give_the_table_of_rows_appended_at_once(seed):
    run_random_calls(seed, "empty")


@pytest.mark.parametrize("seed", range(25))
def test_random_calls_on_rows_without_agent_objects_give_the_table_of_rows_appended_at_once(seed):
    run_random_calls(seed, "rows")


def test_the_random_calls_hold_rows_back():
    most = [run_random_calls(seed, start)[1] for seed in range(4) for start in ("movers", "rows")]
    assert sorted(most)[len(most) // 2] >= 5


# --- what is held back, and what writes it -------------------------------------


def filled_twin():
    """A twin with a typed table, a placed agent and three rows that wait."""
    twin = Twin()
    twin.same(lambda side: side.grid.add_agent_from_id(0, (0, 0)))
    for agent_id in (4, 5, 6):
        def add(side):
            agent = Mover(side.model, agent_id)
            agent.wealth, agent.ratio, agent.alive = agent_id * 2, agent_id / 4, agent_id % 2 == 0
            side.model.add_agent(agent)
        twin.same(add)
    assert twin.waiting() == 3
    return twin


def test_rows_that_fit_wait_until_the_table_is_read():
    twin = filled_twin()
    population = twin.held.model.population
    assert population._data.height == 4 and population.size == 7
    assert [row["id"] for row in population._added] == [4, 5, 6]
    frame = population.data
    assert frame.height == 7 and not population._added and population._data is frame
    assert frame["wealth"].to_list()[4:] == [8, 10, 12]
    assert frame["grid_position"].to_list() == [(0, 0)] + [None] * 6
    twin.check("raw")
    twin.check("table")


def test_the_rows_that_waited_are_one_chunk():
    twin = filled_twin()
    assert twin.held.model.population.data["id"].n_chunks() == 2
    assert twin.at_once.model.population.data["id"].n_chunks() == 4


READERS = {
    "agents_df": lambda side: side.model.agents_df,
    "population.data": lambda side: side.model.population.data,
    "get_agent_data": lambda side: side.model.get_agent_data(5),
    "a new agent reads its value": lambda side: side.model.agents.by_id(5).wealth,
    "an agent reads its value": lambda side: side.model.agents.by_id(1).wealth,
    "agents.ids": lambda side: side.model.agents.ids,
    "a column of the agents": lambda side: side.model.agents.wealth,
    "agents.set": lambda side: side.model.agents.set(step=3),
    "agents.at[...].set": lambda side: side.model.agents.at[[5, 1]].set(wealth=[70, 71]),
    "an agent write and a read of the table": lambda side: (
        setattr(side.model.agents.by_id(6), "wealth", 9), side.model.agents_df)[1],
    "agents_df =": lambda side: setattr(
        side.model, "agents_df", side.model.agents_df.filter(pl.col("id") != 5)),
    "add_agents": lambda side: side.model.add_agents(2, wealth=[1, 2]) and None,
    "add_agents with a class": lambda side: side.model.add_agents(2, agent_class=Mover) and None,
    "an agent that does not fit": lambda side: side.model.add_agent(
        Mover(side.model, 9)) or setattr(side.model.agents.by_id(9), "wealth", 1.5),
    "population.get_agent_value": lambda side: side.model.population.get_agent_value(6, "wealth"),
    "population.set_agent_value": lambda side: side.model.population.set_agent_value(6, "wealth", 1),
    "population.batch_update": lambda side: side.model.population.batch_update({"step": [2] * 7}),
    "population.batch_update_by_ids": lambda side: side.model.population.batch_update_by_ids(
        [6, 0], {"wealth": [1, 2]}),
    "population.batch_add_agents": lambda side: side.model.population.batch_add_agents(2, wealth=5),
    "population.data =": lambda side: setattr(
        side.model.population, "data", side.model.population.data.head(5)),
    "population.replace_frame": lambda side: side.model.population.replace_frame(
        side.model.population.data.with_columns(pl.lit(1).alias("step")), ["step"]),
    "a placement": lambda side: side.grid.add_agent_from_id(5, (2, 2)),
    "a placement and a lookup": lambda side: (
        side.grid.add_agent_from_id(6, (2, 3)), side.grid.get_agent_at_pos((2, 3)),
        side.grid.get_agent_at_pos((0, 0)), side.grid.empty_positions()),
    "a removal": lambda side: side.grid.remove_agent_from_pos((0, 0)),
    "a random empty cell": lambda side: side.grid.get_random_empty_cell(),
    "a step of the agents": lambda side: side.model.agents.step(),
    "a recorded step": lambda side: side.model.record_model("agents", side.model.population.size),
}


@pytest.mark.parametrize("name", sorted(READERS))
def test_code_that_reads_or_changes_the_table_finds_the_added_rows(name):
    twin = filled_twin()

    def call(side):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            return READERS[name](side)
    twin.same(call, name)
    for what in ("reads", "ids", "grid", "raw", "table"):
        twin.check(what)


ROWS = {
    "an int for a float column": {"ratio": 2},
    "a float for an int column": {"wealth": 2.5},
    "a bool for an int column": {"wealth": True},
    "an int beyond Int64": {"wealth": 2 ** 70},
    "the largest Int64": {"wealth": 2 ** 63 - 1},
    "the smallest Int64": {"wealth": -2 ** 63},
    "one more than the largest Int64": {"wealth": 2 ** 63},
    "a NumPy int": {"wealth": np.int64(3)},
    "a NumPy float": {"ratio": np.float64(0.5)},
    "a string for an int column": {"wealth": "rich"},
    "None for a number": {"wealth": None, "ratio": None, "alive": None, "kind": None},
    "a NaN": {"ratio": math.nan},
    "a new column": {"mood": "calm"},
    "a new column of None": {"mood": None},
    "a tuple": {"tags": (1, 2)},
    "a position": {"grid_position": (1, 1)},
    "no position": {"grid_position": None},
    "a Python object": {"thing": Thing()},
    "a string that Polars does not take": {"kind": "\ud800"},
    "bytes for a string column": {"kind": b"raw"},
    "an empty string": {"kind": ""},
    "nothing but an id": {},
}


@pytest.mark.parametrize("name", sorted(ROWS))
@pytest.mark.parametrize("waiting", [False, True])
def test_a_row_of_any_values_gives_the_table_of_a_row_appended_at_once(name, waiting):
    twin = filled_twin() if waiting else Twin()

    def add(side):
        agent = Mover(side.model, 8)
        for attribute, value in ROWS[name].items():
            setattr(agent, attribute, value)
        side.model.add_agent(agent)
    twin.same(add, name)
    twin.check("sizes")
    twin.same(add, name + " again")
    for what in ("reads", "raw", "table"):
        twin.check(what)


IDS = {"a NumPy id": np.int64(8), "a bool": True, "a float": 8.0, "a string": "eight",
       "an id beyond Int64": 2 ** 63, "a negative id": -3, "an id the table has": 1,
       "an id that waits": 5, "no id": None}


@pytest.mark.parametrize("name", sorted(IDS))
def test_an_agent_of_any_id_gives_the_table_of_a_row_appended_at_once(name):
    twin = filled_twin()
    twin.same(lambda side: side.model.add_agent(Mover(side.model, IDS[name])), name)
    twin.same(lambda side: side.grid.get_random_empty_cell(), "random")
    for what in ("sizes", "ids", "grid", "raw", "table"):
        twin.check(what)


def test_rows_without_an_id_give_the_table_of_rows_appended_at_once():
    held, at_once = Population(), Population()
    at_once._fits = lambda row: False
    tables = []
    for population in (held, at_once):
        population.add_agent(0)
        population.add_agent(None, None)
        population.add_agent(None, None)
        tables.append(plain(population.data))
        population.add_agent(1)
        population.add_agent(None)
        tables.append(plain(population.data))
    assert tables[:2] == tables[2:]
    assert held.data["id"].to_list() == [0, None, None, 1, None]


def test_the_column_types_are_read_again_for_a_table_that_other_code_holds():
    held, at_once = Population(), Population()
    at_once._fits = lambda row: False
    outcomes = []
    for population in (held, at_once):
        population.add_agent(0, kind="a")
        population.add_agent(1, kind="b")
        frame = population.data  # the table object itself
        with pytest.raises(Exception):
            population.add_agent(2, kind="\ud800")
        assert population._data is frame and population.size == 2
        # Code that holds the table object gives a column another type in place.
        frame.replace_column(frame.get_column_index("kind"), pl.Series("kind", [1, 2]))
        outcomes.append(outcome(lambda population: (population.add_agent(3, kind="c"),
                                                    population.data)[1], population))
    assert outcomes[0] == outcomes[1]


def test_rows_wait_only_in_a_table_with_rows():
    twin = Twin(start="empty")
    for agent_id in range(3):
        twin.same(lambda side: side.model.add_agent(Mover(side.model, agent_id)))
    # The first row makes the table; the next ones fit it.
    assert twin.held.model.population._data.height == 1 and twin.waiting() == 2
    twin.check("table")


def test_a_population_of_its_own_holds_rows_back():
    held, at_once = Population({"wealth": pl.Int64}), Population({"wealth": pl.Int64})
    at_once._fits = lambda row: False
    for population in (held, at_once):
        population.add_agent(0, wealth=1)
        population.add_agent(1, 3, wealth=2)
        population.add_agent(2)
    assert len(held._added) == 2 and held.size == at_once.size == 3
    assert plain(held.data) == plain(at_once.data)


@pytest.mark.parametrize("copier", [copy.copy, copy.deepcopy])
@pytest.mark.parametrize("waiting", [0, 2])
def test_a_copy_of_a_population_does_not_get_the_rows_added_after_it(waiting, copier):
    sizes = []
    for at_once in (False, True):
        population = Population()
        if at_once:
            population._fits = lambda row: False
        for agent_id in range(1 + waiting):
            population.add_agent(agent_id)
        assert len(population._added) == (0 if at_once else waiting)
        kept = copier(population)
        population.add_agent(7)
        kept.add_agent(8)
        kept.add_agent(9)
        sizes.append((kept.size, population.size, kept.data["id"].to_list(),
                      population.data["id"].to_list()))
    assert sizes[0] == sizes[1]
    assert sizes[0][:2] == (3 + waiting, 2 + waiting)


def test_a_frame_held_from_before_an_agent_was_added_is_not_the_table():
    twin = filled_twin()
    frames = {}

    def hold_and_add(side):
        frames[id(side)] = frame = side.model.agents_df
        side.model.add_agent(Mover(side.model, 9))
        frame.replace_column(frame.get_column_index("step"), pl.Series("step", [5] * frame.height))
        return frame.height
    twin.same(hold_and_add)
    for side in (twin.held, twin.at_once):
        assert side.model.population._data is not frames[id(side)]
    twin.check("raw")
    assert twin.held.model.population.data["step"].to_list() == [0] * 8


def test_queued_placements_of_rows_that_wait_reach_the_table():
    twin = Twin()

    def add_and_place(side):
        cells = []
        for agent_id in range(4, 12):
            side.model.add_agent(Mover(side.model, agent_id))
            cells.append(side.grid.get_random_empty_cell())
            side.grid.add_agent_from_id(agent_id, cells[-1])
        return cells
    twin.same(lambda side: side.grid.add_agent_from_id(0, (0, 0)))
    twin.same(lambda side: side.grid.get_agent_at_pos((0, 0)))  # the index is built
    twin.same(add_and_place)
    population = twin.held.model.population
    assert len(population._added) == 8 and population._data.height == 4
    twin.same(lambda side: side.model.population.data["grid_position"].to_list(), "the table")
    twin.check("grid")
    twin.check("table")


@pytest.mark.parametrize("copier", [copy.copy, copy.deepcopy])
def test_a_copy_of_a_population_has_the_rows_and_the_placements_that_wait(copier):
    twin = filled_twin()

    def place_and_copy(side):
        side.grid.add_agent_from_id(5, (2, 2))
        side.grid.add_agent_from_id(0, (3, 3))
        kept = copier(side.model.population)
        side.grid.add_agent_from_id(5, (4, 4))
        side.model.add_agent(Mover(side.model, 7))
        return kept.data["grid_position"].to_list(), kept.data["id"].to_list(), kept.size
    cells = [(3, 3), None, None, None, None, (2, 2), None]
    assert repr((cells, [0, 1, 2, 3, 4, 5, 6], 7)) in twin.same(place_and_copy)
    twin.check("grid")
    twin.check("table")


def test_a_position_that_an_agent_writes_while_rows_wait_does_not_build_the_index_again(monkeypatch):
    twin = filled_twin()
    twin.check("grid")
    builds = []
    build = environments._Occupancy.__init__
    monkeypatch.setattr(environments._Occupancy, "__init__",
                        lambda self, *args: builds.append(self) or build(self, *args))

    def add_and_write(side):
        for agent_id in (7, 8):
            side.model.add_agent(am.Agent(side.model, agent_id))
        side.grid.get_random_empty_cell()
        side.model.agents.by_id(8).grid_position = (1, 3)
        return side.grid.get_agent_at_pos((1, 3))
    assert "returned', 8)" in twin.same(add_and_write)
    for what in ("grid", "reads", "table"):
        twin.check(what)
    assert not builds


def test_rows_that_wait_after_positions_were_set_are_in_the_index():
    twin = filled_twin()
    twin.check("grid")
    cells = [(0, 0), (1, 1), None, (2, 2), None, None, None]
    twin.same(lambda side: side.model.agents.set(grid_position=pl.Series(cells, dtype=pl.Object)))
    twin.same(lambda side: side.model.add_agent(am.Agent(side.model, 7)))  # no write is queued
    assert twin.waiting() == 1 and not twin.held.model._pending_writes
    twin.same(lambda side: (side.grid.add_agent_from_id(7, (4, 4)),
                            side.grid.get_agent_at_pos((4, 4)), side.grid.get_agent_at_pos((1, 1))))
    assert 7 in environments._INDEXES[twin.held.grid].rows
    for what in ("grid", "reads", "table"):
        twin.check(what)


def test_a_refused_write_leaves_the_rows_and_the_placements_that_wait():
    twin = Twin()
    twin.same(lambda side: side.model.agents.set(load=[2 ** 60 + 1] * 4))

    def add_place_and_write(side):
        for agent_id in (4, 5):
            side.model.add_agent(Mover(side.model, agent_id))
            side.grid.add_agent_from_id(agent_id, side.grid.get_random_empty_cell())
        side.model.agents.by_id(1).wealth = 9
        side.grid.add_agent_from_id(0, (0, 0))
        side.model.agents.by_id(2).load = 2.5
    twin.same(add_place_and_write)
    assert "TypeError" in twin.same(lambda side: side.model.agents_df)
    for what in ("sizes", "grid", "reads", "table"):
        twin.check(what)
    frame = twin.held.model.agents_df
    assert frame["id"].to_list() == [0, 1, 2, 3, 4, 5] and frame["wealth"].to_list()[1] == 9
    assert frame["grid_position"].to_list()[0] == (0, 0) and frame["grid_position"][5] is not None


def test_an_index_built_while_rows_wait_has_their_agents(monkeypatch):
    twin = Twin(start="rows")
    extended = []
    extend = environments._Occupancy.extend
    monkeypatch.setattr(environments._Occupancy, "extend",
                        lambda self, *args: extended.append(self) or extend(self, *args))

    def add(side):
        for agent_id in (4, 5, 6):
            side.model.add_agent(am.Agent(side.model, agent_id))  # no write is queued
    twin.same(add)
    assert twin.waiting() == 3 and twin.held.grid not in environments._INDEXES
    # The grid's first call builds its index.
    twin.same(lambda side: (
        side.grid.add_agent_from_id(5, (2, 2)), side.grid.get_agent_at_pos((2, 2)),
        side.grid.add_agent_from_id(6, (2, 2)), side.grid.get_random_empty_cell()))
    assert environments._INDEXES[twin.held.grid].height == 7
    assert not extended  # each index was built from the whole table
    for what in ("grid", "raw", "table"):
        twin.check(what)


class Worker(am.Agent):
    def setup(self):
        self.wealth = 1

    def step(self):
        self.wealth += 2


def test_a_sweep_over_the_agents_takes_the_rows_that_wait(monkeypatch):
    begin = _sweep.begin
    started = []

    def counted(model, method_name, count):
        sweep = begin(model, method_name, count)
        # The sweep starts from the whole table.
        started.append((sweep is not None, len(model.population._added)))
        return sweep
    monkeypatch.setattr(_sweep, "begin", counted)
    tables = []
    for at_once in (False, True):
        model = RowModel({"show_progress": False, "seed": 1})
        if at_once:
            model.population._fits = lambda row: False
        model.add_agents(70, agent_class=Worker)
        for agent_id in range(70, 80):
            agent = Worker(model, agent_id)
            agent.wealth = 5
            model.add_agent(agent)
        assert len(model.population._added) == (0 if at_once else 10)
        model.agents.call("step")
        tables.append(repr(plain(model.agents_df)))
    assert tables[0] == tables[1]
    assert model.agents_df["wealth"].to_list() == [3] * 70 + [7] * 10
    assert started and started[:len(started) // 2] == started[len(started) // 2:]


class Founder(am.Agent):
    def setup(self):
        self.children = 0

    def step(self):
        if self.id % 2 == 0 and len(self.model.agents) < 40:
            child = Founder(self.model, self.model.following)
            child.children = 0
            self.model.following += 1
            self.model.add_agent(child)
            self.children += 1


class Founders(am.Model):
    def setup(self):
        self.following = 6
        self.add_agents(6, agent_class=Founder)

    def step(self):
        self.agents.step()

    def update(self):
        self.record_model("agents", len(self.agents))


def test_a_run_whose_agents_add_agents_gives_the_run_with_rows_appended_at_once(monkeypatch):
    def run():
        model = Founders({"steps": 4, "seed": 3, "show_progress": False})
        results = model.run()
        return plain(model.agents_df), plain(results["agents"]), plain(results["model"])
    held = run()
    monkeypatch.setattr(Population, "_fits", lambda self, row: False)
    assert repr(held) == repr(run())
    assert held[0][0][2] == list(range(len(held[0][0][2]))) and len(held[0][0][2]) > 6


# --- the work per added agent ---------------------------------------------------


def table_work(monkeypatch, call):
    """How often ``call`` appends rows to the table, and builds or compares a grid's index."""
    counts = {}

    def counted(owner, name):
        original = getattr(owner, name)
        counts[name] = 0

        def wrapper(*args, **kwargs):
            counts[name] += 1
            return original(*args, **kwargs)
        monkeypatch.setattr(owner, name, wrapper)

    with monkeypatch.context() as monkeypatch:
        counted(Population, "_align_and_concat")
        counted(Population, "_write_added")
        counted(environments._Occupancy, "__init__")
        counted(environments._Occupancy, "matches")
        call()
    return counts


class Settlers(am.Model):
    """Adds its agents one at a time and places each on a random empty cell."""

    def setup(self):
        self.grid = am.GridEnvironment(self, size=(30, 30))
        for agent_id in range(self.p["agents"]):
            agent = am.Agent(self, agent_id)
            agent.wealth = agent_id % 7
            agent.kind = "settler"
            self.add_agent(agent)
            self.grid.add_agent_from_id(agent_id, self.grid.get_random_empty_cell())


def test_the_table_work_of_adding_agents_one_at_a_time_does_not_grow_with_the_agents(monkeypatch):
    work = {}
    for agents in (50, 400):
        model = Settlers({"agents": agents, "seed": 2, "show_progress": False})
        work[agents] = table_work(monkeypatch, model.setup)
        assert model.agents_df.height == agents
        assert model.agents_df["grid_position"].null_count() == 0
    assert work[50] == work[400]
    assert sum(work[50].values()) <= 8


def test_the_segregation_example_sets_up_with_the_same_table_work_for_more_agents(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "examples" / "smac_calibration_advanced.py"
    spec = importlib.util.spec_from_file_location("smac_calibration_advanced_rows", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    work = {}
    for grid_size in (10, 20):
        model = module.SegregationModel({
            "grid_size": grid_size, "density": 0.6, "agent_type_distribution": "binary",
            "type_A_fraction": 0.5, "base_tolerance": 0.5, "base_mobility": 0.5,
            "neighborhood_radius": 1, "search_radius": 2, "max_location_evaluations": 5,
            "steps": 1, "seed": 1, "show_progress": False,
        })
        work[grid_size] = table_work(monkeypatch, model.setup)
        assert model.agents_df.height == int(grid_size * grid_size * 0.6)
    assert work[10] == work[20]
    assert sum(work[10].values()) <= 8


def test_next_id_tracks_out_of_order_and_non_int_held_ids():
    model = RowModel({"show_progress": False, "seed": 1})
    model.add_agent(am.Agent(model, 0))
    model.add_agent(am.Agent(model, 10))
    model.add_agent(am.Agent(model, 4))
    assert model.population._next_id() == 11

    # Non-int ids held in _added clear _added_max_id and fall back to scanning.
    str_model = RowModel({"show_progress": False, "seed": 1})
    str_model.add_agent(am.Agent(str_model, "a"))
    str_model.add_agent(am.Agent(str_model, "b"))
    assert len(str_model.population._added) == 1
    assert str_model.population._added_max_id is None
    with pytest.raises(TypeError):
        str_model.population._next_id()


def test_next_id_invalidates_cached_max_when_frame_is_handed_out():
    model = RowModel({"show_progress": False, "seed": 1})
    model.add_agents(3)
    assert model.population._next_id() == 3

    df = model.agents_df
    df.replace_column(df.get_column_index("id"), pl.Series("id", [0, 1, 99], dtype=pl.Int64))
    assert model.population._next_id() == 100

    pop_df = model.population.data
    pop_df.replace_column(
        pop_df.get_column_index("id"), pl.Series("id", [0, 1, 250], dtype=pl.Int64)
    )
    assert model.population._next_id() == 251

