"""Python-loop sweeps (``ambr._sweep``) give what the exact path gives.

Each comparison runs one model twice: with sweeps, and with ``_MIN_AGENTS``
above the population, so that every read and write goes through the column
descriptors and the write queue. The runs must leave the same agent table
(values and types), the same instance values and the same recorded reads.
"""

import copy
import inspect
import pickle

import numpy as np
import polars as pl
import pytest

import ambr as am
from ambr import _auto_batch, _sweep, base
from ambr.agent import _Column, _held_columns, _SweepColumn, ensure_column
from ambr.model import _ColumnWrites
from ambr.environments import SpaceEnvironment

N = 80
STEPS = 3
TRY_BATCH = _auto_batch.try_batch


@pytest.fixture(autouse=True)
def python_loop(monkeypatch):
    # Coverage uses the tracing API that stops batching under a debugger.
    monkeypatch.setattr("ambr._auto_batch.gettrace", lambda: None)
    # Keep every agent method in the Python loop, where sweeps run, both for
    # calls on the agent list and for activation.
    monkeypatch.setattr("ambr.sequences.try_batch", lambda agents, name: 0)
    monkeypatch.setattr("ambr._auto_batch.try_batch", lambda agents, name: 0)


@pytest.fixture
def held(monkeypatch):
    """The columns that each sweep holds, one sorted list per sweep."""
    found = []
    begin = _sweep.begin

    def recording(model, method_name, count):
        sweep = begin(model, method_name, count)
        if sweep is not None:
            found.append(sorted(entry[0] for entry in sweep.held))
        return sweep

    monkeypatch.setattr(_sweep, "begin", recording)
    return found


def make(agent_class, n=N, steps=STEPS, step=None, prepare=None, **extra):
    """A model of ``n`` agents that runs for ``steps`` steps.

    ``model.calls`` counts the steps, from 1; ``model.seen`` collects what
    the agents record; ``prepare(model)`` runs at the end of the setup.
    """

    class Model(am.Model):
        def setup(self):
            self.seen = []
            self.calls = 0
            for name, value in extra.items():
                setattr(self, name, value)
            self.add_agents(self.p.n, agent_class=agent_class)
            if prepare is not None:
                prepare(self)

        def step(self):
            self.calls += 1
            if step is None:
                self.agents.step()
            else:
                step(self)

    return Model({"n": n, "steps": steps, "seed": 3, "show_progress": False})


def build(agent_class, **kwargs):
    """Run a model of ``make`` and return it."""
    model = make(agent_class, **kwargs)
    model.run()
    return model


def outcome(model):
    frame = model.agents_df
    attrs = [
        {k: v for k, v in vars(agent).items() if k != "model" and not k.startswith("_ambr")}
        for agent in model.agents
    ]
    return frame, attrs, model.seen


def compare(monkeypatch, run):
    """``run()`` with sweeps and without; assert the same outcome."""
    swept = outcome(run())
    assert base._active_sweep is None and not _held_columns
    with monkeypatch.context() as patch:
        patch.setattr(_sweep, "_MIN_AGENTS", 10**9)
        exact = outcome(run())
    assert swept[0].schema == exact[0].schema
    # Polars finds no Object column equal, not even to itself.
    plain = [name for name, dtype in exact[0].schema.items() if dtype != pl.Object]
    assert swept[0].select(plain).equals(exact[0].select(plain))
    for name in exact[0].columns:
        if name not in plain:
            assert swept[0][name].to_list() == exact[0][name].to_list()
    assert swept[1] == exact[1]
    assert swept[2] == exact[2]
    return swept


class Wealth(am.Agent):
    def setup(self):
        self.wealth = 0.25 + self.id / 40

    def step(self):
        if self.wealth > 0.5:
            self.wealth = self.wealth * 0.99
        else:
            self.wealth = self.wealth + 0.1


class Giver(am.Agent):
    def setup(self):
        self.wealth = 1

    def step(self):
        if self.wealth > 0:
            other = self.model.agents.by_id(int(self.model.rng.integers(self.model.p.n)))
            other.wealth += 1
            self.wealth -= 1
            self.model.seen.append((self.id, other.id, other.wealth, self.wealth))


@pytest.mark.parametrize(
    "every, raise_by, whole",
    [(2, 1, [True] * STEPS), (2, 0.5, [False] + [True] * (STEPS - 1)), (10, 1, [False] * STEPS)],
    ids=["half-of-the-agents", "a-wider-type-first", "a-tenth-of-the-agents"],
)
def test_a_column_that_changed_in_part_is_written_back_exactly(
    monkeypatch, held, every, raise_by, whole
):
    # A quarter of the values or more written back as one column, when the
    # column keeps its type; otherwise agent by agent.
    class Part(am.Agent):
        def setup(self):
            self.wealth = self.id

        def step(self):
            if self.id % every == 0:
                self.wealth = self.wealth + raise_by

    kinds = []

    def step(model):
        model.agents.step()
        kinds.append(type(model._pending_writes.get("wealth")) is _ColumnWrites)
        model.seen.append([(type(a.wealth), a.wealth) for a in model.agents])

    swept = compare(monkeypatch, lambda: build(Part, step=step))
    assert held == [["wealth"]] * STEPS
    assert kinds == whole + [False] * STEPS
    assert swept[0].schema["wealth"] == (pl.Int64 if raise_by == 1 else pl.Float64)


@pytest.mark.parametrize(
    "start, value",
    [
        (str, np.int64(4)),
        (str, np.float32(0.5)),
        (int, np.int32(4)),
        (int, True),
        (float, 2**60),
        (bool, 1),
        (float, np.float32(0.5)),
    ],
    ids=["a-number-into-text", "a-float32-into-text", "an-int32-into-int64",
         "a-bool-into-int64", "a-large-int-into-float64", "an-int-into-bool",
         "a-float32-into-float64"],
)
def test_a_column_that_changed_in_part_takes_the_type_a_partial_write_gives(
    monkeypatch, held, start, value
):
    # Polars converts a value to the type of the values around it without a
    # check (4 to "4" in a String Series); the write of a third of the
    # values gives the type that writing those values gives.
    class Part(am.Agent):
        def setup(self):
            self.x = start(self.id)

        def step(self):
            if self.id % 3 == 0:
                self.x = value
            self.model.seen.append((type(self.x), self.x))

    compare(monkeypatch, lambda: build(Part))
    assert held == [["x"]] * STEPS


def test_a_value_no_type_holds_with_the_others_raises_as_on_the_exact_path(monkeypatch):
    import datetime

    class Part(am.Agent):
        def setup(self):
            self.x = self.id

        def step(self):
            if self.id % 3 == 0:
                self.x = datetime.datetime(2021, 1, 1)

    with pytest.raises(TypeError, match="no column type holds"):
        build(Part)
    with monkeypatch.context() as patch:
        patch.setattr(_sweep, "_MIN_AGENTS", 10**9)
        with pytest.raises(TypeError, match="no column type holds"):
            build(Part)


def test_a_table_replaced_before_a_partial_write_back_is_flushed_keeps_its_values(
    monkeypatch, held
):
    # The whole column holds the other rows' values from the table the sweep
    # read; once the table is replaced, only the changed values are written.
    class Part(am.Agent):
        def setup(self):
            self.wealth = self.id

        def step(self):
            if self.id % 2 == 0:
                self.wealth = self.wealth + 1

    def step(model):
        model.agents.step()
        population = model.population
        population.replace_frame(population.data.with_columns(pl.col("wealth") * 10))

    compare(monkeypatch, lambda: build(Part, step=step))
    assert held == [["wealth"]] * STEPS


# --- what a sweep holds -------------------------------------------------------


def test_an_own_field_rule_matches_the_exact_path(monkeypatch, held):
    compare(monkeypatch, lambda: build(Wealth))
    assert held == [["wealth"]] * STEPS


def test_writes_to_other_agents_match_the_exact_path(monkeypatch, held):
    compare(monkeypatch, lambda: build(Giver))
    assert held == [["wealth"]] * STEPS


def test_writes_of_every_value_type_match_the_exact_path(monkeypatch, held):
    class Mixed(am.Agent):
        def setup(self):
            self.tally = self.id
            self.flag = False
            self.label = "a"
            self.level = 1.0
            self.size = 2

        def step(self):
            self.tally = self.tally + (0.5 if self.id % 7 == 0 else 1)
            self.flag = not self.flag
            self.label = self.label + "b" if self.id % 2 else None
            self.level = np.float64(self.level) * 2
            self.size = np.array(self.size + 1)
            self.model.seen.append((self.tally, self.flag, self.label, self.level, self.size))

    swept = compare(monkeypatch, lambda: build(Mixed))
    assert held == [["flag", "label", "level", "size", "tally"]] * STEPS
    assert swept[0].schema["tally"] == pl.Float64


def test_a_subset_view_call_matches_the_exact_path(monkeypatch, held):
    def step(model):
        model.agents.where(pl.col("wealth") > 1.0).step()
        model.agents.call("step")
        model.seen.append(model.agents.where(pl.col("wealth") > 1e9).step().dtype)

    # Agents 31 and up start above 1.0; the empty view calls no agent.
    swept = compare(monkeypatch, lambda: build(Wealth, n=200, step=step))
    assert held == [["wealth"]] * (2 * STEPS)
    assert swept[2] == [np.dtype(np.float64)] * STEPS


def test_a_view_of_few_agents_is_not_swept(monkeypatch, held):
    def step(model):
        model.agents.where(pl.col("id") < 160).step()
        model.agents.where(pl.col("id") < 120).step()

    compare(monkeypatch, lambda: build(Wealth, n=8 * 128, step=step))
    assert held == [["wealth"]] * STEPS


def test_writes_queued_before_a_sweep_are_what_it_reads(monkeypatch, held):
    def step(model):
        model.agents.by_id(5).wealth = 9.0
        model.agents.by_id(6).wealth = 0.0
        model.agents.step()

    compare(monkeypatch, lambda: build(Wealth, step=step))
    assert held == [["wealth"]] * STEPS


def test_inherited_and_super_methods_match_the_exact_path(monkeypatch, held):
    class Rich(Wealth):
        def step(self):
            super().step()
            self.wealth = self.wealth + self.bonus()

        def bonus(self):
            return 0.01 if self.wealth > 1.0 else 0.0

    class Poor(Wealth):
        pass

    class Model(am.Model):
        def setup(self):
            self.seen = []
            self.add_agents(N // 2, agent_class=Rich)
            self.add_agents(N // 2, agent_class=Poor)

        def step(self):
            self.agents.step()

    def run():
        model = Model({"steps": STEPS, "seed": 3, "show_progress": False})
        model.run()
        return model

    compare(monkeypatch, run)
    assert held == [["wealth"]] * STEPS


def test_a_small_population_is_not_swept(monkeypatch, held):
    n = _sweep._MIN_AGENTS - 1
    compare(monkeypatch, lambda: build(Wealth, n=n))
    assert held == []


def test_a_column_with_a_class_value_is_not_held(monkeypatch, held):
    class Defaulted(Wealth):
        rate = 0.5

        def setup(self):
            super().setup()
            self.rate = 0.9

        def step(self):
            self.wealth = self.wealth * self.rate

    compare(monkeypatch, lambda: build(Defaulted))
    assert held == [["wealth"]] * STEPS


def test_agents_compared_by_value_are_not_swept(monkeypatch, held):
    # A held value is found by agent: an agent that the sweep did not load
    # must not find one by comparing equal to a loaded agent.
    class Swept(am.Agent):
        def setup(self):
            self.wealth = 1.0

        def step(self):
            self.wealth = self.wealth + 1.0

    class ByValue(Swept):
        def __eq__(self, other):
            return isinstance(other, Swept) and self.id == other.id

        __hash__ = Swept.__hash__

    # No ByValue agent exists: a class that can reach the column is enough.
    compare(monkeypatch, lambda: build(Swept))
    assert held == []


def test_a_column_holding_a_callable_is_not_held(monkeypatch, held):
    class CallableInt(int):
        def __call__(self):
            return int(self)

    class Calls(am.Agent):
        def setup(self):
            self.tally = 1
            self.wealth = 1.0

        def step(self):
            self.wealth = self.wealth + 1
            if callable(self.tally):
                self.model.seen.append(self.tally())
                return
            if self.id == 3:
                self.tally = CallableInt(7)
            else:
                self.tally = self.tally + 1
            self.model.seen.append(self.tally)

    compare(monkeypatch, lambda: build(Calls))
    # Agent 3 writes a callable in step 1, which ends that sweep; the later
    # sweeps leave the column to its descriptor.
    assert held == [["tally", "wealth"]] + [["wealth"]] * (STEPS - 1)


class Ager(am.Agent):
    def setup(self):
        self.age = self.id

    def step(self):
        self.age += 1


def test_batched_methods_do_not_start_sweeps(monkeypatch, held):
    monkeypatch.setattr("ambr.sequences.try_batch", TRY_BATCH)
    result = make(Ager).run()
    assert result.info["auto_batch"]["batches"] == STEPS
    assert held == []


# --- what ends a sweep --------------------------------------------------------


def test_reading_the_agent_table_mid_sweep_matches(monkeypatch, held):
    class Reader(Wealth):
        def step(self):
            super().step()
            if self.id in (10, 50):
                self.model.seen.append(self.model.agents_df["wealth"].to_list())
                self.model.seen.append(self.model.agents.wealth.to_list())

    compare(monkeypatch, lambda: build(Reader))


def test_column_writes_mid_sweep_match(monkeypatch, held):
    class Writer(Wealth):
        def step(self):
            super().step()
            if self.id != 20 + self.model.calls:
                return
            model = self.model
            if model.calls == 1:
                model.agents.wealth = [0.1] * model.p.n
            elif model.calls == 2:
                model.agents.set(wealth=[0.2] * model.p.n)
            elif model.calls == 3:
                model.agents_df = model.agents_df.with_columns(pl.col("wealth") + 1)
            else:
                model.agents.update_data({"wealth": [0.3] * model.p.n})

    compare(monkeypatch, lambda: build(Writer, steps=4))


def saving_the_table(model):
    """Keep the table before each sweep, for agents to put back."""
    model.saved = model.agents_df
    model.agents.step()


def test_frame_writes_that_read_no_queue_mid_sweep_match(monkeypatch, held):
    class Writer(Wealth):
        def step(self):
            super().step()
            if self.id != 20 + self.model.calls:
                return
            model = self.model
            if model.calls == 2:
                model.population.data = model.saved.with_columns(pl.col("wealth") - 1)
            elif model.calls == 3:
                model.update_agent_data(60, {"wealth": 100.0})
            elif model.calls == 4:
                model.space.df = model.saved.with_columns(pl.col("wealth") * 3)
            elif model.calls == 6:
                model.agents_df = model.saved

    def prepare(model):
        model.space = SpaceEnvironment(model, bounds=[(0, 20), (0, 20)])

    compare(monkeypatch, lambda: build(Writer, steps=6, step=saving_the_table, prepare=prepare))
    # Creating the space resets the model's id-to-row index. The agents hold
    # the table's rows in order, so the first step holds the column too.
    assert held == [["wealth"]] * 6


def test_replacing_the_table_in_place_mid_sweep_matches(monkeypatch, held):
    class Replacer(Wealth):
        def step(self):
            super().step()
            if self.id == 30:
                population = self.model.population
                population.replace_frame(population.data.with_columns(pl.col("wealth") * 2))

    compare(monkeypatch, lambda: build(Replacer))


def test_new_agents_mid_sweep_match(monkeypatch, held):
    class Parent(Wealth):
        def step(self):
            super().step()
            if self.id % 25 == 0:
                child = self.model.add_agents(1, agent_class=Wealth)
                self.model.seen.append(len(child))

    compare(monkeypatch, lambda: build(Parent))


def test_removing_agents_mid_sweep_matches(monkeypatch, held):
    class Leaver(Wealth):
        def step(self):
            super().step()
            if self.id % 30 == 7:
                self.model.agents.remove(self)
            self.model.seen.append(self.wealth)

    compare(monkeypatch, lambda: build(Leaver))


def overwriting_the_column(model):
    """Write the column over the view, which leaves the instance copies as they were."""
    model.agents.wealth = [float(agent_id) for agent_id in model.agents.ids]
    model.agents.step()


@pytest.mark.parametrize("how", ["remove", "clear"])
def test_agents_leaving_the_list_mid_sweep_read_their_instance_values(monkeypatch, held, how):
    # An agent outside the model's agent list reads its instance value, which
    # a column write over the view does not change.
    class Leaving(Wealth):
        def step(self):
            super().step()
            if self.id == 30:
                others = [self.model.agents.by_id(i) for i in (31, 40, 50)]
                if how == "remove":
                    self.model.agents.remove(others[0])
                else:
                    self.model.agents.clear()
                self.model.seen.append([other.wealth for other in others])
                others[1].wealth = others[1].wealth + 1

    compare(monkeypatch, lambda: build(Leaving, steps=1, step=overwriting_the_column))
    assert held == [["wealth"]]


@pytest.mark.parametrize("how", ["append", "insert"])
def test_a_copy_taking_over_an_id_mid_sweep_matches(monkeypatch, held, how):
    # The copy becomes the agent tracked under id 40, and the agent it copies
    # then reads its instance value.
    class Copier(Wealth):
        def step(self):
            super().step()
            if self.id == 30:
                original = self.model.agents.by_id(40)
                twin = copy.copy(original)
                if how == "append":
                    self.model.agents.append(twin)
                else:
                    self.model.agents.insert(len(self.model.agents), twin)
                self.model.seen.append((original.wealth, twin.wealth))

    compare(monkeypatch, lambda: build(Copier, steps=1, step=overwriting_the_column))
    assert held == [["wealth"]]


def test_reordering_the_agent_list_between_steps_matches(monkeypatch, held):
    def step(model):
        model.agents.step()
        model.agents.reverse()

    compare(monkeypatch, lambda: build(Giver, step=step))
    assert held == [["wealth"]] * STEPS


def test_swapping_ids_mid_sweep_matches(monkeypatch, held):
    class Swapper(Wealth):
        def step(self):
            super().step()
            if self.id == 10:
                other = self.model.agents.by_id(11)
                self.id, other.id = 11, 10
                self.model.seen.append((self.wealth, other.wealth))
                self.wealth = -1.0

    compare(monkeypatch, lambda: build(Swapper, steps=2))


def test_switching_class_mid_sweep_matches(monkeypatch, held):
    class Grown(Wealth):
        def step(self):
            self.wealth = self.wealth + 5

    class Growing(Wealth):
        def step(self):
            super().step()
            if self.id == 12:
                self.__class__ = Grown

    compare(monkeypatch, lambda: build(Growing))


def test_replacing_an_instance_dict_mid_sweep_matches(monkeypatch, held):
    class Renewed(Wealth):
        def step(self):
            if self.id == 12:
                self.__dict__ = dict(vars(self))
            super().step()
            self.model.seen.append(self.wealth)

    compare(monkeypatch, lambda: build(Renewed))


def test_deleting_an_instance_value_mid_sweep_matches(monkeypatch, held):
    class Forgetful(Wealth):
        def step(self):
            super().step()
            if self.id == 12:
                del self.wealth
            self.model.seen.append(self.wealth)

    compare(monkeypatch, lambda: build(Forgetful, steps=1))


def test_descriptor_writes_and_deletions_mid_sweep_match(monkeypatch, held):
    class Direct(Wealth):
        def step(self):
            super().step()
            if self.id == 10:
                object.__setattr__(self, "wealth", 7.0)
            if self.id == 11:
                object.__delattr__(self, "wealth")
            self.model.seen.append(self.wealth)

    compare(monkeypatch, lambda: build(Direct, steps=1))
    assert held == [["wealth"]]


def test_an_agent_without_a_model_mid_sweep_keeps_its_writes(monkeypatch, held):
    class Detached(Wealth):
        def step(self):
            model = self.model
            if self.id == 12:
                del self.model
            super().step()
            model.seen.append(self.wealth)

    def step(model):
        model.agents.step()
        model.agents.by_id(12).model = model

    compare(monkeypatch, lambda: build(Detached, step=step))


def test_a_nested_agent_call_mid_sweep_matches(monkeypatch, held):
    class Caller(Wealth):
        def step(self):
            super().step()
            if self.id == 40:
                self.model.agents.call("tax")
            self.model.seen.append(self.wealth)

        def tax(self):
            self.wealth = self.wealth - 0.05

    compare(monkeypatch, lambda: build(Caller))
    assert held == [["wealth"]] * (2 * STEPS)


def test_a_batched_call_mid_sweep_matches(monkeypatch, held):
    batches = []
    try_batch = TRY_BATCH

    def only_tax(agents, name):
        if name != "tax":
            return 0
        count = try_batch(agents, name)
        batches.append(count)
        return count

    monkeypatch.setattr("ambr.sequences.try_batch", only_tax)

    class Caller(Ager):
        def step(self):
            self.age += 2
            if self.id == 40:
                self.model.agents.tax()
            self.model.seen.append(self.age)

        def tax(self):
            self.age -= 1

    compare(monkeypatch, lambda: build(Caller))
    # One batch per step in each of the two runs.
    assert batches == [N] * (2 * STEPS)
    assert held == [["age"]] * STEPS


def test_a_copy_of_an_agent_reads_and_writes_the_queue(monkeypatch, held):
    class Twin(Wealth):
        def step(self):
            super().step()
            if self.id == 5:
                twin = copy.copy(self)
                self.model.seen.append(twin.wealth)
                twin.wealth = twin.wealth + 100
            self.model.seen.append(self.wealth)

    compare(monkeypatch, lambda: build(Twin))


def test_an_agent_copied_before_the_sweep_writes_the_queue(monkeypatch, held):
    class Twin(Wealth):
        def step(self):
            if self.id == 70:
                self.model.twin.wealth = 50.0
            super().step()
            self.model.seen.append(self.wealth)

    def step(model):
        if model.calls == 1:
            model.twin = copy.copy(model.agents.by_id(3))
        model.agents.step()

    compare(monkeypatch, lambda: build(Twin, step=step))


def test_agents_of_another_model_read_and_write_their_own_table(monkeypatch, held):
    class Peer(Wealth):
        def step(self):
            other = self.model.other.agents.by_id(self.id)
            self.wealth = self.wealth + other.wealth
            other.wealth = other.wealth * 2

    def run():
        other = build(Peer, steps=0)
        model = build(Peer, other=other)
        model.seen.append(other.agents_df["wealth"].to_list())
        return model

    compare(monkeypatch, run)


def test_a_value_compared_subclass_defined_mid_sweep_reads_its_own_values(monkeypatch, held):
    # Its agents would find a held value by comparing equal to a loaded agent.
    # Its own base class, so that the other tests' classes keep sweeping.
    class Origin(am.Agent):
        def setup(self):
            self.wealth = 1.0

        def step(self):
            if self.id == 9:

                class Twin(Origin):
                    def __eq__(self, other):
                        return getattr(other, "id", None) == self.id

                    def __hash__(self):
                        return object.__hash__(self.model.agents.by_id(self.id))

                twin = Twin.__new__(Twin)
                vars(twin).update(vars(self))
                self.wealth = self.wealth + 10
                self.model.seen.append(twin.wealth)
            self.wealth = self.wealth * 2

    compare(monkeypatch, lambda: build(Origin, steps=1))


def test_a_write_by_an_agent_of_a_class_the_sweep_did_not_load_hashes_nothing(monkeypatch, held):
    # The held values are found by agent, and only the loaded classes hash
    # and compare by identity: a write by an agent of another class must not
    # be looked up there.
    hashed = []

    class Outsider(am.Agent):
        def __hash__(self):
            hashed.append(1)
            return object.__hash__(self)

    class Origin(Wealth):
        def step(self):
            super().step()
            if self.id == 9:
                stray = Outsider.__new__(Outsider)
                stray.wealth = 5.0
                self.model.seen.append(vars(stray)["wealth"])

    compare(monkeypatch, lambda: build(Origin, steps=1))
    assert held == [["wealth"]]
    assert not hashed


def test_a_new_subclass_mid_sweep_gets_the_column_descriptor(monkeypatch, held):
    made = []

    class Maker(Wealth):
        def step(self):
            super().step()
            if self.id == 9 and self.model.calls == 1:
                made.append(type("Made", (Maker,), {"__hash__": Maker.__hash__}))
            self.model.seen.append(self.wealth)

    def step(model):
        model.agents.step()
        if model.calls == 1:
            model.add_agents(1, agent_class=made[-1])

    compare(monkeypatch, lambda: build(Maker, step=step))
    assert type(inspect.getattr_static(made[0], "wealth")) is _Column


def test_an_error_mid_sweep_keeps_the_writes_before_it(monkeypatch, held):
    class Failing(Wealth):
        def step(self):
            super().step()
            if self.id == 33 and self.model.calls == 2:
                raise RuntimeError("stop")

    def run():
        model = make(Failing)
        with pytest.raises(RuntimeError, match="stop"):
            model.run()
        return model

    compare(monkeypatch, run)
    assert held == [["wealth"]] * 2


# --- the class while and after a sweep runs -----------------------------------


def test_a_call_outside_a_run_puts_the_descriptors_back(monkeypatch, held):
    model = build(Wealth, steps=1)
    model.agents.step()
    assert held == [["wealth"]] * 2
    assert type(inspect.getattr_static(Wealth, "wealth")) is _Column
    with pytest.raises(AttributeError):
        Wealth.wealth
    assert base._active_sweep is None and not _held_columns


def test_the_column_descriptors_return_after_each_sweep(monkeypatch, held):
    during = []

    class Watched(Wealth):
        def step(self):
            super().step()
            if self.id == 0:
                during.append(type(inspect.getattr_static(Watched, "wealth")))

    build(Watched)
    assert during == [_SweepColumn] * STEPS
    assert type(inspect.getattr_static(Watched, "wealth")) is _Column
    assert base._active_sweep is None and not _held_columns


def namespaces(cls):
    """Each attribute of ``cls`` and of its bases, as the class dicts hold them."""
    return [(klass, name, value) for klass in cls.__mro__ for name, value in vars(klass).items()]


def same_objects(first, second):
    return len(first) == len(second) and all(
        a[0] is b[0] and a[1] == b[1] and a[2] is b[2] for a, b in zip(first, second)
    )


def test_a_sweep_writes_no_attribute_of_the_agent_class(monkeypatch, held):
    # CPython gives a class 1,000 type version tags, and each replacement of
    # a class attribute costs one. A class left without one loses the
    # interpreter's attribute and method caches for the rest of the process,
    # so more sweeps than that must leave the class dicts as they are.
    steps = 520
    during = []
    kinds = []

    class Watched(Wealth):
        def step(self):
            super().step()
            if self.id == 0:
                during.append(namespaces(Watched))
                kinds.append(type(inspect.getattr_static(Watched, "wealth")))

    build(Watched, steps=1)
    before = namespaces(Watched)
    # The descriptor is in the dict of Watched or, once another test has run
    # Wealth agents, of Wealth.
    column = inspect.getattr_static(Watched, "wealth")
    assert type(column) is _Column
    del during[:], kinds[:], held[:]

    model = build(Watched, steps=steps)
    assert held == [["wealth"]] * steps
    # The sweeps held the column through this descriptor ...
    assert kinds == [_SweepColumn] * steps
    # ... which stayed the class attribute, like every other one.
    assert all(same_objects(before, seen) for seen in during)
    assert same_objects(before, namespaces(Watched))
    assert inspect.getattr_static(Watched, "wealth") is column and type(column) is _Column
    # Its getter is the read of a _Column again, not the held values' lookup.
    agent = model.agents.by_id(7)
    assert column.fget.__self__ is column and column.fget(agent) == agent.wealth
    assert column.fset.__self__ is column and column.fdel.__self__ is column
    assert base._active_sweep is None and not _held_columns


def test_a_class_built_from_the_namespace_of_another_has_its_own_descriptors(monkeypatch, held):
    # dataclass(slots=True) and attrs.define return a class built from the
    # namespace of the class they are given.
    class First(am.Agent):
        def setup(self):
            self.wealth = 0.25 + self.id / 40

        def step(self):
            self.wealth = self.wealth * 2
            if self.id in (10, N + 10):
                # The descriptor's setter: the instance value, which a swept
                # agent does not read.
                object.__setattr__(self, "wealth", 7.0)
            self.model.seen.append(self.wealth)

    build(First, steps=1)
    Second = type("Second", (am.Agent,), dict(vars(First)))
    column = vars(First)["wealth"]
    other = vars(Second)["wealth"]
    assert type(other) is _Column and other is not column
    assert (other.name, other.default) == (column.name, column.default)
    assert Second._ambr_columns[1]["wealth"] is other

    class Model(am.Model):
        def setup(self):
            self.seen = []
            self.add_agents(N, agent_class=First)
            self.add_agents(N, agent_class=Second)

        def step(self):
            self.agents.step()

    def run():
        model = Model({"n": 2 * N, "steps": STEPS, "seed": 3, "show_progress": False})
        model.run()
        return model

    del held[:]
    compare(monkeypatch, run)
    assert held == [["wealth"]] * STEPS
    assert vars(First)["wealth"] is column and vars(Second)["wealth"] is other
    assert type(column) is _Column and type(other) is _Column


def test_a_sweep_leaves_the_reads_of_a_class_built_from_the_same_namespace(monkeypatch, held):
    # Agents of the second class cannot be keys of the held values: the class
    # compares them by value and gives them no hash.
    others = []

    class First(am.Agent):
        def setup(self):
            self.wealth = 1.0 + self.id

        def step(self):
            self.wealth = self.wealth + 1
            if self.id == 5 and others:
                self.model.seen.append(others[3].wealth)

    build(First, steps=1)
    namespace = dict(vars(First))
    assert type(namespace["wealth"]) is _Column
    namespace["__eq__"] = lambda self, other: isinstance(other, am.Agent) and self.id == other.id
    namespace["__hash__"] = None
    Second = type("Second", (am.Agent,), namespace)

    del held[:]
    apart = build(Second, steps=1)
    assert held == []
    others.extend(apart.agents)
    swept = compare(monkeypatch, lambda: build(First))
    assert held == [["wealth"]] * STEPS
    assert swept[2] == [5.0] * STEPS


def test_a_descriptor_copied_or_pickled_mid_sweep_is_an_ordinary_column(monkeypatch, held):
    made = []

    class Watched(Wealth):
        def step(self):
            super().step()
            if self.id == 0:
                column = inspect.getattr_static(Watched, "wealth")
                made.append((
                    column, type(column), copy.copy(column), copy.deepcopy(column),
                    pickle.loads(pickle.dumps(column)),
                ))

    model = build(Watched)
    assert held == [["wealth"]] * STEPS and len(made) == STEPS
    agent = model.agents.by_id(7)
    for column, kind, *clones in made:
        assert kind is _SweepColumn
        for clone in clones:
            assert type(clone) is _Column and clone is not column
            assert (clone.name, clone.default) == (column.name, column.default)
            # It reads the agent table, not the values the sweep held.
            assert clone.fget.__self__ is clone and clone.fget(agent) == agent.wealth


def test_a_descriptor_copied_under_another_name_is_not_held(monkeypatch, held):
    # Such a descriptor reads the column it was made for, so the values of
    # the column it is copied under are not what its reads return.
    class Source(am.Agent):
        def setup(self):
            self.wealth = 1.0

        def step(self):
            pass

    build(Source, steps=1)

    class Renamed(am.Agent):
        money = vars(Source)["wealth"]

        def setup(self):
            self.wealth = 1.0
            self.money = 5.0

        def step(self):
            self.money = self.money + 1
            self.model.seen.append(self.money)

    compare(monkeypatch, lambda: build(Renamed))
    assert held == []
    assert type(vars(Renamed)["money"]) is _Column


# --- populations and models a sweep covers in part or not at all --------------


def test_agent_classes_without_the_column_leave_it_to_the_others(monkeypatch, held):
    class Model(am.Model):
        def setup(self):
            self.seen = []
            self.add_agents(N, agent_class=Giver)
            self.add_agents(N // 4, agent_class=Ager)

        def step(self):
            self.agents.step()

    def run():
        model = Model({"n": N, "steps": STEPS, "seed": 3, "show_progress": False})
        model.run()
        return model

    compare(monkeypatch, run)
    assert held == [["age", "wealth"]] * STEPS


def test_an_agent_of_a_class_the_sweep_leaves_out_writes_the_column(monkeypatch, held):
    # Aging agents join before the table has an age column, so their class
    # reads age without a column descriptor and the sweep holds age for the
    # Ager agents only.
    class Aging(Giver):
        def step(self):
            super().step()
            if self.id == 7:
                self.age = 1
                # The sweep does not hold this agent's age: the write ends it.
                self.model.seen.append(base._active_sweep is None)

    class Model(am.Model):
        def setup(self):
            self.seen = []
            self.add_agents(N, agent_class=Aging)
            self.add_agents(N // 4, agent_class=Ager)

        def step(self):
            self.agents.step()

    def run():
        model = Model({"n": N, "steps": 1, "seed": 3, "show_progress": False})
        model.run()
        return model

    swept = compare(monkeypatch, run)
    assert held == [["age", "wealth"]]
    assert True in swept[2]


def test_a_table_in_another_order_is_swept_once_its_rows_are_known(monkeypatch, held):
    def step(model):
        if model.calls == 1:
            model.agents_df = model.agents_df.reverse()
        model.agents.step()

    compare(monkeypatch, lambda: build(Giver, step=step))
    # The first sweep after the reversal finds no id-to-row index and leaves
    # the columns to their descriptors; its flush builds the index.
    assert held == [["wealth"]] * (STEPS - 1)


def test_an_agent_bound_to_another_model_stops_sweeps(monkeypatch, held):
    def step(model):
        if model.calls == 2:
            model.agents.by_id(3).model = make(Wealth, n=1)
        model.agents.step()

    compare(monkeypatch, lambda: build(Wealth, step=step))
    assert held == [["wealth"]]


def test_a_model_with_its_own_write_queue_is_not_swept(monkeypatch, held):
    class Queued(am.Model):
        def setup(self):
            self.seen = []
            self.add_agents(N, agent_class=Wealth)

        def step(self):
            self.agents.step()

        def _queue_write(self, column, agent_id, value):
            self.seen.append((column, agent_id, value))
            super()._queue_write(column, agent_id, value)

    def run():
        model = Queued({"steps": STEPS, "seed": 3, "show_progress": False})
        model.run()
        return model

    compare(monkeypatch, run)
    assert held == []


@pytest.mark.parametrize("contract", ["check", "raise"])
def test_contract_runs_are_not_swept(monkeypatch, held, contract):
    def run():
        model = make(Wealth)
        model.run(contract=contract)
        return model

    compare(monkeypatch, run)
    assert held == []


# --- activation (ambr.scheduling.activate) ------------------------------------


def activating(mode, method="step"):
    """A model step that activates the agents in ``mode``."""
    return lambda model: model.activate_agents(mode, method=method)


@pytest.mark.parametrize("mode", ["sequential", "random", "simultaneous"])
@pytest.mark.parametrize("agent_class", [Wealth, Giver], ids=["own", "transfer"])
def test_activation_matches_the_exact_path(monkeypatch, held, mode, agent_class):
    compare(monkeypatch, lambda: build(agent_class, step=activating(mode)))
    assert held == [["wealth"]] * STEPS


class Staged(am.Agent):
    def setup(self):
        self.wealth = 0.25 + self.id / 40
        self.share = 0.0

    def step(self):
        other = self.model.agents.by_id((self.id + 1) % self.model.p.n)
        self.share = (self.wealth + other.wealth) / 2

    def advance(self):
        self.wealth = self.share
        self.model.seen.append(self.wealth)


def test_simultaneous_activation_sweeps_each_phase(monkeypatch, held):
    compare(monkeypatch, lambda: build(Staged, step=activating("simultaneous")))
    assert held == [["share", "wealth"]] * (2 * STEPS)


def test_a_plain_list_of_agents_is_swept(monkeypatch, held):
    def step(model):
        am.activate(list(reversed(model.agents)), "random", rng=model.rng)

    compare(monkeypatch, lambda: build(Giver, step=step))
    assert held == [["wealth"]] * STEPS


class Plain(am.Agent):
    def step(self):
        self.wealth = self.wealth * 0.99 + 0.01


@pytest.mark.parametrize("written", [0, 2], ids=["no-writes", "every-other-agent"])
def test_a_column_some_agents_read_from_the_table_is_held_without_a_row_index(
    monkeypatch, held, written
):
    # The new table has no id-to-row index. The agents hold its rows in
    # order, so a column that some agents read from the table is held from
    # the first step: each agent's row is its place in the list.
    class Reader(am.Agent):
        def step(self):
            self.wealth = self.wealth * 0.99 + 0.01

    def prepare(model):
        model.agents_df = model.agents_df.with_columns(wealth=pl.col("id") / 40 + 0.25)
        # The class reads the new column through the table from the start.
        ensure_column(Reader, "wealth")
        if written:
            for agent in model.agents:
                if agent.id % written:
                    agent.wealth = 1.0

    compare(monkeypatch, lambda: build(Reader, step=activating("random"), prepare=prepare))
    assert held == [["wealth"]] * STEPS


def test_a_list_in_another_order_waits_for_the_row_index(monkeypatch, held):
    # The agents do not hold the table's rows in order: a column that they
    # read from the table is held once the first step's reads built the index.
    def prepare(model):
        model.agents_df = model.agents_df.with_columns(wealth=pl.col("id") / 40 + 0.25)
        ensure_column(Plain, "wealth")
        model.agents.agents.reverse()

    compare(monkeypatch, lambda: build(Plain, step=activating("random"), prepare=prepare))
    assert held == [["wealth"]] * (STEPS - 1)


def test_sweeps_hold_their_columns_after_a_removal(monkeypatch, held):
    # The table loses a row between two sweeps. The agents still hold its
    # rows in order, so the next sweep holds the column without the index.
    def step(model):
        model.agents.step()
        model.agents.by_id(10 * model.calls).remove()
        model.seen.append(model.agents_df.height)

    frame, _attrs, seen = compare(monkeypatch, lambda: build(Wealth, step=step))
    assert held == [["wealth"]] * STEPS
    assert seen == [N - 1, N - 2, N - 3]
    assert frame["id"].to_list() == [i for i in range(N) if i not in (10, 20, 30)]


def test_a_removal_that_the_table_has_not_dropped_yet_matches(monkeypatch, held):
    # The row of the removed agent is still in the table when the next sweep
    # starts: nothing read the table in between.
    def step(model):
        model.agents.step()
        model.agents.by_id(10 * model.calls).remove()

    frame, _attrs, _seen = compare(monkeypatch, lambda: build(Wealth, step=step))
    assert held == [["wealth"]] * STEPS
    assert frame.height == N - STEPS


def test_removals_mid_sweep_match(monkeypatch, held):
    class Dying(Wealth):
        def step(self):
            super().step()
            self.model.seen.append(self.id)
            if self.id == 20 + self.model.calls:
                agents = self.model.agents
                agents.by_id(60 + self.model.calls).remove()    # its turn has not come
                agents.by_id(5 + self.model.calls).remove()     # called already
                self.remove()

    frame, _attrs, seen = compare(monkeypatch, lambda: build(Dying))
    gone = {61, 6, 21, 62, 7, 22, 63, 8, 23}
    assert frame["id"].to_list() == [i for i in range(N) if i not in gone]
    # Each sweep calls every agent it still has once.
    assert len(seen) == (N - 1) + (N - 4) + (N - 7)
    assert held == [["wealth"]] * STEPS


class Nesting(am.Agent):
    def setup(self):
        self.wealth = 0.25 + self.id / 40
        self.age = 0

    def step(self):
        self.wealth = self.wealth * 0.99 + 0.01
        if self.id == 40:
            self.model.activate_agents("random", method="birthday")
            self.model.seen.append(self.model.agents_df["wealth"].sum())

    def birthday(self):
        self.age = self.age + 1


def test_activation_inside_a_sweep_ends_the_sweep_first(monkeypatch, held):
    compare(monkeypatch, lambda: build(Nesting))
    assert held == [["wealth"], ["age"]] * STEPS


@pytest.mark.parametrize("mode", ["random", "simultaneous"])
def test_an_error_mid_activation_puts_the_descriptors_back(monkeypatch, held, mode):
    class Failing(Wealth):
        def step(self):
            super().step()
            if self.id == 33 and self.model.calls == 2:
                raise RuntimeError("stop")

    def run():
        model = make(Failing, step=activating(mode))
        with pytest.raises(RuntimeError, match="stop"):
            model.run()
        assert base._active_sweep is None and not _held_columns
        assert type(inspect.getattr_static(Wealth, "wealth")) is _Column
        return model

    compare(monkeypatch, run)
    assert held == [["wealth"]] * 2


@pytest.mark.parametrize("mode", ["sequential", "random", "simultaneous"])
def test_contract_runs_of_activation_are_not_swept(monkeypatch, held, mode):
    def run():
        model = make(Wealth, step=activating(mode))
        model.run(contract="check")
        return model

    compare(monkeypatch, run)
    assert held == []


def test_activating_objects_whose_model_has_no_attribute_dict_calls_them():
    class Host:
        __slots__ = ()

    class Thing:
        def __init__(self):
            self.model = Host()
            self.calls = 0

        def step(self):
            self.calls += 1

    things = [Thing() for _ in range(3)]
    am.activate(things, "random")
    assert [thing.calls for thing in things] == [1, 1, 1]


# --- writes of the value a column already held --------------------------------


class Rewriter(am.Agent):
    """Writes that leave the object the column held, and some that change it."""

    def setup(self):
        self.flag = self.id % 2 == 0
        self.level = self.id
        self.other = 0

    def step(self):
        self.flag = self.flag  # the object the column holds
        self.level = self.level + 1  # and back: the same small int again
        self.level = self.level - 1
        if self.id % 5 == 0:
            self.level = self.level + 3
        self.model.seen.append((self.flag, self.level))


def _quietly(edit):
    def run(model):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            edit(model)

    return run


# Changes of the agent table that bypass the write queue. On the exact path,
# every write is queued, so a write of the value an agent's column already
# held puts that value back at the next flush, over the change.
TABLE_EDITS = {
    "set_agent_value": _quietly(lambda model: model.population.set_agent_value(6, "level", 500)),
    "batch_update": _quietly(lambda model: model.population.batch_update(
        {"level": np.arange(N) * 10, "flag": np.zeros(N, dtype=bool)})),
    "batch_update_by_ids": _quietly(lambda model: model.population.batch_update_by_ids(
        [2, 5, 6], {"level": [-1, -2, -3]})),
    "data_setter": _quietly(lambda model: setattr(model.population, "data", model.population.data.with_columns(
        pl.col("level") * 7, pl.col("flag").not_()))),
    "replace_frame": lambda model: model.population.replace_frame(
        model.population.data.with_columns(pl.col("level").reverse())),
    "agents_df": lambda model: setattr(model, "agents_df", model.population.data.with_columns(
        pl.col("level") + 1000)),
}


@pytest.mark.parametrize("edit", TABLE_EDITS.values(), ids=TABLE_EDITS.keys())
@pytest.mark.parametrize("when", ["after", "during", "after-two-sweeps"])
def test_a_table_change_before_the_flush_gives_what_queued_rewrites_give(
    monkeypatch, held, edit, when
):
    if when == "during":
        class Agent(Rewriter):
            def step(self):
                super().step()
                if self.id == 40:
                    edit(self.model)

        def step(model):
            model.agents.step()
    else:
        Agent = Rewriter

        def step(model):
            model.agents.step()
            if when == "after-two-sweeps":
                model.agents.step()
            model.seen.append([(agent.flag, agent.level) for agent in model.agents])
            edit(model)

    compare(monkeypatch, lambda: build(Agent, step=step))
    if edit is TABLE_EDITS["agents_df"] and when != "during":
        # A call right after the table is assigned is not swept.
        assert held[0] == ["flag", "level"] and all(entry == held[0] for entry in held)
    else:
        assert held == [["flag", "level"]] * (STEPS * (2 if when == "after-two-sweeps" else 1))


def test_a_change_of_other_columns_keeps_the_rewrites_out_of_the_queue(monkeypatch, held):
    counts = []

    def step(model):
        model.agents.step()
        model.population.replace_frame(
            model.population.data.with_columns(pl.col("other") + 1), ["other"]
        )
        counts.append((len(model.population._sweep_rewrites), "flag" in model._pending_writes))
        model.agents_df  # flushes

    swept = compare(monkeypatch, lambda: build(Rewriter, step=step))
    assert counts[:STEPS] == [(2, False)] * STEPS
    assert swept[0]["other"].to_list() == [STEPS] * N


def test_rewrite_records_last_until_the_flush(held):
    model = make(Rewriter, steps=1)
    model.run()
    assert model.population._sweep_rewrites == []
    model.agents.step()
    assert [record[2] for record in model.population._sweep_rewrites] == ["flag", "level"]
    model.agents_df
    assert model.population._sweep_rewrites == []
    model.agents.step()
    model._pending_writes = {}
    model.population.replace_frame(model.population.data.clone())
    assert model.population._sweep_rewrites == [] and model._pending_writes == {}


class Widen(am.Agent):
    def setup(self):
        self.x = self.id

    def step(self):
        self.x = self.x + 0
        if self.id == 7 and self.model.calls == 1:
            self.model.agents.by_id(3).x = np.float32(0.5)
        self.model.seen.append((type(self.x), self.x))


def test_a_type_a_flush_widens_to_counts_the_rewrites(monkeypatch, held):
    # On the exact path the queue holds every agent's integer next to the
    # float32, and their Series is Float64; without them it is Float32.
    swept = compare(monkeypatch, lambda: build(Widen))
    assert swept[0].schema["x"] == pl.Float64


def test_rewrites_of_a_dropped_queue_take_no_part(monkeypatch, held):
    # Code that sets the table drops the queue first (as the agents_df
    # setter does); a write after that is the only one the flush sees.
    class Late(Widen):
        def step(self):
            self.x = self.x + 0

    def step(model):
        model.agents.step()
        model._pending_writes = {}
        model.agents.by_id(3).x = np.float32(0.5)
        model.seen.append(model.agents_df.schema["x"])

    swept = compare(monkeypatch, lambda: build(Late, step=step, steps=1))
    assert swept[2] == [pl.Float32]


def test_sweep_flushes_only_named_pending_only_columns(monkeypatch, held):
    seen_during = []

    class Deferred(am.Agent):
        def step(self):
            if self.id == 0:
                seen_during.append((
                    list(self.model.population._data.columns),
                    list(self.model._pending_writes.keys()),
                ))
            self.wealth = self.wealth + 1

    model = am.Model({"steps": 1, "seed": 1, "show_progress": False})
    for agent_id in range(N):
        agent = Deferred(model, agent_id)
        model.add_agent(agent)
        agent.wealth = float(agent_id)
        agent.extra = agent_id * 2

    assert "wealth" not in model.population._data.columns
    assert "extra" not in model.population._data.columns
    model.agents.call("step")
    assert held == [["wealth"]]
    assert seen_during == [(["id", "step", "wealth"], ["extra"])]


def test_callable_names_and_begin_names_restore_on_error():
    import functools

    class Item(am.Agent):
        def setup(self):
            self.wealth = 1.0 + self.id

    model = am.Model({"steps": 1, "seed": 1, "show_progress": False})
    model.add_agents(N, agent_class=Item)

    def fn(m, scale):
        return max(a.wealth * scale for a in m.agents)

    part = functools.partial(fn, scale=2)
    assert "wealth" in _sweep.callable_names(part)
    assert "wealth" in _sweep.callable_names(lambda m: sum(a.wealth for a in m.agents))

    sweep = _sweep.begin_names(model, _sweep.callable_names(part))
    assert sweep is not None
    assert type(inspect.getattr_static(Item, "wealth")) is _SweepColumn
    try:
        # Calling begin_names while a sweep is active leaves the active sweep in place.
        assert _sweep.begin_names(model, ("wealth",)) is None
        assert base._active_sweep is sweep
        try:
            assert part(model) == (1.0 + N - 1) * 2
            raise RuntimeError("boom")
        except RuntimeError:
            pass
    finally:
        sweep.end()
    assert type(inspect.getattr_static(Item, "wealth")) is _Column
    assert base._active_sweep is None and not _held_columns

