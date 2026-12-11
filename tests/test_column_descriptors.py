"""Agent columns read through descriptors on the agent class.

Every value asserted here is what attribute access returned before the
descriptors (with ``Agent.__getattribute__``); the tests near the end check
the descriptors themselves.
"""

import copy
import inspect
import os
import pickle
import pydoc
import subprocess
import sys
import warnings
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

import ambr as am
from ambr.agent import _MISSING, _Column, class_attribute
from ambr.population import Population


N = 100


class Holder(am.Agent):
    def setup(self):
        self.x = float(self.id)

    def step(self):
        self.x = self.x + 1.0


def make_model(agent_class=Holder, n=N, **columns):
    class Model(am.Model):
        def setup(self):
            self.add_agents(self.p.n, agent_class=agent_class, **columns)

        def step(self):
            if inspect.isfunction(getattr(agent_class, "step", None)):
                self.agents.step()

    model = Model({"n": n, "steps": 1, "seed": 1, "show_progress": False})
    model.run()
    # run() hands its final frame to the results, which reads it cell by cell;
    # a frame of the model's own is read from cached columns.
    model.population.replace_frame(model.population.data.clone())
    return model


@pytest.fixture(autouse=True)
def disable_debugger_detection(monkeypatch):
    # Coverage uses the tracing API that stops batching under a debugger.
    monkeypatch.setattr("ambr._auto_batch.gettrace", lambda: None)


def fresh_holder():
    """A new agent class, so no earlier test has given it a descriptor."""

    class Fresh(am.Agent):
        def setup(self):
            self.x = float(self.id)

    return Fresh


def read_all(model, name, ids=None):
    ids = range(len(model.agents)) if ids is None else ids
    return [getattr(model.agents.by_id(i), name) for i in ids]


def column(model, name):
    return model.population.data.sort("id")[name].to_list()


# --- class values and columns ----------------------------------------------


class Sheep(am.Agent):
    energy = 10


def test_a_class_value_is_read_until_a_column_of_that_name_exists():
    model = make_model(Sheep)
    assert read_all(model, "energy") == [10] * N
    model.agents.energy = np.arange(N) * 2
    assert read_all(model, "energy") == list(range(0, 2 * N, 2))
    assert Sheep.energy == 10


def test_an_initial_value_given_to_add_agents_hides_the_class_value():
    model = make_model(Sheep, energy=np.arange(N))
    assert read_all(model, "energy") == list(range(N))


class Defaults:
    energy = 7


class Goat(Defaults, am.Agent):
    pass


def test_a_class_value_from_a_plain_base_class_gives_way_to_the_column():
    model = make_model(Goat)
    assert read_all(model, "energy", [0, 1]) == [7, 7]
    model.agents.energy = np.full(N, 3)
    assert read_all(model, "energy", [0, 1]) == [3, 3]
    assert Goat.energy == 7


class Parent(am.Agent):
    def setup(self):
        self.energy = 1.0


class Child(Parent):
    energy = 5.0


def test_a_subclass_value_gives_way_to_the_column_its_agents_write():
    make_model(Parent)
    model = make_model(Child)
    assert read_all(model, "energy", [0, 1]) == [1.0, 1.0]
    assert Child.energy == 5.0


class Leveled(am.Agent):
    def setup(self):
        self._level = 0
        self.level = 3

    @property
    def level(self):
        return self._level * 10

    @level.setter
    def level(self, value):
        self._level = value


def test_a_property_keeps_ordinary_lookup_and_its_writes_still_reach_the_table():
    model = make_model(Leveled)
    assert read_all(model, "level", [0, 1]) == [30, 30]
    assert column(model, "level") == [3] * N
    model.agents.by_id(0).level = 4
    assert model.agents.by_id(0).level == 40
    model._flush_pending_writes()
    assert column(model, "level")[:2] == [4, 3]


class Plain(am.Agent):
    pass


def test_a_method_wins_over_a_column_of_its_name_and_a_column_without_one_is_read():
    with_method = make_model(Holder)
    assert inspect.ismethod(with_method.agents.by_id(0).step)
    without_method = make_model(Plain)
    assert read_all(without_method, "step", [0, 1]) == [0, 0]


def test_a_draw_column_is_read_and_without_one_draw_is_the_keyed_method():
    model = make_model(Plain, draw=np.arange(N) / 10)
    assert read_all(model, "draw", [3, 4]) == [0.3, 0.4]
    model = make_model(Plain)
    assert inspect.ismethod(model.agents.by_id(3).draw)
    assert Plain.draw is am.Agent.draw


def test_a_column_created_by_a_column_write_is_read():
    model = make_model(fresh_holder())
    read_all(model, "x")
    model.agents.y = np.arange(N) * 3
    assert read_all(model, "y", [0, 5]) == [0, 15]


def test_a_pending_write_of_a_new_column_is_read_before_the_flush():
    model = make_model(fresh_holder())
    read_all(model, "x")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.update_agent_data(4, {"z": 1.5})
    assert model.agents.by_id(4).z == 1.5


def test_a_callable_on_the_instance_is_returned_instead_of_the_column():
    model = make_model()
    agent = model.agents.by_id(4)
    vars(agent)["x"] = len
    assert agent.x is len


def test_an_instance_value_written_past_setattr_does_not_hide_the_column():
    model = make_model()
    agent = model.agents.by_id(4)
    vars(agent)["x"] = 999.0
    assert agent.x == 5.0


def test_deleting_the_instance_value_leaves_the_column():
    model = make_model()
    agent = model.agents.by_id(4)
    del agent.x
    assert "x" not in vars(agent)
    assert agent.x == 5.0
    with pytest.raises(AttributeError):
        del agent.x


def test_replacing_the_instance_dict_keeps_column_reads():
    model = make_model()
    agent = model.agents.by_id(4)
    agent.__dict__ = dict(vars(agent))
    assert agent.x == 5.0
    agent.x = 6.5
    assert agent.x == 6.5


def test_an_agent_without_a_row_reads_its_instance_values():
    model = make_model()
    loose = Holder(model, 10_000)
    loose.setup()
    assert loose.x == 10_000.0
    assert loose.random is model.random
    with pytest.raises(AttributeError):
        loose.missing
    del loose.x
    with pytest.raises(AttributeError):
        loose.x


# --- what the fast read checks ------------------------------------------------


def test_reads_after_a_population_replacement_see_the_new_table():
    model = make_model()
    read_all(model, "x")
    replacement = Population()
    replacement.replace_frame(model.population.data.with_columns(pl.col("x") * 0))
    model.population = replacement
    assert read_all(model, "x", [3, 4]) == [0.0, 0.0]


def test_reads_by_id_when_ids_are_not_positions():
    model = make_model()
    read_all(model, "x")
    model.agents_df = model.agents_df.filter(pl.col("id") != 0)
    model.agents.by_id(0).x  # tracked, without a row: its instance value
    assert model.agents.by_id(0).x == 1.0
    assert read_all(model, "x", range(1, N)) == [float(i) + 1.0 for i in range(1, N)]


def test_a_negative_or_out_of_range_id_reads_the_instance_value():
    model = make_model()
    read_all(model, "x")
    for agent_id in (-1, N + 5):
        agent = model.agents.by_id(7)
        model.agents._agents_by_id[agent_id] = agent
        object.__setattr__(agent, "id", agent_id)
        vars(agent)["x"] = 123.0
        assert agent.x == 123.0
        object.__setattr__(agent, "id", 7)
        del model.agents._agents_by_id[agent_id]


def test_reads_after_the_agent_list_is_replaced_see_untracked_agents():
    model = make_model()
    read_all(model, "x")
    agent = model.agents.by_id(4)
    vars(agent)["x"] = 123.0
    model.agents = am.AgentList(model, [])
    assert agent.x == 123.0


def test_dirty_device_columns_are_synced_before_a_read(monkeypatch):
    model = make_model()
    read_all(model, "x")
    agent = model.agents.by_id(4)
    execution = SimpleNamespace(tracked_agents=True, dirty_columns={"x"})
    monkeypatch.setitem(model.__dict__, "_execution", execution)
    synced = []

    def sync(model, name):
        synced.append(name)
        model.population.replace_frame(model.population.data.with_columns(pl.col(name) * 0 - 1))
        execution.dirty_columns.discard(name)

    monkeypatch.setattr("ambr.agent.sync_device_column_to_frame", sync)
    assert agent.x == -1.0
    assert synced == ["x"]


class ContractRecorder:
    active = True

    def __init__(self):
        self.calls = []

    def record_activation_read(self, name, agent_id):
        self.calls.append(("read", name, agent_id))

    def record_buffered_write(self, name, agent_id):
        self.calls.append(("buffer", name, agent_id))

    def record_activation_write(self, name, agent_id, value):
        self.calls.append(("write", name, agent_id, value))


def test_a_dirty_device_column_missing_from_the_table_is_synced_before_a_read(monkeypatch):
    model = make_model(fresh_holder())
    read_all(model, "x")
    agent = model.agents.by_id(4)
    execution = SimpleNamespace(tracked_agents=True, dirty_columns={"z"})
    monkeypatch.setitem(model.__dict__, "_execution", execution)

    def sync(model, name):
        model.population.replace_frame(model.population.data.with_columns(pl.lit(2.5).alias(name)))
        execution.dirty_columns.discard(name)

    monkeypatch.setattr("ambr.agent.sync_device_column_to_frame", sync)
    assert agent.z == 2.5


def test_reads_and_writes_are_recorded_for_the_contract(monkeypatch):
    model = make_model()
    read_all(model, "x")
    agent = model.agents.by_id(4)
    other = model.agents.by_id(5)
    recorder = ContractRecorder()
    monkeypatch.setitem(model.__dict__, "_contract", recorder)
    assert agent.x == 5.0
    other.x = 2.5
    assert other.x == 2.5
    assert recorder.calls == [
        ("read", "x", 4), ("buffer", "x", 5), ("write", "x", 5, 2.5), ("read", "x", 5),
    ]


def test_an_agent_outside_the_list_with_the_id_of_a_row_reads_its_instance_values():
    model = make_model()
    read_all(model, "x")
    loose = Holder(model, 4)
    vars(loose)["x"] = -5.0
    assert loose.x == -5.0
    assert model.agents.by_id(4).x == 5.0


def test_a_model_that_replaces_its_write_queue_receives_the_writes(monkeypatch):
    model = make_model()
    agent = model.agents.by_id(4)
    queued = []
    monkeypatch.setitem(
        model.__dict__, "_queue_write", lambda name, agent_id, value: queued.append((name, agent_id, value))
    )
    agent.x = 2.5
    assert queued == [("x", 4, 2.5)]
    assert "x" not in model._pending_writes


class Fox(am.Agent):
    speed = 2

    def setup(self):
        self.x = float(self.id)


def test_a_class_value_without_a_column_is_read_from_a_cached_table():
    model = make_model(Fox)
    read_all(model, "x")
    agent = model.agents.by_id(4)
    assert agent.speed == 2
    model.agents.speed = np.full(N, 9)
    assert agent.speed == 9


def test_a_dropped_column_is_not_read_from_the_instance():
    model = make_model()
    read_all(model, "x")
    agent = model.agents.by_id(4)
    model.agents_df = model.agents_df.drop("x")
    assert "x" in vars(agent)
    for _ in range(2):  # the second read finds the table's columns cached
        with pytest.raises(AttributeError):
            agent.x


def test_random_reads_the_model_stream_unless_a_column_has_its_name():
    model = make_model(fresh_holder())
    read_all(model, "x")
    agent = model.agents.by_id(4)
    assert agent.random is model.random
    assert agent.rng is model.rng
    model.agents_df = model.agents_df.with_columns(pl.Series("random", np.arange(N) * 1.5))
    assert agent.random == 6.0


def test_a_memory_declared_later_returns_its_view_after_its_column_is_dropped():
    model = make_model(fresh_holder())
    read_all(model, "x")
    am.Memory(model, "trail", 2)
    model.agents_df = model.agents_df.drop("trail")
    model.agents_df = model.agents_df.clone()
    read_all(model, "x")
    assert type(model.agents.by_id(4).trail).__name__ == "AgentMemory"


class Base(am.Agent):
    level = 1


class Top(Base):
    level = 2

    def setup(self):
        self.x = float(self.id)

    def base_level(self):
        return super().level


def test_super_reads_the_base_class_value_until_a_column_of_that_name_exists():
    model = make_model(Top)
    read_all(model, "x")
    agent = model.agents.by_id(4)
    assert (agent.level, agent.base_level()) == (2, 1)
    assert (Top.level, super(Top, Top).level) == (2, 1)
    model.agents.level = np.full(N, 7)
    assert (agent.level, agent.base_level()) == (7, 7)
    assert (Top.level, super(Top, Top).level) == (2, 1)


# --- the descriptors themselves --------------------------------------------------


def test_columns_are_descriptors_and_methods_stay_functions():
    make_model()
    assert type(vars(Holder)["x"]) is _Column
    assert inspect.isfunction(vars(Holder)["step"])
    with pytest.raises(AttributeError):
        Holder.x
    assert not hasattr(Holder, "x")
    assert class_attribute(Holder, "x", None) is None
    assert type(vars(Sheep)["energy"]) is _Column
    assert class_attribute(Sheep, "energy") == 10


def test_a_column_descriptor_is_copied_and_pickled_as_its_name_and_default():
    make_model()
    make_model(Sheep)
    for column in (vars(Holder)["x"], vars(Sheep)["energy"]):
        clones = [copy.copy(column), copy.deepcopy(column)]
        clones += [pickle.loads(pickle.dumps(column, protocol)) for protocol in range(pickle.HIGHEST_PROTOCOL + 1)]
        for clone in clones:
            assert type(clone) is _Column and clone is not column
            assert (clone.name, clone.default) == (column.name, column.default)
    # No default stays the marker for none, which is not pickled as a value.
    assert vars(Holder)["x"].default is _MISSING
    assert all(
        clone.default is _MISSING
        for clone in (copy.deepcopy(vars(Holder)["x"]), pickle.loads(pickle.dumps(vars(Holder)["x"])))
    )


def test_an_agent_class_pickled_with_its_descriptors_runs_in_another_process():
    # joblib and dask send a function to their worker processes with
    # cloudpickle, which pickles a class defined in a script, in a notebook
    # or, as here, in a function with its attributes, the descriptors included.
    cloudpickle = pytest.importorskip("cloudpickle")

    class Wolf(am.Agent):
        speed = 2

        def setup(self):
            self.x = 0

        def step(self):
            self.x = self.x + self.speed

    class Model(am.Model):
        def setup(self):
            self.add_agents(N, agent_class=Wolf)

        def step(self):
            self.agents.step()

    def total(seed):
        model = Model({"steps": 3, "seed": seed, "show_progress": False})
        model.run()
        return int(model.agents_df["x"].sum())

    # After a run the class has a descriptor for ``x`` besides the one for ``speed``.
    assert total(1) == 6 * N
    assert type(vars(Wolf)["speed"]) is _Column and type(vars(Wolf)["x"]) is _Column
    source = os.path.dirname(os.path.dirname(am.__file__))
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [source, os.environ.get("PYTHONPATH")])))
    done = subprocess.run(
        [sys.executable, "-c", "import pickle, sys; print(pickle.loads(sys.stdin.buffer.read())(1))"],
        input=cloudpickle.dumps(total), capture_output=True, env=environment, timeout=300,
    )
    assert done.returncode == 0, done.stderr.decode()
    assert done.stdout.split()[-1] == str(6 * N).encode()


def test_a_column_descriptor_is_a_property_that_reads_sets_and_deletes():
    class Wolf(am.Agent):
        """A wolf."""

        energy = 10

        def setup(self):
            self.x = float(self.id)

        @property
        def double(self):
            return self.x * 2

    model = make_model(Wolf)
    agent = model.agents.by_id(4)
    # Code that walks a class for its properties finds the columns among them.
    found = {name: value for name, value in vars(Wolf).items() if isinstance(value, property)}
    assert {"energy", "x", "double"} <= set(found)
    assert [found[name].fget(agent) for name in ("energy", "x", "double")] == [10, 4.0, 8.0]
    # The setter and the deleter are the descriptor's: the instance value.
    found["x"].fset(agent, 9.0)
    assert vars(agent)["x"] == 9.0
    found["x"].fdel(agent)
    assert "x" not in vars(agent) and agent.x == 4.0
    # help() lists them with the data descriptors, not as read-only properties.
    sections = pydoc.render_doc(Wolf, renderer=pydoc.plaintext).split("-" * 70)

    def listed(title):
        text = next(part for part in sections if title in part)
        return [line.strip(" |") for line in text.splitlines() if line.strip(" |")][1:]

    assert listed("Readonly properties defined here") == ["double"]
    assert {"energy", "x"} <= set(listed("Data descriptors defined here"))


def test_a_batchable_rule_still_batches_once_its_field_has_a_descriptor():
    class Counter(am.Agent):
        def setup(self):
            self.age = 0

        def step(self):
            self.age += 1

    class Model(am.Model):
        def setup(self):
            self.add_agents(self.p.n, agent_class=Counter)

        def step(self):
            self.agents.step()

    model = Model({"n": N, "steps": 3, "seed": 1, "show_progress": False})
    result = model.run()
    assert type(vars(Counter)["age"]) is _Column
    assert result.info["auto_batch"]["batches"] == 3
    assert result.info["auto_batch"]["fallbacks"] == []


def test_a_class_value_still_stops_a_batch():
    class Aging(am.Agent):
        age = 0

        def step(self):
            self.age += 1

    class Model(am.Model):
        def setup(self):
            self.add_agents(self.p.n, agent_class=Aging)

        def step(self):
            self.agents.step()

    result = Model({"n": N, "steps": 2, "seed": 1, "show_progress": False}).run()
    assert result.info["auto_batch"]["batches"] == 0
    kinds = {entry["kind"] for entry in result.info["auto_batch"]["fallbacks"]}
    assert kinds == {"custom_attribute_access"}
    assert result["agents"].sort("id")["age"].to_list() == [2] * N


def test_a_batched_field_created_after_the_agents_is_read_from_the_table():
    class Counter(am.Agent):
        def step(self):
            self.age += 1

    class Model(am.Model):
        def setup(self):
            self.add_agents(self.p.n, agent_class=Counter)
            self.agents.age = np.zeros(self.p.n, dtype=np.int64)

        def step(self):
            self.agents.step()

    model = Model({"n": N, "steps": 2, "seed": 1, "show_progress": False})
    result = model.run()
    assert result.info["auto_batch"]["batches"] == 2
    agent = model.agents.by_id(4)
    assert vars(agent)["age"] == 2
    model.agents.age = np.full(N, 100, dtype=np.int64)
    assert agent.age == 100

