"""A batch leaves agent instances to receive its values when code reads them.

Reads of a tracked agent's column use the agent table, so a batch that writes
every agent stores the values on the instances only when code reads or
changes an instance dict (``ambr.base.settle_bindings``). Each test runs a
model with batching and in the Python loop and compares what code saw.
"""

import copy
import pickle
import struct

import pytest

import ambr as am
from ambr import _sweep
from ambr.base import binding_debts, instance_dict, write_hooks


N = 96
STEPS = 3


@pytest.fixture(autouse=True)
def disable_debugger_detection(monkeypatch):
    # Coverage uses the same tracing API as debuggers. Keep the coverage hook
    # installed while testing the path a model takes outside a debugger.
    monkeypatch.setattr("ambr._auto_batch.gettrace", lambda: None)


def _key(value):
    """A value with its type and, for a float, its bits."""
    if type(value) is float:
        return "float", struct.unpack("<q", struct.pack("<d", value))[0]
    return type(value).__name__, value


class Rule(am.Agent):
    """An own-field rule (``ambr._own_rules``)."""

    def setup(self):
        self.v = 0.25 + self.id / 40
        self.w = 1
        self.tags = [self.id]

    def step(self):
        if self.v > 0.5:
            self.v = self.v * 0.99
        else:
            self.v = self.v + 0.1

    def half(self):
        if self.id % 2 == 0:
            self.v = self.v + 1.0

    def nudge(self):
        # Writes through another reference, so the sweep stays in the loop
        # and holds the column (ambr._sweep).
        other = self.model.agents.by_id(self.id)
        other.v = other.v + 1.0


class Count(am.Agent):
    """An integer column update (``ambr._auto_batch`` integer plans)."""

    def setup(self):
        self.v = self.id
        self.w = 1
        self.tags = [self.id]

    def step(self):
        self.v += 1

    def half(self):
        if self.id % 2 == 0:
            self.v = self.v + 1

    def nudge(self):
        other = self.model.agents.by_id(self.id)
        other.v = other.v + 1


class Walker(am.Agent):
    """A bounded keyed random walk (``ambr._auto_batch`` walk plans)."""

    def setup(self):
        self.v = 50.0
        self.w = 1
        self.tags = [self.id]

    def step(self):
        self.v = max(0.0, min(100.0, self.v + (self.draw("v") * 2.0 - 1.0)))

    def half(self):
        if self.id % 2 == 0:
            self.v = self.v + 1.0

    def nudge(self):
        # Writes through another reference, so the sweep stays in the loop
        # and holds the column (ambr._sweep).
        other = self.model.agents.by_id(self.id)
        other.v = other.v + 1.0


class Given(am.Agent):
    """Columns that ``add_agents`` creates, which the instances do not hold."""

    def step(self):
        self.v = self.v + 1.0

    def half(self):
        if self.id % 2 == 0:
            self.v = self.v + 1.0

    def nudge(self):
        # Writes through another reference, so the sweep stays in the loop
        # and holds the column (ambr._sweep).
        other = self.model.agents.by_id(self.id)
        other.v = other.v + 1.0


def _read(model, agent, name="v"):
    try:
        return _key(getattr(agent, name))
    except AttributeError as error:
        return "AttributeError", str(error)


def _remove(model):
    agent = model.agents.by_id(model.t)
    model.agents.remove(agent)
    model.gone.append(agent)
    model.seen.append(_read(model, agent))


def _pop(model):
    agent = model.agents.pop()
    model.gone.append(agent)
    model.seen.append(_read(model, agent))


def _replace_list(model):
    agents = list(model.agents)
    model.gone.append(agents[0])
    model.agents = am.AgentList(model, agents[1:])
    model.seen.append(_read(model, agents[0]))


def _scalar_write(model):
    agent = model.agents.by_id(3)
    agent.v = agent.v * 2
    model.seen.append(_key(vars(agent)["v"]))


def _delete(model):
    agent = model.agents.by_id(2)
    del agent.v
    model.seen.append(("v" in vars(agent), _read(model, agent)))


def _copy(model):
    agent = model.agents.by_id(4)
    model.seen.append(_key(vars(copy.copy(agent))["v"]))
    model.seen.append(_key(dict(object.__getattribute__(agent, "__dict__"))["v"]))


def _replace_dict(model):
    agent = model.agents.by_id(5)
    agent.__dict__ = dict(agent.__dict__)
    model.seen.append(_key(vars(agent)["v"]))


def _drop_column(model):
    if model.t == STEPS - 1:
        model.agents_df = model.agents_df.drop("v")
        model.seen.append(_read(model, model.agents.by_id(6)))


def _drop_column_unshared(model):
    # A table that agents_df did not hand out, without pending writes of the
    # column: the second read takes the cached path of the column descriptor.
    if model.t == STEPS - 1:
        model._flush_pending_writes()
        model.population.replace_frame(model.population.data.drop("v"))
        model.seen.append(_read(model, model.agents.by_id(6), "w"))
        model.seen.append(_read(model, model.agents.by_id(6)))


def _push_removed(model):
    # A memory push on an agent without a row stores the value on the
    # instance; the value left by the batch comes first, as in the loop.
    if not hasattr(model, "memory"):
        model.memory = am.Memory(model, "m", 2)
    agent = model.agents.by_id(model.t + 10)
    model.agents.remove(agent)
    model.gone.append(agent)
    agent.m.push(1.5)
    model.seen.append(list(vars(agent)))


def _container_read(model):
    agent = model.agents.by_id(8)
    model.seen.append(agent.tags)


def _object_setattr(model):
    agent = model.agents.by_id(3)
    object.__setattr__(agent, "v", type(agent.v)(9))
    model.seen.append(_key(vars(agent)["v"]))


def _object_delattr(model):
    agent = model.agents.by_id(2)
    try:
        object.__delattr__(agent, "v")
    except AttributeError as error:
        model.seen.append(("AttributeError", str(error)))
    model.seen.append(("v" in vars(agent), _read(model, agent)))


def _loop_sweep(model):
    model.agents.nudge()
    model.seen.append(_key(vars(model.agents.by_id(7))["v"]))


def _partial_batch(model):
    model.agents.half()
    model.seen.append([_key(vars(agent)["v"]) for agent in list(model.agents)[:4]])


def _nothing(model):
    return None


AFTER = {
    "nothing": _nothing,
    "remove": _remove,
    "pop": _pop,
    "replace_list": _replace_list,
    "scalar_write": _scalar_write,
    "delete": _delete,
    "copy": _copy,
    "replace_dict": _replace_dict,
    "drop_column": _drop_column,
    "drop_column_unshared": _drop_column_unshared,
    "object_setattr": _object_setattr,
    "container_read": _container_read,
    "push_removed": _push_removed,
    "object_delattr": _object_delattr,
    "loop_sweep": _loop_sweep,
    "partial_batch": _partial_batch,
}


class Bindings(am.Model):
    def setup(self):
        self.seen = []
        self.gone = []
        if self.p.agent_class is Given:
            self.add_agents(self.p.n, agent_class=Given, v=[i / 8 for i in range(self.p.n)], w=1,
                            tags=[[i] for i in range(self.p.n)])
        else:
            self.add_agents(self.p.n, agent_class=self.p.agent_class)

    def step(self):
        self.agents.step()
        AFTER[self.p.after](self)


def _outcome(params, auto_batch):
    model = Bindings(params)
    result = model.run(auto_batch=auto_batch)
    # The run stores every value, and attribute writes check nothing extra.
    assert not binding_debts and not write_hooks
    # The names in order, too: a value stored later must not move its name.
    raw = [(list(instance_dict(agent)), _key(instance_dict(agent).get("v")))
           for agent in list(model.agents) + model.gone]
    return model.seen, raw, result.info["auto_batch"]


@pytest.mark.parametrize("agent_class", [Rule, Count, Walker, Given], ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("after", sorted(AFTER))
def test_instances_hold_what_the_loop_stores_when_code_reads_them(agent_class, after):
    params = {"n": N, "steps": STEPS, "seed": 7, "agent_class": agent_class, "after": after,
              "show_progress": False}
    batched_seen, batched_raw, info = _outcome(params, True)
    seen, raw, _ = _outcome(params, False)
    # A removed agent keeps its table row, so later sweeps stay in the loop.
    assert info["batches"] >= (1 if after in ("remove", "pop", "replace_list", "push_removed") else STEPS)
    assert batched_seen == seen
    assert batched_raw == raw


def test_a_batch_leaves_the_instances_until_code_reads_them():
    class Watch(Bindings):
        def step(self):
            self.agents.step()
            agent = self.agents.by_id(1)
            # object.__getattribute__ runs the __dict__ property too; only
            # instance_dict skips it.
            self.seen.append((len(binding_debts), _key(instance_dict(agent)["v"]),
                              _key(agent.v), _key(object.__getattribute__(agent, "__dict__")["v"]),
                              len(binding_debts)))

    params = {"n": N, "steps": 2, "agent_class": Rule, "after": "nothing", "show_progress": False}
    model = Watch(params)
    model.run()
    start = 0.25 + 1 / 40
    first = start + 0.1
    second = first + 0.1
    assert model.seen == [
        (1, _key(start), _key(first), _key(first), 0),
        (1, _key(first), _key(second), _key(second), 0),
    ]


def test_pickled_agents_hold_the_batch_values():
    class Pickled(Bindings):
        def step(self):
            self.agents.step()
            agent = self.agents.by_id(1)
            state = pickle.loads(pickle.dumps(vars(agent)["v"]))
            self.seen.append(_key(state))

    params = {"n": N, "steps": 2, "agent_class": Rule, "after": "nothing", "show_progress": False}
    batched = Pickled(params)
    batched.run()
    exact = Pickled(params)
    exact.run(auto_batch=False)
    assert batched.seen == exact.seen


def test_a_batch_with_new_bindings_stores_the_values_left_for_the_field():
    # Assigning agents_df makes the next sweep check the agents again and
    # bind their instances anew; the values left for the earlier bindings are
    # stored then, so one entry per field remains.
    class Growing(Bindings):
        def step(self):
            self.agents.step()
            self.seen.append(len(binding_debts))
            self.agents_df = self.agents_df

    params = {"n": N, "steps": 3, "agent_class": Given, "after": "nothing", "show_progress": False}
    model = Growing(params)
    result = model.run()
    assert result.info["auto_batch"]["batches"] == 3
    assert model.seen == [1, 1, 1]
    exact = Growing(params)
    exact.run(auto_batch=False)
    assert [vars(agent).get("v") for agent in model.agents] == [vars(agent).get("v") for agent in exact.agents]


def test_a_new_batch_replaces_the_values_left_for_the_same_agents():
    class Twice(Bindings):
        def step(self):
            self.agents.step()
            self.agents.step()
            self.seen.append(len(binding_debts))

    params = {"n": N, "steps": 2, "agent_class": Rule, "after": "nothing", "show_progress": False}
    model = Twice(params)
    result = model.run()
    assert result.info["auto_batch"]["batches"] == 4
    assert model.seen == [1, 1]
    exact = Twice(params)
    exact.run(auto_batch=False)
    assert [vars(agent)["v"] for agent in model.agents] == [vars(agent)["v"] for agent in exact.agents]


@pytest.mark.parametrize("agent_class", [Rule, Count, Walker, Given], ids=lambda cls: cls.__name__)
def test_a_sweep_that_holds_the_column_starts_from_the_stored_values(monkeypatch, agent_class):
    held = []
    begin = _sweep.begin

    def recording(model, method_name, count):
        sweep = begin(model, method_name, count)
        if sweep is not None:
            held.append(sorted(entry[0] for entry in sweep.held))
        return sweep

    monkeypatch.setattr(_sweep, "begin", recording)
    params = {"n": N, "steps": STEPS, "seed": 7, "agent_class": agent_class, "after": "loop_sweep",
              "show_progress": False}
    batched = _outcome(params, True)
    assert ["v"] in held
    assert batched[:2] == _outcome(params, False)[:2]
