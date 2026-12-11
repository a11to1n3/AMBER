"""Models that run in several threads of one process share their agent classes.

A Python-loop sweep (``ambr._sweep``) switches the column descriptors of the
agent classes while it runs, and those serve every thread. Each test stops
one thread at a chosen point, lets another thread run a model or read and
write agents of another model of the same class, and compares what the models
end with against the same models run one at a time.
"""

import copy
import dataclasses
import sys
import threading
from contextlib import contextmanager

import numpy as np
import pytest

import ambr as am
from ambr import _sweep, base
from ambr import agent as agent_module
from ambr.agent import _Column, _held_columns, _MISSING, _SweepColumn
from ambr.environments import Position

# ``_sweep.begin`` itself, which the ``begun`` fixture wraps.
BEGIN = _sweep.begin
N = 80
STEPS = 4
# The agent and the call of ``agents.step()`` at which a model's thread stops.
AT = (2, N // 2)
# Seconds that a stopped thread waits to go on; a passing test stays far below.
WAIT = 60


@pytest.fixture(autouse=True)
def python_loop(monkeypatch):
    # Coverage uses the tracing API that stops batching under a debugger.
    monkeypatch.setattr("ambr._auto_batch.gettrace", lambda: None)
    # Keep every agent method in the Python loop, where sweeps run.
    monkeypatch.setattr("ambr.sequences.try_batch", lambda agents, name: 0)
    monkeypatch.setattr("ambr._auto_batch.try_batch", lambda agents, name: 0)


class Gate:
    """A point at which one thread stops until another lets it go on."""

    def __init__(self):
        self.reached = threading.Event()
        self.opened = threading.Event()

    def stop(self):
        self.reached.set()
        if not self.opened.wait(WAIT):
            raise TimeoutError("the gate stayed shut")

    def wait(self, worker):
        """Return once ``worker`` has stopped at the gate."""
        for _ in range(WAIT * 100):
            if self.reached.wait(0.01):
                return
            if not worker.is_alive():
                break
        if worker.error is not None:
            raise worker.error
        raise AssertionError("the thread did not reach the gate")

    def open(self):
        self.opened.set()


class Worker(threading.Thread):
    """A thread that keeps what its call returns or raises."""

    def __init__(self, call):
        super().__init__(daemon=True)
        self.call = call
        self.value = None
        self.error = None

    def run(self):
        try:
            self.value = self.call()
        except BaseException as error:  # raised again by ``finish``
            self.error = error

    def finish(self):
        self.join(WAIT)
        assert not self.is_alive(), "the thread did not finish"
        if self.error is not None:
            raise self.error
        return self.value


class Saver(am.Agent):
    def setup(self):
        self.age = 0
        self.wealth = 1.0 + self.id

    def step(self):
        self.age += 1
        self.model.checkpoint(self)
        # A NumPy scalar, which a write converts to a host value before it
        # stores it (``ambr.agent.host_value``).
        self.wealth = np.float64(self.wealth * 1.5 + self.age)


def make(agent_class=Saver, checkpoint=None, steps=STEPS):
    """A model of ``N`` agents; each agent's step calls ``checkpoint(call, agent)``."""

    class Model(am.Model):
        def setup(self):
            self.calls = 0
            self.add_agents(N, agent_class=agent_class)

        def step(self):
            self.calls += 1
            self.agents.step()

        def checkpoint(self, agent):
            if checkpoint is not None:
                checkpoint(self.calls, agent)

    return Model({"steps": steps, "seed": 3, "show_progress": False})


def run(model):
    model.run()
    return model


def outcome(model):
    """The agent table and the instance values that a model ends with."""
    attrs = [
        {k: v for k, v in vars(agent).items() if k != "model" and not k.startswith("_ambr")}
        for agent in model.agents
    ]
    return model.agents_df.to_dict(as_series=False), attrs


def table(model, name):
    """Column ``name`` of the agent table by agent id."""
    frame = model.agents_df
    return dict(zip(frame["id"].to_list(), frame[name].to_list()))


def assert_no_sweep(*classes):
    assert base._active_sweep is None and not _held_columns and not base.sweep_claim
    assert "held" not in base.write_hooks
    for cls in classes:
        assert not [name for name, value in vars(cls).items() if type(value) is _SweepColumn]


@contextmanager
def stopped_sweep(agent_class=Saver):
    """Run a model in a thread and stop it in the step of agent ``AT[1]`` in call ``AT[0]``.

    Yields the model and its thread while the thread waits there, in a sweep
    that holds ``age`` and ``wealth``, and lets the thread go on at the exit.
    """
    gate = Gate()
    model = make(agent_class, lambda call, agent: gate.stop() if (call, agent.id) == AT else None)
    worker = Worker(lambda: run(model))
    worker.start()
    try:
        gate.wait(worker)
        sweep = base._active_sweep
        assert sweep is not None and sweep.model is model
        assert sorted(_held_columns) == ["age", "wealth"]
        yield model, worker
    finally:
        gate.open()
        worker.join(WAIT)


@pytest.fixture
def begun(monkeypatch):
    """``(thread, held columns or None)`` for each call that could begin a sweep."""
    found = []
    begin = _sweep.begin

    def recording(model, method_name, count):
        sweep = begin(model, method_name, count)
        held = None if sweep is None else sorted(entry[0] for entry in sweep.held)
        found.append((threading.current_thread(), held))
        return sweep

    monkeypatch.setattr(_sweep, "begin", recording)
    return found


@pytest.mark.parametrize("other", ["run", "read", "write", "add", "remove"])
def test_a_sweep_outlasts_what_another_thread_does_with_another_model(other):
    alone = outcome(run(make()))
    bystander = run(make(steps=1))
    wealth = table(bystander, "wealth")
    with stopped_sweep() as (model, worker):
        sweep = base._active_sweep
        if other == "run":
            assert outcome(run(make())) == alone
        elif other == "read":
            assert {agent.id: agent.wealth for agent in bystander.agents} == wealth
            assert {agent.age for agent in bystander.agents} == {1}
            assert all(hasattr(agent, "wealth") for agent in bystander.agents)
        elif other == "write":
            for agent in bystander.agents:
                agent.wealth = agent.wealth + 1
                agent.age += 6
            assert table(bystander, "wealth") == {key: value + 1 for key, value in wealth.items()}
            assert set(table(bystander, "age").values()) == {7}
            assert {agent.age for agent in bystander.agents} == {7}
        elif other == "add":
            bystander.add_agents(2, agent_class=Saver)
            added = list(bystander.agents)[N:]
            assert [agent.age for agent in added] == [0, 0]
            assert [agent.wealth for agent in added] == [1.0 + agent.id for agent in added]
            assert bystander.agents_df.height == N + 2
        else:
            removed = bystander.agents.by_id(5)
            removed.remove()
            assert (removed.id, removed.age, removed.wealth) == (5, 1, wealth[5])
            assert len(bystander.agents) == N - 1
            assert table(bystander, "wealth") == {key: value for key, value in wealth.items() if key != 5}
        # The stopped thread's sweep still holds its columns.
        assert base._active_sweep is sweep
        assert sorted(_held_columns) == ["age", "wealth"]
        assert type(vars(Saver)["wealth"]) is _SweepColumn
    assert outcome(worker.finish()) == alone
    assert_no_sweep(Saver)


@pytest.mark.parametrize("other", ["run", "read", "write"])
def test_a_write_stopped_before_it_is_stored_is_not_lost(monkeypatch, other):
    alone = outcome(run(make()))
    bystander = run(make(steps=1))
    gate = Gate()
    armed = threading.local()
    host_value = agent_module.host_value

    def stopping(value):
        # ``Agent.__setattr__`` converts the value after it found the agent
        # among the held values and before it stores the value there.
        if getattr(armed, "now", False):
            armed.now = False
            gate.stop()
        return host_value(value)

    def arm(call, agent):
        if (call, agent.id) == AT:
            armed.now = True

    monkeypatch.setattr(agent_module, "host_value", stopping)
    model = make(checkpoint=arm)
    worker = Worker(lambda: run(model))
    worker.start()
    try:
        gate.wait(worker)
        assert base._active_sweep is not None and base._active_sweep.model is model
        if other == "run":
            assert outcome(run(make())) == alone
        elif other == "read":
            assert bystander.agents[0].wealth == table(bystander, "wealth")[bystander.agents[0].id]
        else:
            bystander.agents[0].wealth = 0.5
    finally:
        gate.open()
    assert outcome(worker.finish()) == alone
    assert_no_sweep(Saver)


def test_a_sweep_stopped_while_it_takes_its_columns_takes_and_returns_them_all(monkeypatch):
    alone = outcome(run(make()))
    gate = Gate()
    hold_column = _sweep.hold_column
    worker = None
    taken = []

    def stopping(column, values):
        if threading.current_thread() is worker and column.name == "wealth":
            taken.append(column)
            if len(taken) == AT[0]:
                gate.stop()
        hold_column(column, values)

    monkeypatch.setattr(_sweep, "hold_column", stopping)
    model = make()
    worker = Worker(lambda: run(model))
    worker.start()
    try:
        gate.wait(worker)
        # The sweep holds ``age`` and has not taken ``wealth`` yet.
        assert base._active_sweep is not None and base._active_sweep.model is model
        assert sorted(_held_columns) == ["age"]
        assert outcome(run(make())) == alone
        assert sorted(_held_columns) == ["age"]
    finally:
        gate.open()
    assert outcome(worker.finish()) == alone
    assert_no_sweep(Saver)


def test_a_run_holds_no_column_while_another_threads_sweep_runs(begun):
    alone = outcome(run(make()))
    assert [held for _thread, held in begun] == [["age", "wealth"]] * STEPS
    del begun[:]
    here = threading.current_thread()
    with stopped_sweep() as (model, worker):
        assert outcome(run(make())) == alone
        assert [held for thread, held in begun if thread is here] == [None] * STEPS
    assert outcome(worker.finish()) == alone
    # The other thread's sweeps held their columns, before and after the stop.
    assert [held for thread, held in begun if thread is worker] == [["age", "wealth"]] * STEPS
    del begun[:]
    assert outcome(run(make())) == alone
    assert [held for _thread, held in begun] == [["age", "wealth"]] * STEPS
    assert_no_sweep(Saver)


def test_two_threads_that_stop_in_turn_end_with_what_each_gives_alone(begun):
    alone = outcome(run(make()))
    del begun[:]
    second_gate = Gate()
    second = make(checkpoint=lambda call, agent: second_gate.stop() if (call, agent.id) == AT else None)
    second_worker = Worker(lambda: run(second))
    try:
        with stopped_sweep() as (first, first_worker):
            sweep = base._active_sweep
            second_worker.start()
            second_gate.wait(second_worker)
            # The second thread is in the same step of its own model; the
            # first thread's sweep goes on.
            assert base._active_sweep is sweep and sweep.model is first
            assert [held for thread, held in begun if thread is second_worker] == [None, None]
        # The first thread has finished while the second one waits in a step
        # that holds no column.
        assert outcome(first_worker.finish()) == alone
        assert base._active_sweep is None and not _held_columns
    finally:
        second_gate.open()
    assert outcome(second_worker.finish()) == alone
    # The second thread's later sweeps hold their columns again.
    assert [held for thread, held in begun if thread is second_worker] == (
        [None, None] + [["age", "wealth"]] * (STEPS - 2)
    )
    assert_no_sweep(Saver)


def test_a_class_that_compares_by_value_made_during_another_threads_sweep_has_its_own_columns():
    class Local(am.Agent):
        setup = Saver.setup
        step = Saver.step

    class Plain(am.Model):
        def setup(self):
            self.add_agents(2, agent_class=am.Agent)

        def step(self):
            pass

    # A model of plain agents gives ``Agent`` a descriptor of the table's
    # ``step`` column, which the ``step`` method of ``Local`` hides.
    Plain({"steps": 1, "seed": 3, "show_progress": False}).run()
    assert type(vars(am.Agent)["step"]) is _Column
    alone = outcome(run(make(Local)))
    with stopped_sweep(Local) as (model, worker):
        sweep = base._active_sweep

        class Valued(Local):
            def __eq__(self, other):
                return type(other) is type(self) and other.id == self.id

            __hash__ = None

        made = outcome(run(make(Valued)))
        assert base._active_sweep is sweep
        assert type(vars(Local)["wealth"]) is _SweepColumn
        assert type(vars(Valued)["wealth"]) is _Column and type(vars(Valued)["age"]) is _Column
        # Only the names that the class reads through a descriptor of a base.
        assert "step" not in vars(Valued) and "setup" not in vars(Valued)
    assert outcome(worker.finish()) == alone
    assert made == outcome(run(make(Valued)))
    assert_no_sweep(Local, Valued)


def test_a_snapshot_records_a_descriptor_that_another_threads_sweep_holds_as_an_idle_one():
    run(make())
    idle = am.Model._replay_instance_items(vars(Saver)["wealth"])
    with stopped_sweep() as (model, worker):
        column = vars(Saver)["wealth"]
        assert type(column) is _SweepColumn
        assert am.Model._replay_instance_items(column) == idle
    worker.finish()
    # The name and the default; nothing that a sweep changes.
    assert idle == [(("slot", "name"), "wealth"), (("slot", "default"), _MISSING)]
    assert_no_sweep(Saver)


def test_values_that_one_thread_is_storing_on_instances_are_stored_before_another_writes():
    model = run(make(steps=1))
    agents = list(model.agents)
    gate = Gate()

    class Values:
        """Stands for a column of values that a batch left to store on the instances."""

        def to_list(self):
            gate.stop()
            return [100.0 + agent.id for agent in agents]

    base.defer_bindings([base.instance_dict(agent) for agent in agents], "wealth", Values())
    storing = Worker(base.settle_bindings)
    writing = Worker(lambda: setattr(agents[0], "wealth", 5.0))
    storing.start()
    try:
        gate.wait(storing)
        # A write first stores what is left to store. This one waits for the
        # thread that is storing it, and then stores the later value.
        writing.start()
        writing.join(0.3)
    finally:
        gate.open()
    storing.finish()
    writing.finish()
    assert base.instance_dict(agents[0])["wealth"] == 5.0
    assert [base.instance_dict(agent)["wealth"] for agent in agents[1:]] == [
        100.0 + agent.id for agent in agents[1:]
    ]
    assert not base.binding_debts and "debts" not in base.write_hooks


def test_two_threads_that_first_write_an_attribute_give_the_class_one_descriptor(monkeypatch):
    class Fresh(am.Agent):
        pass

    gate = Gate()
    state = agent_module._state
    late = threading.local()

    def stopping(cls, name):
        found = state(cls, name)
        if cls is Fresh and name == "score" and getattr(late, "stops", False):
            late.stops = False
            gate.stop()
        return found

    def slow():
        late.stops = True
        return agent_module.ensure_column(Fresh, "score")

    monkeypatch.setattr(agent_module, "_state", stopping)
    worker = Worker(slow)
    worker.start()
    try:
        # The thread has found no descriptor of ``score`` and stops before it makes one.
        gate.wait(worker)
        column = agent_module.ensure_column(Fresh, "score")
    finally:
        gate.open()
    assert type(column) is _Column
    assert worker.finish() is column
    assert vars(Fresh)["score"] is column
    assert agent_module._registry(Fresh)["score"] is column


def test_a_thread_waits_for_the_state_of_a_name_that_another_thread_works_out(monkeypatch):
    class Fresh(am.Agent):
        pass

    gate = Gate()
    class_values = agent_module.class_values
    worker = None

    def stopping(cls, name):
        if cls is Fresh and name == "score" and threading.current_thread() is worker:
            gate.stop()
        return class_values(cls, name)

    monkeypatch.setattr(agent_module, "class_values", stopping)
    worker = Worker(lambda: agent_module.ensure_column(Fresh, "score"))
    other = Worker(lambda: agent_module.ensure_column(Fresh, "score"))
    worker.start()
    try:
        # The thread stops while it looks up what the class defines as ``score``.
        gate.wait(worker)
        other.start()
        other.join(0.3)
    finally:
        gate.open()
    column = worker.finish()
    assert type(column) is _Column
    assert other.finish() is column
    assert vars(Fresh)["score"] is column
    assert agent_module._registry(Fresh)["score"] is column


@pytest.mark.parametrize("how", ["step fails", "plan fails", "hold fails", "no plan", "nothing held"])
def test_a_sweep_that_fails_or_holds_nothing_leaves_the_next_one_its_columns(monkeypatch, begun, how):
    def boom(*args):
        raise RuntimeError("stop")

    with monkeypatch.context() as patch:
        if how == "step fails":
            model = make(checkpoint=lambda call, agent: boom() if (call, agent.id) == AT else None)
        else:
            model = make()
            if how == "plan fails":
                patch.setattr(_sweep, "_plan", boom)
            elif how == "hold fails":
                hold_column = _sweep.hold_column
                patch.setattr(
                    _sweep, "hold_column",
                    lambda column, values: boom() if column.name == "wealth" else hold_column(column, values),
                )
            elif how == "no plan":
                patch.setattr(_sweep, "_plan", lambda classes, name: None)
            else:
                patch.setattr(_sweep, "_hold", lambda *args: None)
        if how.endswith("fails"):
            with pytest.raises(RuntimeError, match="stop"):
                model.run()
        else:
            model.run()
            assert [held for _thread, held in begun] == [None] * STEPS
    assert_no_sweep(Saver)
    del begun[:]
    alone = outcome(run(make()))
    assert [held for _thread, held in begun] == [["age", "wealth"]] * STEPS
    # Another thread's sweeps hold their columns too.
    del begun[:]
    worker = Worker(lambda: outcome(run(make())))
    worker.start()
    assert worker.finish() == alone
    assert [held for _thread, held in begun] == [["age", "wealth"]] * STEPS
    assert_no_sweep(Saver)


@pytest.mark.parametrize("made", ["during the sweep", "before the sweep"])
def test_a_dataclass_of_agents_runs_while_another_threads_sweep_holds_its_bases_columns(made):
    def family():
        class Local(am.Agent):
            setup = Saver.setup
            step = Saver.step

        class Made(Local):
            pass

        return Local, Made

    # ``dataclass`` gives the class ``__eq__``, and None as its ``__hash__``,
    # after the class statement. No sweep holds a column that such a class
    # reads through, so the runs to compare with use classes of their own.
    data_class = dataclasses.dataclass(init=False)
    alone = outcome(run(make(data_class(family()[1]))))
    alone_local = outcome(run(make(family()[0])))
    Local, Made = family()
    with stopped_sweep(Local) as (model, worker):
        sweep = base._active_sweep
        if made == "during the sweep":
            class Made(Local):
                pass

        # The sweep's check of the classes found ``Made`` plain, or not at all.
        assert Made.__hash__ is object.__hash__
        Made = data_class(Made)
        assert Made.__hash__ is None
        assert outcome(run(make(Made))) == alone
        assert base._active_sweep is sweep
        assert type(vars(Local)["wealth"]) is _SweepColumn
        assert type(vars(Made)["wealth"]) is _Column and type(vars(Made)["age"]) is _Column
    assert outcome(worker.finish()) == alone_local
    assert outcome(run(make(Made))) == alone
    assert_no_sweep(Local, Made)


@pytest.mark.parametrize(
    "work", ["table", "view", "column write", "copy", "delete", "add", "remove"]
)
def test_work_that_a_step_hands_to_another_thread_and_waits_for_is_done_as_in_the_step(begun, work):
    def task(model):
        agent = model.agents[3]
        if work == "table":
            return model.agents_df["wealth"].to_list()
        if work == "view":
            return float(model.agents.wealth.sum())
        if work == "column write":
            model.agents.wealth = 100.0
        elif work == "copy":
            # A copy is not among the sweep's values: it reads the queue.
            return copy.copy(agent).wealth, agent.wealth
        elif work == "delete":
            del agent.note
            return agent.wealth
        elif work == "add":
            return len(model.add_agents(1, agent_class=Saver))
        else:
            # An agent whose turn in this call has come, and one whose turn
            # has not: each keeps the values that its row has now.
            called, waiting = model.agents.by_id(AT[1] - 1), model.agents.by_id(N - 1)
            called.remove()
            waiting.remove()
            return [(a.age, a.wealth) for a in (called, waiting)], len(model.agents)

    def done(helper):
        seen = []

        def checkpoint(call, agent):
            if call == 1 and work == "delete":
                object.__setattr__(agent, "note", agent.id)
            if (call, agent.id) != AT:
                return
            if helper:
                thread = Worker(lambda: task(agent.model))
                thread.start()
                seen.append(thread.finish())
            else:
                seen.append(task(agent.model))

        del begun[:]
        model = run(make(checkpoint=checkpoint))
        return seen, outcome(model), [held for _thread, held in begun]

    in_the_step = done(False)
    assert done(True) == in_the_step
    # The calls after the one that handed the work over hold their columns again.
    assert in_the_step[2][AT[0]:] == [["age", "wealth"]] * (STEPS - AT[0])
    assert_no_sweep(Saver)


def interrupted(at):
    """Run a model and raise KeyboardInterrupt as a sweep begins or ends.

    The interrupt comes at a line of ``_sweep.begin`` or ``_Sweep.end``, the
    ``at``-th that they reach while the thread has the claim. Returns
    whether the run was interrupted.
    """
    codes = (BEGIN.__code__, _sweep._Sweep.end.__code__)
    me = threading.get_ident()
    seen = [0]

    def lines(frame, event, arg):
        if event == "line" and base.sweep_claim.get(0) == me:
            seen[0] += 1
            if seen[0] == at:
                raise KeyboardInterrupt
        return lines

    def calls(frame, event, arg):
        return lines if frame.f_code in codes else None

    tracer = sys.gettrace()
    sys.settrace(calls)
    try:
        run(make(steps=1))
    except KeyboardInterrupt:
        return True
    finally:
        sys.settrace(tracer)
    return False


def test_an_interrupt_while_a_sweep_begins_or_ends_leaves_later_sweeps_their_columns(begun):
    alone = outcome(run(make()))

    def interrupted_then_run(at):
        stopped = interrupted(at)
        del begun[:]
        return stopped, outcome(run(make())), [held for _thread, held in begun]

    for at in range(1, 400):
        worker = Worker(lambda: interrupted_then_run(at))
        worker.start()
        stopped, same_thread, held = worker.finish()
        if not stopped:
            break
        # The thread's next run holds its columns, and so does another thread's.
        assert (at, same_thread, held) == (at, alone, [["age", "wealth"]] * STEPS)
        assert_no_sweep(Saver)
        del begun[:]
        assert outcome(run(make())) == alone
        assert (at, [held for _thread, held in begun]) == (at, [["age", "wealth"]] * STEPS)
        assert_no_sweep(Saver)
    # Every line from the one that takes the claim to the one that frees it.
    assert at > 20


def test_a_model_goes_on_after_an_interrupt_in_the_end_of_a_sweep(monkeypatch):
    def stepped(interrupt):
        model = run(make(steps=2))
        release = _sweep.release_column

        def once(column):
            monkeypatch.setattr(_sweep, "release_column", release)
            raise KeyboardInterrupt

        if interrupt:
            # The sweep has run every agent's step and gives back its first column.
            monkeypatch.setattr(_sweep, "release_column", once)
            with pytest.raises(KeyboardInterrupt):
                model.step()
        else:
            model.step()
        model.step()
        return outcome(model)

    assert stepped(True) == stepped(False)
    assert_no_sweep(Saver)


def test_a_claim_and_a_sweep_that_a_thread_left_behind_are_that_threads_next_time(begun):
    alone = outcome(run(make()))

    def leave_and_run():
        # As an exception between two instructions leaves them: the sweep was
        # never handed to the call that would end it.
        left = make()
        left.setup()
        sweep = BEGIN(left, "step", N)
        claim = {0: threading.get_ident()}
        assert sweep is not None and base._active_sweep is sweep and base.sweep_claim == claim
        # A call that would begin a sweep without ending this one holds nothing.
        assert BEGIN(left, "step", N) is None
        assert base._active_sweep is sweep and base.sweep_claim == claim
        del begun[:]
        result = outcome(run(make()))
        return result, [held for _thread, held in begun]

    worker = Worker(leave_and_run)
    worker.start()
    assert worker.finish() == (alone, [["age", "wealth"]] * STEPS)
    assert_no_sweep(Saver)


class Earner(am.Agent):
    # A step whose activation sweep a checked run certifies.
    def step(self):
        if self.draw("earn") < 0.25:
            self.wealth += 1


def checked_model(agent_class, after_sweep=None, steps=2):
    """A model that keeps its agent class and calls ``after_sweep(model)`` after each sweep."""

    class Model(am.Model):
        def setup(self):
            self.kind = agent_class
            self.add_agents(20, agent_class=agent_class, wealth=1)

        def step(self):
            self.agents.step()
            if after_sweep is not None:
                after_sweep(self)

    return Model({"steps": steps, "seed": 7, "show_progress": False})


def certificates(result):
    return [(cert.conditional_guarantee, cert.certification_reason) for cert in result["contract"]]


@pytest.mark.parametrize("other", ["first write", "read of an unknown name"])
def test_a_checked_run_keeps_its_certificate_while_another_thread_adds_to_its_agent_class(
    monkeypatch, other
):
    # Coverage tools instrument the interpreter, which withholds certificates.
    monkeypatch.setattr("ambr._certify._interpreter_instrumented", lambda: False)
    model = checked_model(Earner)
    alone = certificates(model.run(contract="check"))
    assert alone == [("established", None)] * 2
    alone_table = outcome(model)
    bystander = checked_model(Earner, steps=0)
    bystander.run()
    gate = Gate()
    # Stops in the second step, after its sweep and before the step's end is checked.
    model = checked_model(Earner, lambda model: gate.stop() if model.t == 1 else None)
    worker = Worker(lambda: certificates(model.run(contract="check")))
    worker.start()
    try:
        gate.wait(worker)
        agent = bystander.agents[0]
        if other == "first write":
            # Gives the class a column descriptor of ``fresh``.
            agent.fresh = 5.0
            assert type(vars(Earner)["fresh"]) is _Column
        else:
            # Gives the class's registry an entry for ``nothing``.
            assert getattr(agent, "nothing", None) is None
    finally:
        gate.open()
    assert worker.finish() == alone
    assert outcome(model) == alone_table
    if other == "first write":
        assert bystander.agents[0].fresh == 5.0
    assert_no_sweep(Earner)


def test_a_replay_in_another_thread_keeps_the_descriptors_that_this_thread_adds(monkeypatch):
    monkeypatch.setattr("ambr._certify._interpreter_instrumented", lambda: False)

    class Shared(am.Agent):
        def step(self):
            self.model.checkpoint(self)
            # The last writer depends on the order: a checked run replays the
            # sweep in another order.
            self.model.val = float(self.id)
            self.model.agents.by_id(0).x = 1

    calls = []
    gate = Gate()

    class Model(am.Model):
        def setup(self):
            self.kind = Shared
            self.val = 0.0
            self.add_agents(2, agent_class=Shared, x=0)

        def step(self):
            self.agents.step()

        def checkpoint(self, agent):
            if self.p.get("stop") and agent.id == 0:
                calls.append(agent)
                if len(calls) == 2:
                    # In the replay of the step, after its snapshot was restored once.
                    gate.stop()

    mine = Model({"steps": 0, "seed": 43, "show_progress": False})
    mine.run()
    checked = Model({"steps": 1, "seed": 43, "show_progress": False, "stop": True})
    worker = Worker(lambda: checked.run(contract="check"))
    worker.start()
    try:
        gate.wait(worker)
        for agent in mine.agents:
            agent.fresh = 5.0
        fresh = vars(Shared)["fresh"]
    finally:
        gate.open()
    race, = [
        violation for cert in worker.finish()["contract"] for violation in cert.violations
        if violation.kind == "activation_race"
    ]
    assert race.divergence_witness is True, race.divergence_reason
    assert vars(Shared)["fresh"] is fresh
    mine.agents.fresh = 9.0
    assert [agent.fresh for agent in mine.agents] == [9.0, 9.0]
    assert_no_sweep(Shared)


def test_threads_with_models_of_one_class_under_frequent_thread_switches():
    steps = 12
    alone = outcome(run(make(steps=steps)))
    bystander = run(make(steps=1))
    wealth = table(bystander, "wealth")
    done = threading.Event()

    def runs():
        return [outcome(run(make(steps=steps))) == alone for _ in range(3)]

    def touches():
        wrong = count = 0
        agents = list(bystander.agents)
        while not done.is_set():
            for agent in agents:
                wrong += agent.wealth != wealth[agent.id] or agent.age != 1
                agent.wealth = wealth[agent.id]
                count += 1
        return wrong, count

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        toucher = Worker(touches)
        runners = [Worker(runs) for _ in range(3)]
        toucher.start()
        for runner in runners:
            runner.start()
        try:
            right = [runner.finish() for runner in runners]
        finally:
            done.set()
        wrong, count = toucher.finish()
    finally:
        sys.setswitchinterval(interval)
    assert right == [[True] * 3] * 3
    assert wrong == 0 and count > 0
    assert table(bystander, "wealth") == wealth
    assert_no_sweep(Saver)


class Walker(Saver):
    """A ``Saver`` that also moves on its model's grid, before and after its step."""

    def step(self):
        grid = self.model.grid
        grid.move_agent(self.id, Position(grid.get_random_empty_cell(), "grid"))
        super().step()
        self.model.found.append(grid.get_agent_at_pos(self.grid_position))


def make_on_grid(checkpoint=None, steps=STEPS):
    """A model of ``Walker`` agents on a 20 by 20 grid."""
    model = make(Walker, checkpoint, steps)
    setup = model.setup

    def setup_on_grid():
        setup()
        model.found = []
        model.grid = am.GridEnvironment(model, size=(20, 20))
        for agent in model.agents:
            model.grid.add_agent_from_id(agent.id, (agent.id % 20, agent.id // 20))

    model.setup = setup_on_grid
    return model


def grid_outcome(model):
    return outcome(model), model.found


def test_models_on_grids_in_two_threads_end_as_they_do_alone():
    alone = grid_outcome(run(make_on_grid()))
    gate = Gate()
    stopped = make_on_grid(lambda call, agent: gate.stop() if (call, agent.id) == AT else None)
    worker = Worker(lambda: run(stopped))
    worker.start()
    try:
        gate.wait(worker)
        # Another model on another grid runs, moves its agents and adds some
        # while the first thread waits inside a step that has moved agents.
        assert grid_outcome(run(make_on_grid())) == alone
        bystander = run(make_on_grid(steps=1))
        bystander.grid.move_agent(0, Position(bystander.grid.get_random_empty_cell(), "grid"))
        bystander.agents.by_id(1).wealth = 7.5
        assert bystander.agents_df.filter(bystander.agents_df["id"] == 1)["wealth"].item() == 7.5
    finally:
        gate.open()
    assert grid_outcome(worker.finish()) == alone
    assert_no_sweep(Walker, Saver)


def test_models_on_grids_under_frequent_thread_switches():
    alone = grid_outcome(run(make_on_grid()))
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        runners = [Worker(lambda: [grid_outcome(run(make_on_grid())) == alone for _ in range(3)])
                   for _ in range(3)]
        for runner in runners:
            runner.start()
        right = [runner.finish() for runner in runners]
    finally:
        sys.setswitchinterval(interval)
    assert right == [[True] * 3] * 3
    assert_no_sweep(Walker, Saver)
