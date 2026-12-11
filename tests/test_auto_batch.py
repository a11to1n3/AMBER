import functools
import inspect
import json
import math
import sys
import time

import numpy as np
import pytest

import ambr as am
from ambr._auto_batch_reasons import explain_method
from ambr.results import RunResults


N = 96
STEPS = 3


@pytest.fixture(autouse=True)
def disable_debugger_detection(monkeypatch):
    # Coverage uses the same tracing API as debuggers. Keep the coverage hook
    # installed while testing the path a model takes outside a debugger.
    monkeypatch.setattr("ambr._auto_batch.gettrace", lambda: None)


class Counter(am.Agent):
    def setup(self):
        self.age = self.id
        self.energy = 100

    def step(self):
        self.age += 1
        self.energy = self.energy - 2

    def advance_age(self):
        self.age += 1


class Counters(am.Model):
    agent_reporters = ["age", "energy"]
    record_initial = True

    def setup(self):
        self.agents = am.AgentList(self, self.p.n, Counter)

    def step(self):
        if self.p.dispatch == "activate":
            self.activate_agents()
        elif self.p.dispatch == "call":
            assert np.array_equal(self.agents.call("step"), np.full(self.p.n, None))
        else:
            assert np.array_equal(self.agents.advance_age(), np.full(self.p.n, None))


@pytest.mark.parametrize("dispatch", ["activate", "call", "broadcast"])
def test_default_run_batches_unmodified_methods_and_preserves_recorded_state(dispatch):
    params = {"n": N, "steps": STEPS, "dispatch": dispatch}
    optimized = Counters(params)
    scalar = Counters(params)
    result = optimized.run()
    reference = scalar.run(auto_batch=False)
    assert result.info["auto_batch"] == {
        "enabled": True, "batches": STEPS, "agent_calls": N * STEPS, "fallbacks": [],
    }
    assert reference.info["auto_batch"]["batches"] == 0
    assert result.agent_vars.equals(reference.agent_vars)
    assert result.agents.equals(reference.agents)
    assert [vars(a)["age"] for a in optimized.agents] == list(range(STEPS, N + STEPS))


class WithPending(Counters):
    record_initial = False
    agent_reporters = None

    def step(self):
        self.activate_agents()
        assert self.agents.by_id(0).age == self.t + 1
        # The batches leave their writes pending: the table holds the values of setup().
        assert self.population.data["age"].to_list() == list(range(N))


def test_batch_preserves_pending_writes_and_flush_boundary():
    result = WithPending({"n": N, "steps": STEPS}).run()
    assert result.info["auto_batch"]["batches"] == STEPS
    assert result.agents["age"].to_list() == list(range(STEPS, N + STEPS))
    assert result.agents["energy"].to_list() == [94] * N


class Donor(am.Agent):
    def setup(self):
        self.wealth = int(self.id == 0)

    def step(self):
        if self.id < 2 and self.wealth:
            self.wealth -= 1
            self.model.agents.by_id(1 - self.id).wealth += 1


class Transfer(am.Model):
    def setup(self):
        self.add_agents(N, agent_class=Donor)

    def step(self):
        self.activate_agents()


def test_order_sensitive_transfers_stay_sequential():
    result = Transfer({"steps": 1}).run()
    assert result.info["auto_batch"]["batches"] == 0
    assert result.agents["wealth"].to_list() == [1] + [0] * (N - 1)


def test_active_monitor_keeps_the_scalar_trace():
    class Monitored(Counters):
        def step(self):
            self.activate_agents()
            self.activate_agents()

    result = Monitored({"n": N, "steps": 1}).run(contract="check")
    assert result.info["auto_batch"]["batches"] == 0
    assert any(v.kind == "duplicate_write" for v in result["contract"][0].violations)


def test_active_debugger_keeps_python_calls(monkeypatch):
    monkeypatch.setattr("ambr._auto_batch.gettrace", lambda: object())
    result = Counters({"n": N, "steps": 1, "dispatch": "broadcast"}).run()
    assert result.info["auto_batch"]["batches"] == 0
    assert result.agents["age"].to_list() == list(range(1, N + 1))


def test_profiler_can_observe_agent_method_calls():
    calls = []

    def observe(frame, event, arg):
        if event == "call" and frame.f_code is Counter.advance_age.__code__:
            calls.append(frame.f_locals["self"].id)

    saved = sys.getprofile()
    try:
        sys.setprofile(observe)
        result = Counters({"n": N, "steps": 1, "dispatch": "broadcast"}).run()
    finally:
        sys.setprofile(saved)
    assert result.info["auto_batch"]["batches"] == 0
    assert calls == list(range(N))


def test_integer_batch_respects_an_agent_id_property():
    class Agent(am.Agent):
        @property
        def id(self):
            self.model.reads += 1
            return self.__dict__["id"]

        @id.setter
        def id(self, value):
            self.__dict__["id"] = value

        def step(self):
            self.x += 1

    class Model(am.Model):
        def setup(self):
            self.reads = 0
            self.add_agents(N, agent_class=Agent, x=0)

        def step(self):
            self.reads = 0
            self.agents.call("step")
            self.record_model("reads", self.reads)

    result = Model({"steps": 1}).run()
    assert result.info["auto_batch"]["batches"] == 0
    assert result["model"]["reads"].to_list() == [N]


class InstanceOverride(Counters):
    def setup(self):
        super().setup()
        first = self.agents.by_id(0)
        object.__setattr__(first, "advance_age", lambda: setattr(first, "age", 9))


def test_per_instance_method_override_keeps_python_dispatch():
    result = InstanceOverride({"n": N, "steps": 1, "dispatch": "broadcast"}).run()
    assert result.info["auto_batch"]["batches"] == 0
    assert result.agents["age"].to_list() == [9] + list(range(2, N + 1))


class OutsideInt64(Counters):
    def setup(self):
        self.add_agents(self.p.n, agent_class=Counter, age=(1 << 63) - 1)


def test_integer_overflow_falls_back_without_wrapping():
    result = OutsideInt64({"n": N, "steps": 1, "dispatch": "broadcast"}).run()
    assert result.info["auto_batch"]["batches"] == 0
    assert result.agents["age"].to_list() == [1 << 63] * N


class ConditionalAgent(Counter):
    def setup(self):
        super().setup()
        self.active = self.id % 2 == 0

    def active_only(self):
        if self.active:
            self.age += 1

    def inactive_only(self):
        if not self.active:
            self.age -= 1

    def once_below_limit(self):
        if self.age < 2:
            self.age += 1
            self.energy -= 2

    def every_sixteenth(self):
        if self.id % 16 == 0:
            self.age += 1

    def either_branch(self):
        if self.active:
            self.age += 1
        else:
            self.age -= 1

    def rounded_branch(self):
        if self.active:
            self.age += 1
        else:
            self.age = round(self.age / 2)


class ConditionalModel(Counters):
    def setup(self):
        self.agents = am.AgentList(self, self.p.n, ConditionalAgent)

    def step(self):
        self.activate_agents(method=self.p.method)


@pytest.mark.parametrize("method", ["active_only", "inactive_only", "once_below_limit", "every_sixteenth"])
def test_simple_conditions_batch_and_match_each_recorded_step(method):
    params = {"n": N, "steps": STEPS, "method": method}
    result = ConditionalModel(params).run()
    reference = ConditionalModel(params).run(auto_batch=False)
    assert result.info["auto_batch"]["agent_calls"] == N * STEPS
    assert result.agent_vars.equals(reference.agent_vars)
    assert result.agents.equals(reference.agents)


def test_two_nonempty_branches_batch_and_match_the_loop():
    params = {"n": N, "steps": STEPS, "method": "either_branch"}
    result = ConditionalModel(params).run()
    reference = ConditionalModel(params).run(auto_batch=False)
    assert result.info["auto_batch"]["batches"] == STEPS
    assert result.info["auto_batch"]["fallbacks"] == []
    assert result.agents.equals(reference.agents)
    assert result.agents["age"].to_list() == [i + (STEPS if i % 2 == 0 else -STEPS) for i in range(N)]


class PartialPending(am.Model):
    def setup(self):
        self.add_agents(N, agent_class=ConditionalAgent, age=0, active=False)

    def step(self):
        self.agents.by_id(self.t).active = True
        self.activate_agents(method="active_only")
        assert self.agents.by_id(0).age == self.t + 1
        assert self.population.data["age"].sum() == 0


def test_conditions_read_pending_values_and_only_stage_selected_writes():
    model = PartialPending({"steps": STEPS})
    result = model.run()
    assert result.info["auto_batch"]["batches"] == STEPS
    assert result.agents["age"].to_list() == [3, 2, 1] + [0] * (N - 3)


class NullCondition(am.Model):
    def setup(self):
        self.add_agents(N, agent_class=ConditionalAgent, active=[None, True] + [False] * (N - 2))

    def step(self):
        self.activate_agents(method="active_only")


def test_null_in_condition_keeps_python_truthiness():
    result = NullCondition({"steps": 1}).run()
    assert result.info["auto_batch"]["batches"] == 0
    assert result.agents["age"].to_list() == [0, 2] + list(range(2, N))


# --- Reasons for methods that run in the Python loop -----------------------


def _marked_line(function, marker="# offending"):
    lines, start = inspect.getsourcelines(function)
    return start + next(i for i, text in enumerate(lines) if marker in text)


def _fallback(result):
    (entry,) = result.info["auto_batch"]["fallbacks"]
    return entry


def _assert_entry(entry, cls, method_name, kind):
    function = getattr(cls, method_name)
    assert entry["class"] == cls.__qualname__
    assert entry["method"] == method_name
    assert entry["file"] == function.__code__.co_filename == __file__
    assert entry["line"] == function.__code__.co_firstlineno
    assert entry["kind"] == kind
    assert entry["reason"].endswith(".") and "LOAD_" not in entry["reason"]


def test_batched_methods_report_no_fallbacks():
    for method in ("active_only", "inactive_only", "once_below_limit", "every_sixteenth"):
        result = ConditionalModel({"n": N, "steps": 1, "method": method}).run()
        assert result.info["auto_batch"]["batches"] == 1
        assert result.info["auto_batch"]["fallbacks"] == []


def test_write_to_another_agent_names_the_method_and_line():
    result = Transfer({"steps": STEPS}).run()
    entry = _fallback(result)
    _assert_entry(entry, Donor, "step", "write_outside_agent")
    assert entry["reason_line"] == _marked_line(Donor.step, "by_id(1 - self.id)")
    assert entry["sweeps"] == STEPS and entry["agent_calls"] == N * STEPS
    assert "wealth" in entry["reason"]


class Gambler(Counter):
    def step(self):
        if self.model.random.random() < 0.5:  # offending
            self.age += 1


class Gamblers(Counters):
    def setup(self):
        self.agents = am.AgentList(self, self.p.n, Gambler)

    def step(self):
        self.agents.step()


def test_shared_random_draw_is_reported_at_its_line():
    entry = _fallback(Gamblers({"n": N, "steps": 1}).run())
    _assert_entry(entry, Gambler, "step", "shared_random")
    assert entry["reason_line"] == _marked_line(Gambler.step)
    assert "self.model.random" in entry["reason"] and "self.draw" in entry["reason"]


class Shapes:
    """Methods outside the batched forms; ``# offending`` marks the reported line."""

    def model_state(self):
        self.age += 1
        self.model.total += 1  # offending

    def helper_call(self):
        self.age += round(1.5)  # offending

    def module_call(self):
        self.x = math.exp(self.x)  # offending

    def loop(self):
        for _ in range(2):  # offending
            self.age += 1

    def unassigned_local(self):
        if self.active:
            bonus = 1
        self.age += bonus  # offending

    def power(self):
        self.age = self.age ** 2  # offending

    def inverted(self):
        self.age = ~self.age  # offending

    def text_constant(self):
        self.label = "adult"  # offending

    def local_attribute(self):
        model = self
        self.age += model.energy  # offending

    def global_constant(self):
        self.age += N  # offending

    def returns_value(self):
        return self.age  # offending

    def try_block(self):
        try:
            self.age += 1
        except AttributeError:  # offending
            pass

    def parameters(self, step=1):  # offending
        self.age += step


@pytest.mark.parametrize("name, kind, words", [
    ("model_state", "write_outside_agent", "self.model.total"),
    ("helper_call", "unsupported_operation", "round()"),
    ("module_call", "unsupported_operation", "math.exp()"),
    ("loop", "unsupported_operation", "loop"),
    ("unassigned_local", "unsupported_operation", "local variable bonus where some agents"),
    ("power", "unsupported_operation", "the ** operator"),
    ("inverted", "unsupported_operation", "~ or unary +"),
    ("text_constant", "unsupported_operation", "the constant 'adult'"),
    ("local_attribute", "unsupported_operation", "model.energy"),
    ("global_constant", "unsupported_operation", "global name N"),
    ("returns_value", "unsupported_operation", "returns a value"),
    ("try_block", "unsupported_operation", "try"),
    ("parameters", "unsupported_operation", "parameters besides self"),
])
def test_method_reasons_point_at_the_offending_line(name, kind, words):
    method = getattr(Shapes, name)
    reason = explain_method(method.__code__)
    assert reason.kind == kind
    assert words in reason.text
    assert reason.line == _marked_line(method)


def test_unsupported_method_in_a_run_points_at_its_line():
    result = ConditionalModel({"n": N, "steps": 1, "method": "rounded_branch"}).run()
    entry = _fallback(result)
    _assert_entry(entry, ConditionalAgent, "rounded_branch", "unsupported_operation")
    assert entry["reason_line"] == _marked_line(ConditionalAgent.rounded_branch, "round(")
    assert "round()" in entry["reason"]


def test_method_reason_is_computed_once_per_code_object():
    explain_method.cache_clear()
    Transfer({"steps": STEPS}).run()
    info = explain_method.cache_info()
    assert (info.misses, info.hits) == (1, STEPS - 1)


class OrderedCounters(Counters):
    def step(self):
        self.activate_agents(mode=self.p.order, method="advance_age")


@pytest.mark.parametrize("params, kind", [
    ({"n": 10, "dispatch": "broadcast"}, "too_few_agents"),
    ({"n": N, "order": "random"}, "activation_order"),
    ({"n": N, "order": "simultaneous"}, "activation_order"),
])
def test_sweep_conditions_are_reported_without_a_source_line(params, kind):
    model_type = OrderedCounters if "order" in params else Counters
    result = model_type({**params, "steps": STEPS}).run()
    reference = model_type({**params, "steps": STEPS}).run(auto_batch=False)
    entry = _fallback(result)
    _assert_entry(entry, Counter, "advance_age", kind)
    assert entry["reason_line"] is None
    assert entry["sweeps"] == STEPS and entry["agent_calls"] == params["n"] * STEPS
    assert result.agents.equals(reference.agents)


def test_contract_checking_is_reported_once_per_sweep():
    result = Counters({"n": N, "steps": STEPS, "dispatch": "call"}).run(contract="check")
    entry = _fallback(result)
    _assert_entry(entry, Counter, "step", "contract_check")
    assert entry["sweeps"] == STEPS


def test_active_debugger_is_reported(monkeypatch):
    monkeypatch.setattr("ambr._auto_batch.gettrace", lambda: object())
    entry = _fallback(Counters({"n": N, "steps": 1, "dispatch": "broadcast"}).run())
    _assert_entry(entry, Counter, "advance_age", "debugger")


class WithArguments(Counters):
    def step(self):
        self.agents.call("advance_age_by", 2)
        self.agents.advance_age_by(step=1)


class ArgumentCounter(Counter):
    def advance_age_by(self, step):
        self.age += step


def test_call_arguments_and_selections_are_reported():
    class Arguments(WithArguments):
        def setup(self):
            self.agents = am.AgentList(self, self.p.n, ArgumentCounter)

    class Selection(ConditionalModel):
        def step(self):
            self.agents.where(self.agents.active).advance_age()

    entry = _fallback(Arguments({"n": N, "steps": 1}).run())
    _assert_entry(entry, ArgumentCounter, "advance_age_by", "call_arguments")
    assert entry["sweeps"] == 2
    entry = _fallback(Selection({"n": N, "steps": 1}).run())
    _assert_entry(entry, ConditionalAgent, "advance_age", "agent_selection")
    assert entry["agent_calls"] == N // 2


def test_data_and_class_conditions_are_reported():
    expected = (
        (NullCondition({"steps": 1}), ConditionalAgent, "active_only", "column_data"),
        (OutsideInt64({"n": N, "steps": 1, "dispatch": "broadcast"}), Counter, "advance_age",
         "integer_overflow"),
        (InstanceOverride({"n": N, "steps": 1, "dispatch": "broadcast"}), Counter, "advance_age",
         "custom_attribute_access"),
    )
    for model, cls, method_name, kind in expected:
        _assert_entry(_fallback(model.run()), cls, method_name, kind)


class Younger(Counter):
    pass


class Mixed(Counters):
    def setup(self):
        self.add_agents(N // 2, agent_class=Counter)
        self.add_agents(N // 2, agent_class=Younger)


class Reversed(Counters):
    def setup(self):
        super().setup()
        self.agents.reverse()


@pytest.mark.parametrize("model_type, kind", [(Mixed, "mixed_classes"), (Reversed, "agent_table")])
def test_roster_conditions_are_reported_and_results_match_the_loop(model_type, kind):
    params = {"n": N, "steps": STEPS, "dispatch": "broadcast"}
    result = model_type(params).run()
    reference = model_type(params).run(auto_batch=False)
    _assert_entry(_fallback(result), Counter, "advance_age", kind)
    assert result.agents.equals(reference.agents)


class GrowingDonor(Donor):
    def grow(self):
        self.age += 1


class Mixture(Counters):
    record_initial = False

    def setup(self):
        self.add_agents(self.p.n, agent_class=GrowingDonor, age=0)

    def step(self):
        self.agents.call("grow")
        self.activate_agents()


def test_reasons_leave_batches_and_agent_tables_unchanged():
    result = Mixture({"n": N, "steps": STEPS}).run()
    reference = Mixture({"n": N, "steps": STEPS}).run(auto_batch=False)
    assert result.info["auto_batch"]["batches"] == STEPS
    assert result.info["auto_batch"]["agent_calls"] == N * STEPS
    assert [(e["method"], e["kind"]) for e in result.info["auto_batch"]["fallbacks"]] == [
        ("step", "write_outside_agent"),
    ]
    assert result.agents.equals(reference.agents)
    assert reference.info["auto_batch"] == {
        "enabled": False, "batches": 0, "agent_calls": 0, "fallbacks": [],
    }


def test_fallbacks_survive_json_and_results_save(tmp_path):
    result = Transfer({"steps": 1}).run()
    fallbacks = result.info["auto_batch"]["fallbacks"]
    assert json.loads(json.dumps(fallbacks)) == fallbacks
    loaded = RunResults.load(result.save(tmp_path / "run"))
    assert loaded.info["auto_batch"] == result.info["auto_batch"]


# --- Review fixes: speed, long methods, and version-independent reasons -----


def _generated(name, body_lines, filename="generated_rules.py"):
    namespace = {}
    source = f"def {name}(self):\n" + "".join(f"    {line}\n" for line in body_lines)
    exec(compile(source, filename, "exec"), namespace)
    return namespace[name]


def test_long_method_is_explained_in_linear_time():
    method = _generated("long_rule", ["self.f0 += 1"] * 3000)
    explain_method.cache_clear()
    started = time.perf_counter()
    reason = explain_method(method.__code__)
    elapsed = time.perf_counter() - started
    first = method.__code__.co_firstlineno
    assert "longer than the batched forms allow" in reason.text
    assert first + 1 < reason.line <= first + 3000
    assert elapsed < 3.0


def test_many_fields_batch_past_extended_arguments():
    # 300 names need EXTENDED_ARG on every supported Python version.
    method = _generated("many_fields", [f"self.f{i} += {i % 3}" for i in range(300)])

    class Many(am.Agent):
        def setup(self):
            for i in range(300):
                setattr(self, f"f{i}", self.id * i)

        step = method

    class ManyModel(am.Model):
        def setup(self):
            self.add_agents(N, agent_class=Many)

        def step(self):
            self.agents.step()

    result = ManyModel({"steps": STEPS}).run()
    reference = ManyModel({"steps": STEPS}).run(auto_batch=False)
    assert result.info["auto_batch"]["batches"] == STEPS
    assert result.agents.equals(reference.agents)
    assert result.agents["f299"].to_list() == [aid * 299 + 2 * STEPS for aid in range(N)]


def helper():
    return 1


class MoreShapes(Counter):
    """More shapes; ``# offending`` marks the reported line."""

    def super_call(self):
        super().step()  # offending

    def is_none(self):
        if self.age is None:  # offending
            self.age += 1

    def two_cases(self):
        match self.age:
            case 1:  # offending
                self.age += 1
            case 2:
                self.age -= 1

    def class_case(self):
        match self.age:
            case int():  # offending
                self.age += 1

    def module_helper(self):
        self.age += helper()  # offending

    def model_counts(self):
        self.model.counts[self.age] += 1  # offending

    def model_grid(self):
        self.model.grid[0] = 1  # offending

    def own_container(self):
        self.items[0] = 1  # offending

    def nothing(self):
        pass  # offending

    def own_reduction(self):
        self.scatter_add(age=1)  # offending


@pytest.mark.parametrize("name, kind, words", [
    ("super_call", "unsupported_operation", "super()"),
    ("is_none", "unsupported_operation", "identity"),
    ("two_cases", "unsupported_operation", "match statement"),
    ("class_case", "unsupported_operation", "match statement"),
    ("module_helper", "unsupported_operation", "calls helper()"),
    ("model_counts", "write_outside_agent", "self.model.counts"),
    ("model_grid", "write_outside_agent", "self.model.grid"),
    ("own_container", "unsupported_operation", "self.items"),
    ("nothing", "unsupported_operation", "updates no fields"),
    ("own_reduction", "unsupported_operation", "calls self.scatter_add()"),
])
def test_reasons_agree_across_python_versions(name, kind, words):
    method = getattr(MoreShapes, name)
    reason = explain_method(method.__code__)
    assert (reason.kind, reason.line) == (kind, _marked_line(method))
    assert words in reason.text


def test_too_long_method_points_at_the_first_line_past_the_limit():
    walk = 'self.x{i} = max(0.0, min(1.0, self.x{i} + (self.draw("x{i}") * 2.0 - 1.0)))'
    method = _generated("ten_walks", [walk.format(i=i) for i in range(10)])
    reason = explain_method(method.__code__)
    first = method.__code__.co_firstlineno
    assert "longer than the batched forms allow" in reason.text
    assert first + 1 < reason.line <= first + 10


class Dynamic(Counter):
    def __getattr__(self, name):  # offending
        if name == "dynamic":
            return lambda: None
        return super().__getattr__(name)


def _decorate(function):
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        return function(*args, **kwargs)
    return wrapper


class Decorated(Counter):
    @_decorate
    def wrapped(self):
        self.age += 1


def test_dynamic_and_decorated_methods_are_reported_where_they_are_defined():
    class DynamicModel(Counters):
        def setup(self):
            self.agents = am.AgentList(self, self.p.n, Dynamic)

        def step(self):
            self.agents.call("dynamic")

    class DecoratedModel(Counters):
        def setup(self):
            self.agents = am.AgentList(self, self.p.n, Decorated)

        def step(self):
            self.agents.wrapped()

    entry = _fallback(DynamicModel({"n": N, "steps": 1}).run())
    assert (entry["class"], entry["method"], entry["kind"]) == ("Dynamic", "dynamic", "custom_attribute_access")
    assert "__getattr__" in entry["reason"]
    assert (entry["file"], entry["line"]) == (__file__, _marked_line(Dynamic.__getattr__))

    result = DecoratedModel({"n": N, "steps": 1}).run()
    entry = _fallback(result)
    wrapped = Decorated.wrapped.__wrapped__
    assert (entry["file"], entry["line"]) == (__file__, wrapped.__code__.co_firstlineno)
    assert entry["kind"] == "unsupported_operation" and "_decorate" in entry["reason"]
    assert entry["reason_line"] == wrapped.__code__.co_firstlineno
    assert result.agents["age"].to_list() == list(range(1, N + 1))


class Walker(am.Agent):
    def setup(self):
        self.x = 50.0

    def step(self):
        self.x = max(0.0, min(100.0, self.x + (self.draw("x") * 2.0 - 1.0)))


class Walk(am.Model):
    def setup(self):
        self.add_agents(N, agent_class=Walker)

    def step(self):
        if self.p.how == "activate":
            self.activate_agents()
        elif self.p.how == "call":
            self.agents.call("step")
        else:
            self.agents.step()


@pytest.mark.parametrize("how", ["activate", "call", "broadcast"])
def test_bounded_walk_batches_every_step_without_a_host_read(how):
    params = {"steps": 5, "seed": 3, "how": how}
    result = Walk(params).run()
    reference = Walk(params).run(auto_batch=False)
    assert result.info["auto_batch"]["batches"] == 5
    assert result.info["auto_batch"]["fallbacks"] == []
    assert result.agents.equals(reference.agents)


# A sweep keeps the per-agent checks it passed (``ambr._auto_batch._SweepChecks``)
# until the roster, an agent instance or the table's ids change. Each case below
# batches two calls, so the third starts from kept checks, then changes the
# agents and expects the third call to see it.
HAZARD_STEPS = 4


class CallableInt(int):
    def __call__(self):
        return int(self)


def _shadow_method(model):
    # An instance attribute named like a method also becomes a column, so
    # this case calls the method through agents.call().
    agent = model.agents.by_id(3)
    agent.step = lambda: setattr(agent, "age", -5)


def _swap_ids(model):
    first, second = model.agents.by_id(1), model.agents.by_id(2)
    first.id, second.id = 2, 1


def _bind_other_model(model):
    model.agents.by_id(3).model = Counters({"n": 1, "dispatch": "broadcast"})


def _delete_model(model):
    del model.agents.by_id(3).model


def _replace_table(model):
    model.agents_df = model.agents_df.reverse()


def _replace_table_in_place(model):
    model.population.replace_frame(model.population.data.reverse())


def _add_agents(model):
    model.add_agents(4, agent_class=Counter)


def _replace_instance_dict(model):
    agent = model.agents.by_id(3)
    agent.__dict__ = dict(vars(agent))


HAZARDS = {
    "none": lambda model: None,
    "shadow_method": _shadow_method,
    "store_callable": lambda model: setattr(model.agents.by_id(3), "age", CallableInt(7)),
    "change_class": lambda model: setattr(model.agents.by_id(3), "__class__", Younger),
    "swap_ids": _swap_ids,
    "bind_other_model": _bind_other_model,
    "delete_model": _delete_model,
    "reverse_agents": lambda model: model.agents.reverse(),
    "sort_agents": lambda model: model.agents._agent_objects.sort(key=lambda a: -a.id),
    "replace_table": _replace_table,
    "replace_table_in_place": _replace_table_in_place,
    "add_agents": _add_agents,
    "replace_instance_dict": _replace_instance_dict,
}


class Hazards(Counters):
    def setup(self):
        super().setup()
        self.calls = 0
        self.kept = []

    def step(self):
        self.calls += 1
        if self.calls == 3:
            HAZARDS[self.p.hazard](self)
        if self.p.dispatch == "call":
            self.agents.call("step")
        else:
            self.agents.advance_age()
        self.kept.append(vars(self.agents).get("_sweep_checks"))


def _hazard_run(hazard, **kwargs):
    dispatch = "call" if hazard == "shadow_method" else "broadcast"
    model = Hazards({"n": N, "steps": HAZARD_STEPS, "dispatch": dispatch, "hazard": hazard})
    return model, model.run(**kwargs)


def test_unchanged_agents_reuse_the_kept_checks():
    model, result = _hazard_run("none")
    assert result.info["auto_batch"]["batches"] == HAZARD_STEPS
    assert model.kept[1] is not None and all(kept is model.kept[1] for kept in model.kept[1:])


@pytest.mark.parametrize("hazard, reason, batches", [
    ("shadow_method", "_INSTANCE_METHOD", 2),
    # The Python loop turns the callable back into an int, so step 4 batches.
    ("store_callable", "_CALLABLE_FIELD", 3),
    ("change_class", "_MIXED", 2),
    ("swap_ids", "_IDS", 2),
    ("bind_other_model", "_IDS", 2),
    ("delete_model", "_IDS", 2),
    ("reverse_agents", "_ROWS", 2),
    ("sort_agents", "_ROWS", 2),
    ("replace_table", "_ROWS", 2),
    ("replace_table_in_place", "_ROWS", 2),
])
def test_kept_checks_rerun_after_the_agents_change(hazard, reason, batches):
    from ambr import _auto_batch

    model, result = _hazard_run(hazard)
    _, reference = _hazard_run(hazard, auto_batch=False)
    assert model.kept[1] is not None
    info = result.info["auto_batch"]
    assert info["batches"] == batches
    assert [entry["reason"] for entry in info["fallbacks"]] == [getattr(_auto_batch, reason).text]
    columns = ["id", "age", "energy"]
    assert result.agents.select(columns).equals(reference.agents.select(columns))


def test_new_agents_join_the_next_batch():
    model, result = _hazard_run("add_agents")
    _, reference = _hazard_run("add_agents", auto_batch=False)
    assert result.info["auto_batch"]["batches"] == HAZARD_STEPS
    assert result.info["auto_batch"]["fallbacks"] == []
    assert len(model.kept[-1].ids) == N + 4
    assert result.agents.equals(reference.agents)


def test_a_replaced_instance_dict_receives_batched_writes():
    model, result = _hazard_run("replace_instance_dict")
    assert result.info["auto_batch"]["batches"] == HAZARD_STEPS
    attrs = object.__getattribute__(model.agents.by_id(3), "__dict__")
    assert attrs["age"] == model.agents_df.filter(am_id_is(3))["age"].item()


def am_id_is(aid):
    import polars as pl

    return pl.col("id") == aid


class ShadowedDraw(Walk):
    def setup(self):
        super().setup()
        self.calls = 0

    def step(self):
        self.calls += 1
        if self.calls == 3:
            # One agent's own draw would also make a column that the others
            # read, so every agent gets one.
            for agent in self.agents:
                agent.draw = lambda key: 0.5
        super().step()


def test_an_instance_draw_stops_kept_draw_batches():
    from ambr import _auto_batch

    params = {"steps": HAZARD_STEPS, "seed": 3, "how": "broadcast"}
    result = ShadowedDraw(params).run()
    reference = ShadowedDraw(params).run(auto_batch=False)
    assert result.info["auto_batch"]["batches"] == 2
    assert [entry["reason"] for entry in result.info["auto_batch"]["fallbacks"]] == [
        _auto_batch._KEYED_DRAWS.text,
    ]
    assert result.agents.select("id", "x").equals(reference.agents.select("id", "x"))


class SecondMethodShadowed(Counters):
    def setup(self):
        super().setup()
        agent = self.agents.by_id(3)
        agent.step = lambda: setattr(agent, "age", -5)

    def step(self):
        self.agents.advance_age()
        self.agents.call("step")


def test_kept_checks_still_look_for_each_new_method_name():
    from ambr import _auto_batch

    params = {"n": N, "steps": HAZARD_STEPS}
    result = SecondMethodShadowed(params).run()
    reference = SecondMethodShadowed(params).run(auto_batch=False)
    info = result.info["auto_batch"]
    assert info["batches"] == HAZARD_STEPS
    assert [(entry["method"], entry["reason"], entry["sweeps"]) for entry in info["fallbacks"]] == [
        ("step", _auto_batch._INSTANCE_METHOD.text, HAZARD_STEPS),
    ]
    columns = ["id", "age", "energy"]
    assert result.agents.select(columns).equals(reference.agents.select(columns))


# A sweep that updates every agent queues its writes as one whole-column
# pending write (``ambr.model._ColumnWrites``). The writes stay pending until
# the flush, which writes the column at once unless something changed them.
# Their per-agent entries are made when code first reads them one by one.


def _pending_kind(writes):
    from ambr.model import _ColumnWrites

    return "_ColumnWrites" if isinstance(writes, _ColumnWrites) else type(writes).__name__


def _after_batch(model):
    return None


def _scalar_int_write(model):
    model.agents.by_id(5).age = 1000


def _scalar_float_write(model):
    # Widens the Int64 column to Float64, as the same scalar write does alone.
    model.agents.by_id(5).age = 2.5


def _sweep(model):
    # ``agents.advance_age()`` reads the agents' columns, which flushes the
    # pending writes first; ``agents.call`` batches on top of them.
    if model.p.how == "call":
        model.agents.call("advance_age")
    else:
        model.agents.advance_age()


def _second_sweep(model):
    _sweep(model)


def _scalar_write_then_sweep(model):
    model.agents.by_id(5).age = 1000
    _sweep(model)


def _scalar_float_write_then_sweep(model):
    model.agents.by_id(5).age = 2.5
    _sweep(model)


def _new_agents(model):
    model.add_agents(3, agent_class=Counter)


def _reorder_table(model):
    model.population.replace_frame(model.population.data.reverse())


AFTER_BATCH = {
    "nothing": _after_batch,
    "scalar_int_write": _scalar_int_write,
    "scalar_float_write": _scalar_float_write,
    "second_sweep": _second_sweep,
    "scalar_write_then_sweep": _scalar_write_then_sweep,
    "scalar_float_write_then_sweep": _scalar_float_write_then_sweep,
    "new_agents": _new_agents,
    "reorder_table": _reorder_table,
}


class WholeColumn(Counters):
    record_initial = False

    def setup(self):
        self.add_agents(self.p.n, agent_class=Counter)
        self.pending_types = []
        self.committed = []

    def step(self):
        before = self.population.data["age"].to_list()
        _sweep(self)
        self.pending_types.append(_pending_kind(self._pending_writes.get("age")))
        self.committed.append(self.population.data["age"].to_list() == before)
        AFTER_BATCH[self.p.after](self)


@pytest.mark.parametrize("how", ["broadcast", "call"])
@pytest.mark.parametrize("after", sorted(AFTER_BATCH))
def test_whole_column_writes_stay_pending_and_match_the_loop(after, how):
    params = {"n": N, "steps": STEPS, "after": after, "how": how}
    model = WholeColumn(params)
    result = model.run()
    reference = WholeColumn(params).run(auto_batch=False)
    # A Float64 age column batches as an own-field rule. Through ``call`` the
    # float write is still pending at the second sweep of step 1, in an Int64
    # column, so that sweep runs in the loop; the broadcast reads the table
    # first, which writes it. Reversing the table again in step 2 lets step 3
    # batch through the broadcast; through ``call`` the row positions cached
    # in step 2 are out of date. The second sweep doubles the batches.
    batches = {"scalar_float_write_then_sweep": 2 * STEPS - (how == "call"),
               "reorder_table": 2 if how == "broadcast" else 1,
               "second_sweep": 2 * STEPS, "scalar_write_then_sweep": 2 * STEPS}
    assert result.info["auto_batch"]["batches"] == batches.get(after, STEPS)
    batched_steps = 1 if after == "reorder_table" else STEPS
    assert model.pending_types[:batched_steps] == ["_ColumnWrites"] * batched_steps
    assert model.committed[:batched_steps] == [True] * batched_steps
    assert result.agents.equals(reference.agents)
    assert result.agent_vars.equals(reference.agent_vars)
    tracked = [object.__getattribute__(agent, "__dict__")["age"] for agent in model.agents]
    assert tracked == [model.agents.by_id(agent.id).age for agent in model.agents]


def test_a_walk_queues_whole_float_columns():
    class Recording(Walk):
        def step(self):
            super().step()
            self.queued = _pending_kind(self._pending_writes.get("x"))

    params = {"steps": 3, "seed": 3, "how": "broadcast"}
    model = Recording(params)
    result = model.run()
    assert model.queued == "_ColumnWrites"
    assert result.agents.equals(Walk(params).run(auto_batch=False).agents)


class TwoWalks(am.Model):
    def setup(self):
        self.add_agents(N, agent_class=Walker)

    def step(self):
        self.agents.call("step")
        if self.p.write:
            self.agents.by_id(3).x = 100.0
        self.agents.call("step")


@pytest.mark.parametrize("write", [False, True])
def test_a_second_walk_reads_the_pending_float_column(write):
    params = {"steps": 3, "seed": 3, "write": write}
    result = TwoWalks(params).run()
    assert result.info["auto_batch"]["batches"] == 6
    assert result.agents.equals(TwoWalks(params).run(auto_batch=False).agents)


def _column_writes(agent_ids, values, ids, deferred):
    import polars as pl
    from ambr.model import _ColumnWrites

    column = pl.Series("age", values)
    if deferred:
        return _ColumnWrites.deferred(agent_ids, column, ids)
    return _ColumnWrites(zip(agent_ids, values), column, ids)


@pytest.mark.parametrize("change", [
    lambda writes: writes.__setitem__(0, 9),
    lambda writes: writes.__delitem__(0),
    lambda writes: writes.pop(0),
    lambda writes: writes.pop("absent", None),
    lambda writes: writes.popitem(),
    lambda writes: writes.setdefault(0, 9),
    lambda writes: writes.update({0: 9}),
    lambda writes: writes.__ior__({0: 9}),
    lambda writes: writes.clear(),
])
@pytest.mark.parametrize("deferred", [False, True])
def test_column_writes_fall_back_after_any_change(change, deferred):
    import polars as pl

    ids = pl.Series("id", [0, 1, 2])
    frame = pl.DataFrame({"id": [0, 1, 2], "age": [0, 0, 0]})
    writes = _column_writes([0, 1, 2], [5, 6, 7], ids, deferred)
    assert writes.whole_column(frame).to_list() == [5, 6, 7]
    change(writes)
    assert writes.whole_column(frame) is None


@pytest.mark.parametrize("deferred", [False, True])
def test_column_writes_follow_only_the_table_rows_they_were_made_for(deferred):
    import polars as pl

    writes = _column_writes([0, 1, 2], [5, 6, 7], pl.Series("id", [0, 1, 2]), deferred)
    assert writes.whole_column(pl.DataFrame({"id": [2, 1, 0], "age": [0, 0, 0]})) is None
    assert writes.whole_column(pl.DataFrame({"id": [0, 1, 2, 3], "age": [0, 0, 0, 0]})) is None
    assert writes.whole_column(pl.DataFrame({"age": [0, 0, 0]})) is None
