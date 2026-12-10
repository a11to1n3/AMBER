"""Own-field rules batch as column operations with the Python loop's exact results."""

import inspect
import math
import random
import struct

import numpy as np
import polars as pl
import pytest

import ambr as am
from ambr._own_rules import RulePlan, rule_plan
from ambr.gpu import GPU_AVAILABLE


N = 72
STEPS = 3
FIELDS = ("i0", "i1", "f0", "f1", "b0")


@pytest.fixture(autouse=True)
def disable_debugger_detection(monkeypatch):
    # Coverage uses the same tracing API as debuggers. Keep the coverage hook
    # installed while testing the path a model takes outside a debugger.
    monkeypatch.setattr("ambr._auto_batch.gettrace", lambda: None)


def _key(value):
    """A value with its type and, for a float, its bits, so -0.0 differs from 0.0.

    All NaNs compare equal: when both operands of an operation are NaN, which
    one CPython returns can change once the interpreter specializes the
    instruction (Python 3.14 on ARM), so their sign and payload are not
    reproducible even in the Python loop.
    """
    if type(value) is float:
        return "float", "nan" if value != value else struct.unpack("<q", struct.pack("<d", value))[0]
    return type(value).__name__, value


def _frame_bits(frame):
    columns = {name: [_key(value) for value in frame[name].to_list()] for name in frame.columns}
    return dict(frame.schema), columns


def _model(agent_class, method, *, dispatch="broadcast", before=None, fields=FIELDS):
    class Rules(am.Model):
        def setup(self):
            self.seen = []
            self.add_agents(self.p.n, agent_class=agent_class)

        def step(self):
            if before is not None:
                before(self)
            if dispatch == "activate":
                self.activate_agents(method=method)
            elif dispatch == "call":
                self.agents.call(method)
            else:
                getattr(self.agents, method)()
            # What each agent reads before the writes reach the table.
            self.seen.append([
                tuple(_key(getattr(agent, name)) for name in fields if name in vars(agent))
                for agent in self.agents
            ])

    return Rules


def _outcome(model_type, params, auto_batch, fields=FIELDS, device=False):
    model = model_type(params)
    if device:
        model = model.gpu()
    try:
        result = model.run(auto_batch=auto_batch)
    except Exception as error:  # the loop raises at the same agent either way
        return ("raised", type(error).__name__), None
    attrs = [tuple(_key(vars(agent)[name]) for name in fields if name in vars(agent))
             for agent in model.agents]
    return (_frame_bits(model.agents_df), attrs, model.seen), result.info["auto_batch"]


def _compare(agent_class, method, *, n=N, steps=STEPS, device=False, **options):
    """Run with batching (on the device if asked) and in the CPU Python loop."""
    model_type = _model(agent_class, method, **options)
    params = {"n": n, "steps": steps, "seed": 5, "show_progress": False}
    fields = options.get("fields", FIELDS)
    batched, info = _outcome(model_type, params, True, fields, device)
    exact, _ = _outcome(model_type, params, False, fields)
    assert batched == exact
    return info


class Wealth(am.Agent):
    def setup(self):
        self.wealth = 0.25 + self.id / 40

    def step(self):
        if self.wealth > 0.5:
            self.wealth = self.wealth * 0.99
        else:
            self.wealth = self.wealth + 0.1


@pytest.mark.parametrize("dispatch", ["broadcast", "call", "activate"])
def test_float_rule_with_else_batches_and_matches_the_loop(dispatch):
    info = _compare(Wealth, "step", dispatch=dispatch, fields=("wealth",))
    assert info["batches"] == STEPS
    assert info["agent_calls"] == N * STEPS
    assert info["fallbacks"] == []


class Mixed(am.Agent):
    def setup(self):
        self.i0 = self.id % 11 - 4
        self.i1 = (self.id * 7) % 13 - 6
        self.f0 = (self.id % 9) * 0.37 - 1.1
        self.f1 = 0.5 + self.id % 5
        self.b0 = self.id % 3 == 0

    def branches(self):
        rate = self.f1 * 2
        if self.f0 > 1 and not self.b0:
            self.f0 -= rate
        elif self.f0 < -1 or self.b0:
            self.f0 /= 3
        else:
            self.f0 = min(self.f0, 3.0, self.f1)
        self.i0 = self.i0 + 1 if self.i0 < 5 else -self.i0
        self.b0 = 0 < self.i0 < 4

    def integers(self):
        self.i0 = (self.i0 * 7) // 3 % 5 - abs(self.i1)
        if self.i0:
            self.i1 += self.i0 % 4
        self.b0 = self.i0 == self.i1 or self.i0 > 2

    def values_of_and_or(self):
        low = self.i0 and self.i1
        high = self.i0 or self.i1
        self.i0 = max(low, high, -3)
        self.f1 = self.f0 if self.b0 else self.f1 * 1.5

    def partial(self):
        if self.b0:
            self.f1 = self.f1 + self.f0
        elif self.i0 > 0:
            self.i1 = -self.i1

    def mixed_arithmetic(self):
        scale = self.i1 / 4
        self.f0 = self.f0 * self.i0 + scale
        self.f1 = abs(self.f1 - self.i1) / (1 + self.f1 * self.f1)
        self.b0 = not self.b0

    def bool_arithmetic(self):
        self.i0 = -self.b0 + self.i0
        self.i1 = abs(self.b0) - self.i1
        self.f1 = self.b0 * 1.5 + self.f1

    def large_integers(self):
        # Int64 comparisons stay exact beyond 2**53, where floats round.
        self.b0 = self.i1 + 9007199254740992 == self.i1 + 9007199254740993
        self.i0 = max(self.i0 + 9007199254740993, self.i0 + 9007199254740992) - 9007199254740992

    def reads_id(self):
        if self.id % 2:
            self.i0 += self.id
        self.f0 = self.f0 + self.id * 0.5

    def clears_its_flag(self):
        # The guard is the b0 column itself, which the method writes first.
        if self.b0:
            self.b0 = False
            self.i0 += 1
            self.f1 = -self.f1

    def swaps(self):
        self.f0, self.f1 = self.f1, self.f0
        if self.b0:
            self.i0, self.i1 = self.i1, self.i0

    def never(self):
        if self.f1 < -100.0:
            self.f0 = 1.0
        self.i1 = self.i1 + 1

    def rebinds(self):
        x = self.f0
        x = x * 2
        if self.b0:
            x = x - self.f1
        self.f0 = x
        self.f1 = x


@pytest.mark.parametrize("method", [
    "branches", "integers", "values_of_and_or", "partial", "mixed_arithmetic", "bool_arithmetic",
    "large_integers", "reads_id", "clears_its_flag", "swaps", "never", "rebinds",
])
@pytest.mark.parametrize("dispatch", ["broadcast", "activate"])
def test_rules_batch_and_match_the_loop(method, dispatch):
    info = _compare(Mixed, method, dispatch=dispatch)
    assert info["batches"] == STEPS
    assert info["fallbacks"] == []


def test_a_rule_writes_only_the_agents_that_set_a_field():
    class Recording(_model(Mixed, "partial")):
        def step(self):
            self.agents.partial()
            self.written = {name: set(self._pending_writes.get(name, {})) for name in FIELDS}

    model = Recording({"n": N, "steps": 1, "show_progress": False})
    assert model.run().info["auto_batch"]["batches"] == 1
    agents = list(model.agents)
    flagged = {agent.id for agent in agents if agent.id % 3 == 0}
    positive = {agent.id for agent in agents if agent.id % 3 and agent.id % 11 - 4 > 0}
    assert model.written["f1"] == flagged
    assert model.written["i1"] == positive
    assert model.written["f0"] == model.written["i0"] == model.written["b0"] == set()


EDGE_FLOATS = [0.0, -0.0, 1.5, -2.25, 0.1, 1e308, -1e308, math.inf, -math.inf, math.nan,
               5e-324, -5e-324, 3.0, 2.0 ** 53]


class Edges(am.Agent):
    def setup(self):
        self.f0 = EDGE_FLOATS[self.id % len(EDGE_FLOATS)]
        self.f1 = EDGE_FLOATS[(self.id // len(EDGE_FLOATS)) % len(EDGE_FLOATS)]
        self.b0 = self.id % 2 == 0

    def step(self):
        self.f0 = max(-0.0, min(self.f0 * -1.0, self.f1)) + self.f1 / 3.0
        self.f1 = self.f1 * 1e308 if self.f0 != self.f0 else -self.f1
        self.b0 = self.f0 < self.f1 or self.f0 == 0.0


def test_float_edges_keep_every_bit():
    info = _compare(Edges, "step", fields=("f0", "f1", "b0"))
    assert info["batches"] == STEPS


# --- where the Python loop keeps the sweep ------------------------------------------------


class Hazards(am.Agent):
    def setup(self):
        self.i0 = self.id % 5
        self.i1 = self.id
        self.f0 = float(self.id % 4)
        self.f1 = 1.0
        self.b0 = False

    def guarded_division(self):
        if self.f0 != 0:
            self.f1 = self.f1 / self.f0
        self.i1 = self.i1 // (self.i0 or 1)

    def division_by_zero(self):
        self.f1 = self.f1 / self.f0

    def integer_floor_by_zero(self):
        self.i1 = self.i1 % self.i0

    def huge_product(self):
        self.b0 = self.i1 * 4611686018427387904 > 0

    def doubled_overflow(self):
        # 0x5555555555555555 * 2 wraps to its own bitwise inverse.
        big = self.i1 * 0 + 6148914691236517205
        self.b0 = big + big > 0

    def sum_overflow(self):
        self.b0 = self.i1 + 9223372036854775800 > 0

    def difference_overflow(self):
        self.b0 = -9223372036854775800 - self.i1 < 0

    def negated_minimum(self):
        self.b0 = -(self.i1 - 9223372036854775807 - 1) > 0

    def absolute_minimum(self):
        self.b0 = abs(self.i1 - 9223372036854775807 - 1) > 0

    def minimum_floor_by_minus_one(self):
        self.b0 = (self.i1 - 9223372036854775807 - 1) // -1 > 0

    def minimum_modulo_minus_one(self):
        self.b0 = (self.i1 - 9223372036854775807 - 1) % -1 > 0

    def large_division(self):
        self.f1 = (self.i1 + 9007199254740990) / 3

    def constant_test(self):
        flag = 0
        if flag:
            self.f1 = 2.0
        else:
            self.f1 = 3.0 + self.f0

    def large_comparison(self):
        self.b0 = self.i1 + 9007199254740990 > 9007199254740991.0

    def int_into_float(self):
        self.f1 = 0

    def mixed_max(self):
        self.f0 = max(0, self.f0 - 1.5)

    def mixed_paths(self):
        self.f1 = 1 if self.b0 else 2.0

    def float_floor(self):
        self.f0 = self.f0 // 2.0


def _single_fallback(info, kind, words):
    (entry,) = info["fallbacks"]
    assert entry["kind"] == kind
    assert words in entry["reason"]
    return entry


@pytest.mark.parametrize("method", ["guarded_division", "constant_test"])
def test_guarded_divisions_and_constant_tests_batch(method):
    info = _compare(Hazards, method)
    assert info["batches"] == STEPS and info["fallbacks"] == []


@pytest.mark.parametrize("method", ["division_by_zero", "integer_floor_by_zero"])
def test_division_by_zero_raises_in_the_loop(method):
    model = _model(Hazards, method)({"n": N, "steps": 1, "show_progress": False})
    with pytest.raises(ZeroDivisionError):
        model.run()
    (entry,) = model._auto_batch_fallbacks.values()
    assert entry["kind"] == "division_by_zero"
    assert entry["reason_line"] == inspect.getsourcelines(getattr(Hazards, method))[1] + 1


@pytest.mark.parametrize("method, kind, words", [
    ("huge_product", "integer_overflow", "Int64 range"),
    ("sum_overflow", "integer_overflow", "Int64 range"),
    ("doubled_overflow", "integer_overflow", "Int64 range"),
    ("difference_overflow", "integer_overflow", "Int64 range"),
    ("negated_minimum", "integer_overflow", "Int64 range"),
    ("absolute_minimum", "integer_overflow", "Int64 range"),
    ("minimum_floor_by_minus_one", "integer_overflow", "smallest Int64 value // -1 or % -1"),
    ("minimum_modulo_minus_one", "integer_overflow", "smallest Int64 value // -1 or % -1"),
    ("large_division", "column_data", "2**53"),
    ("large_comparison", "column_data", "2**53"),
    ("int_into_float", "column_data", "sets f1 to an int, and f1 is a Float64 column"),
    ("mixed_max", "column_data", "max() compares values of different types"),
    ("mixed_paths", "column_data", "different types for different agents"),
    ("float_floor", "column_data", "// or % with a float"),
])
def test_the_loop_keeps_what_python_computes_differently(method, kind, words):
    info = _compare(Hazards, method)
    assert info["batches"] == 0
    entry = _single_fallback(info, kind, words)
    lines, start = inspect.getsourcelines(getattr(Hazards, method))
    assert entry["reason_line"] == start + len(lines) - 1


def test_pending_writes_of_another_type_keep_the_loop_for_that_step():
    def write_int(model):
        if model.t == 1:
            model.agents.by_id(3).wealth = 2

    # A broadcast reads the table first, which writes the pending values.
    info = _compare(Wealth, "step", before=write_int, dispatch="call", fields=("wealth",))
    entry = _single_fallback(info, "column_data", "pending write")
    assert entry["sweeps"] == 1 and info["batches"] == STEPS - 1


def test_pending_writes_of_the_column_type_are_read():
    def write_float(model):
        model.agents.by_id(3).wealth = 0.375 * model.t

    info = _compare(Wealth, "step", before=write_float, fields=("wealth",))
    assert info["batches"] == STEPS and info["fallbacks"] == []


class Fresh(am.Agent):
    def step(self):
        self.score = self.score * 2.0 + 1.0


@pytest.mark.parametrize("dispatch", ["broadcast", "call"])
def test_a_field_every_agent_set_in_the_step_batches(dispatch):
    def set_every_agent(model):
        for agent in model.agents:
            agent.score = 0.25 * agent.id

    info = _compare(Fresh, "step", before=set_every_agent, dispatch=dispatch, fields=("score",), steps=1)
    assert info["batches"] == 1 and info["fallbacks"] == []


class Remembers(am.Agent):
    def step(self):
        self.price = self.price * 1.5 + self.prices


def test_a_memory_field_keeps_the_loop():
    class Market(am.Model):
        def setup(self):
            self.add_agents(N, agent_class=Remembers, price=1.0)
            self.prices = am.Memory(self, "prices", 3)

        def step(self):
            self.agents.step()

    # The Python loop adds the memory object itself, which raises.
    with pytest.raises(TypeError):
        Market({"steps": 1, "show_progress": False}).run(auto_batch=False)
    model = Market({"steps": 1, "show_progress": False})
    with pytest.raises(TypeError):
        model.run()
    (entry,) = model._auto_batch_fallbacks.values()
    assert "prices is an ambr.Memory" in entry["reason"]


def test_a_shadowed_builtin_keeps_the_loop():
    namespace = {"min": lambda *values: 0.0}
    exec("def step(self):\n    self.wealth = min(self.wealth, 1.0)\n", namespace)

    class Shadowed(Wealth):
        step = namespace["step"]

    info = _compare(Shadowed, "step", fields=("wealth",))
    _single_fallback(info, "unsupported_operation", "not the builtin min()")


class FloatAge(am.Agent):
    def setup(self):
        self.age = self.id / 2

    def step(self):
        self.age += 1


def test_an_integer_rule_on_a_float_column_batches():
    info = _compare(FloatAge, "step", fields=("age",))
    assert info["batches"] == STEPS and info["fallbacks"] == []


def _rule(source):
    namespace = {}
    exec(source, namespace)
    return rule_plan(namespace["rule"].__code__)


@pytest.mark.parametrize("source, words", [
    ("def rule(self):\n    while self.i0 < 3:\n        self.i0 += 1\n", "contains a loop"),
    ("def rule(self):\n    self = 1\n    self.i0 = 2\n", "assigns self"),
    ("def rule(self):\n    self.i0 = 1180591620717411303424\n", "outside the Int64 range"),
    ("def rule(self):\n    x = None if self.b0 else 1\n    self.i0 = 2\n", "different kinds of objects"),
    ("def rule(self):\n    x = self\n    self.i0 = x + 1\n", "uses the agent"),
    ("def rule(self):\n    self.i0 += 1\n    return self.i0\n", None),
    ("def rule(self):\n    self.i0 = self._hidden\n", None),
    ("def rule(self):\n    self.i0 = self.model.t\n", None),
    ("def rule(self):\n    self.i0 = 1\n    self.i0.real\n", None),
    ("def rule(self):\n    pass\n", "updates no fields"),
    ("def rule(self):\n" + "    self.i0 = self.i0 + 1\n" * 1200, "longer than the batched forms allow"),
])
def test_rule_plans_explain_what_they_do_not_batch(source, words):
    reason = _rule(source)
    assert type(reason) is not RulePlan
    assert reason.kind == "unsupported_operation" and reason.text.endswith(".")
    if words is not None:
        assert words in reason.text


def test_plans_merge_paths_where_they_rejoin():
    source = "def many(self):\n" + "".join(
        f"    if self.f{i % 2} > {i}:\n        self.i0 += {i}\n    else:\n        self.i1 -= 1\n"
        for i in range(12)
    )
    namespace = {}
    exec(source, namespace)
    plan = rule_plan(namespace["many"].__code__)
    assert type(plan) is RulePlan
    # 12 consecutive if statements: 4096 paths, but one guard and value per statement.
    assert len(plan.nodes) < 200


# --- random rules ---------------------------------------------------------------------------


class _Rules:
    """Random own-field methods over Int64, Float64 and Boolean fields.

    Most expressions have the type of the field they are assigned to, so most
    methods batch; the rest mix types and keep the Python loop.
    """

    FIELDS = {"int": ("i0", "i1"), "float": ("f0", "f1"), "bool": ("b0",)}
    CONSTANTS = {
        "int": ["0", "1", "-1", "2", "3", "7", "-4", "10"],
        "float": ["0.0", "-0.0", "0.5", "1.5", "-2.25", "0.1", "3.0", "1e308"],
        "bool": ["True", "False"],
    }

    def __init__(self, seed):
        self.random = random.Random(seed)
        self.locals = {}

    def kind(self):
        return self.random.choice(["int", "int", "float", "float", "bool"])

    def leaf(self, kind):
        r = self.random.random()
        named = [name for name, found in self.locals.items() if found == kind]
        if r < 0.55:
            return f"self.{self.random.choice(self.FIELDS[kind])}"
        if r < 0.7 and named:
            return self.random.choice(named)
        return self.random.choice(self.CONSTANTS[kind])

    def expression(self, kind, depth=0):
        if self.random.random() < 0.04:
            kind = self.kind()  # a value of another type
        if depth >= 3 or self.random.random() < 0.3:
            return self.leaf(kind)
        deeper = depth + 1
        form = self.random.randrange(9)
        if kind == "bool":
            if form < 4:
                operand = self.random.choice(["int", "float", "bool"])
                op = self.random.choice(["<", "<=", ">", ">=", "==", "!="])
                left, right = self.expression(operand, deeper), self.expression(operand, deeper)
                if form == 0:
                    return f"({left} {op} {right} < {self.expression(operand, deeper)})"
                return f"({left} {op} {right})"
            if form < 6:
                return f"(not {self.expression(self.kind(), deeper)})"
        elif form < 4:
            op = self.random.choice(["+", "-", "*", "/"] if kind == "float" else ["+", "-", "*", "//", "%"])
            left = self.expression(kind, deeper)
            right = self.expression("int" if kind == "float" and form == 0 else kind, deeper)
            return f"({left} {op} {right})"
        elif form == 4:
            return f"(-{self.expression(kind, deeper)})"
        elif form == 5:
            return f"abs({self.expression(kind, deeper)})"
        if form == 6 and kind != "bool":
            arguments = ", ".join(self.expression(kind, deeper) for _ in range(self.random.randint(2, 3)))
            return f"{self.random.choice(['min', 'max'])}({arguments})"
        if form == 7:
            test = self.expression(self.kind(), deeper)
            return f"({self.expression(kind, deeper)} if {test} else {self.expression(kind, deeper)})"
        if form == 8:
            op = self.random.choice(["and", "or"])
            return f"({self.expression(kind, deeper)} {op} {self.expression(kind, deeper)})"
        return self.leaf(kind)

    def statements(self, indent, depth=0):
        lines = []
        pad = "    " * indent
        for _ in range(self.random.randint(1, 3)):
            r = self.random.random()
            kind = self.kind()
            field = self.random.choice(self.FIELDS[kind])
            if r < 0.45:
                lines.append(f"{pad}self.{field} = {self.expression(kind)}")
            elif r < 0.6 and kind != "bool":
                ops = ["+=", "-=", "*=", "/="] if kind == "float" else ["+=", "-=", "*=", "//=", "%="]
                lines.append(f"{pad}self.{field} {self.random.choice(ops)} {self.expression(kind, 1)}")
            elif r < 0.75:
                name = f"v{len(self.locals)}"
                lines.append(f"{pad}{name} = {self.expression(kind)}")
                if indent == 1:
                    self.locals[name] = kind
            elif depth < 2:
                lines.append(f"{pad}if {self.expression(self.kind(), 1)}:")
                lines += self.statements(indent + 1, depth + 1)
                if self.random.random() < 0.5:
                    lines.append(f"{pad}elif {self.expression(self.kind(), 1)}:")
                    lines += self.statements(indent + 1, depth + 1)
                if self.random.random() < 0.6:
                    lines.append(f"{pad}else:")
                    lines += self.statements(indent + 1, depth + 1)
            else:
                lines.append(f"{pad}self.{field} = {self.leaf(kind)}")
        return lines

    def method(self, name):
        self.locals = {}
        source = f"def {name}(self):\n" + "\n".join(self.statements(1)) + "\n"
        namespace = {}
        exec(compile(source, f"<rule {name}>", "exec"), namespace)
        return namespace[name], source


def _agent_for(seed, method):
    values = random.Random(seed)
    edge = values.random() < 0.3
    ints = [0, 1, -1, 2, 3, -7, 10, 1 << 53, (1 << 53) + 1, -(1 << 62), (1 << 63) - 1, -(1 << 63)]
    floats = EDGE_FLOATS if edge else [0.0, -0.0, 0.5, 1.5, -2.25, 3.0, 0.1, -7.5]
    table = [
        (values.choice(ints[:7] if not edge else ints), values.choice(ints[:7]),
         values.choice(floats), values.choice(floats), values.random() < 0.5)
        for _ in range(16)
    ]

    class Random(am.Agent):
        def setup(self):
            self.i0, self.i1, self.f0, self.f1, self.b0 = table[self.id % len(table)]

    Random.step = method
    return Random


@pytest.mark.parametrize("seed", range(0, 160, 8))
def test_random_rules_match_the_loop(seed):
    batched = 0
    for program in range(seed, seed + 8):
        method, source = _Rules(program).method(f"rule_{program}")
        info = _compare(_agent_for(program, method), "step", steps=2)
        if info is not None:
            batched += info["batches"] == 2
            for entry in info["fallbacks"]:
                assert entry["kind"] in {"column_data", "division_by_zero", "integer_overflow",
                                         "unsupported_operation"}, (source, entry)
    assert batched  # each group of programs exercises the batch


# --- device columns -------------------------------------------------------------------------


class _ArraysOnly:
    """NumPy with CuPy's rule that ``any`` and ``all`` take arrays, not scalars."""

    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def any(values):
        assert isinstance(values, np.ndarray), type(values)
        return np.any(values)

    @staticmethod
    def all(values):
        assert isinstance(values, np.ndarray), type(values)
        return np.all(values)


@pytest.fixture(params=["emulated", "cuda"])
def device(request, monkeypatch):
    """Run the device path with NumPy standing in for CuPy, and with CuPy."""
    from ambr import execution

    if request.param == "cuda" and not GPU_AVAILABLE:
        pytest.skip("CUDA/CuPy not available")
    if request.param == "emulated":
        monkeypatch.setattr(execution, "require_gpu", lambda: None)
        monkeypatch.setattr(execution, "get_array_module", lambda _: _ArraysOnly())
        monkeypatch.setattr(execution, "to_device", np.copy)
        monkeypatch.setattr(execution, "to_host", np.copy)
        monkeypatch.setattr(execution, "make_device_rng", np.random.default_rng)
        monkeypatch.setattr(execution, "synchronize", lambda: None)
    return request.param


@pytest.mark.parametrize("agent_class, method, fields", [
    *((Mixed, name, FIELDS) for name in (
        "branches", "integers", "values_of_and_or", "partial", "mixed_arithmetic",
        "bool_arithmetic", "large_integers", "reads_id", "clears_its_flag", "swaps", "never",
        "rebinds")),
    (Wealth, "step", ("wealth",)),
    (FloatAge, "step", ("age",)),
    (Edges, "step", ("f0", "f1", "b0")),
    (Hazards, "guarded_division", FIELDS),
])
def test_rules_batch_on_the_device_and_match_the_cpu_loop(device, agent_class, method, fields):
    info = _compare(agent_class, method, fields=fields, device=True)
    assert info["batches"] == STEPS and info["fallbacks"] == []


@pytest.mark.parametrize("method, kind", [
    ("huge_product", "integer_overflow"),
    ("doubled_overflow", "integer_overflow"),
    ("minimum_floor_by_minus_one", "integer_overflow"),
    ("large_comparison", "column_data"),
    ("int_into_float", "column_data"),
    ("mixed_max", "column_data"),
])
def test_the_device_keeps_the_loop_where_python_differs(device, method, kind):
    info = _compare(Hazards, method, device=True)
    assert info["batches"] == 0
    (entry,) = info["fallbacks"]
    assert entry["kind"] == kind


def test_division_by_zero_raises_on_the_device(device):
    model = _model(Hazards, "division_by_zero")({"n": N, "steps": 1, "show_progress": False}).gpu()
    with pytest.raises(ZeroDivisionError):
        model.run()


@pytest.mark.parametrize("dispatch", ["broadcast", "call", "activate"])
def test_device_rules_read_pending_writes(device, dispatch):
    def write_float(model):
        model.agents.by_id(3).wealth = 0.375 * model.t

    info = _compare(Wealth, "step", before=write_float, dispatch=dispatch, fields=("wealth",), device=True)
    assert info["batches"] == STEPS and info["fallbacks"] == []


def test_device_partial_rules_keep_later_writes_over_pending_ones(device):
    # Agent 3 is pending at 9.0 and then the rule writes it; the rule's value stays.
    def write_pending(model):
        model.agents.by_id(3).f1 = 9.0

    info = _compare(Mixed, "partial", before=write_pending, dispatch="call", device=True)
    assert info["batches"] == STEPS and info["fallbacks"] == []


def test_device_rules_read_pending_writes_over_device_values(device):
    # The first sweep leaves the device column newer than the table.
    def sweep_then_write(model):
        model.agents.step()
        model.agents.by_id(3).wealth = 0.375 * model.t

    info = _compare(Wealth, "step", before=sweep_then_write, fields=("wealth",), device=True)
    assert info["batches"] == 2 * STEPS and info["fallbacks"] == []


@pytest.mark.parametrize("dispatch", ["broadcast", "activate"])
def test_partial_writes_twice_in_a_step_match_the_loop(device, dispatch):
    def partial_first(model):
        model.agents.partial()

    info = _compare(Mixed, "partial", before=partial_first, dispatch=dispatch, device=True)
    assert info["batches"] == 2 * STEPS and info["fallbacks"] == []
