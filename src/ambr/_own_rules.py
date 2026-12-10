"""Batch agent methods that compute their own fields from their own fields.

A method qualifies when it reads and writes only the agent's own fields, local
variables and literal numbers or Booleans, using ``if``/``elif``/``else``,
``and``/``or``/``not``, conditional expressions, comparisons, the operators
``+ - * / // %``, unary minus, and the builtins ``abs``, ``min`` and ``max``.

:func:`rule_plan` reads the method's bytecode once and merges paths where they
rejoin. It keeps, as expressions over the field values the method starts
with, the tests that select each agent's path, the value each field holds
when the method returns, and every operation Python evaluates on the way.
:func:`apply_rule_plan` evaluates those expressions as column operations,
one IEEE operation per Python operation and in the same order, so each value
is the one the Python loop computes. It leaves the sweep to the Python loop
where Python would raise or compute differently: a division by zero, an
integer result outside Int64, an integer above 2**53 in magnitude that meets a
float or a true division, or a value whose type differs from its column.
"""

import builtins
from bisect import bisect_left
import dis
from functools import lru_cache
from inspect import CO_ASYNC_GENERATOR, CO_COROUTINE, CO_GENERATOR, CO_VARARGS, CO_VARKEYWORDS
import operator
import sys
from types import CodeType
from typing import NamedTuple

import numpy as np
import polars as pl

from ._auto_batch import (
    _BORROWED,
    _COMPARISONS,
    _DEVICE_ROWS,
    _MAX_I64,
    _MIN_I64,
    _Reason,
    _queue_batch_columns,
    _queue_batch_updates,
    _read_column,
)
from ._auto_batch_reasons import _line_numbers
from .agent import _AGENT_PROTECTED_ATTRS, _MEMORY_NAMES
from .model import _ColumnWrites


_UNSUPPORTED = "unsupported_operation"
_MAX_LENGTH = 3000
_EXACT_INT = 1 << 53
_PRODUCT_LIMIT = float(1 << 62)
_SKIPPED = {"CACHE", "RESUME", "NOP", "NOT_TAKEN", "EXTENDED_ARG", "PRECALL"}
_LOCAL_LOADS = {"LOAD_FAST", "LOAD_FAST_BORROW", "LOAD_FAST_CHECK"}
_PAIR_LOADS = {"LOAD_FAST_LOAD_FAST", "LOAD_FAST_BORROW_LOAD_FAST_BORROW"}
_CONSTANT_LOADS = {"LOAD_CONST", "LOAD_SMALL_INT"}
_OPERATORS = {
    "+": "+", "+=": "+", "-": "-", "-=": "-", "*": "*", "*=": "*",
    "/": "/", "/=": "/", "//": "//", "//=": "//", "%": "%", "%=": "%",
}
_LEGACY_OPERATORS = {
    "BINARY_ADD": "+", "INPLACE_ADD": "+", "BINARY_SUBTRACT": "-", "INPLACE_SUBTRACT": "-",
    "BINARY_MULTIPLY": "*", "INPLACE_MULTIPLY": "*", "BINARY_TRUE_DIVIDE": "/",
    "INPLACE_TRUE_DIVIDE": "/", "BINARY_FLOOR_DIVIDE": "//", "INPLACE_FLOOR_DIVIDE": "//",
    "BINARY_MODULO": "%", "INPLACE_MODULO": "%",
}
_PYTHON_OPERATORS = {
    "+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b,
    "/": lambda a, b: a / b, "//": lambda a, b: a // b, "%": lambda a, b: a % b,
}
_BUILTINS = {"abs": abs, "min": min, "max": max}
_CONDITION_JUMPS = {
    "POP_JUMP_IF_FALSE": False, "POP_JUMP_IF_TRUE": True,
    "POP_JUMP_FORWARD_IF_FALSE": False, "POP_JUMP_FORWARD_IF_TRUE": True,
}
_FORWARD_JUMPS = {"JUMP_FORWARD", "JUMP_ABSOLUTE", "JUMP", "JUMP_NO_INTERRUPT"}
_LOOP = "The method contains a loop. Batched methods run each statement once."
_KINDS = {pl.Int64: "int", pl.Float64: "float", pl.Boolean: "bool"}
_DTYPES = {"int": np.int64, "float": np.float64, "bool": np.bool_}
_POLARS = {"int": pl.Int64, "float": pl.Float64, "bool": pl.Boolean}
_PYTHON_TYPES = {"int": int, "float": float, "bool": bool}
_ARTICLES = {"int": "an int", "float": "a float", "bool": "a bool"}

_MAX_NODES = 20000
_MARKERS = {"self", "null", "none", "global", "unbound"}


class RulePlan(NamedTuple):
    """A method as expressions over the field values it starts with.

    ``nodes`` holds each expression once, with its operands as indices into
    ``nodes``. Guards are Boolean expressions that select agents: ``true``,
    ``test`` (the truth of a value, or its negation), ``and`` and ``or``.
    """

    nodes: tuple
    writes: tuple       # ((field, value, guard of the agents that set it), ...)
    evaluated: tuple    # ((operation, guard of the agents that evaluate it), ...)
    fields: frozenset   # fields read or written, including ``id``
    builtins: frozenset
    lines: dict         # node -> source line where Python evaluates it
    stores: dict        # field -> source line of its first assignment


class _Reject(Exception):
    def __init__(self, text, line=None):
        super().__init__(text)
        self.reason = _Reason(_UNSUPPORTED, text, line)


class _Unbatched(Exception):
    def __init__(self, reason):
        super().__init__(reason.text)
        self.reason = reason


class _State:
    """The interpreter state of the agents that reach one instruction."""

    __slots__ = ("guard", "stack", "local", "fields", "written")

    def __init__(self, guard, stack, local, fields, written):
        self.guard = guard
        self.stack = stack
        self.local = local
        self.fields = fields
        self.written = written

    def copy(self, guard):
        return _State(guard, list(self.stack), dict(self.local), dict(self.fields), dict(self.written))


class _Graph:
    """Expressions stored once each, so equal expressions share one index."""

    def __init__(self):
        self.nodes = []
        self.index = {}
        self.lines = {}
        self.true = self.add(("true",))
        self.self = self.add(("self",))
        self.null = self.add(("null",))
        self.none = self.add(("none",))
        self.unbound = self.add(("unbound",))

    def add(self, node, line=None):
        found = self.index.get(node)
        if found is None:
            found = self.index[node] = len(self.nodes)
            self.nodes.append(node)
            if len(self.nodes) > _MAX_NODES:
                raise _Reject("The method is longer than the batched forms allow.", line)
        if line is not None:
            self.lines.setdefault(found, line)
        return found

    def is_value(self, node):
        return self.nodes[node][0] not in _MARKERS

    def value(self, node, line):
        if not self.is_value(node):
            raise _Reject(
                "The method uses the agent, None, a function or an unassigned local variable as "
                "a value. Batched methods compute with numbers and Booleans.",
                line,
            )
        return node

    def constant(self, value, line):
        kind = type(value)
        if kind is bool:
            return self.add(("const", "bool", value, value))
        if kind is int:
            if not _MIN_I64 <= value <= _MAX_I64:
                raise _Reject(f"The constant {value} is outside the Int64 range.", line)
            return self.add(("const", "int", value, value))
        if kind is float:
            # The hex form tells 0.0 from -0.0, which compare equal.
            return self.add(("const", "float", value.hex(), value))
        raise _Reject(
            f"The method uses the constant {value!r}. Batched methods use numbers and Booleans.", line,
        )

    def constant_value(self, node):
        found = self.nodes[node]
        return (True, found[3]) if found[0] == "const" else (False, None)

    def folded(self, function, nodes, line):
        """Python's own result for an operation on constants, or ``None``."""
        values = []
        for node in nodes:
            known, value = self.constant_value(node)
            if not known:
                return None
            values.append(value)
        try:
            return self.constant(function(*values), line)
        except ArithmeticError as error:
            raise _Reject(
                f"The method computes a constant that raises {type(error).__name__} in Python.", line,
            ) from None

    def test(self, guard, condition, truth):
        literal = self.add(("test", condition, truth))
        return literal if guard == self.true else self.add(("and", guard, literal))

    def _split(self, guard):
        node = self.nodes[guard]
        if node[0] == "and":
            return node[1], node[2]
        if node[0] == "test":
            return self.true, guard
        return None

    def joined(self, first, second):
        """The guard of the agents of both guards, when the two tests are complementary."""
        if first == second:
            return first
        a, b = self._split(first), self._split(second)
        if a is not None and b is not None and a[0] == b[0]:
            left, right = self.nodes[a[1]], self.nodes[b[1]]
            if left[1] == right[1] and left[2] != right[2]:
                return a[0]
        return None

    def either(self, first, second):
        joined = self.joined(first, second)
        return joined if joined is not None else self.add(("or", first, second))

    def select(self, guard, first, second, line):
        if first == second:
            return first
        if not (self.is_value(first) and self.is_value(second)):
            if self.unbound in (first, second) and self.nodes[first][0] != "self" \
                    and self.nodes[second][0] != "self":
                return self.unbound
            raise _Reject(
                "The method holds different kinds of objects on different paths. Batched "
                "methods compute with numbers and Booleans.",
                line,
            )
        return self.add(("select", guard, first, second), line)

    def merge(self, first, second, line):
        guard = self.either(first.guard, second.guard)
        if len(first.stack) != len(second.stack):
            raise _Reject("The method is not one of the batched forms.", line)
        pick = lambda a, b: self.select(first.guard, a, b, line)  # noqa: E731
        stack = [pick(a, b) for a, b in zip(first.stack, second.stack)]
        local = {}
        for name in first.local.keys() | second.local.keys():
            local[name] = pick(first.local.get(name, self.unbound), second.local.get(name, self.unbound))
        fields = {}
        for name in first.fields.keys() | second.fields.keys():
            unchanged = self.add(("field", name))
            fields[name] = pick(first.fields.get(name, unchanged), second.fields.get(name, unchanged))
        written = dict(first.written)
        for name, agents in second.written.items():
            written[name] = self.either(written[name], agents) if name in written else agents
        return _State(guard, stack, local, fields, written)

    def merge_all(self, states, line):
        states = list(states)
        while len(states) > 1:
            pair = next(((i, j) for i in range(len(states)) for j in range(i + 1, len(states))
                         if self.joined(states[i].guard, states[j].guard) is not None), (0, 1))
            second = states.pop(pair[1])
            first = states.pop(pair[0])
            states.append(self.merge(first, second, line))
        return states[0]


@lru_cache(maxsize=256)
def rule_plan(code: CodeType):
    """The :class:`RulePlan` of a method, or the ``_Reason`` it has none."""
    try:
        return _plan(code)
    except _Reject as rejected:
        return rejected.reason
    except (IndexError, KeyError, TypeError, ValueError):  # an unexpected stack shape
        return _Reason(_UNSUPPORTED, "The method is not one of the batched forms.")


def _plan(code):
    unsupported = CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR
    if (code.co_argcount != 1 or code.co_kwonlyargcount or code.co_flags & unsupported
            or getattr(code, "co_exceptiontable", b"")):
        raise _Reject("The method is not a plain function of self.", code.co_firstlineno)
    ops = [op for op in dis.get_instructions(code) if op.opname not in _SKIPPED]
    lines = _line_numbers(ops)
    if len(ops) > _MAX_LENGTH:
        raise _Reject("The method is longer than the batched forms allow.", lines[_MAX_LENGTH])
    offsets = [op.offset for op in ops]
    receiver = code.co_varnames[0]
    late_null = sys.version_info >= (3, 13)
    graph = _Graph()
    evaluated = {}
    stores = {}
    builtin_names = set()
    reads = set()
    incoming = {0: [_State(graph.true, [], {}, {}, {})]}
    exits = []
    for index, op in enumerate(ops):
        arriving = incoming.pop(index, None)
        if not arriving:
            continue
        name, line = op.opname, lines[index]
        if "BACKWARD" in name:  # JUMP_BACKWARD and, on Python 3.11, POP_JUMP_BACKWARD_IF_*
            raise _Reject(_LOOP, line)
        state = graph.merge_all(arriving, line)
        stack = state.stack

        def made(node):
            node = graph.add(node, line)
            evaluated.setdefault((node, state.guard), None)
            stack.append(node)

        def load_local(local_name):
            if local_name == receiver:
                stack.append(graph.self)
            elif state.local.get(local_name, graph.unbound) != graph.unbound:
                stack.append(state.local[local_name])
            else:
                raise _Reject(
                    f"The method reads the local variable {local_name} where some agents have "
                    "not assigned it.",
                    line,
                )

        def jump():
            if op.argval <= op.offset:
                raise _Reject(_LOOP, line)
            return bisect_left(offsets, op.argval)

        following = index + 1
        if name in _LOCAL_LOADS or name in _PAIR_LOADS:
            for local_name in (op.argval if name in _PAIR_LOADS else (op.argval,)):
                load_local(local_name)
        elif name in ("STORE_FAST", "STORE_FAST_LOAD_FAST", "STORE_FAST_STORE_FAST"):
            names = op.argval if type(op.argval) is tuple else (op.argval,)
            for local_name in (names[:2] if name == "STORE_FAST_STORE_FAST" else names[:1]):
                if local_name == receiver:
                    raise _Reject(f"The method assigns {receiver}.", line)
                state.local[local_name] = graph.value(stack.pop(), line)
            if name == "STORE_FAST_LOAD_FAST":
                load_local(names[1])
        elif name in _CONSTANT_LOADS:
            stack.append(graph.none if op.argval is None else graph.constant(op.argval, line))
        elif name == "LOAD_ATTR":
            owner, field = stack.pop(), op.argval
            if owner != graph.self:
                raise _Reject("The method reads an attribute of something other than the agent.", line)
            if sys.version_info >= (3, 12) and op.arg & 1:
                raise _Reject(f"The method calls {receiver}.{field}().", line)
            if field.startswith("_") or (field in _AGENT_PROTECTED_ATTRS and field != "id"):
                raise _Reject(
                    f"The method reads {receiver}.{field}, which is private or reserved. Batched "
                    "methods read public fields.",
                    line,
                )
            if field in state.fields:
                stack.append(state.fields[field])
            else:
                reads.add(field)
                stack.append(graph.add(("field", field)))
        elif name == "STORE_ATTR":
            owner, value, field = stack.pop(), graph.value(stack.pop(), line), op.argval
            if owner != graph.self:
                raise _Reject("The method sets an attribute of something other than the agent.", line)
            if field.startswith("_") or field in _AGENT_PROTECTED_ATTRS:
                raise _Reject(
                    f"The method sets {receiver}.{field}, which is private or reserved. Batched "
                    "methods update public fields.",
                    line,
                )
            state.fields[field] = value
            state.written[field] = state.guard
            stores.setdefault(field, line)
        elif name == "LOAD_GLOBAL":
            if op.argval not in _BUILTINS:
                raise _Reject(
                    f"The method reads the global name {op.argval}. Batched methods call only "
                    "abs(), min() and max().",
                    line,
                )
            builtin_names.add(op.argval)
            marker = graph.add(("global", op.argval))
            if sys.version_info >= (3, 11) and op.arg & 1:
                stack += [marker, graph.null] if late_null else [graph.null, marker]
            else:
                stack.append(marker)
        elif name == "PUSH_NULL":
            stack.append(graph.null)
        elif name in ("CALL", "CALL_FUNCTION"):
            count = op.arg
            arguments = stack[len(stack) - count:] if count else []
            del stack[len(stack) - count:]
            if name == "CALL":
                first, second = stack[-2:]
                del stack[-2:]
                callee = first if second == graph.null else second if first == graph.null else None
            else:
                callee = stack.pop()
            if callee is None or graph.nodes[callee][0] != "global":
                raise _Reject("The method calls a function other than abs(), min() or max().", line)
            arguments = [graph.value(argument, line) for argument in arguments]
            function = graph.nodes[callee][1]
            if not ((function == "abs" and len(arguments) == 1)
                    or (function in ("min", "max") and len(arguments) >= 2)):
                raise _Reject(
                    f"The method calls {function}() with {len(arguments)} arguments. Batched methods "
                    "call abs() with one value and min() or max() with two or more.",
                    line,
                )
            folded = graph.folded(_BUILTINS[function], arguments, line)
            if folded is not None:
                stack.append(folded)
            else:
                made(("abs", arguments[0]) if function == "abs" else (function, tuple(arguments)))
        elif name == "BINARY_OP" or name in _LEGACY_OPERATORS:
            symbol = _OPERATORS.get(op.argrepr) if name == "BINARY_OP" else _LEGACY_OPERATORS[name]
            if symbol is None:
                raise _Reject(
                    f"The method uses the {op.argrepr} operator. Batched methods use +, -, *, /, // "
                    "and %.",
                    line,
                )
            right = graph.value(stack.pop(), line)
            left = graph.value(stack.pop(), line)
            folded = graph.folded(_PYTHON_OPERATORS[symbol], (left, right), line)
            if folded is not None:
                stack.append(folded)
            else:
                made(("arith", symbol, left, right))
        elif name == "COMPARE_OP":
            if op.argval not in _COMPARISONS:
                raise _Reject(f"The method compares with {op.argval}.", line)
            right = graph.value(stack.pop(), line)
            left = graph.value(stack.pop(), line)
            folded = graph.folded(_COMPARISONS[op.argval], (left, right), line)
            if folded is not None:
                stack.append(folded)
            else:
                made(("cmp", op.argval, left, right))
        elif name in ("UNARY_NEGATIVE", "UNARY_NOT", "TO_BOOL"):
            operand = graph.value(stack.pop(), line)
            function = {"UNARY_NEGATIVE": operator.neg, "UNARY_NOT": operator.not_, "TO_BOOL": bool}[name]
            folded = graph.folded(function, (operand,), line)
            if folded is not None:
                stack.append(folded)
            else:
                made(({"UNARY_NEGATIVE": "neg", "UNARY_NOT": "not", "TO_BOOL": "bool"}[name], operand))
        elif name == "COPY":
            stack.append(stack[-op.arg])
        elif name == "SWAP":
            stack[-1], stack[-op.arg] = stack[-op.arg], stack[-1]
        elif name == "DUP_TOP":
            stack.append(stack[-1])
        elif name == "DUP_TOP_TWO":
            stack += stack[-2:]
        elif name == "ROT_TWO":
            stack[-2:] = [stack[-1], stack[-2]]
        elif name == "ROT_THREE":
            stack[-3:] = [stack[-1], stack[-3], stack[-2]]
        elif name == "ROT_FOUR":
            stack[-4:] = [stack[-1], stack[-4], stack[-3], stack[-2]]
        elif name == "POP_TOP":
            stack.pop()
        elif name in _CONDITION_JUMPS or name in ("JUMP_IF_FALSE_OR_POP", "JUMP_IF_TRUE_OR_POP"):
            keeps = name.startswith("JUMP_IF")
            jumps_when = name.endswith("TRUE") or name.endswith("TRUE_OR_POP")
            condition = graph.value(stack[-1] if keeps else stack.pop(), line)
            destination = jump()
            known, value = graph.constant_value(condition)
            if known:
                if bool(value) == jumps_when:
                    following = destination
                elif keeps:
                    stack.pop()
            else:
                jumped = state.copy(graph.test(state.guard, condition, jumps_when))
                incoming.setdefault(destination, []).append(jumped)
                state.guard = graph.test(state.guard, condition, not jumps_when)
                if keeps:
                    stack.pop()
        elif name in _FORWARD_JUMPS:
            following = jump()
        elif name in ("RETURN_VALUE", "RETURN_CONST"):
            returned = stack.pop() if name == "RETURN_VALUE" else (
                graph.none if op.argval is None else None)
            if returned != graph.none:
                raise _Reject("The method returns a value. Batched methods return nothing.", line)
            exits.append(state)
            continue
        else:
            raise _Reject(
                f"The method uses an operation ({name}) that batched methods do not contain.", line,
            )
        incoming.setdefault(following, []).append(state)
    if incoming or not exits:
        raise _Reject("The method is not one of the batched forms.", lines[-1] if lines else None)
    final = graph.merge_all(exits, lines[-1])
    if not final.written:
        raise _Reject(
            "The method updates no fields. Batched methods update at least one of the agent's "
            "own fields.",
            lines[0] if lines else code.co_firstlineno,
        )
    order = [field for field in stores if field in final.written]
    return RulePlan(
        nodes=tuple(graph.nodes),
        writes=tuple((field, final.fields[field], final.written[field]) for field in order),
        evaluated=tuple(evaluated),
        fields=frozenset(reads) | frozenset(final.written),
        builtins=frozenset(builtin_names),
        lines=graph.lines,
        stores=stores,
    )


# --- reasons a sweep stays in the Python loop -----------------------------------------------

def _not_column(field):
    return _Reason(
        "column_data", f"The field {field} is not a non-null Int64, Float64 or Boolean column in this step.",
    )


def _pending_type(field):
    return _Reason(
        "column_data",
        f"The field {field} has a pending write in this step whose type differs from its column.",
    )


def _write_type(field, kind, column_kind, line):
    return _Reason(
        "column_data",
        f"The method sets {field} to {_ARTICLES[kind]}, and {field} is a {_POLARS[column_kind]} "
        "column in this step. Batched methods write values of the column's type.",
        line,
    )


def _mixed_extremes(function, line):
    return _Reason(
        "column_data",
        f"{function}() compares values of different types in this step and returns one of them "
        "unchanged. Batched methods give each field one type.",
        line,
    )


def _float_floor(line):
    return _Reason(
        "column_data", "The method uses // or % with a float. Batched methods use them with integers.", line,
    )


def _zero_division(line):
    return _Reason(
        "division_by_zero",
        "Some agents divide by zero in this step. The Python loop raises ZeroDivisionError at "
        "the first of them.",
        line,
    )


def _leaves_int64(line):
    return _Reason(
        "integer_overflow",
        "An integer result would leave the Int64 range for some agents in this step. The Python "
        "loop keeps exact Python integers.",
        line,
    )


def _minimum_by_minus_one(line):
    return _Reason(
        "integer_overflow",
        "Some agents take the smallest Int64 value // -1 or % -1 in this step, whose quotient "
        "does not fit in Int64. The Python loop keeps exact Python integers.",
        line,
    )


def _large_integer(line):
    return _Reason(
        "column_data",
        "An integer above 2**53 in magnitude meets a float or a true division in this step. "
        "Python computes these exactly, and float64 arithmetic would round.",
        line,
    )


def _memory(field):
    return _Reason(
        _UNSUPPORTED,
        f"{field} is an ambr.Memory, which holds several values per agent. Batched methods "
        "compute with one value per field.",
    )


def _shadowed(name):
    return _Reason(
        _UNSUPPORTED,
        f"The name {name} in the method's module is not the builtin {name}().",
    )


# --- reading the columns ------------------------------------------------------------------

def _host_column(frame, pending, ids, field):
    """Values of ``field`` as each agent would read them, and their kind; or None and the reason."""
    if field == "id":
        series = _read_column(frame, pending, ids, "id")
        return (series.to_numpy(), "int") if series is not None else (None, _not_column(field))
    buffered = pending.get(field)
    if isinstance(buffered, _ColumnWrites):
        whole = buffered.whole_column(frame)
        if whole is not None and whole.dtype in _KINDS and not whole.null_count():
            return whole.to_numpy(), _KINDS[whole.dtype]
    if not frame.is_empty() and field in frame.columns:
        column = frame[field]
        kind = _KINDS.get(column.dtype)
        if kind is None or column.null_count():
            return None, _not_column(field)
        values = column.to_numpy()
        if buffered:
            values = values.copy()
            positions = {aid: position for position, aid in enumerate(ids)}
            expected = _PYTHON_TYPES[kind]
            for aid, value in buffered.items():
                position = positions.get(aid)
                if position is None or type(value) is not expected or (
                        kind == "int" and not _MIN_I64 <= value <= _MAX_I64):
                    return None, _pending_type(field)
                values[position] = value
        return values, kind
    if buffered and len(buffered) == len(ids):
        values = [buffered.get(aid) for aid in ids]
        types = set(map(type, values))
        if len(types) == 1:
            kind = {int: "int", float: "float", bool: "bool"}.get(types.pop())
            if kind is not None and (kind != "int" or all(_MIN_I64 <= v <= _MAX_I64 for v in values)):
                return np.array(values, dtype=_DTYPES[kind]), kind
    return None, _not_column(field)


def _device_column(execution, frame, pending, ids, field):
    """Values of ``field`` on the device as each agent would read them, and their kind."""
    xp = execution.xp
    if field == "id":
        host, reason = _host_column(frame, pending, ids, field)
        return (None, reason) if host is None else (xp.asarray(host), "int")
    if field not in frame.columns:
        return None, _not_column(field)
    kind = _KINDS.get(frame[field].dtype)
    array = execution.device_columns.get(field)
    dirty = field in execution.dirty_columns
    if kind is None or array is None or array.dtype != _DTYPES[kind] or (
            not dirty and frame[field].null_count()):
        return None, _not_column(field)
    if field not in pending:
        return array, kind
    if dirty:
        # Sweeps write pending values of a column the device changed before they run.
        return None, _not_column(field)
    host, reason = _host_column(frame, pending, ids, field)
    return (None, reason) if host is None else (xp.asarray(host), kind)


# --- evaluation ---------------------------------------------------------------------------

def _mixed_paths(line):
    return _Reason(
        "column_data",
        "A value has different types for different agents in this step, for example an int "
        "on one path through the method and a float on another. Batched methods give each "
        "value one type.",
        line,
    )


class _Evaluation:
    """Kinds and column values of a plan's expressions, each computed once."""

    def __init__(self, xp, plan, columns, kinds):
        self.xp = xp
        self.nodes = plan.nodes
        self.lines = plan.lines
        self.columns = columns
        self.field_kinds = kinds
        self.kinds = {}
        self.values = {}
        self.masks = {}

    def kind(self, node):
        found = self.kinds.get(node)
        if found is None:
            found = self.kinds[node] = self._kind(node)
        return found

    def _kind(self, node):
        found = self.nodes[node]
        tag = found[0]
        if tag == "field":
            return self.field_kinds[found[1]]
        if tag == "const":
            return found[1]
        if tag in ("not", "bool"):
            self.kind(found[1])
            return "bool"
        if tag == "cmp":
            self.kind(found[2]), self.kind(found[3])
            return "bool"
        if tag in ("neg", "abs"):
            return "float" if self.kind(found[1]) == "float" else "int"
        if tag == "arith":
            left, right = self.kind(found[2]), self.kind(found[3])
            if found[1] == "/":
                return "float"
            if found[1] in ("//", "%"):
                if "float" in (left, right):
                    raise _Unbatched(_float_floor(self.lines.get(node)))
                return "int"
            return "float" if "float" in (left, right) else "int"
        if tag == "select":
            first, second = self.kind(found[2]), self.kind(found[3])
            if first != second:
                raise _Unbatched(_mixed_paths(self.lines.get(node)))
            return first
        kinds = {self.kind(argument) for argument in found[1]}
        if len(kinds) != 1:
            raise _Unbatched(_mixed_extremes(tag, self.lines.get(node)))
        return kinds.pop()

    def mask(self, guard):
        """The agents a guard selects, or ``None`` for all of them."""
        if guard in self.masks:
            return self.masks[guard]
        found = self.nodes[guard]
        tag = found[0]
        if tag == "true":
            mask = None
        elif tag == "test":
            mask = self.truth(found[1])
            if not found[2]:
                mask = ~mask
        else:
            first, second = self.mask(found[1]), self.mask(found[2])
            if tag == "and":
                mask = first if second is None else second if first is None else first & second
            else:
                mask = None if first is None or second is None else first | second
        self.masks[guard] = mask
        return mask

    def value(self, node):
        found = self.values.get(node)
        if found is None:
            found = self.values[node] = self._value(node)
        return found

    def as_kind(self, node, kind):
        """The values of ``node`` converted as Python converts them for ``kind`` arithmetic."""
        value = self.value(node)
        if self.kind(node) == kind:
            return value
        dtype = _DTYPES[kind]
        return value.astype(dtype) if getattr(value, "ndim", 0) else dtype(value)

    def truth(self, node):
        kind = self.kind(node)
        value = self.value(node)
        return value if kind == "bool" else value != (0.0 if kind == "float" else 0)

    def _value(self, node):
        found = self.nodes[node]
        tag = found[0]
        xp = self.xp
        if tag == "field":
            return self.columns[found[1]]
        if tag == "const":
            return _DTYPES[found[1]](found[3])
        if tag == "bool":
            return self.truth(found[1])
        if tag == "not":
            return ~self.truth(found[1])
        if tag == "select":
            kind = self.kind(node)
            mask = self.mask(found[1])
            first = self.value(found[2])
            return first if mask is None else xp.where(mask, first, self.value(found[3]))
        if tag == "cmp":
            left, right = self.kind(found[2]), self.kind(found[3])
            kind = left if left == right else "float" if "float" in (left, right) else "int"
            return _COMPARISONS[found[1]](self.as_kind(found[2], kind), self.as_kind(found[3], kind))
        if tag == "neg":
            return -self.as_kind(found[1], self.kind(node))
        if tag == "abs":
            return xp.abs(self.as_kind(found[1], self.kind(node)))
        if tag == "arith":
            symbol = found[1]
            kind = "float" if symbol == "/" else self.kind(node)
            left, right = self.as_kind(found[2], kind), self.as_kind(found[3], kind)
            if symbol == "+":
                return left + right
            if symbol == "-":
                return left - right
            if symbol == "*":
                return left * right
            if symbol == "/":
                return left / right
            if symbol == "//":
                return xp.floor_divide(left, right)
            return xp.remainder(left, right)
        # min() and max() keep the first value unless a later one compares lower (higher).
        kind = self.kind(node)
        compare = _COMPARISONS["<" if tag == "min" else ">"]
        arguments = found[1]
        current = self.as_kind(arguments[0], kind)
        for argument in arguments[1:]:
            candidate = self.as_kind(argument, kind)
            current = xp.where(compare(candidate, current), candidate, current)
        return current

    def hazards(self, node):
        """``(agents, reason)`` pairs: where Python raises or computes differently."""
        found = self.nodes[node]
        tag = found[0]
        line = self.lines.get(node)
        xp = self.xp
        if tag == "arith":
            symbol, left_node, right_node = found[1:]
            left_kind, right_kind = self.kind(left_node), self.kind(right_node)
            if symbol == "/":
                hazards = [(self.value(right_node) == 0, _zero_division(line))]
                if "float" not in (left_kind, right_kind):
                    left, right = self.as_kind(left_node, "int"), self.as_kind(right_node, "int")
                    hazards.append((_beyond_exact(left) | _beyond_exact(right), _large_integer(line)))
                return hazards
            if self.kind(node) != "int":
                return []
            left, right = self.as_kind(left_node, "int"), self.as_kind(right_node, "int")
            if symbol in ("//", "%"):
                return [(right == 0, _zero_division(line)),
                        ((left == _MIN_I64) & (right == -1), _minimum_by_minus_one(line))]
            result = self.value(node)
            if symbol == "+":
                overflow = ((left ^ result) & (right ^ result)) < 0
            elif symbol == "-":
                overflow = ((left ^ right) & (left ^ result)) < 0
            else:
                # Conservative: a product this large may not fit, so keep the loop.
                overflow = ~(xp.abs(_as_float(left) * _as_float(right)) < _PRODUCT_LIMIT)
            return [(overflow, _leaves_int64(line))]
        if tag in ("neg", "abs") and self.kind(node) == "int":
            return [(self.as_kind(found[1], "int") == _MIN_I64, _leaves_int64(line))]
        if tag == "cmp":
            kinds = (self.kind(found[2]), self.kind(found[3]))
            if "float" in kinds and "int" in kinds:
                integer = found[2] if kinds[0] == "int" else found[3]
                return [(_beyond_exact(self.value(integer)), _large_integer(line))]
        return []


def _beyond_exact(values):
    return (values > _EXACT_INT) | (values < -_EXACT_INT)


def _as_float(values):
    return values.astype(np.float64) if getattr(values, "ndim", 0) else np.float64(values)


def _any(xp, values, mask):
    if not getattr(values, "ndim", 0):
        # A hazard of constants holds for every agent or for none.
        return bool(values) and (mask is None or bool(xp.any(mask)))
    if mask is not None:
        values = values & mask
    return bool(xp.any(values))


def _full(xp, values, size, kind):
    if getattr(values, "ndim", 0):
        return values
    return xp.full(size, values, dtype=_DTYPES[kind])


def apply_rule_plan(model, plan, method, state, frame, ids, bindings):
    """Apply ``plan`` to every agent of the sweep; return ``None``, or the reason it did not run."""
    for name in sorted(plan.builtins):
        if method.__globals__.get(name, method.__builtins__.get(name)) is not getattr(builtins, name):
            return _shadowed(name)
    for field in sorted(plan.fields & _MEMORY_NAMES):
        return _memory(field)
    execution = state["_execution"]
    pending = state["_pending_writes"]
    device = execution.config.device == "gpu"
    xp = execution.xp if device else np
    if device:
        if not execution.tracked_agents or "id" in execution.dirty_columns:
            return _DEVICE_ROWS
        if plan.fields & execution.borrowed_columns:
            return _BORROWED
    columns, kinds = {}, {}
    for field in sorted(plan.fields):
        if device:
            values, found = _device_column(execution, frame, pending, ids, field)
        else:
            values, found = _host_column(frame, pending, ids, field)
        if values is None:
            return found
        columns[field], kinds[field] = values, found
    try:
        with np.errstate(all="ignore"):
            finals = _final_values(_Evaluation(xp, plan, columns, kinds), plan, kinds, len(ids))
    except _Unbatched as unbatched:
        return unbatched.reason
    if device:
        touched = plan.fields & pending.keys()
        if touched:
            # The batch writes are newer than the pending writes it read.
            model._flush_pending_writes(columns=touched)
        _write_device(execution, finals)
    else:
        _write_host(pending, frame, ids, bindings, finals, kinds)
    return None


def _final_values(evaluation, plan, kinds, size):
    """``[(field, values, written agents or None)]``; raise ``_Unbatched`` to keep the loop."""
    xp = evaluation.xp
    # An operation runs for the agents of every guard it is evaluated under.
    reached = {}
    for node, guard in plan.evaluated:
        mask = evaluation.mask(guard)
        if node in reached:
            previous = reached[node]
            reached[node] = None if previous is None or mask is None else previous | mask
        else:
            reached[node] = mask
    for node, mask in reached.items():
        if mask is not None and not bool(xp.any(mask)):
            continue
        for agents, reason in evaluation.hazards(node):
            if _any(xp, agents, mask):
                raise _Unbatched(reason)
    finals = []
    for field, node, guard in plan.writes:
        written = evaluation.mask(guard)
        if written is not None:
            if not bool(xp.any(written)):
                continue
            if bool(xp.all(written)):
                written = None
        kind = evaluation.kind(node)
        if kind != kinds[field]:
            raise _Unbatched(_write_type(field, kind, kinds[field], plan.stores.get(field)))
        finals.append((field, _full(xp, evaluation.value(node), size, kind), written))
    return finals


def _write_host(pending, frame, ids, bindings, finals, kinds):
    whole = [pl.Series(field, values, dtype=_POLARS[kinds[field]])
             for field, values, written in finals if written is None]
    if whole:
        _queue_batch_columns(pending, frame, ids, bindings, whole)
    for field, values, written in finals:
        if written is None:
            continue
        positions = np.flatnonzero(written)
        _queue_batch_updates(
            pending, [ids[position] for position in positions],
            [bindings[position] for position in positions],
            [(field, values[positions].tolist())],
        )


def _write_device(execution, finals):
    xp = execution.xp
    arrays = execution.device_columns
    # Copy first: a value or a mask may be a column the method writes, as in a swap
    # or in ``if self.flag: self.flag = False``.
    finals = [(field, xp.array(values, copy=True), None if written is None else xp.array(written, copy=True))
              for field, values, written in finals]
    for field, values, written in finals:
        column = arrays[field]
        column[:] = values if written is None else xp.where(written, values, column)
        if field not in execution.agent_writes:
            execution.agent_writes[field] = written
        elif (previous := execution.agent_writes[field]) is not None:
            execution.agent_writes[field] = None if written is None else previous | written
        execution.dirty_columns.add(field)
