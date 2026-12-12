"""Batch a small, verified subset of ordinary Python agent methods."""

import dis
from functools import lru_cache, partialmethod
from inspect import CO_ASYNC_GENERATOR, CO_COROUTINE, CO_GENERATOR, CO_VARARGS, CO_VARKEYWORDS
from inspect import getattr_static
from itertools import islice, takewhile
from math import isfinite
import operator
import random
import sys
from sys import getprofile, gettrace
from types import CodeType, FunctionType
from typing import NamedTuple, Optional

import numpy as np
import polars as pl

from ._keyed_rng import keyed_uniform
from .agent import Agent, _AGENT_PROTECTED_ATTRS, class_attribute, ensure_columns, instance_changes
from .base import defer_bindings, end_active_sweep, instance_dict, settle_bindings
from .execution import reconcile_host_frame
from .model import Model, _ColumnWrites
from .population import Population


_MIN_AGENTS = 64
_MIN_I64 = -(1 << 63)
_MAX_I64 = (1 << 63) - 1
_AGENT_GET = Agent.__getattribute__
_AGENT_SET = Agent.__setattr__
_AGENT_DRAW = Agent.draw
_MODEL_GET = Model.__getattribute__
_QUEUE_WRITE = Model._queue_write
_MISSING = object()
_RECEIVER_LOADS = {"LOAD_FAST", "LOAD_FAST_BORROW"}
_CONSTANT_LOADS = {"LOAD_CONST", "LOAD_SMALL_INT"}
_IGNORED_OPS = {"CACHE", "RESUME", "NOP", "NOT_TAKEN"}
_CLAMP_BUILTINS = {"min": min, "max": max}
_COMPARISONS = {
    "==": operator.eq, "!=": operator.ne, "<": operator.lt,
    "<=": operator.le, ">": operator.gt, ">=": operator.ge,
}


class _Reason(NamedTuple):
    """Why a sweep ran in the Python loop: a category, a sentence and a source line."""

    kind: str
    text: str
    line: Optional[int] = None


_OWN_LIST = "Only calls on the model's full agent list batch."
_SELECTION = _Reason(
    "agent_selection",
    f"The call runs on a selection of agents, such as the result of where() or select(). {_OWN_LIST}",
)
_OTHER_LIST = _Reason(
    "agent_selection",
    f"The call runs on an agent list other than model.agents. {_OWN_LIST}",
)
_SEQUENCE = _Reason(
    "agent_selection", f"The agents are passed as a plain sequence. {_OWN_LIST}",
)
_LIST_SUBCLASS = _Reason(
    "agent_selection", "The agents are held in a subclass of AgentList. Only calls on a plain AgentList batch.",
)
_TOO_FEW = _Reason(
    "too_few_agents", f"Sweeps over fewer than {_MIN_AGENTS} agents run in the Python loop.",
)
_CALL_ARGUMENTS = _Reason(
    "call_arguments", "The call passes arguments to the method. Only calls without arguments batch.",
)
_RANDOM_ORDER = _Reason(
    "activation_order",
    "Random activation runs the agents in shuffled order in the Python loop. Only "
    "sequential activation and method broadcasts batch.",
)
_SIMULTANEOUS_ORDER = _Reason(
    "activation_order",
    "Simultaneous activation runs the method and then advance for each agent in the "
    "Python loop. Only sequential activation and method broadcasts batch.",
)
_CONTRACT = _Reason(
    "contract_check",
    "Contract checking runs each agent call in the Python loop to record its reads and writes.",
)
_DEBUGGER = _Reason(
    "debugger",
    "A debugger, tracer, profiler or coverage tool is active, so agent calls run in the "
    "Python loop where it can observe them.",
)
_MODEL_ACCESS = _Reason(
    "custom_attribute_access",
    "The model class has a custom metaclass or __getattribute__, so its agent state cannot be batched.",
)
_MODEL_STATE = _Reason(
    "custom_attribute_access",
    "The model replaces its population or write queue, so a batch could bypass them.",
)
_AGENT_METACLASS = _Reason(
    "custom_attribute_access", "The agent class has a custom metaclass, such as ABCMeta.",
)
_AGENT_ACCESS = _Reason(
    "custom_attribute_access",
    "The agent class defines __getattribute__ or __setattr__, so each call runs in the Python loop.",
)
_IDENTITY = _Reason(
    "custom_attribute_access", "The agent class defines id or model itself, for example as a property.",
)
_INSTANCE_METHOD = _Reason(
    "custom_attribute_access", "An agent replaces the method with an attribute of its own.",
)
_CALLABLE_FIELD = _Reason(
    "custom_attribute_access", "An agent stores a function or other callable under an updated field name.",
)
_KEYED_DRAWS = _Reason(
    "custom_attribute_access",
    "Keyed draws need the built-in draw method and the model's own integer seed and step. "
    "The agent or model class replaces one of them.",
)
_NOT_FUNCTION = _Reason(
    "unsupported_operation",
    "The method is not a plain function, for example a staticmethod, classmethod or callable object.",
)
_CLAMP = _Reason(
    "unsupported_operation",
    "The module rebinds min or max, so the random walk does not use the built-in functions.",
)
_EVENT_NAME = _Reason("unsupported_operation", "A draw event name cannot be encoded as UTF-8.")
_MIXED = _Reason(
    "mixed_classes", "The agents in the sweep belong to more than one class. Batching needs one agent class.",
)
_IDS = _Reason(
    "agent_table",
    "Agent IDs are not unique integers bound to this model, so agents cannot be matched to table rows.",
)
_ROWS = _Reason(
    "agent_table",
    "The agent list order differs from the agent table rows, for example after sorting or "
    "shuffling the list. Batching needs the same IDs in the same order.",
)
_STALE_POSITIONS = _Reason(
    "agent_table",
    "The agent table was changed outside AMBER's write API, so its cached row positions are out of date.",
)
_DEVICE_ROWS = _Reason(
    "agent_table", "The GPU run does not hold these agents' rows on the device with unchanged IDs.",
)
_WALK_BORROWED = _Reason(
    "column_data", "A field of the random walk is borrowed with agents.borrow() in this step.",
)
_WALK_NOT_ON_DEVICE = _Reason(
    "column_data",
    "A field of the random walk has agent writes that are not yet on the GPU, for example "
    "from a method that ran in the Python loop.",
)
_DYNAMIC_METHOD = _Reason(
    "custom_attribute_access",
    "The agent class provides the method through __getattr__. Batched methods are plain "
    "functions defined in the class.",
)
_BORROWED = _Reason(
    "column_data", "A batched field is borrowed with agents.borrow() in this step.",
)
_GIFT_LIST = _Reason(
    "partner_list",
    "The exchange draws from a model list that is not the agents of this sweep in sweep order. "
    "The Python loop runs the method.",
)
_GIFT_RNG = _Reason(
    "shared_random",
    "model.random is not the model's random.Random, so the exchange runs in the Python loop.",
)
_GIFT_GPU = _Reason(
    "column_data",
    "This exchange runs as a pass over the host column. A GPU run keeps it in the Python loop.",
)
_GIFT_JUMPS = {"POP_JUMP_IF_FALSE", "POP_JUMP_FORWARD_IF_FALSE"}
_GIFT_SKIP = _IGNORED_OPS | {"PRECALL", "PUSH_NULL"}
_GIFT_CALLS = {"CALL", "CALL_FUNCTION", "CALL_METHOD"}
_GIFT_ATTRS = {"LOAD_ATTR", "LOAD_METHOD"}
_AUG_COPY = {("COPY", 1), ("DUP_TOP", None)}
_AUG_SWAP = {("SWAP", 2), ("ROT_TWO", None)}


def _not_memory(field):
    return _Reason(
        "unsupported_operation",
        f"{field} is not an ambr.Memory of the model, so {field}.push() runs in the Python loop.",
    )


def _memory_values(field, error):
    return _Reason(
        "column_data",
        f"A value pushed into the memory {field} cannot be stored there ({error}). The Python "
        "loop raises the error at the agent that pushes it.",
    )


def _field_on_class(field):
    return _Reason(
        "custom_attribute_access",
        f"The agent class defines {field} itself, for example as a class attribute or "
        "property. Batched fields are set only on agents, for example in setup().",
    )


def _not_int64(field):
    return _Reason("column_data", f"The field {field} is not a non-null Int64 column in this step.")


def _not_float64(field):
    return _Reason(
        "column_data", f"The field {field} is not a non-null Float64 column, which the random walk needs.",
    )


def _pending_not_float(field):
    return _Reason(
        "column_data",
        f"The field {field} has a pending write in this step that is not a float, which the "
        "random walk needs.",
    )


def _not_condition_column(field):
    return _Reason(
        "column_data", f"The if test reads {field}, which is not a non-null Int64 or Boolean column in this step.",
    )


def _negative_modulo(field):
    return _Reason(
        "column_data",
        f"The if test takes {field} modulo a constant, and {field} has negative values in this step.",
    )


def _overflow(field):
    return _Reason(
        "integer_overflow",
        f"Updating {field} would leave the Int64 range for some agents. The Python loop keeps "
        "exact Python integers.",
    )


def _method_reason(code):
    from ._auto_batch_reasons import explain_method

    return explain_method(code)


def _wrapped(function):
    """The innermost function behind ``functools.wraps`` wrappers, or ``None``."""
    inner = None
    seen = {id(function)}
    while type(function) is FunctionType:
        function = function.__dict__.get("__wrapped__")
        if type(function) is not FunctionType or id(function) in seen:
            break
        seen.add(id(function))
        inner = function
    return inner


@lru_cache(maxsize=256)
def _decorated(wrapper):
    """Name the decorator whose wrapper replaced a method.

    ``functools.wraps`` copies the method's ``__qualname__`` onto the wrapper,
    so the name comes from the wrapper's code (Python 3.11+) or from the
    decorator line above the method (Python 3.10).
    """
    inner = _wrapped(wrapper)
    line = inner.__code__.co_firstlineno if inner is not None else None
    qualname = getattr(wrapper.__code__, "co_qualname", None)
    if qualname is not None:
        decorator = qualname.split(".<locals>.")[0]
    else:
        import linecache

        text = linecache.getline(inner.__code__.co_filename, line).strip() if line else ""
        decorator = text[1:].split("(")[0].strip() if text.startswith("@") else ""
    return _Reason(
        "unsupported_operation",
        f"The decorator {decorator or wrapper.__code__.co_name} wraps the method, so each call "
        "runs through its wrapper. Batched methods are plain functions without decorators.",
        line,
    )


def _source_function(method):
    """The function whose source defines a class attribute, without calling user code."""
    if isinstance(method, (staticmethod, classmethod)):
        method = method.__func__
    elif isinstance(method, property):
        method = method.fget
    elif isinstance(method, partialmethod):
        method = method.func
    if type(method) is not FunctionType:
        return None
    return _wrapped(method) or method


def _float_column(frame, pending, ids, field):
    """A Float64 column as each agent would read it, including pending writes.

    Return the values, or ``None`` and the reason they cannot be batched.
    """
    if field not in frame.columns:
        return None, _not_float64(field)
    column = frame[field]
    if column.dtype != pl.Float64 or column.null_count():
        return None, _not_float64(field)
    buffered = pending.get(field)
    if not buffered:
        return column.to_numpy(), None
    if isinstance(buffered, _ColumnWrites):
        whole = buffered.whole_column(frame)
        if whole is not None and whole.dtype == pl.Float64 and not whole.null_count():
            return whole.to_numpy(), None
    values = column.to_numpy().copy()
    positions = {aid: position for position, aid in enumerate(ids)}
    for aid, value in buffered.items():
        position = positions.get(aid)
        if position is None or type(value) is not float:
            return None, _pending_not_float(field)
        values[position] = value
    return values, None


class _Condition(NamedTuple):
    field: str
    comparison: Optional[str]
    value: Optional[int]
    modulus: Optional[int]
    negate: bool


class _DrawCondition(NamedTuple):
    event: str
    draw_index: int
    comparison: str
    threshold: float
    negate: bool


class _BatchPlan(NamedTuple):
    condition: Optional[_Condition | _DrawCondition]
    adjustments: tuple[tuple[str, int], ...]


class _ClippedDrawUpdate(NamedTuple):
    field: str
    event: str
    draw_index: int
    lower: float
    upper: float
    scale: float
    offset: float


def _call_shape(code, instructions):
    shape = []
    for op in instructions:
        name, value = op.opname, op.argval
        if name in _IGNORED_OPS:
            continue
        if name in _RECEIVER_LOADS and value == code.co_varnames[0]:
            shape.append(("receiver", None))
        elif name == "KW_NAMES":
            shape.append(("keyword", code.co_consts[op.arg]))
        elif name in _CONSTANT_LOADS:
            shape.append(("constant", value))
        else:
            shape.append((name, value))
    return shape


def _draw_example(agent):
    if agent.draw("event") < 0.5:
        agent.x += 1


def _indexed_draw_example(agent):
    if agent.draw("event", index=1) < 0.5:
        agent.x += 1


_DRAW_SHAPES = tuple(
    _call_shape(fn.__code__, takewhile(
        lambda op: not op.opname.startswith("POP_JUMP"), dis.get_instructions(fn)
    ))
    for fn in (_draw_example, _indexed_draw_example)
)


def _clipped_draw_example(agent):
    agent.coord = max(-7.25, min(131.75, agent.coord + (agent.draw("event") * 2.75 - 1.25)))


def _indexed_clipped_draw_example(agent):
    agent.coord = max(-7.25, min(131.75, agent.coord + (agent.draw("event", index=7) * 2.75 - 1.25)))


_CLIPPED_DRAW_SHAPES = []
for _example in (_clipped_draw_example, _indexed_clipped_draw_example):
    _ops = list(dis.get_instructions(_example))
    _store = next(i for i, op in enumerate(_ops) if op.opname == "STORE_ATTR")
    _CLIPPED_DRAW_SHAPES.append(_call_shape(_example.__code__, _ops[:_store + 1]))


def _clipped_draw_update(code, instructions):
    shape = _call_shape(code, instructions)
    for template in _CLIPPED_DRAW_SHAPES:
        if len(shape) != len(template):
            continue
        constants = {7: 0}
        field = instructions[-1].argval
        for (name, value), (expected_name, expected_value) in zip(shape, template):
            if name != expected_name:
                break
            if name == "constant":
                if type(value) is not type(expected_value):
                    break
                constants[expected_value] = value
            elif expected_value == "coord":
                if value != field:
                    break
            elif value != expected_value:
                break
        else:
            lower, upper, scale, offset = (constants[key] for key in (-7.25, 131.75, 2.75, 1.25))
            if (field.startswith("_") or field in _AGENT_PROTECTED_ATTRS
                    or not constants["event"] or not 0 <= constants[7] <= _MAX_I64
                    or not all(map(isfinite, (lower, upper, scale, offset)))
                    or lower > upper or scale < 0 or offset < 0):
                return None
            return _ClippedDrawUpdate(field, constants["event"], constants[7], lower, upper, scale, offset)
    return None


class _MemoryPush(NamedTuple):
    memory: str
    field: Optional[str]
    constant: object


def _push_field_example(agent):
    agent.memory.push(agent.field)


def _push_constant_example(agent):
    agent.memory.push(7)


_PUSH_SHAPES = []
for _example in (_push_field_example, _push_constant_example):
    _ops = [op for op in dis.get_instructions(_example) if op.opname not in _IGNORED_OPS]
    _pop = next(i for i, op in enumerate(_ops) if op.opname == "POP_TOP")
    _PUSH_SHAPES.append(_call_shape(_example.__code__, _ops[:_pop + 1]))


def _memory_push(code, instructions):
    """The push of one ``self.<memory>.push(self.<field> or constant)`` statement, or None."""
    shape = _call_shape(code, instructions)
    for template in _PUSH_SHAPES:
        if len(shape) != len(template):
            continue
        memory = field = None
        constant: object = None
        for (name, value), (want_name, want_value) in zip(shape, template):
            if name != want_name:
                break
            if want_value == "memory":
                memory = value
            elif want_value == "field":
                field = value
            elif name == "constant":
                if type(value) not in (bool, int, float):
                    break
                constant = value
            elif value != want_value:
                break
        else:
            if type(memory) is not str or memory.startswith("_") or memory in _AGENT_PROTECTED_ATTRS:
                return None
            if field is not None and (
                type(field) is not str or field.startswith("_") or field in ("model", "p")
            ):
                return None
            return _MemoryPush(memory, field, constant)
    return None


@lru_cache(maxsize=256)
def _memory_push_plan(code: CodeType) -> tuple[_MemoryPush, ...]:
    """Recognize a method whose body only pushes own fields or constants into memories."""
    unsupported = CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR
    if (code.co_argcount != 1 or code.co_kwonlyargcount or code.co_flags & unsupported
            or getattr(code, "co_exceptiontable", b"")):
        return ()
    instructions = list(islice((op for op in dis.get_instructions(code) if op.opname not in _IGNORED_OPS), 61))
    end = _return_size(instructions)
    if not end or len(instructions) > 60:
        return ()
    pushes = []
    start = 0
    body = instructions[:-end]
    for index, instruction in enumerate(body):
        if instruction.opname != "POP_TOP":
            continue
        push = _memory_push(code, body[start:index + 1])
        if push is None:
            return ()
        pushes.append(push)
        start = index + 1
    return tuple(pushes) if pushes and start == len(body) and len(pushes) <= 4 else ()


def _apply_push_plan(model, plan, state, size):
    """Push into the memories for every agent; return ``None``, or the reason it did not run."""
    declared = state.get("_memories") or {}
    for push in plan:
        if push.memory not in declared:
            return _not_memory(push.memory)
        if push.field is not None and push.field in declared:
            return _memory_values(push.memory, f"{push.field} is a memory, not one value per agent")
    execution = state["_execution"]
    device = execution.config.device == "gpu"
    xp = execution.xp if device else np
    if device and (not execution.tracked_agents or "id" in execution.dirty_columns):
        return _DEVICE_ROWS
    staged = []
    # Read and check every value first: the loop would raise at the first
    # value that cannot be stored, before later agents push anything.
    for push in plan:
        memory = declared[push.memory]
        source = push.field if push.field is not None else push.constant
        try:
            staged.append((memory, memory._incoming(source, size, xp, device)))
        except (TypeError, ValueError, KeyError) as error:
            return _memory_values(push.memory, error)
    for memory, values in staged:
        memory.push(values)
    return None


@lru_cache(maxsize=256)
def _clipped_draw_plan(code: CodeType) -> tuple[_ClippedDrawUpdate, ...]:
    unsupported = CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR
    if (code.co_argcount != 1 or code.co_kwonlyargcount or code.co_flags & unsupported
            or getattr(code, "co_exceptiontable", b"")):
        return ()
    instructions = list(islice((op for op in dis.get_instructions(code) if op.opname not in _IGNORED_OPS), 161))
    end = _return_size(instructions)
    if not end or len(instructions) > 160:
        return ()
    updates = {}
    start = 0
    body = instructions[:-end]
    for index, instruction in enumerate(body):
        if instruction.opname != "STORE_ATTR":
            continue
        update = _clipped_draw_update(code, body[start:index + 1])
        if update is None or update.field in updates:
            return ()
        updates[update.field] = update
        start = index + 1
    return tuple(updates.values()) if start == len(body) else ()


def _draw_condition(code, instructions, negate):
    actual = _call_shape(code, instructions)
    for template in _DRAW_SHAPES:
        if len(actual) != len(template):
            continue
        index = 0
        for (name, value), (want_name, want_value) in zip(actual, template):
            if name != want_name:
                break
            if name == "constant" and want_value == "event":
                if type(value) is not str or not value:
                    break
                event = value
            elif name == "constant" and type(want_value) is int:
                if type(value) is not int or not 0 <= value <= _MAX_I64:
                    break
                index = value
            elif name == "constant" and type(want_value) is float:
                if type(value) not in (int, float) or not 0 <= value <= 1:
                    break
                threshold = value
            elif name == "COMPARE_OP":
                if value not in _COMPARISONS:
                    break
                comparison = value
            elif value != want_value:
                break
        else:
            return _DrawCondition(event, index, comparison, threshold, negate)
    return None


def _return_size(instructions) -> int:
    tail = [(op.opname, op.argval) for op in instructions[-2:]]
    if tail[-1:] == [("RETURN_CONST", None)]:
        return 1
    if tail == [("LOAD_CONST", None), ("RETURN_VALUE", None)]:
        return 2
    return 0


def _condition_from_instructions(instructions, receiver, negate):
    if (
        len(instructions) < 2 or instructions[0].opname not in _RECEIVER_LOADS
        or instructions[0].argval != receiver or instructions[1].opname != "LOAD_ATTR"
    ):
        return None
    field = instructions[1].argval
    if field.startswith("_") or (field in _AGENT_PROTECTED_ATTRS and field != "id"):
        return None
    tail = instructions[2:]
    if not tail or (len(tail) == 1 and tail[0].opname == "TO_BOOL"):
        return _Condition(field, None, None, None, negate)
    divisor = None
    if len(tail) == 4:
        constant, modulo, *tail = tail
        if (
            constant.opname not in _CONSTANT_LOADS or type(constant.argval) is not int
            or not 0 < constant.argval <= _MAX_I64
            or (modulo.opname != "BINARY_MODULO" and not (
                modulo.opname == "BINARY_OP" and modulo.argrepr == "%"
            ))
        ):
            return None
        divisor = constant.argval
    if len(tail) != 2:
        return None
    constant, comparison = tail
    if (
        constant.opname not in _CONSTANT_LOADS or type(constant.argval) is not int
        or not _MIN_I64 <= constant.argval <= _MAX_I64
        or comparison.opname != "COMPARE_OP" or comparison.argval not in _COMPARISONS
    ):
        return None
    return _Condition(field, comparison.argval, constant.argval, divisor, negate)


@lru_cache(maxsize=256)
def _agent_plan(code: CodeType) -> Optional[_BatchPlan]:
    """Recognize constant own-field updates behind at most one supported condition."""
    unsupported = CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR
    if (
        code.co_argcount != 1 or code.co_kwonlyargcount or code.co_flags & unsupported
        or getattr(code, "co_exceptiontable", b"")
    ):
        return None
    instructions = list(islice((op for op in dis.get_instructions(code) if op.opname not in _IGNORED_OPS), 41))
    end = _return_size(instructions)
    if not end or len(instructions) > 40:
        return None
    body = instructions[:-end]
    receiver = code.co_varnames[0]
    condition = None
    true_jumps = {"POP_JUMP_IF_TRUE", "POP_JUMP_FORWARD_IF_TRUE"}
    false_jumps = {"POP_JUMP_IF_FALSE", "POP_JUMP_FORWARD_IF_FALSE"}
    for index, op in enumerate(body):
        if op.opname in true_jumps or op.opname in false_jumps:
            if op.argval != instructions[-end].offset:
                return None
            negate = op.opname in true_jumps
            condition = _condition_from_instructions(body[:index], receiver, negate)
            if condition is None:
                condition = _draw_condition(code, body[:index], negate)
            if condition is None:
                return None
            body = body[index + 1:]
            early_end = _return_size(body)
            if early_end:
                body = body[:-early_end]
            break
    adjustments = {}
    while body:
        if len(body) < 6 or body[0].opname not in _RECEIVER_LOADS or body[0].argval != receiver:
            return None
        augmented = (body[1].opname, body[1].arg) in {("COPY", 1), ("DUP_TOP", None)}
        if augmented:
            if len(body) < 7:
                return None
            _, _, read, constant, operation, receiver_op, write = body[:7]
            receiver_matches = (receiver_op.opname, receiver_op.arg) in {
                ("SWAP", 2), ("ROT_TWO", None),
            }
            add = operation.opname == "INPLACE_ADD" or (
                operation.opname == "BINARY_OP" and operation.argrepr == "+="
            )
            subtract = operation.opname == "INPLACE_SUBTRACT" or (
                operation.opname == "BINARY_OP" and operation.argrepr == "-="
            )
            body = body[7:]
        else:
            _, read, constant, operation, receiver_op, write = body[:6]
            receiver_matches = receiver_op.opname in _RECEIVER_LOADS and receiver_op.argval == receiver
            add = operation.opname == "BINARY_ADD" or (
                operation.opname == "BINARY_OP" and operation.argrepr == "+"
            )
            subtract = operation.opname == "BINARY_SUBTRACT" or (
                operation.opname == "BINARY_OP" and operation.argrepr == "-"
            )
            body = body[6:]
        if not (add or subtract) or not receiver_matches:
            return None
        field = read.argval
        if (
            read.opname != "LOAD_ATTR" or write.opname != "STORE_ATTR"
            or write.argval != field or constant.opname not in _CONSTANT_LOADS
            or type(constant.argval) is not int
            or field.startswith("_") or field in _AGENT_PROTECTED_ATTRS or field in adjustments
        ):
            return None
        delta = constant.argval if add else -constant.argval
        if not (_MIN_I64 <= constant.argval <= _MAX_I64 and _MIN_I64 <= delta <= _MAX_I64):
            return None
        adjustments[field] = delta
        if len(adjustments) > 4:
            return None
    return _BatchPlan(condition, tuple(adjustments.items())) if adjustments else None


def _read_column(frame, pending, ids, field, *, allow_boolean=False):
    """Read the column as each agent would see it, including pending writes."""
    if field == "id":
        if any(not _MIN_I64 <= aid <= _MAX_I64 for aid in ids):
            return None
        return pl.Series(field, ids, dtype=pl.Int64)
    buffered = pending.get(field)
    if isinstance(buffered, _ColumnWrites):
        # A batch wrote every agent's value; read them in row order at once.
        column = buffered.whole_column(frame)
        if column is not None and column.dtype == pl.Int64 and not column.null_count():
            return column
    if buffered and len(buffered) == len(ids):
        values = [buffered.get(aid) for aid in ids]
        if allow_boolean and all(type(value) is bool for value in values):
            return pl.Series(field, values, dtype=pl.Boolean)
        if all(type(value) is int and _MIN_I64 <= value <= _MAX_I64 for value in values):
            return pl.Series(field, values, dtype=pl.Int64)
        return None
    if field not in frame.columns:
        return None
    col = frame[field]
    if col.null_count() or (col.dtype != pl.Int64 and not (allow_boolean and col.dtype == pl.Boolean)):
        return None
    if not buffered:
        return col
    positions = {aid: index for index, aid in enumerate(ids)}
    values = col.to_list()
    for aid, value in buffered.items():
        if aid not in positions:
            return None
        if col.dtype == pl.Boolean:
            if type(value) is not bool:
                return None
        elif type(value) is not int or not _MIN_I64 <= value <= _MAX_I64:
            return None
        values[positions[aid]] = value
    return pl.Series(field, values, dtype=col.dtype)


def _condition_mask(condition: _Condition, frame, pending, ids):
    return _checked_condition_mask(condition, frame, pending, ids)[0]


def _checked_condition_mask(condition: _Condition, frame, pending, ids):
    """Return the selection mask, or ``None`` and the reason it is unavailable."""
    col = _read_column(frame, pending, ids, condition.field, allow_boolean=condition.comparison is None)
    if col is None:
        return None, _not_condition_column(condition.field)
    if condition.modulus is not None:
        if col.min() < 0:
            return None, _negative_modulo(condition.field)
        col = col % condition.modulus
    if condition.comparison is not None:
        selected = _COMPARISONS[condition.comparison](col, condition.value)
    else:
        selected = col if col.dtype == pl.Boolean else col != 0
    return (~selected if condition.negate else selected), None


def _draw_context(model_type, cls, state, frame, bindings, agents=None):
    if (class_attribute(cls, "draw", None) is not _AGENT_DRAW
            or any(getattr_static(cls, name, _MISSING) is not _MISSING for name in ("id", "model"))
            or _agents_hold(agents, bindings, "draw")
            or "draw" in frame.columns
            or "draw" in state["_pending_writes"]
            or "draw" in state["_execution"].device_columns
            or any(getattr_static(model_type, name, _MISSING) is not _MISSING
                   for name in ("t", "_keyed_seed", "_contract"))):
        return None, "Certification requires the built-in keyed draw method and model bindings."
    seed, step = state["_keyed_seed"], state["t"]
    if type(seed) is not int or type(step) is not int:
        return None, "Certification requires an integer seed and step for keyed draws."
    return (seed, step), None


def _draw_mask(condition, values):
    compare = _COMPARISONS[condition.comparison]
    return [compare(value, condition.threshold) != condition.negate for value in values]


def _apply_device_plan(model, execution, plan, fields, frame, pending, ids, draw_mask):
    """Keep values and selection masks on the device until a host read.

    Return ``None`` after the batch, or the reason the batch did not run.
    """
    if not execution.tracked_agents or "id" in execution.dirty_columns:
        return _DEVICE_ROWS
    if fields & execution.borrowed_columns:
        return _BORROWED

    touched = fields & pending.keys()
    condition = plan.condition if isinstance(plan.condition, _Condition) else None
    xp = execution.xp
    arrays = execution.device_columns
    candidates = arrays.copy() if touched else arrays
    for field in touched:
        allow_boolean = condition is not None and field == condition.field and condition.comparison is None
        host = _read_column(frame, pending, ids, field, allow_boolean=allow_boolean)
        if host is None:
            return _not_condition_column(field) if allow_boolean else _not_int64(field)
        dtype = np.bool_ if host.dtype == pl.Boolean else np.int64
        if field in execution.dirty_columns:
            current = arrays[field].astype(dtype, copy=True)
            buffered = pending[field]
            row_positions = {aid: pos for pos, aid in enumerate(ids)}
            indices = [row_positions[aid] for aid in buffered]
            current[xp.asarray(indices, dtype=xp.int64)] = xp.asarray(list(buffered.values()), dtype=dtype)
            candidates[field] = current
        else:
            candidates[field] = xp.asarray(host.to_numpy().astype(dtype, copy=False))

    mask = xp.asarray(draw_mask, dtype=xp.bool_) if draw_mask is not None else None
    invalid = None
    negative = None
    if condition is not None:
        column = candidates.get(condition.field)
        if column is None:
            return _not_condition_column(condition.field)
        if condition.comparison is None:
            if column.dtype not in (np.int64, np.bool_):
                return _not_condition_column(condition.field)
            mask = column != 0
        else:
            if column.dtype != np.int64:
                return _not_condition_column(condition.field)
            if condition.modulus is not None:
                invalid = negative = column < 0
                column = column % condition.modulus
            mask = _COMPARISONS[condition.comparison](column, condition.value)
        if condition.negate:
            mask = ~mask

    overflow_fields = []
    for field, delta in plan.adjustments:
        column = candidates.get(field)
        if column is None or column.dtype != np.int64:
            return _not_int64(field)
        if not delta:
            continue
        overflows = column > _MAX_I64 - delta if delta > 0 else column < _MIN_I64 - delta
        if mask is not None:
            overflows &= mask
        overflow_fields.append((field, overflows))
        invalid = overflows if invalid is None else invalid | overflows
    if invalid is not None and xp.any(invalid).item():
        # The batch is rejected; find the first cause only on this path.
        if negative is not None and xp.any(negative).item():
            return _negative_modulo(condition.field)
        return next((_overflow(field) for field, overflows in overflow_fields
                     if xp.any(overflows).item()), _overflow(plan.adjustments[0][0]))

    if touched:
        model._flush_pending_writes(columns=touched)
    for field, delta in plan.adjustments:
        column = arrays[field]
        updated = column + delta
        column[:] = updated if mask is None else xp.where(mask, updated, column)
        if field not in execution.agent_writes:
            execution.agent_writes[field] = mask
        elif (previous := execution.agent_writes[field]) is not None:
            execution.agent_writes[field] = None if mask is None else previous | mask
        execution.dirty_columns.add(field)
    return None


def _tracked_sweep_method(agents, method_name):
    """Locate a plain method on the tracked root without invoking descriptors."""
    return _checked_sweep_method(agents, method_name)[0]


def _checked_sweep_method(agents, method_name):
    """Return ``(state, cls, method)``, or ``None`` and the reason there is none."""
    from .sequences import AgentList

    if type(agents) is not AgentList or not agents._agent_objects:
        return None, _SEQUENCE
    objects = agents._agent_objects
    model = agents.model
    model_type = type(model)
    if (
        not isinstance(model, Model) or type(model_type) is not type
        or model_type.__getattribute__ is not _MODEL_GET
    ):
        return None, _MODEL_ACCESS
    state = vars(model)
    if state.get("agents") is not agents:
        return None, _OTHER_LIST
    if (
        getattr_static(model_type, "_queue_write", None) is not _QUEUE_WRITE
        or "_queue_write" in state or type(state.get("population")) is not Population
    ):
        return None, _MODEL_STATE
    if len(agents._agents_by_id) != len(objects):
        return None, _IDS
    cls = type(objects[0])
    if type(cls) is not type:
        return None, _AGENT_METACLASS
    if cls.__getattribute__ is not _AGENT_GET or cls.__setattr__ is not _AGENT_SET:
        return None, _AGENT_ACCESS
    method = class_attribute(cls, method_name, None)
    if type(method) is not FunctionType:
        if method is None and getattr_static(cls, "__getattr__", None) is not Agent.__getattr__:
            return None, _DYNAMIC_METHOD
        return None, _NOT_FUNCTION
    return (state, cls, method), None


def _tracked_sweep_rows(agents, method_name, state, cls):
    """Check that the scheduling roster and the committed row index agree."""
    return _checked_sweep_rows(agents, method_name, state, cls)[0]


class _SweepChecks:
    """The per-agent checks a sweep passed, kept while nothing they read changes.

    They read the roster (its ``changes`` count), the agent instances (the
    count from :func:`ambr.agent.instance_changes`), and the model's id
    positions (``_id_version`` and the two position caches, which are
    replaced, never edited). ``names`` holds attribute names that no agent
    has on its instance; ``fields`` holds sets of fields that hold no
    callable. Both stay true until the instance count changes, because only
    counted changes add instance attributes or store callables.
    """

    __slots__ = ("roster", "model", "cls", "positions", "stamp", "ids", "id_series",
                 "bindings", "names", "fields")

    def __init__(self, roster, model, cls, state, stamp, ids, id_series, bindings):
        self.roster = roster
        self.model = model
        self.cls = cls
        self.positions = state.get("_id_pos_cache")
        self.stamp = stamp
        self.ids = ids
        self.id_series = id_series
        self.bindings = bindings
        self.names = set()
        self.fields = set()


def _sweep_stamp(roster, state):
    changes = getattr(roster, "changes", None)
    if changes is None:
        return None
    return changes, instance_changes(), state["_id_version"], state.get("_ids_arange_cache")


def _current_checks(agents, state, cls):
    """The kept checks of ``agents``, or None when something they read changed."""
    checks = agents.__dict__.get("_sweep_checks")
    if checks is None:
        return None
    roster = agents._agent_objects
    if (checks.roster is not roster or checks.model is not agents.model or checks.cls is not cls
            or checks.positions is not state.get("_id_pos_cache")
            or checks.stamp != _sweep_stamp(roster, state)):
        return None
    return checks


def _kept_checks(agents, bindings):
    """The kept checks that produced ``bindings`` in this sweep, if any."""
    checks = agents.__dict__.get("_sweep_checks") if agents is not None else None
    return checks if checks is not None and checks.bindings is bindings else None


def _agents_hold(agents, bindings, name):
    """True when an agent of the sweep has an instance attribute ``name``."""
    checks = _kept_checks(agents, bindings)
    if checks is not None and name in checks.names:
        return False
    if any(name in attrs for attrs in bindings):
        return True
    if checks is not None:
        checks.names.add(name)
    return False


def _fields_hold_callables(agents, bindings, fields):
    """True when an agent stores a callable under one of ``fields``."""
    checks = _kept_checks(agents, bindings)
    key = frozenset(fields)
    if checks is not None and key in checks.fields:
        return False
    if any(callable(attrs.get(field)) for field in fields for attrs in bindings):
        return True
    if checks is not None:
        checks.fields.add(key)
    return False


def _checked_sweep_rows(agents, method_name, state, cls):
    """Return ``(frame, ids, bindings)``, or ``None`` and the reason they disagree.

    The per-agent checks run in Python, so a sweep that passed them keeps
    them (see :class:`_SweepChecks`); later calls compare only the table's
    id column and look for an instance attribute named like the method.
    """
    model = agents.model
    checks = _current_checks(agents, state, cls)
    if checks is not None:
        if _agents_hold(agents, checks.bindings, method_name):
            return None, _INSTANCE_METHOD
        frame = state["population"].data
        if type(frame) is not pl.DataFrame:
            return None, _ROWS
        if not frame.is_empty() and ("id" not in frame.columns or not frame["id"].equals(checks.id_series)):
            return None, _ROWS
        return (frame, checks.ids, checks.bindings), None
    object.__setattr__(agents, "_sweep_checks", None)
    stamp = _sweep_stamp(agents._agent_objects, state)
    bindings = []
    ids = []
    for agent in agents._agent_objects:
        if type(agent) is not cls:
            return None, _MIXED
        attrs = instance_dict(agent)
        if type(attrs) is not dict:
            return None, _AGENT_ACCESS
        aid = attrs.get("id")
        if type(aid) is not int or attrs.get("model") is not model:
            return None, _IDS
        if method_name in attrs:
            return None, _INSTANCE_METHOD
        if agents._agents_by_id.get(aid) is not agent:
            return None, _IDS
        bindings.append(attrs)
        ids.append(aid)
    if len(set(ids)) != len(ids):
        return None, _IDS

    frame = state["population"].data
    if type(frame) is not pl.DataFrame:
        return None, _ROWS
    if not frame.is_empty() and ("id" not in frame.columns or frame["id"].to_list() != ids):
        return None, _ROWS

    # A frame edited outside the normal write API can leave an old ID cache.
    # Keep the scalar behavior in that case.
    version = state["_id_version"]
    if state.get("_ids_arange_cache") == (version, True) and ids != list(range(len(ids))):
        return None, _STALE_POSITIONS
    positions = state.get("_id_pos_cache")
    if positions is not None and positions[0] == version:
        if any(positions[1].get(aid) != pos for pos, aid in enumerate(ids)):
            return None, _STALE_POSITIONS
    if stamp is not None and stamp == _sweep_stamp(agents._agent_objects, state):
        try:
            id_series = pl.Series("id", ids, dtype=pl.Int64)
        except (OverflowError, TypeError, ValueError, pl.exceptions.PolarsError):
            id_series = None
        if id_series is not None:
            checks = _SweepChecks(agents._agent_objects, model, cls, state, stamp, ids, id_series, bindings)
            checks.names.add(method_name)
            object.__setattr__(agents, "_sweep_checks", checks)
    return (frame, ids, bindings), None


def _interpreter_instrumented():
    """A tracer or profiler can execute Python between agent operations."""
    monitoring = getattr(sys, "monitoring", None)
    return (gettrace() is not None or getprofile() is not None
            or (monitoring is not None and any(monitoring.get_tool(i) for i in range(6))))


def _plan_fields(plan):
    fields = {field for field, _ in plan.adjustments}
    if isinstance(plan.condition, _Condition):
        fields.add(plan.condition.field)
    return fields


def _queue_batch_updates(pending, ids, bindings, updates):
    # Preserve the scalar write boundary and Python instance bindings.
    settle_bindings()
    for field, values in updates:
        writes = pending.setdefault(field, {})
        writes.update(zip(ids, values))
    _bind_batch_values(bindings, updates)


def _queue_batch_columns(pending, frame, ids, bindings, columns):
    """Queue a batch that wrote every agent's value of each column.

    The writes stay pending until the next flush, as the scalar calls leave
    them, but as :class:`ambr.model._ColumnWrites` that keep the Series, so
    the flush and the next batch read each column at once; their per-agent
    entries are made only if code reads them one by one. Any earlier pending
    write of those fields belongs to an agent of the sweep (the read checked
    that), so the new values replace all of them. The instances receive the
    values when code first reads or changes an instance dict
    (:func:`ambr.base.settle_bindings`). Without table rows to follow
    (``frame`` is empty), the writes are queued one per agent.
    """
    if frame.is_empty():
        _queue_batch_updates(pending, ids, bindings, [(column.name, column.to_list()) for column in columns])
        return
    frame_ids = frame["id"]
    for column in columns:
        pending[column.name] = _ColumnWrites.deferred(ids, column, frame_ids)
        defer_bindings(bindings, column.name, column)


def _bind_batch_values(bindings, updates):
    """Give each updated agent its new value on the instance, as a scalar write does."""
    for field, values in updates:
        for attrs, value in zip(bindings, values):
            attrs[field] = value


def _apply_clipped_draw_plan(agents, method, plan, cls, state, frame, ids, bindings):
    """Apply a bounded keyed walk; return ``None``, or the reason it did not run."""
    if any(method.__globals__.get(name, method.__builtins__.get(name)) is not builtin
           for name, builtin in _CLAMP_BUILTINS.items()):
        return _CLAMP
    context, _ = _draw_context(type(agents.model), cls, state, frame, bindings, agents)
    if context is None:
        return _KEYED_DRAWS
    seed, step = context
    execution = state["_execution"]
    pending = state["_pending_writes"]
    device = execution.config.device == "gpu"
    fields = {update.field for update in plan}
    if fields & execution.borrowed_columns:
        return _WALK_BORROWED
    # On CPU, read pending writes as each agent would, like the integer rules do;
    # the walk's own writes from the previous step are pending until a host read.
    if device and fields & pending.keys():
        return _WALK_NOT_ON_DEVICE
    if device and (not execution.tracked_agents or "id" in execution.dirty_columns):
        return _DEVICE_ROWS
    columns = {}
    for field in fields:
        if device:
            if field not in frame.columns or frame[field].dtype != pl.Float64 or frame[field].null_count():
                return _not_float64(field)
            array = execution.device_columns.get(field)
        else:
            array, reason = _float_column(frame, pending, ids, field)
            if reason is not None:
                return reason
        if array is None or array.dtype != np.float64:
            return _not_float64(field)
        columns[field] = array

    xp = execution.xp
    updates = []
    try:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            for update in plan:
                draws = np.fromiter(
                    (keyed_uniform(seed, step, aid, update.event, update.draw_index) for aid in ids),
                    dtype=np.float64, count=len(ids),
                )
                moved = columns[update.field] + (xp.asarray(draws) * update.scale - update.offset)
                # Match Python min/max, including ties and unordered comparisons.
                bounded = xp.where(moved < update.upper, moved, update.upper)
                bounded = xp.where(update.lower < bounded, bounded, update.lower)
                updates.append((update.field, bounded))
    except UnicodeEncodeError:
        return _EVENT_NAME
    if device:
        for field, values in updates:
            columns[field][:] = values
            execution.agent_writes[field] = None
            execution.dirty_columns.add(field)
    else:
        _queue_batch_columns(pending, frame, ids, bindings, [
            pl.Series(field, values, dtype=pl.Float64) for field, values in updates
        ])
    return None


class _GiftPlan(NamedTuple):
    """A gift of a constant from an agent's own integer field to one partner.

    The partner is ``self.model.random.choice(self.model.<list>)``. The list
    has to be the sweep's agents in sweep order, so the index ``choice`` would
    return is the row of the field.
    """

    field: str
    threshold: int
    list_attr: str
    delta: int


def _comparison(op):
    if op.argval in _COMPARISONS:
        return op.argval
    text = op.argrepr
    if text.startswith("bool(") and text.endswith(")"):
        text = text[5:-1]
    return text if text in _COMPARISONS else None


def _gift_condition(ops, receiver):
    """``self.<field> > <int>``, or ``None``."""
    if len(ops) == 5 and ops[4].opname == "TO_BOOL":
        ops = ops[:4]
    if (
        len(ops) != 4 or ops[0].opname not in _RECEIVER_LOADS or ops[0].argval != receiver
        or ops[1].opname != "LOAD_ATTR" or ops[2].opname not in _CONSTANT_LOADS
        or type(ops[2].argval) is not int or ops[3].opname != "COMPARE_OP"
        or _comparison(ops[3]) != ">"
    ):
        return None
    field = ops[1].argval
    if type(field) is not str or field.startswith("_") or field in _AGENT_PROTECTED_ATTRS:
        return None
    return field, ops[2].argval


def _aug_field(ops, index, local, which):
    """One ``local.field += constant`` or ``-=``, or ``None``.

    Return the index after the statement, the field and the positive constant.
    """
    if index >= len(ops) or ops[index].opname not in _RECEIVER_LOADS or ops[index].argval != local:
        return None
    index += 1
    if index >= len(ops) or (ops[index].opname, ops[index].arg) not in _AUG_COPY:
        return None
    index += 1
    if index >= len(ops) or ops[index].opname != "LOAD_ATTR":
        return None
    field = ops[index].argval
    index += 1
    if index >= len(ops) or ops[index].opname not in _CONSTANT_LOADS or type(ops[index].argval) is not int:
        return None
    delta = ops[index].argval
    index += 1
    if index >= len(ops):
        return None
    op = ops[index]
    if which == "+=":
        matches = op.opname == "INPLACE_ADD" or (op.opname == "BINARY_OP" and op.argrepr == "+=")
    else:
        matches = op.opname == "INPLACE_SUBTRACT" or (op.opname == "BINARY_OP" and op.argrepr == "-=")
    if not matches:
        return None
    index += 1
    if index >= len(ops) or (ops[index].opname, ops[index].arg) not in _AUG_SWAP:
        return None
    index += 1
    if index >= len(ops) or ops[index].opname != "STORE_ATTR" or ops[index].argval != field:
        return None
    return index + 1, field, delta


def _gift_body(ops, receiver, field):
    """The choice and the two updates, or ``None``."""
    index = 0

    def take(names, arg=_MISSING):
        nonlocal index
        if index >= len(ops) or ops[index].opname not in names:
            return None
        if arg is not _MISSING and ops[index].argval != arg:
            return None
        op = ops[index]
        index += 1
        return op

    def chain(names):
        if take(_RECEIVER_LOADS, receiver) is None:
            return False
        return all(take(_GIFT_ATTRS, name) is not None for name in names)

    if not chain(("model", "random", "choice")) or not chain(("model",)):
        return None
    list_op = take(_GIFT_ATTRS)
    called = take(_GIFT_CALLS)
    stored = take({"STORE_FAST"})
    if (
        list_op is None or called is None or called.arg != 1 or stored is None
        or stored.argval == receiver or type(stored.argval) is not str
    ):
        return None
    list_attr = list_op.argval
    if (
        type(list_attr) is not str or not list_attr or list_attr.startswith("_")
        or list_attr in _AGENT_PROTECTED_ATTRS
    ):
        return None
    added = _aug_field(ops, index, stored.argval, "+=")
    if added is None:
        return None
    index, add_field, delta = added
    removed = _aug_field(ops, index, receiver, "-=")
    if removed is None:
        return None
    index, sub_field, sub_delta = removed
    if index != len(ops) or add_field != field or sub_field != field or sub_delta != delta:
        return None
    return list_attr, delta


@lru_cache(maxsize=256)
def _gift_plan(code: CodeType) -> Optional[_GiftPlan]:
    """Recognize a gift of a constant to one agent drawn with ``model.random.choice``."""
    unsupported = CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR
    if (
        code.co_argcount != 1 or code.co_kwonlyargcount or code.co_flags & unsupported
        or getattr(code, "co_exceptiontable", b"")
    ):
        return None
    instructions = [op for op in dis.get_instructions(code) if op.opname not in _GIFT_SKIP]
    end = _return_size(instructions)
    if not end or len(instructions) > 64:
        return None
    jump_at = next((i for i, op in enumerate(instructions) if op.opname in _GIFT_JUMPS), None)
    if jump_at is None or instructions[jump_at].argval != instructions[-end].offset:
        return None
    receiver = code.co_varnames[0]
    compared = _gift_condition(instructions[:jump_at], receiver)
    if compared is None:
        return None
    field, threshold = compared
    body = instructions[jump_at + 1:-end]
    body_end = _return_size(body)
    if not body_end:
        return None
    parsed = _gift_body(body[:-body_end], receiver, field)
    if parsed is None or not _MIN_I64 <= threshold <= _MAX_I64:
        return None
    list_attr, delta = parsed
    if not 0 < delta <= _MAX_I64:
        return None
    return _GiftPlan(field, threshold, list_attr, delta)


def _same_agents(partners, objects):
    """True when ``partners`` is the sweep's agent objects in sweep order."""
    if type(partners) is not list or len(partners) != len(objects):
        return False
    for partner, agent in zip(partners, objects):
        if partner is not agent:
            return False
    return True


def _give_in_order(values, randrange, threshold, delta):
    """Move ``delta`` from each value above ``threshold`` to ``randrange(len(values))``.

    ``random.Random.randrange(n)`` consumes the same draw as ``choice`` on a
    sequence of length ``n``.
    """
    count = len(values)
    for index in range(count):
        if values[index] > threshold:
            chosen = randrange(count)
            values[chosen] += delta
            values[index] -= delta


def _std_random(rng):
    """True when ``rng`` is a ``random.Random`` whose ``choice`` and ``randrange`` are its own.

    ``choice(seq)`` is ``seq[randrange(len(seq))]``. The pass calls ``randrange``
    and writes that index, so a replacement of either method stays in the loop.
    """
    if type(rng) is not random.Random:
        return False
    choice = getattr(rng, "choice", None)
    draw = getattr(rng, "randrange", None)
    return (
        getattr(choice, "__func__", None) is random.Random.choice
        and getattr(draw, "__func__", None) is random.Random.randrange
    )


def _apply_gift(agents, plan, state, frame, ids, bindings):
    """Apply a gift plan. Return ``None``, or the reason the Python loop runs.

    Every refusal happens before the first draw. A later miss could not be
    replayed: the stream and the column would already have moved.
    """
    execution = state["_execution"]
    if execution.config.device == "gpu":
        return _GIFT_GPU
    if plan.field in execution.borrowed_columns:
        return _BORROWED
    column = _read_column(frame, state["_pending_writes"], ids, plan.field)
    if column is None:
        return _not_int64(plan.field)
    if not _same_agents(state.get(plan.list_attr), agents._agent_objects):
        return _GIFT_LIST
    if getattr_static(type(agents.model), "random", _MISSING) is not Model.__dict__["random"]:
        return _GIFT_RNG
    rng = state.get("random")
    if not _std_random(rng):
        return _GIFT_RNG
    count = column.len()
    span = plan.delta * count
    low, high = column.min(), column.max()
    # Each agent gives at most once, so one cell can move by less than ``span``.
    # The bound is wide on purpose: it refuses before any draw.
    if low - span < _MIN_I64 or high + span > _MAX_I64:
        return _overflow(plan.field)
    values = column.to_list()
    _give_in_order(values, rng.randrange, plan.threshold, plan.delta)
    _queue_batch_columns(state["_pending_writes"], frame, ids, bindings, [
        pl.Series(plan.field, values, dtype=pl.Int64)
    ])
    return None


def try_batch(agents, method_name: str) -> int:
    """Apply an equivalent batch and return the number of calls replaced.

    When the sweep stays in the Python loop, record why in the model's
    ``results.info["auto_batch"]["fallbacks"]``.
    """
    end_active_sweep(getattr(agents, "model", None))
    model = getattr(agents, "__dict__", {}).get("model")
    if getattr(model, "__dict__", {}).get("_pending_removals"):
        # The rows of removed agents leave the table before it is compared
        # with the list (Agent.remove).
        model._flush_pending_writes()
    count, reason = _batch(agents, method_name)
    if reason is not None:
        note_unbatched(agents, method_name, reason)
    return count


def _batch(agents, method_name):
    """Return the number of calls replaced, or 0 and the reason for the Python loop."""
    from .sequences import AgentList, FilteredAgentList, _SubView

    if type(agents) is FilteredAgentList and agents._whole_list():
        # A view of every agent of its list, in the list's order, such as the
        # one ``add_agents`` returns for a model's first agents: the call is
        # the same as the call on the list.
        agents = agents._parent
    if type(agents) is not AgentList:
        if isinstance(agents, _SubView):
            return 0, _SELECTION
        return 0, _LIST_SUBCLASS if isinstance(agents, AgentList) else _SEQUENCE
    if len(agents._agent_objects) < _MIN_AGENTS:
        return 0, _TOO_FEW
    tracked, reason = _checked_sweep_method(agents, method_name)
    if tracked is None:
        return 0, reason
    state, cls, method = tracked
    execution = state.get("_execution")
    if not state.get("_auto_batch_enabled") or execution is None:
        return 0, None
    if (state["_contract"].mode != "off" or state["_contract"]._in_replay
            or state.get("_activation_override_order") is not None):
        return 0, _CONTRACT
    if _interpreter_instrumented():
        return 0, _DEBUGGER
    if any(getattr_static(cls, name, _MISSING) is not _MISSING for name in ("id", "model")):
        return 0, _IDENTITY
    plan = _agent_plan(method.__code__)
    clipped_plan = _clipped_draw_plan(method.__code__) if plan is None else ()
    push_plan = _memory_push_plan(method.__code__) if plan is None and not clipped_plan else ()
    rule = None
    gift = None
    if plan is None and not clipped_plan and not push_plan:
        rule = _rule_plan(method.__code__)
        if rule is None:
            gift = _gift_plan(method.__code__)
            if gift is None:
                if _wrapped(method) is not None:
                    return 0, _decorated(method)
                return 0, _method_reason(method.__code__)
    if plan is not None:
        fields = _plan_fields(plan)
    elif clipped_plan:
        fields = {update.field for update in clipped_plan}
    elif push_plan:
        fields = {push.memory for push in push_plan} | {
            push.field for push in push_plan if push.field is not None
        }
    elif rule is not None:
        fields = set(rule.fields)
    else:
        fields = {gift.field}
    reason = _claim_fields(agents, cls, fields)
    if reason is not None:
        return 0, reason
    rows, reason = _checked_sweep_rows(agents, method_name, state, cls)
    if rows is None:
        return 0, reason
    frame, ids, bindings = rows
    if _fields_hold_callables(agents, bindings, fields):
        return 0, _CALLABLE_FIELD
    if push_plan:
        reason = _apply_push_plan(agents.model, push_plan, state, len(ids))
    elif clipped_plan:
        reason = _apply_clipped_draw_plan(agents, method, clipped_plan, cls, state, frame, ids, bindings)
    elif plan is not None:
        reason = _apply_plan(agents, plan, cls, state, frame, ids, bindings, fields)
        if reason is not None and reason.kind == "column_data":
            # Fields of other types, such as Float64, can still batch as an own-field
            # rule over the same fields, which were claimed above.
            rule = _rule_plan(method.__code__)
            if rule is not None and rule.fields <= fields:
                reason = _apply_rule(agents, rule, method, state, frame, ids, bindings)
    elif rule is not None:
        reason = _apply_rule(agents, rule, method, state, frame, ids, bindings)
    else:
        reason = _apply_gift(agents, gift, state, frame, ids, bindings)
    if reason is not None:
        return 0, reason
    state["_auto_batches"] += 1
    state["_auto_batched_agent_calls"] += len(ids)
    return len(ids), None


def _rule_plan(code):
    """The own-field rule plan of a method, or ``None``."""
    from ._own_rules import RulePlan, rule_plan

    plan = rule_plan(code)
    return plan if type(plan) is RulePlan else None


def _apply_rule(agents, rule, method, state, frame, ids, bindings):
    from ._own_rules import apply_rule_plan

    return apply_rule_plan(agents.model, rule, method, state, frame, ids, bindings)


def _claim_fields(agents, cls, fields):
    """Read ``fields`` through the agent table; return the reason a field cannot be."""
    for field in fields:
        if class_attribute(cls, field, _MISSING) is not _MISSING:
            return _field_on_class(field)
    # The batch writes these fields on the instances: read them through the table.
    ensure_columns(cls, fields)
    execution = vars(agents.model)["_execution"]
    if execution.exposed_frame is not None:
        reconcile_host_frame(agents.model, execution)
    return None


def _apply_plan(agents, plan, cls, state, frame, ids, bindings, fields):
    """Apply an integer plan; return ``None``, or the reason it did not run."""
    execution = state["_execution"]
    pending = state["_pending_writes"]
    condition = plan.condition
    draw_mask = None
    if isinstance(condition, _DrawCondition):
        context, _ = _draw_context(type(agents.model), cls, state, frame, bindings, agents)
        if context is None:
            return _KEYED_DRAWS
        seed, step = context
        try:
            draw_mask = _draw_mask(condition, (
                keyed_uniform(seed, step, aid, condition.event, condition.draw_index) for aid in ids
            ))
        except UnicodeEncodeError:
            return _EVENT_NAME
    if execution.config.device == "gpu":
        return _apply_device_plan(agents.model, execution, plan, fields, frame, pending, ids, draw_mask)

    mask = None
    selected_ids = ids
    selected_bindings = bindings
    if draw_mask is not None:
        mask = pl.Series(draw_mask, dtype=pl.Boolean)
    elif condition is not None:
        mask, reason = _checked_condition_mask(condition, frame, pending, ids)
        if mask is None:
            return reason
    if mask is not None:
        selected_rows = mask.arg_true().to_list()
        selected_ids = [ids[pos] for pos in selected_rows]
        selected_bindings = [bindings[pos] for pos in selected_rows]

    columns = []
    if selected_ids:
        for field, delta in plan.adjustments:
            column = _read_column(frame, pending, ids, field)
            if column is None:
                return _not_int64(field)
            if mask is not None:
                column = column.filter(mask)
            low, high = column.min(), column.max()
            if low + delta < _MIN_I64 or high + delta > _MAX_I64:
                return _overflow(field)
            columns.append((column + delta).alias(field))

    if mask is None:
        _queue_batch_columns(pending, frame, ids, bindings, columns)
    else:
        # Only the selected agents are written, so the writes stay per agent.
        _queue_batch_updates(pending, selected_ids, selected_bindings,
                             [(column.name, column.to_list()) for column in columns])
    return None


def _sweep_head(agents):
    """The first agent of a sweep and the number of agents it calls."""
    from .sequences import AgentList, _SubView

    if isinstance(agents, AgentList):
        objects = agents._agent_objects
        return (objects[0] if objects else None), len(objects)
    if isinstance(agents, _SubView):
        ids = agents._ids_series()
        if not len(ids):
            return None, 0
        return agents._root()._agents_by_id.get(ids[0]), len(ids)
    if isinstance(agents, (list, tuple)):
        return (agents[0] if agents else None), len(agents)
    return None, 0


def note_unbatched(agents, method_name: str, reason: _Reason) -> None:
    """Record that a sweep ran ``method_name`` in the Python loop, and why.

    Recording is a side effect for ``results.info["auto_batch"]``: it reads
    only plain attributes and never raises into the run.
    """
    try:
        agent, calls = _sweep_head(agents)
        if agent is None:
            return
        model = instance_dict(agent).get("model")
        state = object.__getattribute__(model, "__dict__")
        fallbacks = state.get("_auto_batch_fallbacks")
        contract = state.get("_contract")
        if (type(fallbacks) is not dict or not state.get("_auto_batch_enabled")
                or state.get("_execution") is None or getattr(contract, "_in_replay", False)):
            return
        cls = type(agent)
        method = class_attribute(cls, method_name, None)
        if method is None:
            # A method from the instance or from __getattr__ still runs in the loop.
            method = instance_dict(agent).get(method_name)
            if not callable(method):
                method = None
            if method is None and reason is _DYNAMIC_METHOD:
                method = getattr_static(cls, "__getattr__", None)
            if method is None:
                return
        function = _source_function(method)
        code = function.__code__ if function is not None else None
        key = (cls.__module__, cls.__qualname__, method_name, reason)
        entry = fallbacks.get(key)
        if entry is None:
            entry = fallbacks[key] = {
                "class": cls.__qualname__,
                "method": method_name,
                "file": code.co_filename if code is not None else None,
                "line": code.co_firstlineno if code is not None else None,
                "kind": reason.kind,
                "reason": reason.text,
                "reason_line": reason.line,
                "sweeps": 0,
                "agent_calls": 0,
            }
        entry["sweeps"] += 1
        entry["agent_calls"] += calls
    except Exception:  # diagnostics must never change the run
        return
