"""Explain why an agent method's bytecode is outside the batched rules.

``_auto_batch`` calls :func:`explain_method` only after both of its template
matchers have rejected a method, so the explanation never changes a batching
decision. The result is cached per code object.
"""

import builtins
import dis
import sys
from functools import lru_cache
from inspect import CO_ASYNC_GENERATOR, CO_COROUTINE, CO_GENERATOR, CO_VARARGS, CO_VARKEYWORDS
from types import CodeType

from ._auto_batch import (
    _CONSTANT_LOADS,
    _IGNORED_OPS,
    _MAX_I64,
    _MIN_I64,
    _RECEIVER_LOADS,
    _Reason,
    _clipped_draw_update,
    _condition_from_instructions,
    _draw_condition,
    _return_size,
)
from .agent import _AGENT_PROTECTED_ATTRS


_UNSUPPORTED = "unsupported_operation"
_OUTSIDE = "write_outside_agent"
_SHARED = "shared_random"

_OWN_FIELDS = "Batched methods only update the agent's own fields."
_ALLOWED_CALLS = "Batched methods call only self.draw(), min() and max()."
_GENERIC = _Reason(
    _UNSUPPORTED,
    "The method is not one of the batched forms: integer additions or subtractions "
    "of constants on the agent's own fields behind at most one if test, or a "
    "bounded keyed random walk.",
)

_SHARED_STREAMS = frozenset({"random", "rng", "nprandom"})
_SCATTERS = frozenset({"scatter_add", "scatter_max"})
_ATTR_LOADS = frozenset({"LOAD_ATTR", "LOAD_METHOD"})
_PAIR_LOADS = frozenset({"LOAD_FAST_LOAD_FAST", "LOAD_FAST_BORROW_LOAD_FAST_BORROW"})
_LOCAL_LOADS = _RECEIVER_LOADS | _PAIR_LOADS | {"LOAD_FAST_CHECK", "LOAD_FAST_AND_CLEAR"}
_GLOBAL_LOADS = frozenset({"LOAD_GLOBAL", "LOAD_NAME"})
_DEREF_LOADS = frozenset({"LOAD_DEREF", "LOAD_CLOSURE", "LOAD_CLASSDEREF", "LOAD_FROM_DICT_OR_DEREF"})
_NAMED_LOADS = _ATTR_LOADS | _GLOBAL_LOADS | _DEREF_LOADS
_CALLS = frozenset({
    "CALL", "CALL_FUNCTION", "CALL_METHOD", "CALL_FUNCTION_KW", "CALL_KW", "CALL_FUNCTION_EX",
})
_COPIES = frozenset({("COPY", 1), ("DUP_TOP", None)})
_SWAPS = frozenset({("SWAP", 2), ("ROT_TWO", None)})
_FORWARD_CONDITIONS = frozenset({
    "POP_JUMP_IF_FALSE", "POP_JUMP_IF_TRUE", "POP_JUMP_FORWARD_IF_FALSE",
    "POP_JUMP_FORWARD_IF_TRUE", "POP_JUMP_IF_NONE", "POP_JUMP_IF_NOT_NONE",
    "POP_JUMP_FORWARD_IF_NONE", "POP_JUMP_FORWARD_IF_NOT_NONE",
    "JUMP_IF_FALSE_OR_POP", "JUMP_IF_TRUE_OR_POP",
})
_FORWARD_JUMPS = frozenset({"JUMP_FORWARD", "JUMP", "JUMP_NO_INTERRUPT"})
_ADDS = frozenset({"+", "+=", "-", "-="})
_SCAN_OPERATORS = _ADDS | {"*", "*=", "%", "%="}
_LEGACY_OPERATORS = {
    "BINARY_ADD": "+", "BINARY_SUBTRACT": "-", "INPLACE_ADD": "+=", "INPLACE_SUBTRACT": "-=",
    "BINARY_MULTIPLY": "*", "INPLACE_MULTIPLY": "*=", "BINARY_MODULO": "%", "INPLACE_MODULO": "%=",
    "BINARY_TRUE_DIVIDE": "/", "INPLACE_TRUE_DIVIDE": "/=", "BINARY_FLOOR_DIVIDE": "//",
    "INPLACE_FLOOR_DIVIDE": "//=", "BINARY_POWER": "**", "INPLACE_POWER": "**=",
    "BINARY_LSHIFT": "<<", "INPLACE_LSHIFT": "<<=", "BINARY_RSHIFT": ">>", "INPLACE_RSHIFT": ">>=",
    "BINARY_AND": "&", "INPLACE_AND": "&=", "BINARY_OR": "|", "INPLACE_OR": "|=",
    "BINARY_XOR": "^", "INPLACE_XOR": "^=", "BINARY_MATRIX_MULTIPLY": "@",
    "INPLACE_MATRIX_MULTIPLY": "@=",
}

_LOOP = "The method contains a loop or comprehension. Batched methods run each statement once."
_TRY = "The method uses try/except or try/finally. Batched methods contain no try blocks."
_RAISE = "The method raises an exception or uses assert. Batched methods contain neither."
_WITH = "The method uses a with block. Batched methods contain no with blocks."
_INDEX = "The method indexes a list, dict or array. Batched methods read whole fields."
_ITEM = "The method assigns an item of a list, dict or array. Batched methods update whole fields."
_BUILD = (
    "The method builds or unpacks a tuple, list, dict, set or string. Batched methods "
    "work with single field values."
)
_UNARY = "The method negates or inverts a value. Batched methods add or subtract constants."
_MEMBERSHIP = (
    "The method tests identity or membership with is or in. Batched if tests compare "
    "one field with a constant."
)
_FUNCTION = (
    "The method creates a function, lambda, comprehension or generator expression. "
    "Batched methods contain plain statements."
)
_IMPORT = "The method imports a module. Batched methods contain no imports."
_SUPER = f"The method calls super(). {_ALLOWED_CALLS}"
_RETURNS = "The method returns a value. Batched methods return nothing."
_UNKNOWN_CALL = f"The method calls a function or method. {_ALLOWED_CALLS}"

_OP_REASONS = {
    **dict.fromkeys(("GET_ITER", "FOR_ITER", "GET_AITER", "GET_ANEXT", "END_FOR", "SEND",
                     "GET_YIELD_FROM_ITER", "JUMP_BACKWARD", "JUMP_BACKWARD_NO_INTERRUPT",
                     "JUMP_ABSOLUTE", "POP_JUMP_BACKWARD_IF_FALSE", "POP_JUMP_BACKWARD_IF_TRUE",
                     "POP_JUMP_BACKWARD_IF_NONE", "POP_JUMP_BACKWARD_IF_NOT_NONE"), _LOOP),
    **dict.fromkeys(("SETUP_FINALLY", "PUSH_EXC_INFO", "CHECK_EXC_MATCH", "JUMP_IF_NOT_EXC_MATCH",
                     "POP_EXCEPT", "RERAISE", "CHECK_EG_MATCH", "WITH_EXCEPT_START"), _TRY),
    **dict.fromkeys(("RAISE_VARARGS", "LOAD_ASSERTION_ERROR"), _RAISE),
    **dict.fromkeys(("SETUP_WITH", "BEFORE_WITH", "SETUP_ASYNC_WITH", "BEFORE_ASYNC_WITH",
                     "LOAD_SPECIAL"), _WITH),
    **dict.fromkeys(("BINARY_SUBSCR", "BINARY_SLICE"), _INDEX),
    **dict.fromkeys(("STORE_SUBSCR", "DELETE_SUBSCR", "STORE_SLICE"), _ITEM),
    **dict.fromkeys(("BUILD_LIST", "BUILD_TUPLE", "BUILD_SET", "BUILD_MAP", "BUILD_CONST_KEY_MAP",
                     "BUILD_STRING", "BUILD_SLICE", "LIST_APPEND", "LIST_EXTEND", "LIST_TO_TUPLE",
                     "SET_ADD", "SET_UPDATE", "MAP_ADD", "DICT_UPDATE", "DICT_MERGE",
                     "FORMAT_VALUE", "FORMAT_SIMPLE", "FORMAT_WITH_SPEC", "CONVERT_VALUE",
                     "UNPACK_SEQUENCE", "UNPACK_EX"), _BUILD),
    **dict.fromkeys(("UNARY_NEGATIVE", "UNARY_INVERT", "UNARY_NOT", "UNARY_POSITIVE"), _UNARY),
    **dict.fromkeys(("IS_OP", "CONTAINS_OP"), _MEMBERSHIP),
    **dict.fromkeys(("MAKE_FUNCTION", "MAKE_CLOSURE", "LOAD_BUILD_CLASS"), _FUNCTION),
    **dict.fromkeys(("IMPORT_NAME", "IMPORT_FROM", "IMPORT_STAR"), _IMPORT),
    "LOAD_SUPER_ATTR": _SUPER,
}


def _unsupported(text, line=None):
    return _Reason(_UNSUPPORTED, text, line)


def _line_numbers(instructions):
    """Source line of each instruction, ``None`` where the compiler gives none."""
    lines, current = [], None
    for op in instructions:
        line = getattr(getattr(op, "positions", None), "lineno", None)
        if line is None and type(op.starts_line) is int:  # Python 3.10
            current = op.starts_line
        if line is None and not hasattr(op, "positions"):
            line = current
        lines.append(line)
    return lines


def _line_at(lines, index):
    """The line of an instruction, or of its nearest neighbour that has one."""
    for position in (*range(index, len(lines)), *range(index - 1, -1, -1)):
        if lines[position] is not None:
            return lines[position]
    return None


def _is_receiver(op, receiver):
    if op.opname in _RECEIVER_LOADS or op.opname == "LOAD_FAST_CHECK":
        return op.argval == receiver
    if op.opname in _PAIR_LOADS:
        return type(op.argval) is tuple and op.argval[-1] == receiver
    return False


def _has_null_marker(op):
    """Python 3.11+ show a call's NULL beside the loaded name, before or after it."""
    name = op.argval
    return op.argrepr in (f"NULL + {name}", f"NULL|self + {name}", f"{name} + NULL", f"{name} + NULL|self")


def _is_call_load(op):
    """A load that the interpreter marks as the callable of a following call."""
    return op.opname == "LOAD_METHOD" or _has_null_marker(op)


def _global_is_called(op):
    if sys.version_info >= (3, 11):
        return _has_null_marker(op)
    # Python 3.10 marks method calls only; treat callable builtins as calls.
    return callable(getattr(builtins, op.argval, None))


def _dotted_before(instructions, index, receiver):
    """Name of the plain attribute chain that ends at ``index``, if there is one."""
    names = []
    while index >= 0 and instructions[index].opname in _ATTR_LOADS:
        names.append(instructions[index].argval)
        index -= 1
    if index < 0:
        return None
    base = instructions[index]
    if _is_receiver(base, receiver):
        root = receiver
    elif base.opname in _LOCAL_LOADS | _GLOBAL_LOADS | _DEREF_LOADS:
        root = base.argval[-1] if type(base.argval) is tuple else base.argval
    else:
        return None
    return ".".join([root, *reversed(names)])


def _store_target(instructions, index):
    """Index of the instruction that pushed the object a STORE_ATTR writes to."""
    if index and (instructions[index - 1].opname, instructions[index - 1].arg) in _SWAPS:
        field = instructions[index].argval
        for position in range(index - 2, 1, -1):
            op = instructions[position]
            before = instructions[position - 1]
            if op.opname in _ATTR_LOADS and op.argval == field and (before.opname, before.arg) in _COPIES:
                return position - 2
        return None
    return index - 1 if index else None


def _outside_write_or_shared_draw(instructions, lines, receiver):
    """Constructs that depend on activation order, in instruction order."""
    for index, op in enumerate(instructions):
        name = op.opname
        line = _line_at(lines, index)
        if name in ("STORE_ATTR", "DELETE_ATTR"):
            target = _store_target(instructions, index)
            if target is None or not _is_receiver(instructions[target], receiver):
                owner = None if target is None else _dotted_before(instructions, target, receiver)
                where = f"{owner}.{op.argval}" if owner else f"{op.argval} on another agent or object"
                return _Reason(_OUTSIDE, f"The method sets {where}. {_OWN_FIELDS}", line)
        elif name in ("STORE_GLOBAL", "DELETE_GLOBAL", "STORE_NAME", "DELETE_NAME"):
            return _Reason(_OUTSIDE, f"The method assigns the global variable {op.argval}. {_OWN_FIELDS}", line)
        elif name in ("STORE_DEREF", "DELETE_DEREF"):
            return _Reason(
                _OUTSIDE,
                f"The method assigns the variable {op.argval} of an enclosing function. {_OWN_FIELDS}",
                line,
            )
        elif name in _NAMED_LOADS and op.argval in _SHARED_STREAMS:
            where = _dotted_before(instructions, index, receiver) or op.argval
            return _Reason(
                _SHARED,
                f"The method uses {where}, which draws from a random stream shared by all "
                'agents. Batched methods use keyed draws, such as self.draw("event") < 0.5.',
                line,
            )
        elif (name in _ATTR_LOADS and op.argval in _SCATTERS
              and not (index and _is_receiver(instructions[index - 1], receiver))):
            return _Reason(
                _OUTSIDE, f"The method changes other agents' fields with {op.argval}(). {_OWN_FIELDS}", line,
            )
    return None


def _signature(code):
    line = code.co_firstlineno
    if code.co_flags & (CO_GENERATOR | CO_ASYNC_GENERATOR):
        return _unsupported("The method is a generator. Batched methods return nothing.", line)
    if code.co_flags & CO_COROUTINE:
        return _unsupported("The method is a coroutine (async def). Batched methods are plain functions.", line)
    if code.co_argcount != 1 or code.co_kwonlyargcount or code.co_flags & (CO_VARARGS | CO_VARKEYWORDS):
        return _unsupported("The method takes parameters besides self. Batched methods take only self.", line)
    return None


def _chain(instructions, index):
    """Follow attribute loads after a base load; stop at a method about to be called.

    A call marker on the base covers the attributes after it, as in
    ``math.exp(x)``: an argument never starts with an attribute load. Python
    3.11 and 3.12 push the NULL of a plain call before the callable, 3.13 and
    later after it.
    """
    names = []
    called = _is_call_load(instructions[index]) or (
        index and instructions[index - 1].opname == "PUSH_NULL"
    )
    while index + 1 < len(instructions) and instructions[index + 1].opname in _ATTR_LOADS:
        index += 1
        names.append(instructions[index].argval)
        if _is_call_load(instructions[index]):
            return index, names, True
    after = index + 1 < len(instructions) and instructions[index + 1].opname == "PUSH_NULL"
    return index, names, bool(called or after)


def _chain_reason(base, names, called, receiver, line):
    """Reason for one load chain, or ``None``; the flag marks an allowed call."""
    def calls(name):
        return _unsupported(f"The method calls {name}(). {_ALLOWED_CALLS}", line), False

    if base.opname in _LOCAL_LOADS:
        values = base.argval if type(base.argval) is tuple else (base.argval,)
        local = next((value for value in values if value != receiver), None)
        if local is not None:
            return _unsupported(
                f"The method uses the local variable {local}. Batched methods use the agent's "
                "fields and literal constants directly.",
                line,
            ), False
        if not names:
            return None, False
        dotted = ".".join([receiver, *names])
        if len(names) == 1:
            if called:
                return (None, True) if names[0] == "draw" else calls(dotted)
            return None, False
        if called:
            return calls(dotted)
        return _unsupported(
            f"The method reads {dotted}. Batched methods read only the agent's own fields "
            "and literal constants.",
            line,
        ), False
    if base.opname in _DEREF_LOADS:
        if base.argval == "__class__":
            return _unsupported(_SUPER, line), False
        return _unsupported(
            f"The method reads {base.argval} from an enclosing function. Batched methods use "
            "literal constants.",
            line,
        ), False
    dotted = ".".join([base.argval, *names])
    if called or (not names and _global_is_called(base)):
        if dotted in ("min", "max"):
            return None, True
        return calls(dotted)
    return _unsupported(
        f"The method reads the global name {dotted}. Batched methods use literal constants.",
        line,
    ), False


_BLOCK_REASONS = frozenset({_LOOP, _TRY, _WITH, _RAISE, _IMPORT})


def _first_block(instructions, lines):
    """A loop, try, with, raise or import, which outranks the calls inside it."""
    for index, op in enumerate(instructions):
        reason = _OP_REASONS.get(op.opname)
        if reason in _BLOCK_REASONS:
            if op.opname == "SETUP_FINALLY":  # Python 3.10: name the except line, as 3.11+ do
                index = next((i for i, handler in enumerate(instructions)
                              if handler.offset == op.argval), index)
            return _unsupported(reason, _line_at(lines, index))
        if (op.opname in _FORWARD_CONDITIONS or op.opname in _FORWARD_JUMPS) and (
            op.argval is not None and op.argval < op.offset
        ):
            return _unsupported(_LOOP, _line_at(lines, index))
    return None


def _first_unsupported(instructions, lines, receiver):
    """The first instruction that no batched form contains."""
    pending_calls = 0
    index = 0
    while index < len(instructions):
        op = instructions[index]
        name = op.opname
        line = _line_at(lines, index)
        if name in _LOCAL_LOADS or name in _GLOBAL_LOADS or name in _DEREF_LOADS:
            end, names, called = _chain(instructions, index)
            reason, allowed_call = _chain_reason(op, names, called, receiver, line)
            if reason is not None:
                return reason
            pending_calls += allowed_call
            index = end + 1
            continue
        if name in _ATTR_LOADS and _is_call_load(op):
            return _unsupported(f"The method calls {op.argval}(). {_ALLOWED_CALLS}", line)
        if name in _CALLS:
            if not pending_calls:
                return _unsupported(_UNKNOWN_CALL, line)
            pending_calls -= 1
        elif name in ("STORE_FAST", "DELETE_FAST", "STORE_FAST_LOAD_FAST", "STORE_FAST_STORE_FAST",
                      "STORE_FAST_MAYBE_NULL"):
            local = op.argval[0] if type(op.argval) is tuple else op.argval
            return _unsupported(
                f"The method assigns the local variable {local}. Batched methods update fields "
                "directly, as in self.x += 1.",
                line,
            )
        elif name == "BINARY_OP" or name in _LEGACY_OPERATORS:
            symbol = op.argrepr if name == "BINARY_OP" else _LEGACY_OPERATORS[name]
            if "[" in symbol:
                return _unsupported(_INDEX, line)
            if symbol not in _SCAN_OPERATORS:
                return _unsupported(
                    f"The method uses the {symbol} operator. Batched updates add or subtract "
                    "integer constants.",
                    line,
                )
        elif name == "LOAD_CONST" and isinstance(op.argval, CodeType):
            return _unsupported(_FUNCTION, line)
        elif name == "RETURN_CONST" and op.argval is not None:
            return _unsupported(_RETURNS, line)
        elif name == "RETURN_VALUE" and not (
            index and instructions[index - 1].opname in _CONSTANT_LOADS
            and instructions[index - 1].argval is None
        ):
            return _unsupported(_RETURNS, line)
        elif name in _FORWARD_CONDITIONS or name in _FORWARD_JUMPS:
            if op.argval is not None and op.argval < op.offset:
                return _unsupported(_LOOP, line)
        elif name in _OP_REASONS:
            return _unsupported(_OP_REASONS[name], line)
        index += 1
    return None


def _condition_reason(code, prefix, receiver, line):
    if any(op.opname in _ATTR_LOADS and op.argval == "draw" for op in prefix):
        return _unsupported(
            'The if test uses a keyed draw in another form. A batched test compares '
            'self.draw("event") with a constant between 0 and 1.',
            line,
        )
    if len(prefix) >= 2 and _is_receiver(prefix[0], receiver) and prefix[1].opname == "LOAD_ATTR":
        field = prefix[1].argval
        if field.startswith("_") or (field in _AGENT_PROTECTED_ATTRS and field != "id"):
            return _unsupported(
                f"The if test reads {field}, which is private or reserved. A batched test "
                "reads a public field.",
                line,
            )
        if sum(op.opname == "LOAD_ATTR" for op in prefix) > 1:
            return _unsupported(
                "The if test compares two fields. A batched test compares one field with a "
                "literal constant.",
                line,
            )
        if any(op.opname in _CONSTANT_LOADS and type(op.argval) is not int for op in prefix):
            return _unsupported(
                f"The if test compares {field} with a non-integer constant. A batched test "
                "compares an integer field with an integer constant.",
                line,
            )
    return _unsupported(
        "The if test is not one of the batched forms: a Boolean or integer field, an "
        "integer field (optionally % a constant) compared with an integer constant, or a "
        "keyed draw compared with a constant.",
        line,
    )


def _operation(op):
    return op.argrepr if op.opname == "BINARY_OP" else _LEGACY_OPERATORS.get(op.opname)


def _update_reason(code, segment, receiver, line):
    """Why one statement ending in STORE_ATTR is not batched; ``None`` if it is."""
    field = segment[-1].argval
    if field.startswith("_") or field in _AGENT_PROTECTED_ATTRS:
        return _unsupported(
            f"The method sets {field}, which is private or reserved. Batched methods update "
            "public fields.",
            line,
        )
    if _clipped_draw_update(code, segment) is not None:
        return None
    if any((op.opname in _ATTR_LOADS and op.argval == "draw")
           or (op.opname in _GLOBAL_LOADS and op.argval in ("min", "max")) for op in segment):
        return _unsupported(
            "The random walk is not in the batched form self.x = max(lower, min(upper, "
            'self.x + (self.draw("event") * scale - offset))) with finite bounds, '
            "lower <= upper and non-negative scale and offset.",
            line,
        )
    augmented = len(segment) >= 7 and (segment[1].opname, segment[1].arg) in _COPIES
    if len(segment) >= 6 and _is_receiver(segment[0], receiver) and segment[1 + augmented].opname == "LOAD_ATTR":
        source = segment[1 + augmented].argval
        operand = segment[2 + augmented:-3]
        symbol = _operation(segment[-3])
        if source != field:
            return _unsupported(
                f"The method sets {field} from the field {source}. Batched updates add a "
                "constant to the same field.",
                line,
            )
        if symbol not in _ADDS:
            return _unsupported(
                f"The method updates {field} with an operator other than + or -. Batched "
                "integer updates add or subtract a constant.",
                line,
            )
        if len(operand) == 1 and operand[0].opname in _CONSTANT_LOADS:
            value = operand[0].argval
            if type(value) is not int:
                return _unsupported(
                    f"The method adds a non-integer constant to {field}. Batched integer updates "
                    "use whole numbers; Float64 fields batch only in a bounded keyed random walk.",
                    line,
                )
            delta = value if symbol in ("+", "+=") else -value
            if not (_MIN_I64 <= value <= _MAX_I64 and _MIN_I64 <= delta <= _MAX_I64):
                return _unsupported(f"The constant added to {field} is outside the Int64 range.", line)
            return None
        if len(operand) == 2 and _is_receiver(operand[0], receiver) and operand[1].opname == "LOAD_ATTR":
            return _unsupported(
                f"The method adds the field {operand[1].argval} to {field}. Batched updates add "
                "or subtract a literal integer constant.",
                line,
            )
    elif all(op.opname in _CONSTANT_LOADS or _is_receiver(op, receiver) for op in segment[:-1]):
        return _unsupported(
            f"The method assigns a new value to {field}. Batched integer updates add or "
            f"subtract a constant, as in self.{field} += 1.",
            line,
        )
    return _unsupported(
        f"The update of {field} is not one of the batched forms: self.{field} += constant, "
        f"self.{field} -= constant, or a bounded keyed random walk.",
        line,
    )


def _structure(code, instructions, lines, receiver):
    """Shape problems once every instruction belongs to some batched form."""
    end = _return_size(instructions)
    if not end:
        return None
    body = instructions[:-end]
    final = instructions[-end].offset
    conditions = [i for i, op in enumerate(body) if op.opname in _FORWARD_CONDITIONS]
    if len(conditions) > 1:
        return _unsupported(
            "The method tests more than one condition (and, or, elif or a nested if). "
            "Batched methods have at most one if test.",
            _line_at(lines, conditions[1]),
        )
    jumps = [i for i, op in enumerate(body) if op.opname in _FORWARD_JUMPS]
    if jumps or (conditions and body[conditions[0]].argval != final):
        target = body[jumps[0]].argval if jumps else body[conditions[0]].argval
        position = next((i for i, op in enumerate(instructions) if op.offset == target), None)
        return _unsupported(
            "The method runs code when its if test is false, in an else branch or after "
            "the if block. A batched if test has no else and ends the method.",
            _line_at(lines, position if position is not None else conditions[0]),
        )
    conditioned = bool(conditions)
    if conditioned:
        jump = conditions[0]
        prefix = body[:jump]
        if (_condition_from_instructions(prefix, receiver, False) is None
                and _draw_condition(code, prefix, False) is None):
            return _condition_reason(code, prefix, receiver, _line_at(lines, jump))
        offset = jump + 1
        body = body[jump + 1:]
        early = _return_size(body)
        if early:
            body = body[:-early]
    else:
        offset = 0

    updates, walks, start = [], [], 0
    for index, op in enumerate(body):
        if op.opname != "STORE_ATTR":
            continue
        line = _line_at(lines, offset + index)
        segment = body[start:index + 1]
        field = op.argval
        if field in updates:
            return _unsupported(
                f"The method updates {field} more than once. Batched methods update each "
                "field once.",
                line,
            )
        reason = _update_reason(code, segment, receiver, line)
        if reason is not None:
            return reason
        walks.append(_clipped_draw_update(code, segment) is not None)
        updates.append(field)
        start = index + 1
        if len(updates) == 5 and not any(walks):
            return _unsupported(
                "The method updates more than four fields. Batched integer updates change at "
                "most four fields.",
                line,
            )
        if walks[-1] != walks[0]:
            return _unsupported(
                "The method combines a random walk with integer updates. A batched method "
                "uses one of the two forms.",
                line,
            )
        if walks[-1] and conditioned:
            return _unsupported(
                "The random walk is inside an if test. A batched random walk has no if test.", line,
            )
    if not updates:
        return _unsupported(
            "The method updates no fields. Batched methods update at least one of the "
            "agent's own fields.",
        )
    if start != len(body):
        return _unsupported(
            "The statement computes a value without storing it in a field. Batched "
            "methods contain only field updates and one if test.",
            _line_at(lines, offset + start),
        )
    if len(instructions) > (160 if walks[0] else 40):
        return _unsupported("The method is longer than the batched forms allow.")
    return None


@lru_cache(maxsize=256)
def explain_method(code: CodeType) -> _Reason:
    """Say which construct keeps a method out of the batched forms, and where."""
    try:
        instructions = [op for op in dis.get_instructions(code) if op.opname not in _IGNORED_OPS]
        lines = _line_numbers(instructions)
        receiver = code.co_varnames[0] if code.co_argcount else None
        return (
            _outside_write_or_shared_draw(instructions, lines, receiver)
            or _signature(code)
            or _first_block(instructions, lines)
            or _first_unsupported(instructions, lines, receiver)
            or _structure(code, instructions, lines, receiver)
            or _GENERIC
        )
    except Exception:  # an explanation must never affect the run
        return _GENERIC
