"""Explain why an agent method's bytecode is outside the batched rules.

``_auto_batch`` calls :func:`explain_method` only after both of its template
matchers have rejected a method, so the explanation never changes a batching
decision. The result is cached per code object, and every pass over the
instructions is linear in the method's length.
"""

import builtins
import dis
import sys
from functools import lru_cache
from inspect import CO_ASYNC_GENERATOR, CO_COROUTINE, CO_GENERATOR, CO_VARARGS, CO_VARKEYWORDS
from types import CodeType
from typing import NamedTuple, Optional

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
_ALLOWED_CALLS = (
    "Batched methods call only abs(), min(), max() and self.draw(), or only push() into memories."
)
_PUSH_FORM = (
    "A method batches its pushes when its body holds only statements such as "
    "self.prices.push(self.price) or self.prices.push(1): an ambr.Memory of the agent, "
    "and an own field or a constant."
)
_GENERIC = _Reason(
    _UNSUPPORTED,
    "The method is not one of the batched forms: rules that compute the agent's own "
    "fields from its own fields, local variables and constants, a keyed draw test with "
    "integer updates, a bounded keyed random walk, or pushes of own fields or constants "
    "into memories.",
)
_DRAWS = "A method that uses self.draw()"

_SHARED_STREAMS = frozenset({"random", "rng", "nprandom", "random_agent"})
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
_NONE_TESTS = frozenset({
    "POP_JUMP_IF_NONE", "POP_JUMP_IF_NOT_NONE", "POP_JUMP_FORWARD_IF_NONE",
    "POP_JUMP_FORWARD_IF_NOT_NONE",
})
_FORWARD_CONDITIONS = _NONE_TESTS | {
    "POP_JUMP_IF_FALSE", "POP_JUMP_IF_TRUE", "POP_JUMP_FORWARD_IF_FALSE",
    "POP_JUMP_FORWARD_IF_TRUE", "JUMP_IF_FALSE_OR_POP", "JUMP_IF_TRUE_OR_POP",
}
_FORWARD_JUMPS = frozenset({"JUMP_FORWARD", "JUMP", "JUMP_NO_INTERRUPT"})
_ADDS = frozenset({"+", "+=", "-", "-="})
_SCAN_OPERATORS = _ADDS | {"*", "*=", "/", "/=", "//", "//=", "%", "%="}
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
_MATCH = "The method uses a match statement. Batched methods use if, elif and else."
_INDEX = "The method indexes a list, dict or array. Batched methods read whole fields."
_BUILD = (
    "The method builds or unpacks a tuple, list, dict, set or string. Batched methods "
    "work with single field values."
)
_UNARY = "The method applies ~ or unary +. Batched methods negate with - and test with not."
_MEMBERSHIP = (
    "The method tests identity or membership with is or in. Batched methods compare "
    "numbers and Booleans."
)
_FUNCTION = (
    "The method creates a function, lambda, comprehension or generator expression. "
    "Batched methods contain plain statements."
)
_IMPORT = "The method imports a module. Batched methods contain no imports."
_SUPER = f"The method calls super(). {_ALLOWED_CALLS}"
_RETURNS = "The method returns a value. Batched methods return nothing."
_UNKNOWN_CALL = f"The method calls a function or method. {_ALLOWED_CALLS}"
_ITEM = "The method assigns an item of a list, dict or array. Batched methods update whole fields."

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
    **dict.fromkeys(("MATCH_CLASS", "MATCH_MAPPING", "MATCH_SEQUENCE", "MATCH_KEYS",
                     "GET_LEN"), _MATCH),
    **dict.fromkeys(("BINARY_SUBSCR", "BINARY_SLICE"), _INDEX),
    **dict.fromkeys(("STORE_SUBSCR", "DELETE_SUBSCR", "STORE_SLICE"), _ITEM),
    **dict.fromkeys(("BUILD_LIST", "BUILD_TUPLE", "BUILD_SET", "BUILD_MAP", "BUILD_CONST_KEY_MAP",
                     "BUILD_STRING", "BUILD_SLICE", "LIST_APPEND", "LIST_EXTEND", "LIST_TO_TUPLE",
                     "SET_ADD", "SET_UPDATE", "MAP_ADD", "DICT_UPDATE", "DICT_MERGE",
                     "FORMAT_VALUE", "FORMAT_SIMPLE", "FORMAT_WITH_SPEC", "CONVERT_VALUE",
                     "UNPACK_SEQUENCE", "UNPACK_EX"), _BUILD),
    **dict.fromkeys(("UNARY_INVERT", "UNARY_POSITIVE"), _UNARY),
    **dict.fromkeys(("IS_OP", "CONTAINS_OP"), _MEMBERSHIP),
    **dict.fromkeys(_NONE_TESTS, _MEMBERSHIP),
    **dict.fromkeys(("MAKE_FUNCTION", "MAKE_CLOSURE", "LOAD_BUILD_CLASS"), _FUNCTION),
    **dict.fromkeys(("IMPORT_NAME", "IMPORT_FROM", "IMPORT_STAR"), _IMPORT),
    "LOAD_SUPER_ATTR": _SUPER,
}
_BLOCK_REASONS = frozenset({_LOOP, _TRY, _WITH, _RAISE, _IMPORT, _MATCH})


def _unsupported(text, line=None):
    return _Reason(_UNSUPPORTED, text, line)


def _line_numbers(instructions):
    """Source line of each instruction; a gap takes the next known line, else the last."""
    lines, current = [], None
    for op in instructions:
        positions = getattr(op, "positions", None)
        if positions is None:  # Python 3.10
            if type(op.starts_line) is int:
                current = op.starts_line
            lines.append(current)
        else:
            lines.append(positions.lineno)
    following = None
    for index in range(len(lines) - 1, -1, -1):
        if lines[index] is None:
            lines[index] = following
        else:
            following = lines[index]
    previous = None
    for index, line in enumerate(lines):
        if line is None:
            lines[index] = previous
        else:
            previous = line
    return lines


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


class _Value(NamedTuple):
    """Where a stack value came from: a base name and the attributes read from it."""

    kind: str  # "self", "local", "global", "deref", "const", "null" or "value"
    name: Optional[str] = None
    attrs: tuple = ()
    base: Optional[int] = None

    def dotted(self):
        if self.kind in ("self", "local", "global", "deref"):
            return ".".join((self.name, *self.attrs))
        return None


_NULL = _Value("null")
_COMPUTED = _Value("value")
_NO_STACK = frozenset({
    "NOP", "RESUME", "CACHE", "EXTENDED_ARG", "NOT_TAKEN", "PRECALL", "KW_NAMES",
    "COPY_FREE_VARS", "MAKE_CELL",
})
_TWO_TO_ONE = frozenset({"BINARY_OP", "COMPARE_OP", "IS_OP", "CONTAINS_OP", "BINARY_SUBSCR",
                         "FORMAT_WITH_SPEC", *_LEGACY_OPERATORS})
_ONE_TO_ONE = frozenset({"UNARY_NEGATIVE", "UNARY_INVERT", "UNARY_NOT", "UNARY_POSITIVE",
                         "TO_BOOL", "FORMAT_SIMPLE", "CONVERT_VALUE"})
_STOPS = frozenset({"RETURN_VALUE", "RETURN_CONST", "RAISE_VARARGS", "RERAISE",
                    "JUMP_FORWARD", "JUMP", "JUMP_NO_INTERRUPT", "JUMP_BACKWARD",
                    "JUMP_BACKWARD_NO_INTERRUPT", "JUMP_ABSOLUTE"})


class _Flow(NamedTuple):
    stores: dict   # index of an attribute or item store -> the object it writes to
    called: set    # (base index, attribute count) of chains a Python 3.10 call consumes


def _simulate(instructions, receiver):
    """Follow where each stack value came from, in one pass.

    Only the instructions agent methods commonly use are modelled; after any
    other instruction the stack is unknown until the next jump target, and the
    callers fall back to simpler patterns there.
    """
    stores, called, saved = {}, set(), {}
    stack = []
    late_null = sys.version_info >= (3, 13)
    for index, op in enumerate(instructions):
        if stack is None:
            stack = list(saved[op.offset]) if op.offset in saved else None
            if stack is None:
                continue
        name, arg = op.opname, op.arg
        try:
            if name in _NO_STACK:
                pass
            elif name in _LOCAL_LOADS:
                for value in (op.argval if type(op.argval) is tuple else (op.argval,)):
                    stack.append(_Value("self" if value == receiver else "local", value, (), index))
            elif name in _CONSTANT_LOADS:
                stack.append(_Value("const", base=index))
            elif name in _GLOBAL_LOADS:
                value = _Value("global", op.argval, (), index)
                if _has_null_marker(op):
                    stack += [value, _NULL] if late_null else [_NULL, value]
                else:
                    stack.append(value)
            elif name in _DEREF_LOADS:
                if name == "LOAD_FROM_DICT_OR_DEREF":
                    stack.pop()
                stack.append(_Value("deref", op.argval, (), index))
            elif name in _ATTR_LOADS:
                owner = stack.pop()
                value = (owner._replace(attrs=owner.attrs + (op.argval,)) if owner.dotted()
                         else _Value("value", None, (op.argval,), index))
                stack += [value, _NULL] if _is_call_load(op) else [value]
            elif name == "PUSH_NULL":
                stack.append(_NULL)
            elif name == "COPY":
                stack.append(stack[-arg])
            elif name == "SWAP":
                stack[-1], stack[-arg] = stack[-arg], stack[-1]
            elif name == "DUP_TOP":
                stack.append(stack[-1])
            elif name == "DUP_TOP_TWO":
                stack += stack[-2:]
            elif name == "ROT_TWO":
                stack[-2:] = [stack[-1], stack[-2]]
            elif name == "ROT_THREE":
                stack[-3:] = [stack[-1], stack[-3], stack[-2]]
            elif name == "POP_TOP":
                stack.pop()
            elif name in _TWO_TO_ONE:
                del stack[-2:]
                stack.append(_COMPUTED)
            elif name in _ONE_TO_ONE:
                stack[-1] = _COMPUTED
            elif name in ("BUILD_TUPLE", "BUILD_LIST", "BUILD_SET", "BUILD_STRING", "BUILD_SLICE"):
                del stack[len(stack) - arg:]
                stack.append(_COMPUTED)
            elif name in ("CALL_FUNCTION", "CALL_FUNCTION_KW"):
                width = arg + 1 + (name == "CALL_FUNCTION_KW")
                callee = stack[-width]
                if callee.dotted():
                    called.add((callee.base, len(callee.attrs)))
                del stack[len(stack) - width:]
                stack.append(_COMPUTED)
            elif name in ("CALL", "CALL_METHOD", "CALL_KW"):
                del stack[len(stack) - arg - 2 - (name == "CALL_KW"):]
                stack.append(_COMPUTED)
            elif name in ("STORE_ATTR", "DELETE_ATTR"):
                stores[index] = stack.pop()
                if name == "STORE_ATTR":
                    stack.pop()
            elif name in ("STORE_SUBSCR", "DELETE_SUBSCR"):
                stack.pop()
                stores[index] = stack.pop()
                if name == "STORE_SUBSCR":
                    stack.pop()
            elif name in ("STORE_FAST", "STORE_GLOBAL", "STORE_DEREF", "STORE_NAME"):
                stack.pop()
            elif name in _FORWARD_CONDITIONS:
                if not name.startswith("JUMP_IF"):
                    stack.pop()
                saved.setdefault(op.argval, list(stack))
                if name.startswith("JUMP_IF"):
                    stack.pop()
            elif name in _STOPS:
                if name in _FORWARD_JUMPS or name.startswith("JUMP"):
                    saved.setdefault(op.argval, list(stack))
                stack = None
            else:
                stack = None
        except IndexError:
            stack = None
    return _Flow(stores, called)


def _store_target(instructions, index):
    """Index of the load that pushed a STORE_ATTR's object, when the simulation lost it."""
    if index and (instructions[index - 1].opname, instructions[index - 1].arg) in _SWAPS:
        field = instructions[index].argval
        for position in range(index - 2, max(1, index - 64), -1):
            op = instructions[position]
            before = instructions[position - 1]
            if op.opname in _ATTR_LOADS and op.argval == field and (before.opname, before.arg) in _COPIES:
                return position - 2
        return None
    return index - 1 if index else None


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


def _attribute_owner(instructions, index, receiver, flow):
    """``(is_the_agent, dotted name or None)`` for the object a STORE_ATTR writes."""
    owner = flow.stores.get(index)
    if owner is not None:
        return owner.kind == "self" and not owner.attrs, owner.dotted()
    target = _store_target(instructions, index)
    if target is None:
        return False, None
    if _is_receiver(instructions[target], receiver):
        return True, receiver
    return False, _dotted_before(instructions, target, receiver)


def _outside_write_or_shared_draw(instructions, lines, receiver, flow):
    """Constructs that depend on activation order, in instruction order."""
    for index, op in enumerate(instructions):
        name = op.opname
        if name in ("STORE_ATTR", "DELETE_ATTR"):
            own, owner = _attribute_owner(instructions, index, receiver, flow)
            if not own:
                where = f"{owner}.{op.argval}" if owner else f"{op.argval} on another agent or object"
                return _Reason(_OUTSIDE, f"The method sets {where}. {_OWN_FIELDS}", lines[index])
        elif name in ("STORE_SUBSCR", "DELETE_SUBSCR"):
            container = flow.stores.get(index)
            if container is not None and not (container.kind == "self" and len(container.attrs) == 1):
                where = container.dotted() or "another object"
                return _Reason(_OUTSIDE, f"The method assigns an item of {where}. {_OWN_FIELDS}", lines[index])
        elif name in ("STORE_GLOBAL", "DELETE_GLOBAL", "STORE_NAME", "DELETE_NAME"):
            return _Reason(
                _OUTSIDE, f"The method assigns the global variable {op.argval}. {_OWN_FIELDS}", lines[index],
            )
        elif name in ("STORE_DEREF", "DELETE_DEREF"):
            return _Reason(
                _OUTSIDE,
                f"The method assigns the variable {op.argval} of an enclosing function. {_OWN_FIELDS}",
                lines[index],
            )
        elif name in _NAMED_LOADS and op.argval in _SHARED_STREAMS:
            where = _dotted_before(instructions, index, receiver) or op.argval
            return _Reason(
                _SHARED,
                f"The method uses {where}, which draws from a random stream shared by all "
                'agents. Batched methods use keyed draws, such as self.draw("event") < 0.5.',
                lines[index],
            )
        elif (name in _ATTR_LOADS and op.argval in _SCATTERS
              and not (index and _is_receiver(instructions[index - 1], receiver))):
            return _Reason(
                _OUTSIDE, f"The method changes other agents' fields with {op.argval}(). {_OWN_FIELDS}",
                lines[index],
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


def _first_block(instructions, lines):
    """A loop, try, with, match, raise or import, which outranks the calls inside it."""
    for index, op in enumerate(instructions):
        reason = _OP_REASONS.get(op.opname)
        if reason in _BLOCK_REASONS:
            if op.opname == "SETUP_FINALLY":  # Python 3.10: name the except line, as 3.11+ do
                index = next((i for i, handler in enumerate(instructions)
                              if handler.offset == op.argval), index)
            return _unsupported(reason, lines[index])
        if (op.opname in _FORWARD_CONDITIONS or op.opname in _FORWARD_JUMPS) and (
            op.argval is not None and op.argval < op.offset
        ):
            return _unsupported(_LOOP, lines[index])
        # A case that compares a copy of the subject with a literal.
        if ((op.opname, op.arg) in _COPIES and index + 1 < len(instructions)
                and instructions[index + 1].opname in _CONSTANT_LOADS):
            return _unsupported(_MATCH, lines[index])
    return None


def _chain(instructions, index, flow):
    """Follow attribute loads after a base load; stop at a method about to be called.

    A call marker on the base covers the attributes after it, as in
    ``math.exp(x)``: an argument never starts with an attribute load. Python
    3.11 and 3.12 push the NULL of a plain call before the callable, 3.13 and
    later after it. Python 3.10 marks only positional method calls, so the
    simulation supplies the other calls there.
    """
    start, names = index, []
    called = _is_call_load(instructions[index]) or (
        index and instructions[index - 1].opname == "PUSH_NULL"
    )
    while index + 1 < len(instructions) and instructions[index + 1].opname in _ATTR_LOADS:
        index += 1
        names.append(instructions[index].argval)
        if _is_call_load(instructions[index]):
            return index, names, True
    after = index + 1 < len(instructions) and instructions[index + 1].opname == "PUSH_NULL"
    return index, names, bool(called or after or (start, len(names)) in flow.called)


def _global_is_called(op, index, flow):
    if sys.version_info >= (3, 11):
        return _has_null_marker(op)
    # The simulation can lose track; then treat callable builtins as calls.
    return (index, 0) in flow.called or callable(getattr(builtins, op.argval, None))


def _chain_reason(base, index, names, called, receiver, line, flow):
    """Reason for one load chain, or ``None``; the flag marks an allowed call."""
    def calls(name):
        return _unsupported(f"The method calls {name}(). {_ALLOWED_CALLS}", line), False

    if base.opname in _LOCAL_LOADS:
        values = base.argval if type(base.argval) is tuple else (base.argval,)
        local = next((value for value in values if value != receiver), None)
        if local is not None:
            if called:
                return calls(".".join([local, *names]))
            if names:
                return _unsupported(
                    f"The method reads {'.'.join([local, *names])}. Batched methods read only "
                    "the agent's own fields, local variables and literal constants.",
                    line,
                ), False
            return None, False
        if not names:
            return None, False
        dotted = ".".join([receiver, *names])
        if len(names) == 1:
            if called:
                return (None, True) if names[0] == "draw" else calls(dotted)
            return None, False
        if called and len(names) == 2 and names[1] == "push":
            return _unsupported(f"The method calls {dotted}(). {_PUSH_FORM}", line), False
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
    if base.argval == "super":
        return _unsupported(_SUPER, line), False
    dotted = ".".join([base.argval, *names])
    if called or (not names and _global_is_called(base, index, flow)):
        if dotted in ("abs", "min", "max"):
            return None, True
        return calls(dotted)
    return _unsupported(
        f"The method reads the global name {dotted}. Batched methods use literal constants.",
        line,
    ), False


def _first_unsupported(instructions, lines, receiver, flow):
    """The first instruction that no batched form contains."""
    pending_calls = 0
    index = 0
    while index < len(instructions):
        op = instructions[index]
        name = op.opname
        line = lines[index]
        if name in _LOCAL_LOADS or name in _GLOBAL_LOADS or name in _DEREF_LOADS:
            end, names, called = _chain(instructions, index, flow)
            reason, allowed_call = _chain_reason(op, index, names, called, receiver, line, flow)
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
        elif name == "DELETE_FAST":
            return _unsupported(
                f"The method deletes the local variable {op.argval}. Batched methods assign "
                "local variables and leave them.",
                line,
            )
        elif name in ("STORE_SUBSCR", "DELETE_SUBSCR"):
            container = flow.stores.get(index)
            where = container.dotted() if container is not None else None
            if where:
                return _unsupported(
                    f"The method assigns an item of {where}. Batched methods update whole fields.", line,
                )
            return _unsupported(_ITEM, line)
        elif name == "BINARY_OP" or name in _LEGACY_OPERATORS:
            symbol = op.argrepr if name == "BINARY_OP" else _LEGACY_OPERATORS[name]
            if "[" in symbol:
                return _unsupported(_INDEX, line)
            if symbol not in _SCAN_OPERATORS:
                return _unsupported(
                    f"The method uses the {symbol} operator. Batched methods use +, -, *, /, // "
                    "and %.",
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
                f"The if test compares two fields. {_DRAWS} batches when its test compares one "
                "field with a literal constant.",
                line,
            )
        if any(op.opname in _CONSTANT_LOADS and type(op.argval) is not int for op in prefix):
            return _unsupported(
                f"The if test compares {field} with a non-integer constant. {_DRAWS} batches "
                "when its test compares an integer field with an integer constant.",
                line,
            )
    return _unsupported(
        "The if test is not one of the forms that batch in a method that uses self.draw(): "
        "a keyed draw compared with a constant, a Boolean or integer field, or an integer "
        "field (optionally % a constant) compared with an integer constant.",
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
                f"The method sets {field} from the field {source}. {_DRAWS} batches updates "
                "that add a constant to the same field.",
                line,
            )
        if symbol not in _ADDS:
            return _unsupported(
                f"The method updates {field} with an operator other than + or -. {_DRAWS} "
                "batches integer updates that add or subtract a constant.",
                line,
            )
        if len(operand) == 1 and operand[0].opname in _CONSTANT_LOADS:
            value = operand[0].argval
            if type(value) is not int:
                return _unsupported(
                    f"The method adds a non-integer constant to {field}. {_DRAWS} batches integer "
                    "updates of whole numbers, and Float64 fields only in a bounded keyed random walk.",
                    line,
                )
            delta = value if symbol in ("+", "+=") else -value
            if not (_MIN_I64 <= value <= _MAX_I64 and _MIN_I64 <= delta <= _MAX_I64):
                return _unsupported(f"The constant added to {field} is outside the Int64 range.", line)
            return None
        if len(operand) == 2 and _is_receiver(operand[0], receiver) and operand[1].opname == "LOAD_ATTR":
            return _unsupported(
                f"The method adds the field {operand[1].argval} to {field}. {_DRAWS} batches "
                "updates that add or subtract a literal integer constant.",
                line,
            )
    elif all(op.opname in _CONSTANT_LOADS or _is_receiver(op, receiver) for op in segment[:-1]):
        return _unsupported(
            f"The method assigns a new value to {field}. {_DRAWS} batches integer updates "
            f"that add or subtract a constant, as in self.{field} += 1.",
            line,
        )
    return _unsupported(
        f"The update of {field} is not one of the forms that batch with self.draw(): "
        f"self.{field} += constant, "
        f"self.{field} -= constant, or a bounded keyed random walk.",
        line,
    )


def _structure(code, instructions, lines, receiver, plan_length):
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
            f"{_DRAWS} batches with at most one if test.",
            lines[conditions[1]],
        )
    jumps = [i for i, op in enumerate(body) if op.opname in _FORWARD_JUMPS]
    if jumps or (conditions and body[conditions[0]].argval != final):
        target = body[jumps[0]].argval if jumps else body[conditions[0]].argval
        position = next((i for i, op in enumerate(instructions) if op.offset == target), None)
        return _unsupported(
            "The method runs code when its if test is false, in an else branch or after "
            f"the if block. {_DRAWS} batches when its if test has no else and ends the method.",
            lines[position if position is not None else conditions[0]],
        )
    conditioned = bool(conditions)
    if conditioned:
        jump = conditions[0]
        prefix = body[:jump]
        if (_condition_from_instructions(prefix, receiver, False) is None
                and _draw_condition(code, prefix, False) is None):
            return _condition_reason(code, prefix, receiver, lines[jump])
        offset = jump + 1
        body = body[jump + 1:]
        early = _return_size(body)
        if early:
            body = body[:-early]
    else:
        offset = 0

    updates, walks, start = set(), [], 0
    for index, op in enumerate(body):
        if op.opname != "STORE_ATTR":
            continue
        line = lines[offset + index]
        segment = body[start:index + 1]
        field = op.argval
        if field in updates:
            return _unsupported(
                f"The method updates {field} more than once. {_DRAWS} batches when it "
                "updates each field once.",
                line,
            )
        reason = _update_reason(code, segment, receiver, line)
        if reason is not None:
            return reason
        walks.append(_clipped_draw_update(code, segment) is not None)
        updates.add(field)
        start = index + 1
        if len(updates) == 5 and not any(walks):
            return _unsupported(
                f"The method updates more than four fields. {_DRAWS} batches integer updates "
                "of at most four fields.",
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
            lines[0] if lines else code.co_firstlineno,
        )
    if start != len(body):
        return _unsupported(
            f"The statement computes a value without storing it in a field. {_DRAWS} "
            "batches when it contains only field updates and one if test.",
            lines[offset + start],
        )
    limit = 160 if walks[0] else 40
    if plan_length > limit:
        return _unsupported(
            "The method is longer than the batched forms allow.",
            lines[min(limit, len(lines) - 1)],
        )
    return None


def _rule_reason(code, instructions):
    """Why a method without keyed draws is not an own-field rule.

    Methods that call ``self.draw()`` batch only in the draw forms, which
    :func:`_structure` explains.
    """
    if any(op.opname in _ATTR_LOADS and op.argval == "draw" for op in instructions):
        return None
    from ._own_rules import rule_plan

    reason = rule_plan(code)
    return reason if type(reason) is _Reason else _GENERIC


@lru_cache(maxsize=256)
def explain_method(code: CodeType) -> _Reason:
    """Say which construct keeps a method out of the batched forms, and where."""
    try:
        listed = [op for op in dis.get_instructions(code) if op.opname not in _IGNORED_OPS]
        # EXTENDED_ARG only widens the next argument; keep it for the length limit.
        instructions = [op for op in listed if op.opname != "EXTENDED_ARG"]
        lines = _line_numbers(instructions)
        receiver = code.co_varnames[0] if code.co_argcount else None
        flow = _simulate(instructions, receiver)
        return (
            _outside_write_or_shared_draw(instructions, lines, receiver, flow)
            or _signature(code)
            or _first_block(instructions, lines)
            or _first_unsupported(instructions, lines, receiver, flow)
            or _rule_reason(code, instructions)
            or _structure(code, instructions, lines, receiver, len(listed))
            or _GENERIC
        )
    except Exception:  # an explanation must never affect the run
        return _GENERIC
