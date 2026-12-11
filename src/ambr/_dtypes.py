"""Column types for agent-table writes.

AMBER changes a value only when asked to. A write keeps a column's type when
every written value converts to it exactly. Otherwise a whole-column write
gives the column the values' type, and a partial write (a view, ``at[...]``,
``set()``, an agent attribute or a scatter reduction) widens the column to a
type that holds the existing and the new values exactly. When no such type
exists between Boolean, integer, float, datetime and duration types, a
partial write raises :class:`TypeError` rather than truncating, rounding,
wrapping or reinterpreting a value. A Polars expression keeps the type Polars
gives the column when that type holds the kept and the new values exactly,
and otherwise follows the partial-write rule. Lists and arrays of these
types follow the same rule element by element. Writes involving other types
(strings, structs, objects, or lists of them) keep the type Polars chooses.

Exact conversions are between Boolean, integer and float types, between
datetimes or durations of different units with the same time zone, and
between lists or arrays whose elements convert exactly.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import polars as pl

# NumPy has no 128-bit integers, and some Polars versions panic (a
# BaseException) when asked to convert them, so they are never converted.
WIDE_INTEGER_DTYPES = tuple(
    dtype for dtype in (getattr(pl, "Int128", None), getattr(pl, "UInt128", None)) if dtype is not None
)

_NUMPY_DTYPES: Dict[Any, Optional[np.dtype]] = {}


def numpy_dtype(dtype: Any) -> Optional[np.dtype]:
    """The NumPy dtype of a Boolean, integer or float Polars dtype, else None."""
    if dtype in WIDE_INTEGER_DTYPES:
        return None
    if dtype not in _NUMPY_DTYPES:
        try:
            converted = np.dtype(pl.Series("_", [], dtype=dtype).to_numpy().dtype)
        except Exception:
            converted = None
        _NUMPY_DTYPES[dtype] = converted if converted is not None and converted.kind in "biuf" else None
    return _NUMPY_DTYPES[dtype]


def polars_dtype(dtype: Any) -> Any:
    """The Polars dtype of a NumPy Boolean, integer or float dtype."""
    return pl.Series("_", np.empty(0, dtype=np.dtype(dtype))).dtype


def array_exact(xp: Any, values: Any, dtype: Any) -> bool:
    """True when every element of ``values`` converts to ``dtype`` exactly.

    Works on NumPy and CuPy arrays without leaving the device. Only Boolean,
    integer and float types convert. Conversions to an integer type are
    checked by range (and integrality for floats), conversions of integers to
    a float type by converting back within range, and float-to-float or
    to-Boolean conversions by a round trip; no step relies on how a library
    converts an out-of-range float to an integer, which differs between NumPy
    (wraps) and CuPy (saturates).
    """
    source = np.dtype(values.dtype)
    dtype = np.dtype(dtype)
    if source == dtype:
        return True
    if source.kind not in "biuf" or dtype.kind not in "biuf":
        return False
    if values.size == 0:
        return True
    if dtype.kind in "iu":
        if source.kind == "b":
            return True
        info = np.iinfo(dtype)
        if source.kind in "iu":
            # Compared as Python ints: NumPy before 1.25 compares uint64 with
            # an int64 bound in float64, where 2**63 equals 2**63 - 1.
            return int(values.min()) >= info.min and int(values.max()) <= info.max
        if not bool(xp.isfinite(values).all()) or not bool((values == xp.trunc(values)).all()):
            return False
        return bool(values.min() >= float(info.min)) and bool(values.max() < float(info.max) + 1.0)
    with np.errstate(all="ignore"):
        converted = values.astype(dtype)
        if source.kind in "iu":
            info = np.iinfo(source)
            # A float rounded outside the source range cannot come back exactly.
            if not (
                bool(converted.min() >= float(info.min))
                and bool(converted.max() < float(info.max) + 1.0)
            ):
                return False
        back = converted.astype(source)
    same = back == values
    if source.kind == "f":
        same = same | (xp.isnan(back) & xp.isnan(values))
    return bool(same.all())


def _nesting(dtype: Any) -> Optional[tuple]:
    """``(kind, element dtype, width)`` of a List or Array dtype, else None."""
    if isinstance(dtype, pl.List):
        return ("List", dtype.inner, None)
    if isinstance(dtype, pl.Array):
        return ("Array", dtype.inner, dtype.size)
    return None


def _depth(dtype: Any) -> int:
    """How many List or Array levels ``dtype`` has."""
    depth = 0
    nesting = _nesting(dtype)
    while nesting is not None:
        depth += 1
        nesting = _nesting(nesting[1])
    return depth


def _elements(values: pl.Series) -> pl.Series:
    """The elements of a List or Array Series, one level down."""
    try:
        return values.explode(empty_as_null=True)
    except TypeError:  # Polars without empty_as_null
        return values.explode()


def null_elements(values: pl.Series) -> bool:
    """True when a List or Array Series holds a null element at any depth."""
    while _nesting(values.dtype) is not None:
        values = _elements(values.drop_nulls())
        if values.null_count():
            return True
    return False


def _temporal_kind(dtype: Any) -> Optional[str]:
    for kind in ("Datetime", "Duration"):
        base = getattr(pl, kind)
        if dtype == base or isinstance(dtype, base):
            if kind == "Datetime":
                return f"Datetime:{getattr(dtype, 'time_zone', None)}"
            return kind
    return None


def exact_cast(values: pl.Series, dtype: Any) -> Optional[pl.Series]:
    """``values`` cast to ``dtype`` when every value converts exactly, else None.

    Nulls convert to any dtype. Other values convert between Boolean, integer
    and float types without truncation, rounding or wrapping, between any
    integer type and a 128-bit integer type that holds it, and between
    datetimes or durations of different units with the same time zone when no
    precision is lost. ``"1"`` is not converted to ``1``.
    """
    if values.dtype == dtype:
        return values
    if dtype == pl.Null:
        return None
    if values.dtype == pl.Null:
        return values.cast(dtype)
    target_nesting, source_nesting = _nesting(dtype), _nesting(values.dtype)
    if target_nesting is not None or source_nesting is not None:
        # Lists and arrays convert when every element does; Polars casts
        # their elements without a check (``[1.5]`` to List(Int64) is ``[1]``).
        if target_nesting is None or source_nesting is None:
            return None
        if exact_cast(_elements(values), target_nesting[1]) is None:
            return None
        try:
            # A list or array converts to an array only when every length is
            # its width.
            return values.cast(dtype)
        except Exception:
            return None
    if dtype in WIDE_INTEGER_DTYPES:
        source = numpy_dtype(values.dtype)
        if source is not None and source.kind in "biu":
            if dtype == getattr(pl, "UInt128", None) and source.kind == "i":
                present = values.drop_nulls()
                if present.len() and present.min() < 0:
                    return None
            return values.cast(dtype)
        return None
    target = numpy_dtype(dtype)
    source = numpy_dtype(values.dtype)
    if target is not None and source is not None:
        present = values.drop_nulls() if values.null_count() else values
        if not array_exact(np, present.to_numpy(), target):
            return None
        return values.cast(dtype)
    kind = _temporal_kind(values.dtype)
    if kind is not None and kind == _temporal_kind(dtype):
        try:
            converted = values.cast(dtype, strict=True)
            back = converted.cast(values.dtype, strict=True)
        except Exception:
            return None
        return converted if bool(back.eq_missing(values).all()) else None
    return None


def kept_type(values: pl.Series, column_dtype: Any) -> pl.Series:
    """``values`` in the column's dtype when they convert exactly, else unchanged."""
    if column_dtype is None:
        return values
    cast = exact_cast(values, column_dtype)
    return values if cast is None else cast


def _widening_candidates(old: Any, new: Any) -> List[Any]:
    """Types to try, in order, for a column of ``old`` that receives ``new`` values."""
    old_nesting, new_nesting = _nesting(old), _nesting(new)
    if old_nesting is not None and new_nesting is not None:
        elements = _widening_candidates(old_nesting[1], new_nesting[1])
        nested: List[Any] = []
        # An Array column stays an Array when every new list has its width.
        if old_nesting[0] == "Array" and new_nesting[2] in (None, old_nesting[2]):
            nested += [pl.Array(element, old_nesting[2]) for element in elements]
        # A list of the old elements also holds an array of another width
        # and empty or null-only lists.
        return nested + [new, pl.List(old_nesting[1])] + [pl.List(element) for element in elements]
    old_np, new_np = numpy_dtype(old), numpy_dtype(new)
    candidates: List[Any] = [new]
    if old_np is not None and new_np is not None:
        candidates.append(polars_dtype(np.result_type(old_np, new_np)))
        if old_np.kind in "iu" and new_np.kind in "iu" and old_np.kind != new_np.kind:
            wide = getattr(pl, "Int128", None)
            if wide is not None:
                candidates.append(wide)
        candidates.append(pl.Float64)
    return candidates


def _checked(dtype: Any) -> bool:
    """Boolean, integer, float, datetime and duration types, and lists and arrays of them, follow the strict rule."""
    nesting = _nesting(dtype)
    if nesting is not None:
        return _checked(nesting[1])
    return numpy_dtype(dtype) is not None or dtype in WIDE_INTEGER_DTYPES or _temporal_kind(dtype) is not None


def _checked_pair(old: Any, new: Any) -> bool:
    """Both types follow the strict rule and nest equally deep."""
    return _checked(old) and _checked(new) and _depth(old) == _depth(new)


def partial_write_dtype(column: Optional[pl.Series], values: pl.Series, name: str) -> Any:
    """The dtype a column takes when ``values`` are written to some of its rows.

    ``column`` is the current column (None when it does not exist yet). The
    column keeps its dtype when the values convert exactly. Otherwise, when
    both are Boolean, integer, float, datetime or duration types, it takes the
    first type that holds its current values and the new values exactly, and
    :class:`TypeError` is raised when there is none, for example for an
    integer written into a Datetime column, or a fraction written into an
    Int64 column that holds integers beyond 2**53. Lists and arrays of these
    types are checked element by element. For other types (strings, structs,
    objects, lists of these, or lists nested to another depth) the result is
    None: Polars chooses the type, as it always has.
    """
    if column is None or column.dtype == pl.Null:
        return values.dtype
    old = column.dtype
    if values.dtype == old or values.dtype == pl.Null or exact_cast(values, old) is not None:
        return old
    if not _checked_pair(old, values.dtype):
        return None
    present = column.drop_nulls() if column.null_count() else column
    for target in _widening_candidates(old, values.dtype):
        if target == old:
            continue
        if exact_cast(values, target) is not None and exact_cast(present, target) is not None:
            return target
    raise TypeError(
        f"Cannot write {values.dtype} values into the {old} column {name!r} on some rows: "
        f"no column type holds the existing and the new values exactly. Assign the whole "
        f"column, or cast it first, for example model.agents_df = "
        f"model.agents_df.with_columns(pl.col({name!r}).cast(...))."
    )


_NUMBER_KINDS = ("int", "float", "bool")


def _kind(value: Any) -> Optional[str]:
    """``'bool'``, ``'int'``, ``'float'`` or ``'none'`` for a value, else None.

    A list, tuple or NumPy array takes the kind of its elements: ``'float'``
    if any element is a float, else ``'int'`` if any is an integer, and so
    on. Any other element (a string, a datetime) gives None.
    """
    if value is None:
        return "none"
    if isinstance(value, (bool, np.bool_)):
        return "bool"
    if isinstance(value, (int, np.integer)):
        return "int"
    if isinstance(value, (float, np.floating)):
        return "float"
    if isinstance(value, np.ndarray) and value.dtype.kind in "biuf":
        return {"b": "bool", "i": "int", "u": "int", "f": "float"}[value.dtype.kind] if value.size else "none"
    if isinstance(value, (list, tuple, np.ndarray)):
        found = set()
        for item in value:
            kind = _kind(item)
            if kind is None:
                return None
            found.add(kind)
        return next((kind for kind in ("float", "int", "bool") if kind in found), "none")
    return None


def _same(left: Any, right: Any) -> bool:
    """``left == right`` for values and nested lists, with NaN equal to NaN."""
    if isinstance(right, (np.ndarray, np.generic)):
        right = right.tolist()
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        return (
            isinstance(left, (list, tuple))
            and isinstance(right, (list, tuple))
            and len(left) == len(right)
            and all(map(_same, left, right))
        )
    if left == right:
        return True
    return isinstance(left, float) and isinstance(right, float) and left != left and right != right


def _number_leaf(dtype: Any) -> bool:
    """A Boolean, integer or float type, or a list or array of one."""
    nesting = _nesting(dtype)
    while nesting is not None:
        dtype = nesting[1]
        nesting = _nesting(dtype)
    return numpy_dtype(dtype) is not None or dtype in WIDE_INTEGER_DTYPES


def written_series(name: str, values: List[Any]) -> pl.Series:
    """Python values written one by one, as one Series that holds each exactly.

    Polars gives a list of values one inferred type and converts the others
    to it without a check: ``2**53 + 1`` next to ``2.5`` gives Float64 and is
    rounded, and ``2.5`` after a NumPy integer gives Int64 and becomes 2.
    When the values mix Boolean, integer and float numbers, or lists of them,
    and the inferred Series does not hold them, each kind is converted on its
    own and the Series takes the first type that holds them all exactly, as a
    partial write chooses; :class:`TypeError` is raised when there is none.
    Values of other types keep the type Polars infers. NumPy scalars among
    values of other types count as the Python numbers they hold, so the
    type does not depend on the order of the values.
    """
    kinds = set(map(type, values))
    kinds.discard(type(None))
    nested = bool(kinds & {list, tuple, np.ndarray})
    if len(kinds) <= 1 and not nested:
        return pl.Series(name, values, strict=False)
    # NumPy scalars compare through float64, which would hide a rounding, and
    # Polars converts the values after a NumPy scalar to its type: 3 after
    # np.float32(0.5) gives Float32, before it Float64.
    plain = (
        [value.item() if isinstance(value, np.generic) else value for value in values]
        if any(issubclass(kind, np.generic) for kind in kinds)
        else values
    )
    series = pl.Series(name, values if nested else plain, strict=False)
    if not _number_leaf(series.dtype):
        return series
    if np.ndarray in kinds:
        if all(map(_same, series.to_list(), values)):
            return series
    elif series.to_list() == plain:
        return series
    positions: Dict[str, List[int]] = {}
    for index, value in enumerate(values):
        kind = _kind(value)
        if kind is None:
            # Not only numbers: the type Polars infers from Python values.
            return series if plain is values else pl.Series(name, plain, strict=False)
        positions.setdefault(kind, []).append(index)
    parts = []
    nested = bool(kinds & {list, tuple, np.ndarray})
    for kind in _NUMBER_KINDS:
        if kind not in positions:
            continue
        chosen = [values[index] for index in positions[kind]]
        if nested:
            part = pl.Series(name, chosen, strict=False)
            if not all(map(_same, part.to_list(), chosen)):
                raise TypeError(
                    f"A list written to column {name!r} mixes integers and floats that "
                    f"no element type holds exactly; convert its elements first."
                )
        else:
            convert = {"int": int, "float": float, "bool": bool}[kind]
            part = pl.Series(name, [convert(value) for value in chosen], strict=False)
        parts.append((positions[kind], part))
    if not parts:
        return series
    order, joined = parts[0]
    for where, part in parts[1:]:
        try:
            target = partial_write_dtype(joined, part, name)
        except TypeError:
            raise TypeError(
                f"The values written to column {name!r} since the agent table was last "
                f"read include {joined.dtype} and {part.dtype} values that no column type "
                f"holds exactly; convert them to one type before assigning them."
            ) from None
        if target is None:
            return series
        joined = pl.concat([joined.cast(target), part.cast(target)])
        order = order + where
    if "none" in positions:
        joined = pl.concat([joined, pl.Series(name, [None] * len(positions["none"]), dtype=joined.dtype)])
        order = order + positions["none"]
    return joined.gather(np.argsort(np.asarray(order), kind="stable")).alias(name)


def expression_write_dtype(column: pl.Series, new: pl.Series, chosen: Any, name: str) -> Any:
    """The dtype for a column after a Polars expression write, or None to keep ``chosen``.

    ``column`` is the column before the write, ``new`` the expression's values
    on the same rows (null where the row keeps its value), and ``chosen`` the
    type Polars gives the result. That type is kept when it holds the kept
    and the new values exactly, or when the column or the expression is not a
    Boolean, integer, float, datetime or duration type. Otherwise the column
    takes the type of a partial write of the new values (see
    :func:`partial_write_dtype`), which raises :class:`TypeError` when no
    type holds both, or the new values' type when no row keeps a value.
    """
    if (column.dtype == chosen and new.dtype == chosen) or not _checked_pair(column.dtype, new.dtype):
        return None
    written = new.is_not_null()
    kept = column.filter(~written).drop_nulls()
    values = new.filter(written)
    if _checked(chosen) and exact_cast(values, chosen) is not None and (
        not kept.len() or exact_cast(kept, chosen) is not None
    ):
        return None
    # With no kept value, the write replaces the column, as a whole-column
    # write of values does.
    return partial_write_dtype(kept if kept.len() else None, values, name)
