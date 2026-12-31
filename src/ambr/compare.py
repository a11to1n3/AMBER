"""Compare a model's execution modes step by step.

A readable object-oriented step and its vectorised or GPU port share AMBER's
agent table and its keyed draws, so two implementations of the same rule must
leave identical agent columns after every step. :func:`compare_modes` runs the
reference mode and each candidate mode from the same parameters and seed,
reads the agent table after setup and after every step and reports where
they first differ.

The comparison is a test on the runs it is given, not a proof that two
implementations agree on every input. Both implementations must take their
random numbers from keyed draws (:meth:`~ambr.agent.Agent.draw` or
``keyed_uniform``); a shared random stream is consumed in execution order and
makes otherwise identical rules differ. The reference mode calls every agent
method in Python, so comparisons belong to small and medium configurations.
"""

from __future__ import annotations

import copy
import numbers
import random as _random
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import polars as pl

from ._auto_batch import _interpreter_instrumented
from .base import BaseAgent, BaseModel, declared_default
from .execution import ExecutionConfig
from .gpu import GPU_AVAILABLE, _is_cupy_array, to_host

__all__ = [
    "ColumnDifference",
    "StepDifference",
    "ModeComparison",
    "ModeComparisonReport",
    "compare_modes",
]

#: Named execution modes accepted by :func:`compare_modes`.
MODE_SPECS: Dict[str, Dict[str, Any]] = {
    "oop": {"device": "cpu", "mode": "oop", "auto_batch": False},
    "vectorized": {"device": "cpu", "mode": "vectorized", "auto_batch": True},
    "gpu": {"device": "gpu", "mode": "vectorized", "auto_batch": True},
}

_INTEGER_DTYPES = (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64)
#: Integers up to this magnitude convert to float64 without rounding.
_EXACT_FLOAT_INTEGERS = 2 ** 53


@dataclass(frozen=True)
class ColumnDifference:
    """Agents whose value in one column differs between two modes after a step."""

    column: str
    agents: int
    max_abs_error: Optional[float]
    """Largest ``|candidate - reference|`` over the differing agents whose two values
    are both present, for a column that either mode stores as floats (for lists
    or arrays of floats, over the differing elements of lists of equal length).
    ``inf`` when such a pair holds NaN or an infinity. ``None`` for integer,
    Boolean, string and other columns, which must match exactly, and when every
    differing pair has a null."""
    examples: Tuple[Tuple[Any, Any, Any], ...]
    """Up to ``max_examples`` ``(agent_id, reference_value, candidate_value)``."""


@dataclass(frozen=True)
class StepDifference:
    """Everything that differs between two modes after one step."""

    step: int
    """Steps completed when the agent tables were read: 0 is the state after
    setup, before the first step, and 1 the state after the first step."""
    columns: Tuple[ColumnDifference, ...] = ()
    missing_ids: Tuple[Any, ...] = ()
    """Agent identifiers present in the reference but not in the candidate."""
    extra_ids: Tuple[Any, ...] = ()
    """Agent identifiers present in the candidate but not in the reference."""
    state: Tuple[str, ...] = ()
    """Keys of the extra state that differ (see ``state=``)."""
    reference_violations: Tuple[Any, ...] = ()
    """Monitor violations of the reference at this step, when ``check=True``."""
    dtypes: Tuple[Tuple[str, str, str], ...] = ()
    """``(column, reference_dtype, candidate_dtype)`` for columns stored with different types."""
    columns_only_in_reference: Tuple[str, ...] = ()
    columns_only_in_candidate: Tuple[str, ...] = ()
    stopped: str = ""
    """Which mode had ended its run with ``Model.stop`` while the other went on."""

    @property
    def cells(self) -> int:
        return sum(c.agents for c in self.columns)

    def describe(self) -> str:
        parts = [self.stopped] if self.stopped else []
        for name, ref_dtype, cand_dtype in self.dtypes:
            parts.append(f"column {name!r} is {ref_dtype} in the reference and {cand_dtype} in the candidate")
        for c in self.columns:
            err = "" if c.max_abs_error is None else f", max error {c.max_abs_error:.6g}"
            ex = c.examples[0] if c.examples else None
            example = "" if ex is None else f"; e.g. agent {ex[0]}: {ex[1]!r} vs {ex[2]!r}"
            parts.append(f"column {c.column!r}: {c.agents} agents{err}{example}")
        if self.columns_only_in_reference:
            parts.append("columns only in the reference: " + ", ".join(self.columns_only_in_reference))
        if self.columns_only_in_candidate:
            parts.append("columns only in the candidate: " + ", ".join(self.columns_only_in_candidate))
        if self.missing_ids:
            parts.append(f"{len(self.missing_ids)} agents missing from the candidate")
        if self.extra_ids:
            parts.append(f"{len(self.extra_ids)} agents only in the candidate")
        if self.state:
            parts.append("state " + ", ".join(repr(k) for k in self.state))
        return "; ".join(parts) if parts else "no difference"


@dataclass
class ModeComparison:
    """Step-by-step comparison of one candidate mode with the reference."""

    reference: str
    candidate: str
    steps: int
    agreeing_steps: int = 0
    """Steps (of 1 to ``steps``) after which the tables agree."""
    differing_steps: List[int] = field(default_factory=list)
    """Steps after which the tables differ; 0 when they differ after setup."""
    first_difference: Optional[StepDifference] = None
    columns_only_in_reference: Tuple[str, ...] = ()
    """Columns that the reference had after some step and the candidate never had."""
    columns_only_in_candidate: Tuple[str, ...] = ()
    """Columns that the candidate had after some step and the reference never had."""

    @property
    def agree(self) -> bool:
        """True when the agent tables (and extra state) match after setup and every step."""
        return not self.differing_steps and self.agreeing_steps == self.steps

    def describe(self) -> str:
        head = f"{self.candidate} vs {self.reference}: "
        if self.agree:
            return head + ("identical after setup" if self.steps == 0
                           else f"identical after setup and all {self.steps} steps")
        first = self.first_difference
        setup = "setup differs; " if 0 in self.differing_steps else ""
        where = "setup" if first.step == 0 else f"step {first.step}"
        return (head + f"{setup}agree in {self.agreeing_steps} of {self.steps} steps; "
                f"first difference after {where}: {first.describe()}")


class ModeComparisonReport(dict):
    """Mapping from candidate mode name to its :class:`ModeComparison`."""

    def __init__(self, reference: str, steps: int, seed: Any):
        super().__init__()
        #: Name of the reference mode.
        self.reference = reference
        #: Number of steps compared: those of the reference.
        self.steps = steps
        #: Seed shared by every run.
        self.seed = seed
        #: :class:`~ambr.results.RunResults` of every run, keyed by mode name.
        self.results: Dict[str, Any] = {}
        #: Per-step monitor certificates of the reference, when ``check=True``.
        self.certificates: List[Any] = []
        #: Caveats found while comparing (for example a shared random stream).
        self.notes: List[str] = []

    @property
    def agree(self) -> bool:
        """True when every candidate agrees with the reference after setup and every step."""
        return all(c.agree for c in self.values())

    def describe(self) -> str:
        lines = [f"Reference {self.reference}, {self.steps} steps, seed {self.seed}"]
        lines += ["  " + c.describe() for c in self.values()]
        lines += ["  note: " + n for n in self.notes]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.describe()

    def __repr__(self) -> str:
        return f"<ModeComparisonReport agree={self.agree} {dict.__repr__(self)}>"


def _resolve_mode(spec: Union[str, Mapping[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    if isinstance(spec, str):
        key = spec.lower().strip()
        if key not in MODE_SPECS:
            raise ValueError(f"unknown mode {spec!r}; use one of {sorted(MODE_SPECS)} or a dict "
                             "with 'device', 'mode' and 'auto_batch'")
        return key, dict(MODE_SPECS[key])
    if isinstance(spec, Mapping):
        cfg = {"device": "cpu", "mode": "vectorized", "auto_batch": True}
        unknown = set(spec) - set(cfg) - {"name"}
        if unknown:
            raise ValueError(f"unknown mode keys {sorted(unknown)}")
        cfg.update({k: v for k, v in spec.items() if k != "name"})
        cfg["device"], cfg["mode"] = str(cfg["device"]).lower(), str(cfg["mode"]).lower()
        cfg["auto_batch"] = bool(cfg["auto_batch"])
        name = spec.get("name") or f"{cfg['device']}/{cfg['mode']}" + ("" if cfg["auto_batch"] else "/no-batch")
        return str(name), cfg
    raise TypeError(f"a mode is a name or a dict, not {type(spec).__name__}")


# --- comparing values ---------------------------------------------------------

def _host_value(value: Any) -> np.ndarray:
    return np.asarray(to_host(value))


def _is_array(value: Any) -> bool:
    return isinstance(value, np.ndarray) or _is_cupy_array(value)


def _is_float(value: Any) -> bool:
    return isinstance(value, (float, np.floating))


def _arrays_equal(x: Any, y: Any, seen: set) -> bool:
    hx, hy = _host_value(x), _host_value(y)
    if hx.shape != hy.shape:
        return False
    if hx.dtype.kind in "biufc" and hy.dtype.kind in "biufc":
        return bool(np.array_equal(hx, hy, equal_nan=hx.dtype.kind in "fc" or hy.dtype.kind in "fc"))
    return all(_values_equal(p, q, seen) for p, q in zip(hx.ravel().tolist(), hy.ravel().tolist()))


def _values_equal(x: Any, y: Any, seen: Optional[set] = None) -> bool:
    """Equality of Python values from two runs (Object cells, ``state=`` values).

    The runs build separate objects, so identity cannot decide. Agents are
    equal when they have the same class and id, the models of the two runs
    are equal when they have the same class, arrays and Polars frames compare
    by value, NaN matches NaN, lists, tuples and dicts compare item by item,
    and an object whose class does not define ``__eq__`` compares its type
    and attributes. Every other value uses ``==``.
    """
    if x is y:
        return True
    if x is None or y is None:
        return False
    if isinstance(x, BaseAgent) or isinstance(y, BaseAgent):
        return type(x) is type(y) and getattr(x, "id", None) == getattr(y, "id", None)
    if isinstance(x, BaseModel) or isinstance(y, BaseModel):
        return type(x) is type(y)
    if _is_array(x) or _is_array(y):
        return _is_array(x) and _is_array(y) and _arrays_equal(x, y, seen if seen is not None else set())
    if isinstance(x, (pl.DataFrame, pl.Series)) or isinstance(y, (pl.DataFrame, pl.Series)):
        return type(x) is type(y) and x.equals(y)
    if _is_float(x) and _is_float(y) and x != x and y != y:
        return True
    seen = set() if seen is None else seen
    pair = (id(x), id(y))
    if pair in seen:  # a cycle: equal unless another part differs
        return True
    if type(x) is type(y) and isinstance(x, (list, tuple)):
        seen.add(pair)
        return len(x) == len(y) and all(_values_equal(p, q, seen) for p, q in zip(x, y))
    if type(x) is type(y) and isinstance(x, dict):
        seen.add(pair)
        return x.keys() == y.keys() and all(_values_equal(x[k], y[k], seen) for k in x)
    cls = type(x)
    if cls is type(y) and cls.__eq__ is object.__eq__ and hasattr(x, "__dict__"):
        seen.add(pair)
        return _values_equal(vars(x), vars(y), seen)
    try:
        return bool(x == y)
    except Exception:
        return False


class _Copier:
    """Deep copies of values that a later step could change in place.

    A copy keeps the model, its agents and its random streams by identity,
    so a value that refers to an agent does not copy the model. A value that
    cannot be copied is kept as it is and named in ``notes``.
    """

    def __init__(self, notes: Dict[str, None]):
        self.notes = notes
        self._model: Any = None
        self._memo: Optional[Dict[int, Any]] = None

    def begin(self, model) -> None:
        """Start an observation of ``model``; objects it holds are not copied."""
        self._model, self._memo = model, None

    def __call__(self, value: Any, where: str) -> Any:
        if value is None or type(value) in (bool, int, float, complex, str, bytes):
            return value
        if self._memo is None:
            model = self._model
            self._memo = dict(model._replay_anchors()) if hasattr(model, "_replay_anchors") else {}
        try:
            return copy.deepcopy(value, self._memo)
        except Exception as exc:
            self.notes[(
                f"{where} holds a {type(value).__name__} that cannot be copied "
                f"({type(exc).__name__}: {exc}); the object itself is kept, so a change "
                "made to it in a later step also changes the value kept for an earlier step."
            )] = None
            return value


def _kind(dtype: Any) -> str:
    if dtype == pl.Object:
        return "object"
    if isinstance(dtype, (pl.List, pl.Array)):
        inner = getattr(dtype, "inner", None)
        return "float_list" if inner is not None and inner.is_float() else "other"
    if dtype == pl.Boolean:
        return "bool"
    if dtype in _INTEGER_DTYPES:
        return "int"
    if dtype.is_float():
        return "float"
    return "other"


def _integer_values(series: pl.Series) -> np.ndarray:
    """Integer or Boolean values as int64 or uint64 (nulls as 0), without rounding."""
    if series.dtype == pl.Boolean:
        series = series.cast(pl.UInt8)
    values = series.fill_null(0).to_numpy()
    return values.astype(np.uint64 if values.dtype.kind == "u" else np.int64, copy=False)


def _integers_equal(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    if x.dtype == y.dtype:
        return x == y
    signed, unsigned = (x, y) if x.dtype.kind == "i" else (y, x)
    return (signed >= 0) & (signed.astype(np.uint64) == unsigned)


def _float_integer_gap(f: np.ndarray, i: np.ndarray) -> np.ndarray:
    """``|f - i|`` for float64 ``f`` and int64 or uint64 ``i``.

    Integers of magnitude 2**53 or more do not convert to float64 exactly, so
    their gap is computed from the exact difference instead.
    """
    approx = i.astype(np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        gap = np.abs(f - approx)
    for k in np.flatnonzero((np.abs(approx) >= _EXACT_FLOAT_INTEGERS) & np.isfinite(f)):
        gap[k] = float(abs(Fraction(float(f[k])) - int(i[k])))
    return gap


def _numeric_difference(a: pl.Series, b: pl.Series, atol: float, rtol: float
                        ) -> Tuple[np.ndarray, Optional[float]]:
    """Differing rows of two numeric columns, at least one stored as floats."""
    a_null, b_null = a.is_null().to_numpy(), b.is_null().to_numpy()
    both = ~a_null & ~b_null
    a_float, b_float = _kind(a.dtype) == "float", _kind(b.dtype) == "float"
    if a_float and b_float:
        x, y = a.cast(pl.Float64).to_numpy(), b.cast(pl.Float64).to_numpy()
        with np.errstate(invalid="ignore", over="ignore"):
            gap = np.abs(x - y)
        same = (x == y) | (np.isnan(x) & np.isnan(y))
        scale = np.abs(x)
    else:
        f, i = (b, a) if a_float is False else (a, b)
        fv, iv = f.cast(pl.Float64).to_numpy(), _integer_values(i)
        gap = _float_integer_gap(fv, iv)
        same = gap == 0
        scale = np.abs(a.cast(pl.Float64).to_numpy())
    if atol or rtol:
        with np.errstate(invalid="ignore", over="ignore"):
            same = same | (gap <= atol + rtol * scale)
    differ = (a_null ^ b_null) | (both & ~same)
    gaps = gap[differ & both]
    error = None
    if gaps.size:
        gaps = np.where(np.isnan(gaps), np.inf, gaps)
        error = float(gaps.max())
    return differ, error


def _explode(series: pl.Series) -> pl.Series:
    try:
        return series.explode(empty_as_null=False)
    except TypeError:  # Polars without the argument; the lists here are never empty
        return series.explode()


def _float_list_difference(a: pl.Series, b: pl.Series, atol: float, rtol: float
                           ) -> Tuple[np.ndarray, Optional[float]]:
    """Differing rows of two columns of float lists or arrays, element by element."""
    a, b = a.cast(pl.List(pl.Float64)), b.cast(pl.List(pl.Float64))
    a_null, b_null = a.is_null().to_numpy(), b.is_null().to_numpy()
    a_len, b_len = a.list.len().fill_null(0).to_numpy(), b.list.len().fill_null(0).to_numpy()
    both = ~a_null & ~b_null
    differ = (a_null ^ b_null) | (both & (a_len != b_len))
    rows = both & (a_len == b_len) & (a_len > 0)
    if not rows.any():
        return differ, None
    mask = pl.Series(rows)
    elements, error = _numeric_difference(_explode(a.filter(mask)), _explode(b.filter(mask)), atol, rtol)
    owner = np.repeat(np.flatnonzero(rows), a_len[rows])
    differ[owner[elements]] = True
    return differ, error


def _column_difference(a: pl.Series, b: pl.Series, atol: float, rtol: float
                       ) -> Tuple[np.ndarray, Optional[float]]:
    """Rows where two aligned columns differ, and the max error for float columns."""
    ka, kb = _kind(a.dtype), _kind(b.dtype)
    if ka == kb == "float_list":
        return _float_list_difference(a, b, atol, rtol)
    if "object" not in (ka, kb):
        if "float" in (ka, kb) and {ka, kb} <= {"float", "int", "bool"}:
            return _numeric_difference(a, b, atol, rtol)
        if a.dtype == b.dtype:
            try:
                return a.ne_missing(b).to_numpy().astype(bool, copy=False), None
            except Exception:
                pass
        elif {ka, kb} <= {"int", "bool"}:
            a_null, b_null = a.is_null().to_numpy(), b.is_null().to_numpy()
            same = _integers_equal(_integer_values(a), _integer_values(b))
            return (a_null ^ b_null) | (~a_null & ~b_null & ~same), None
    differ = np.array([not _values_equal(x, y) for x, y in zip(a.to_list(), b.to_list())], dtype=bool)
    return differ, None


def _align(ref: pl.DataFrame, cand: pl.DataFrame
           ) -> Tuple[pl.DataFrame, pl.DataFrame, Tuple[Any, ...], Tuple[Any, ...]]:
    """Pair the rows of two agent tables by agent id, whatever their row order."""
    rid, cid = ref["id"], cand["id"]
    if rid.dtype == cid.dtype:
        if rid.len() == cid.len() and rid.equals(cid):
            return ref, cand, (), ()
        if rid.dtype.is_numeric():
            ri, ci = rid.to_numpy(), cid.to_numpy()
            ro, co = np.argsort(ri, kind="stable"), np.argsort(ci, kind="stable")
            if ri.size == ci.size and np.array_equal(ri[ro], ci[co]):
                return ref[ro], cand[co], (), ()
    # Different agent sets (or id types): pair the k-th row of each id.
    rows: Dict[Any, List[int]] = {}
    for pos, key in enumerate(cid.to_list()):
        rows.setdefault(key, []).append(pos)
    used: Dict[Any, int] = {}
    ref_rows, cand_rows, missing = [], [], []
    for pos, key in enumerate(rid.to_list()):
        found, k = rows.get(key), used.get(key, 0)
        if found is not None and k < len(found):
            ref_rows.append(pos)
            cand_rows.append(found[k])
            used[key] = k + 1
        else:
            missing.append(key)
    extra = [key for key, found in rows.items() for _ in range(len(found) - used.get(key, 0))]
    return ref[ref_rows], cand[cand_rows], _sorted(missing), _sorted(extra)


def _compare_tables(ref: pl.DataFrame, cand: pl.DataFrame, atol: float, rtol: float, max_examples: int,
                    copy_value: Optional[Callable[[Any, str], Any]] = None):
    """Compare two agent tables after the same step, matching agents by id.

    ``copy_value`` copies the candidate's example values of Object columns, so
    that a later step cannot change them.
    """
    shared = [c for c in ref.columns if c in cand.columns]
    only_ref = tuple(c for c in ref.columns if c not in cand.columns)
    only_cand = tuple(c for c in cand.columns if c not in ref.columns)
    dtypes = tuple((c, str(ref[c].dtype), str(cand[c].dtype)) for c in shared
                   if ref[c].dtype != cand[c].dtype)
    ref, cand, missing, extra = _align(ref, cand)
    ids = ref["id"]
    columns = []
    for name in shared:
        if name == "id":
            continue
        a, b = ref[name], cand[name]
        differ, error = _column_difference(a, b, atol, rtol)
        count = int(differ.sum())
        if count:
            pick = np.flatnonzero(differ)[:max_examples].tolist()
            if copy_value is not None and b.dtype == pl.Object:
                examples = tuple((ids[i], a[i], copy_value(b[i], f"column {name!r}")) for i in pick)
            else:
                examples = tuple((ids[i], a[i], b[i]) for i in pick)
            columns.append(ColumnDifference(name, count, error, examples))
    return tuple(columns), dtypes, only_ref, only_cand, missing, extra


def _arrays_differ(x: np.ndarray, y: np.ndarray, atol: float, rtol: float) -> bool:
    if x.shape != y.shape or x.dtype != y.dtype:
        return True
    if x.dtype.kind in "fc":
        if atol or rtol:
            return not np.allclose(y, x, rtol=rtol, atol=atol, equal_nan=True)
        return not np.array_equal(x, y, equal_nan=True)
    if x.dtype.kind == "O":
        return not all(_values_equal(p, q) for p, q in zip(x.ravel().tolist(), y.ravel().tolist()))
    return not np.array_equal(x, y)


def _state_value(value: Any, copier: Optional[_Copier], where: str) -> Any:
    """A ``state=`` value as kept for comparison.

    Arrays are kept on the host, numbers as 0-d arrays and lists of numbers or
    strings as arrays. Other values (dicts, ragged lists, objects) are kept as
    values; ``copier`` copies them for the reference, whose values are compared
    after later steps have run.
    """
    if _is_cupy_array(value):
        return np.asarray(to_host(value))
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "O":
            return copier(value, where) if copier is not None else value
        return value.copy() if copier is not None else value
    if isinstance(value, (bool, int, float, complex, np.generic)):
        return np.asarray(value)
    if isinstance(value, (list, tuple)):
        try:
            array = np.asarray(value)
        except (ValueError, TypeError):
            array = None
        if array is not None and array.dtype.kind in "biufcUSmM":
            return array
    return copier(value, where) if copier is not None else value


def _state_differs(x: Any, y: Any, atol: float, rtol: float) -> bool:
    if (isinstance(x, np.ndarray) and isinstance(y, np.ndarray)
            and x.dtype.kind != "O" and y.dtype.kind != "O"):
        return _arrays_differ(x, y, atol, rtol)
    return not _values_equal(x, y)


def _compare_state(ref: Mapping[str, Any], cand: Mapping[str, Any], atol: float, rtol: float) -> Tuple[str, ...]:
    """Keys of extra state that differ. Arrays of different shape or dtype differ;
    float arrays use the tolerance and every other value must be equal."""
    differing = []
    for key in sorted(set(ref) | set(cand), key=str):
        if key not in ref or key not in cand or _state_differs(ref[key], cand[key], atol, rtol):
            differing.append(key)
    return tuple(differing)


def _sorted(values) -> Tuple[Any, ...]:
    try:
        return tuple(sorted(values))
    except TypeError:
        return tuple(sorted(values, key=str))


# --- running the modes --------------------------------------------------------

def _read_agents(model) -> pl.DataFrame:
    """Read the agent table as a step observer, without exposing it to the model.

    ``_agents_frame`` flushes pending writes and copies changed GPU columns to
    the host, as any read does. It also records the returned frame as exposed
    to user code, so that later operations check it for in-place edits; the
    observer does not edit it, so that record is put back and the observed run
    continues as an unobserved one would.
    """
    execution = model._execution
    exposed = execution.exposed_frame if execution is not None else None
    state = model.__dict__
    exposed_id = state.get("_exposed_agents_frame_id")
    frame = model._agents_frame()
    if execution is not None:
        execution.exposed_frame = exposed
    if exposed_id is None:
        state.pop("_exposed_agents_frame_id", None)
    else:
        state["_exposed_agents_frame_id"] = exposed_id
    return frame


def _snapshot(model, columns, state, copier: Optional[_Copier] = None
              ) -> Tuple[pl.DataFrame, Optional[Dict[str, Any]]]:
    """The agent table (and ``state=`` values) after a step.

    The reference passes a ``copier``: its tables are compared after later
    steps have run, so Object cells and mutable state values are copied when
    read. Polars columns of other types cannot be changed in place, so a table
    without Object columns is kept without copying.
    """
    reference = copier is not None
    if reference:
        copier.begin(model)
    frame = _read_agents(model)
    if columns is not None:
        keep = ["id"] + [c for c in columns if c in frame.columns]
    else:
        keep = list(frame.columns)
    table = frame.select(keep)
    if reference:
        objects = [name for name, dtype in table.schema.items() if dtype == pl.Object]
        if objects:
            table = table.with_columns([
                pl.Series(name, [copier(v, f"column {name!r}") for v in table[name].to_list()],
                          dtype=pl.Object)
                for name in objects
            ])
    extra = None
    if state is not None:
        extra = {k: _state_value(v, copier, f"state {k!r}") for k, v in dict(state(model)).items()}
    return table, extra


def _resolved_step_hook(model: Any, mode: str) -> Any:
    """The underlying step function ``model`` dispatches in ``mode``."""
    from .model import Model

    if mode == "oop":
        fn = model.step_oop
        if getattr(fn, "__func__", None) is Model.step_oop:
            fn = model.step
    else:
        fn = model.step_vectorized
        if getattr(fn, "__func__", None) is Model.step_vectorized:
            step = model.step
            fn = model.step_oop if getattr(step, "__func__", None) is Model.step else step
    return getattr(fn, "__func__", fn)


def _run(factory: Callable[[], Any], name: str, cfg: Dict[str, Any], steps: int, contract: str,
         on_step: Callable[[Any], None], seed: Any = None):
    model = factory()
    if seed is not None and getattr(model, "_keyed_seed", seed) != seed:
        raise ValueError(
            "The factory builds models with different keyed seeds, so their draws cannot match. "
            "Give the model a fixed 'seed' parameter.")
    config = ExecutionConfig(device=cfg["device"], mode=cfg["mode"])
    if model._fast_path_is_eligible(config, contract, getattr(model, "_run_gpu_fast", None),
                                    getattr(model, "_setup_gpu_fast", None)):
        raise RuntimeError(
            "This model approves an optimised GPU loop, which does not expose per-step state. "
            "Compare the general GPU path, which runs when no approval is given.")
    if cfg["device"] == "gpu":
        model.gpu(mode=cfg["mode"])
    else:
        model.cpu(mode=cfg["mode"])
    model._step_observers.append(on_step)
    try:
        results = model.run(steps=steps, contract=contract, auto_batch=cfg["auto_batch"])
    except Exception as exc:
        if hasattr(exc, "add_note"):
            exc.add_note(f"raised while compare_modes ran mode {name!r}")
        raise
    finally:
        model._step_observers.remove(on_step)
    return model, results


def _record_stop(comp: ModeComparison, step: int, stopped: str) -> None:
    """Note ``step`` as a difference: only one of the two modes ran it."""
    comp.differing_steps.append(step)
    if comp.first_difference is None:
        comp.first_difference = StepDifference(step, stopped=stopped)


def compare_modes(
    model: Union[type, Callable[[], Any]],
    parameters: Optional[Mapping[str, Any]] = None,
    against: Union[str, Mapping[str, Any], Iterable[Union[str, Mapping[str, Any]]]] = ("vectorized",),
    *,
    reference: Union[str, Mapping[str, Any]] = "oop",
    steps: Optional[int] = None,
    columns: Optional[Sequence[str]] = None,
    atol: float = 0.0,
    rtol: float = 0.0,
    state: Optional[Callable[[Any], Mapping[str, Any]]] = None,
    check: bool = False,
    max_examples: int = 5,
) -> ModeComparisonReport:
    """Run a model in a reference mode and in candidate modes, and compare them step by step.

    Each run starts from a fresh model built from the same ``parameters`` and
    seed. After setup (reported as step 0) and after every step, the agent
    table of each candidate is compared with the reference's table at the same
    point, agent by agent (rows are paired by agent id, whatever their order)
    and column by column:

    * integer, Boolean, string and other non-float values must match exactly,
      including integers above 2**53 and between integer types of different
      width or sign;
    * float columns must satisfy ``|candidate - reference| <= atol + rtol * |reference|``
      (exactly equal with the default tolerances); NaN matches NaN. Lists and
      arrays of floats must have the same length and use the tolerance element
      by element; deeper nesting and structs compare exactly;
    * a null matches only a null, so a null and NaN differ;
    * a column stored with a different dtype in the candidate (for example
      ``Int64`` and ``Float64``) differs even when its values are equal, and its
      values are compared as above;
    * a column present in one table only, and an agent present in one table
      only, differ;
    * cells of ``Object`` columns compare by value: agents by class and id,
      objects without ``__eq__`` by their attributes. The reference's cells
      are copied when read, so a later change in place does not alter them.

    Args:
        model: a :class:`~ambr.model.Model` subclass, called as ``model(parameters)``,
            or a zero-argument factory returning a new model.
        parameters: model parameters. When they give no ``seed``, the runs use
            the default seed that the class declares in ``params``, or else a
            random seed, so that every run uses the same keyed draws.
        against: candidate mode or modes: ``'vectorized'`` (CPU, automatic batching
            on), ``'gpu'`` (GPU, vectorised), ``'oop'``, or a dict with ``device``,
            ``mode``, ``auto_batch`` and an optional ``name``.
        reference: the reference mode, by default ``'oop'``: every agent method
            runs in Python with automatic batching off.
        steps: steps to run, by default ``parameters['steps']`` or 100.
        columns: agent columns to compare (the ``id`` column is always used to
            pair agents). By default every column of either table. A listed
            column must be in the reference table after setup or some step;
            when it is in one table only at a step, that step differs.
        atol, rtol: absolute and relative tolerance for float columns and float
            arrays in ``state``.
        state: optional ``callable(model) -> mapping`` of extra values to compare
            after setup and after every step, such as an environment grid held by model code.
            Arrays must have the same shape and dtype; float arrays use the
            tolerance and other arrays must match exactly. Other values are
            compared by value, and the reference's are copied when read.
        check: run the reference with ``contract='check'`` and attach the monitor's
            violations at the first differing step. A shared random stream in the
            reference is reported in ``notes``.
        max_examples: example agents kept per differing column.

    When the reference ends its run early with :meth:`~ambr.model.Model.stop`,
    its steps up to there are compared. A candidate that stops after another
    step, or not at all, differs from the step after the earlier stop.

    Returns:
        :class:`ModeComparisonReport` mapping each candidate name to a
        :class:`ModeComparison`; ``report.agree`` is True when all candidates match
        the reference after setup and after every step.

    The comparison is a test on the runs it is given, not a proof of equivalence.
    """
    params = dict(parameters or {})
    if isinstance(model, type):
        if parameters is None:
            raise TypeError("pass the model parameters when `model` is a class")
        if "seed" not in params:
            params["seed"] = declared_default(model, "seed")
        if params.get("seed") is None:
            params["seed"] = _random.getrandbits(63)
        cls = model
        factory = lambda: cls(dict(params))  # noqa: E731
        seed = params["seed"]
    else:
        factory = model
        seed = None
    if steps is None:
        steps = params.get("steps", 100)
    if isinstance(steps, bool) or not isinstance(steps, numbers.Integral):
        raise TypeError(f"steps must be an integer, not {steps!r}")
    steps = int(steps)
    if steps < 0:
        raise ValueError(f"steps must be zero or more, not {steps}")
    if atol < 0 or rtol < 0:
        raise ValueError("atol and rtol must be zero or more")
    if max_examples < 0:
        raise ValueError("max_examples must be zero or more")
    if columns is not None:
        columns = [c for c in columns if c != "id"]
    candidates = [against] if isinstance(against, (str, Mapping)) else list(against)
    if not candidates:
        raise ValueError("give at least one candidate mode")
    ref_name, ref_cfg = _resolve_mode(reference)
    resolved = [_resolve_mode(c) for c in candidates]
    names = [n for n, _ in resolved]
    if len(set(names)) != len(names) or ref_name in names or any(cfg == ref_cfg for _, cfg in resolved):
        raise ValueError("candidate modes must differ from each other and from the reference")
    for _, cfg in [(ref_name, ref_cfg)] + resolved:
        if cfg["device"] == "gpu" and not GPU_AVAILABLE:
            raise RuntimeError("a GPU mode was requested but CuPy with a CUDA device is not available")

    report = ModeComparisonReport(ref_name, steps, seed)
    ref_tables: List[pl.DataFrame] = []
    ref_state: List[Optional[Dict[str, Any]]] = []
    copy_notes: Dict[str, None] = {}
    ref_copier = _Copier(copy_notes)

    def record_reference(m):
        table, extra = _snapshot(m, columns, state, ref_copier)
        ref_tables.append(table)
        ref_state.append(extra)

    instrumented = _interpreter_instrumented()
    if instrumented and any(cfg["auto_batch"] for _, cfg in [(ref_name, ref_cfg)] + resolved):
        report.notes.append(
            "A tracer or profiler is active (for example coverage or a debugger), so automatic "
            "batching is off: modes that differ only in auto_batch run the same Python loop.")
    ref_model, ref_results = _run(factory, ref_name, ref_cfg, steps, "check" if check else "off",
                                  record_reference)
    report.results[ref_name] = ref_results
    ref_step_hook = _resolved_step_hook(ref_model, ref_cfg["mode"])
    ref_auto = (getattr(ref_results, "info", None) or {}).get("auto_batch") or {}
    ref_batches = int(ref_auto.get("batches", 0))
    if report.seed is None:
        report.seed = getattr(ref_model, "_keyed_seed", None)
    ref_cols = set().union(*(t.columns for t in ref_tables)) if ref_tables else set()
    if columns is not None:
        absent = [c for c in columns if c not in ref_cols]
        if absent:
            raise ValueError(f"columns {absent} are not in the agent table of mode {ref_name!r}")
    ref_stopped = ref_model._stop_requested and 0 < len(ref_tables) <= steps
    if len(ref_tables) != steps + 1 and not ref_stopped:
        raise RuntimeError(f"the reference ran {max(len(ref_tables) - 1, 0)} observable steps "
                           f"instead of {steps}")
    if ref_stopped:
        ran = len(ref_tables) - 1
        report.notes.append(f"The reference stopped after step {ran} of {steps}.")
        steps = report.steps = ran
    if check:
        report.certificates = list(getattr(ref_model, "contract_certificates", []) or [])
        if any(v.kind == "premise_p3_violation" for c in report.certificates for v in c.violations):
            report.notes.append(
                "The reference draws from a shared random stream (premise P3). Modes that consume it "
                "in a different order cannot agree; use Agent.draw for keyed draws.")
    violations_at = {c.step + 1: tuple(c.violations) for c in report.certificates}
    cand_copier = _Copier(copy_notes)

    for name, cfg in resolved:
        comp = ModeComparison(reference=ref_name, candidate=name, steps=steps)
        seen_cols: set = set()

        observed = [0]

        def compare_step(m, comp=comp, seen_cols=seen_cols, name=name, observed=observed):
            k = observed[0]  # 0 is the state after setup, k the state after step k
            observed[0] += 1
            if k >= len(ref_tables):
                if not ref_stopped:
                    raise RuntimeError(f"mode {name!r} ran more steps than the reference")
                _record_stop(comp, k, f"the reference stopped after step {steps} "
                                      "and the candidate did not")
                return
            table, extra = _snapshot(m, columns, state)
            seen_cols.update(table.columns)
            copy_example = None
            if comp.first_difference is None:
                cand_copier.begin(m)
                copy_example = cand_copier
            diffs, dtypes, only_ref, only_cand, missing, extra_ids = _compare_tables(
                ref_tables[k], table, atol, rtol, max_examples, copy_example)
            state_diff = _compare_state(ref_state[k], extra, atol, rtol) if state is not None else ()
            if diffs or dtypes or only_ref or only_cand or missing or extra_ids or state_diff:
                comp.differing_steps.append(k)
                if comp.first_difference is None:
                    comp.first_difference = StepDifference(
                        k, diffs, missing, extra_ids, state_diff,
                        violations_at.get(k, ()), dtypes, only_ref, only_cand)
            elif k:
                comp.agreeing_steps += 1

        # One step more than a reference that stopped shows whether the
        # candidate stops there too.
        cand_model, results = _run(factory, name, cfg, steps + ref_stopped, "off", compare_step,
                                   seed=report.seed)
        report.results[name] = results
        cand_auto = (getattr(results, "info", None) or {}).get("auto_batch") or {}
        cand_batches = int(cand_auto.get("batches", 0))
        if (
            not instrumented
            and steps > 0
            and cfg["device"] == ref_cfg["device"]
            and (cfg["auto_batch"] or ref_cfg["auto_batch"])
            and ref_batches == 0
            and cand_batches == 0
            and _resolved_step_hook(cand_model, cfg["mode"]) is ref_step_hook
        ):
            fallbacks = (cand_auto if cfg["auto_batch"] else ref_auto).get("fallbacks") or []
            kinds = list(
                dict.fromkeys(
                    str(fb["kind"])
                    for fb in fallbacks
                    if isinstance(fb, Mapping) and fb.get("kind")
                )
            )
            if kinds:
                report.notes.append(
                    f"Mode {name!r} shares the same step method as {ref_name!r} and ran 0 automatic "
                    f"batches (fallback: {', '.join(kinds)}), so both runs executed the Python loop."
                )
            else:
                report.notes.append(
                    f"Mode {name!r} shares the same step method as {ref_name!r} and ran 0 automatic "
                    "batches, so both runs executed the same step code."
                )
        if cand_model._stop_requested and 0 < observed[0] <= steps:
            _record_stop(comp, observed[0], f"the candidate stopped after step {observed[0] - 1} "
                                            "and the reference did not")
        elif observed[0] not in (steps + 1, steps + 1 + ref_stopped):
            raise RuntimeError(f"mode {name!r} ran {max(observed[0] - 1, 0)} observable steps "
                               f"instead of {steps}")
        comp.columns_only_in_reference = tuple(sorted(ref_cols - seen_cols))
        comp.columns_only_in_candidate = tuple(sorted(seen_cols - ref_cols))
        report[name] = comp
    report.notes.extend(copy_notes)
    return report
