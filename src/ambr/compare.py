"""Compare a model's execution modes step by step.

A readable object-oriented step and its vectorised or GPU port share AMBER's
agent table and its keyed draws, so two implementations of the same rule must
leave identical agent columns after every step. :func:`compare_modes` runs the
reference mode and each candidate mode from the same parameters and seed,
reads the agent table after every step and reports where they first differ.

The comparison is a test on the runs it is given, not a proof that two
implementations agree on every input. Both implementations must take their
random numbers from keyed draws (:meth:`~ambr.agent.Agent.draw` or
``keyed_uniform``); a shared random stream is consumed in execution order and
makes otherwise identical rules differ. The reference mode calls every agent
method in Python, so comparisons belong to small and medium configurations.
"""

from __future__ import annotations

import math
import random as _random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import polars as pl

from .gpu import GPU_AVAILABLE, to_host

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

_FLOAT_DTYPES = (pl.Float32, pl.Float64)


@dataclass(frozen=True)
class ColumnDifference:
    """Agents whose value in one column differs between two modes after a step."""

    column: str
    agents: int
    max_abs_error: Optional[float]
    examples: Tuple[Tuple[Any, Any, Any], ...]
    """Up to ``max_examples`` ``(agent_id, reference_value, candidate_value)``."""


@dataclass(frozen=True)
class StepDifference:
    """Everything that differs between two modes after one step."""

    step: int
    """Steps completed when the agent tables were read (1 is the first step)."""
    columns: Tuple[ColumnDifference, ...] = ()
    missing_ids: Tuple[Any, ...] = ()
    """Agent identifiers present in the reference but not in the candidate."""
    extra_ids: Tuple[Any, ...] = ()
    """Agent identifiers present in the candidate but not in the reference."""
    state: Tuple[str, ...] = ()
    """Keys of the extra state that differ (see ``state=``)."""
    reference_violations: Tuple[Any, ...] = ()
    """Monitor violations of the reference at this step, when ``check=True``."""

    @property
    def cells(self) -> int:
        return sum(c.agents for c in self.columns)

    def describe(self) -> str:
        parts = []
        for c in self.columns:
            err = "" if c.max_abs_error is None else f", max error {c.max_abs_error:.6g}"
            ex = c.examples[0] if c.examples else None
            example = "" if ex is None else f"; e.g. agent {ex[0]}: {ex[1]!r} vs {ex[2]!r}"
            parts.append(f"column {c.column!r}: {c.agents} agents{err}{example}")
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
    differing_steps: List[int] = field(default_factory=list)
    first_difference: Optional[StepDifference] = None
    columns_only_in_reference: Tuple[str, ...] = ()
    columns_only_in_candidate: Tuple[str, ...] = ()

    @property
    def agree(self) -> bool:
        """True when the agent tables (and extra state) match after every step."""
        return not self.differing_steps and self.agreeing_steps == self.steps

    def describe(self) -> str:
        head = f"{self.candidate} vs {self.reference}: "
        if self.agree:
            text = head + f"identical after all {self.steps} steps"
        else:
            first = self.first_difference
            text = (head + f"agree in {self.agreeing_steps} of {self.steps} steps; first difference "
                    f"after step {first.step}: {first.describe()}")
        unmatched = []
        if self.columns_only_in_reference:
            unmatched.append("only in the reference: " + ", ".join(self.columns_only_in_reference))
        if self.columns_only_in_candidate:
            unmatched.append("only in the candidate: " + ", ".join(self.columns_only_in_candidate))
        if unmatched:
            text += " (columns not compared, " + "; ".join(unmatched) + ")"
        return text


class ModeComparisonReport(dict):
    """Mapping from candidate mode name to its :class:`ModeComparison`.

    Attributes:
        reference: name of the reference mode.
        steps: number of steps compared.
        seed: seed shared by every run.
        results: :class:`~ambr.results.RunResults` of every run, keyed by mode name.
        certificates: per-step monitor certificates of the reference, when ``check=True``.
        notes: caveats found while comparing (for example a shared random stream).
    """

    def __init__(self, reference: str, steps: int, seed: Any):
        super().__init__()
        self.reference = reference
        self.steps = steps
        self.seed = seed
        self.results: Dict[str, Any] = {}
        self.certificates: List[Any] = []
        self.notes: List[str] = []

    @property
    def agree(self) -> bool:
        """True when every candidate agrees with the reference after every step."""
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
        name = spec.get("name") or f"{cfg['device']}/{cfg['mode']}" + ("" if cfg["auto_batch"] else "/no-batch")
        return str(name), cfg
    raise TypeError(f"a mode is a name or a dict, not {type(spec).__name__}")


def _host_value(value: Any) -> np.ndarray:
    return np.asarray(to_host(value))


def _values_equal(x: Any, y: Any) -> bool:
    """Equality for cells of object columns, which may hold arrays."""
    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
        try:
            return bool(np.array_equal(_host_value(x), _host_value(y)))
        except Exception:
            return False
    try:
        return bool(x == y)
    except Exception:
        return False


def _normalise(series: pl.Series) -> pl.Series:
    """Compare integers by value across widths, as a lossless Int64 or Float64 view."""
    dt = series.dtype
    if dt.is_integer():
        return series.cast(pl.Int64) if dt != pl.UInt64 else series.cast(pl.Float64)
    if dt in _FLOAT_DTYPES:
        return series.cast(pl.Float64)
    return series


def _compare_columns(ref: pl.DataFrame, cand: pl.DataFrame, columns: Sequence[str],
                     atol: float, rtol: float, max_examples: int) -> Tuple[ColumnDifference, ...]:
    ids = ref["id"]
    out = []
    for name in columns:
        a, b = _normalise(ref[name]), _normalise(cand[name])
        numeric = a.dtype.is_numeric() and b.dtype.is_numeric()
        floating = numeric and (a.dtype in _FLOAT_DTYPES or b.dtype in _FLOAT_DTYPES)
        err = None
        if floating:
            x = a.cast(pl.Float64).to_numpy()
            y = b.cast(pl.Float64).to_numpy()
            both_nan = np.isnan(x) & np.isnan(y)
            close = np.isclose(y, x, rtol=rtol, atol=atol, equal_nan=True) | both_nan
            # to_numpy turns nulls into NaN; a null against a value or NaN still differs.
            null_mismatch = (a.is_null() ^ b.is_null()).to_numpy()
            mask = ~close | null_mismatch
            if mask.any():
                finite = mask & np.isfinite(x) & np.isfinite(y)
                err = float(np.max(np.abs(x[finite] - y[finite]))) if finite.any() else math.inf
            mask = pl.Series(mask)
        elif numeric:
            mask = a.ne_missing(b)
            if mask.any():
                diff = (a.cast(pl.Float64) - b.cast(pl.Float64)).abs().filter(mask).drop_nulls()
                err = float(diff.max()) if diff.len() else None
        else:
            try:
                mask = a.ne_missing(b)
            except Exception:
                mask = pl.Series([not _values_equal(x, y) for x, y in zip(a.to_list(), b.to_list())],
                                 dtype=pl.Boolean)
        count = int(mask.sum())
        if count:
            pick = mask.arg_true().head(max_examples).to_list()
            examples = tuple((ids[i], ref[name][i], cand[name][i]) for i in pick)
            out.append(ColumnDifference(name, count, err, examples))
    return tuple(out)


def _compare_state(ref: Mapping[str, Any], cand: Mapping[str, Any], atol: float, rtol: float) -> Tuple[str, ...]:
    differing = []
    for key in sorted(set(ref) | set(cand), key=str):
        if key not in ref or key not in cand:
            differing.append(key)
            continue
        x, y = _host_value(ref[key]), _host_value(cand[key])
        if x.shape != y.shape:
            differing.append(key)
        elif np.issubdtype(x.dtype, np.number) and np.issubdtype(y.dtype, np.number):
            if not np.allclose(y, x, rtol=rtol, atol=atol, equal_nan=True):
                differing.append(key)
        elif not np.array_equal(x, y):
            differing.append(key)
    return tuple(differing)


def _sorted(values) -> Tuple[Any, ...]:
    try:
        return tuple(sorted(values))
    except TypeError:
        return tuple(sorted(values, key=str))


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


def _snapshot(model, columns, state, mode: str) -> Tuple[pl.DataFrame, Optional[Dict[str, Any]]]:
    frame = _read_agents(model)
    if columns is not None:
        absent = [c for c in columns if c not in frame.columns]
        if absent:
            raise ValueError(f"columns {absent} are not in the agent table of mode {mode!r}")
        keep = ["id"] + list(columns)
    else:
        keep = list(frame.columns)
    table = frame.select(keep).sort("id")
    extra = None
    if state is not None:
        extra = {k: _host_value(v).copy() for k, v in dict(state(model)).items()}
    return table, extra


def _run(factory: Callable[[], Any], cfg: Dict[str, Any], steps: int, contract: str,
         on_step: Callable[[Any], None], seed: Any = None):
    model = factory()
    if seed is not None and getattr(model, "_keyed_seed", seed) != seed:
        raise ValueError(
            "The factory builds models with different keyed seeds, so their draws cannot match. "
            "Give the model a fixed 'seed' parameter.")
    if getattr(model, "_fast_path_approval", None) is not None and cfg["device"] == "gpu":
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
    finally:
        model._step_observers.remove(on_step)
    return model, results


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
    seed. After every step the agent table of each candidate is compared with
    the reference's table after the same step, agent by agent and column by
    column. Integer and boolean columns must match exactly (integers are compared
    by value across widths); float columns must satisfy
    ``|candidate - reference| <= atol + rtol * |reference|``.

    Args:
        model: a :class:`~ambr.model.Model` subclass, called as ``model(parameters)``,
            or a zero-argument factory returning a new model.
        parameters: model parameters. A ``seed`` is added when missing, so that
            every run uses the same keyed draws.
        against: candidate mode or modes: ``'vectorized'`` (CPU, automatic batching
            on), ``'gpu'`` (GPU, vectorised), ``'oop'``, or a dict with ``device``,
            ``mode``, ``auto_batch`` and an optional ``name``.
        reference: the reference mode, by default ``'oop'``: every agent method
            runs in Python with automatic batching off.
        steps: steps to run, by default ``parameters['steps']`` or 100.
        columns: agent columns to compare. By default every column present in both
            tables; columns present in only one mode are listed, not compared.
        atol, rtol: absolute and relative tolerance for float columns.
        state: optional ``callable(model) -> mapping`` of extra arrays to compare
            after every step, such as an environment grid held by model code.
        check: run the reference with ``contract='check'`` and attach the monitor's
            violations at the first differing step. A shared random stream in the
            reference is reported in ``notes``.
        max_examples: example agents kept per differing column.

    Returns:
        :class:`ModeComparisonReport` mapping each candidate name to a
        :class:`ModeComparison`; ``report.agree`` is True when all candidates match
        the reference after every step.

    The comparison is a test on the runs it is given, not a proof of equivalence.
    """
    params = dict(parameters or {})
    if isinstance(model, type):
        if parameters is None:
            raise TypeError("pass the model parameters when `model` is a class")
        if params.get("seed") is None:
            params["seed"] = _random.getrandbits(63)
        cls = model
        factory = lambda: cls(dict(params))  # noqa: E731
        seed = params["seed"]
    else:
        factory = model
        seed = None
    if steps is None:
        steps = int(params.get("steps", 100))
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

    def record_reference(m):
        table, extra = _snapshot(m, columns, state, ref_name)
        ref_tables.append(table)
        ref_state.append(extra)

    ref_model, ref_results = _run(factory, ref_cfg, steps, "check" if check else "off", record_reference)
    report.results[ref_name] = ref_results
    if report.seed is None:
        report.seed = getattr(ref_model, "_keyed_seed", None)
    ref_cols = set().union(*(t.columns for t in ref_tables)) if ref_tables else set()
    if len(ref_tables) != steps:
        raise RuntimeError(f"the reference ran {len(ref_tables)} observable steps instead of {steps}")
    if check:
        report.certificates = list(getattr(ref_model, "contract_certificates", []) or [])
        if any(v.kind == "premise_p3_violation" for c in report.certificates for v in c.violations):
            report.notes.append(
                "The reference draws from a shared random stream (premise P3). Modes that consume it "
                "in a different order cannot agree; use Agent.draw for keyed draws.")
    violations_at = {c.step + 1: tuple(c.violations) for c in report.certificates}

    for name, cfg in resolved:
        comp = ModeComparison(reference=ref_name, candidate=name, steps=steps)
        seen_cols: set = set()

        def compare_step(m, comp=comp, seen_cols=seen_cols, name=name):
            k = len(comp.differing_steps) + comp.agreeing_steps
            if k >= len(ref_tables):
                raise RuntimeError(f"mode {name!r} ran more steps than the reference")
            table, extra = _snapshot(m, columns, state, name)
            ref = ref_tables[k]
            seen_cols.update(table.columns)
            shared = [c for c in ref.columns if c in table.columns and c != "id"]
            ref_ids, cand_ids = ref["id"], table["id"]
            missing = extra_ids = ()
            if ref_ids.len() != cand_ids.len() or not ref_ids.equals(cand_ids):
                rs, cs = set(ref_ids.to_list()), set(cand_ids.to_list())
                missing, extra_ids = _sorted(rs - cs), _sorted(cs - rs)
                both = list(rs & cs)
                ref = ref.filter(pl.col("id").is_in(both))
                table = table.filter(pl.col("id").is_in(both))
            diffs = _compare_columns(ref, table, shared, atol, rtol, max_examples)
            state_diff = _compare_state(ref_state[k], extra, atol, rtol) if state is not None else ()
            step_no = k + 1
            if diffs or missing or extra_ids or state_diff:
                comp.differing_steps.append(step_no)
                if comp.first_difference is None:
                    comp.first_difference = StepDifference(
                        step_no, diffs, missing, extra_ids, state_diff,
                        violations_at.get(step_no, ()))
            else:
                comp.agreeing_steps += 1

        _, results = _run(factory, cfg, steps, "off", compare_step, seed=report.seed)
        report.results[name] = results
        observed = comp.agreeing_steps + len(comp.differing_steps)
        if observed != steps:
            raise RuntimeError(f"mode {name!r} ran {observed} observable steps instead of {steps}")
        comp.columns_only_in_reference = tuple(sorted(ref_cols - seen_cols))
        comp.columns_only_in_candidate = tuple(sorted(seen_cols - ref_cols))
        report[name] = comp
    return report
