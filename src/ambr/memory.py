"""Fixed-window agent memory stored as one fixed-width array column.

A :class:`Memory` keeps the last ``window`` values pushed for each agent in
the agent table, as a Polars ``Array(dtype, window)`` column holding the
values oldest first. Slots that have not been filled yet are null. Pushes and
rolling statistics work on every agent at once, on the CPU or, during
``model.gpu().run()``, on the GPU, where the memory stays on the device until
the host reads the table. ``agent.<name>`` gives an :class:`AgentMemory` for
one agent, for use inside agent methods.
"""

from __future__ import annotations

import numbers
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import numpy as np
import polars as pl

from ._dtypes import array_exact, numpy_dtype
from .agent import _MEMORY_NAMES
from .execution import active_execution
from .gpu import to_host

if TYPE_CHECKING:
    from .model import Model

__all__ = ["Memory", "AgentMemory"]

_DTYPES = (pl.Float64, pl.Int64, pl.Int32, pl.Int16, pl.Int8, pl.UInt32, pl.UInt16, pl.UInt8)
_I64_MIN, _I64_MAX = -(1 << 63), (1 << 63) - 1
_EXACT_FLOAT = 1 << 53
_RESERVED = frozenset({"id", "step", "model", "p"})


def memories(model: Any) -> Dict[str, "Memory"]:
    """The memories declared on ``model``, by column name."""
    return getattr(model, "__dict__", {}).get("_memories") or {}


def ensure_memory_columns(model: "Model") -> None:
    """Give every declared memory its column, with its array type.

    Agents added after a memory was declared, and frames built before it,
    get an empty memory. A column that already holds lists of the window's
    length is converted to the array type.
    """
    declared = memories(model)
    if not declared:
        return
    population = model.population
    frame = population.data
    updates = []
    for name, memory in declared.items():
        if name not in frame.columns:
            updates.append(memory._empty(frame.height))
        elif frame.schema[name] != memory._array_dtype or frame[name].null_count():
            updates.append(memory._converted(frame[name]))
    if updates:
        population.replace_frame(frame.with_columns(updates), [update.name for update in updates])


def _is_cupy(values: Any) -> bool:
    return getattr(type(values), "__module__", "").split(".")[0] == "cupy"


def _array_module(values: Any):
    if _is_cupy(values):
        import cupy

        return cupy
    return np


class Memory:
    """The last ``window`` values pushed for each agent, stored as one array column.

    ``Memory(model, name, window, dtype=pl.Float64)`` adds the column
    ``name`` to the agent table, of Polars type ``Array(dtype, window)``. Each
    cell holds an agent's values oldest first; a slot not yet filled is null.
    Agents added later start with an empty memory.

    * :meth:`push` appends one value per agent and drops the oldest value of
      a full memory, for every agent at once.
    * :meth:`count`, :meth:`sum`, :meth:`mean`, :meth:`min`, :meth:`max` and
      :meth:`last` return one value per agent, aligned with the rows of
      ``model.agents``: NumPy arrays on the CPU, CuPy arrays during a GPU
      run.
    * ``agent.<name>`` inside an agent method is an :class:`AgentMemory`
      with the same operations for that agent.

    ``dtype`` is ``pl.Float64`` or an integer type up to 64 bits
    (``pl.UInt64`` excluded). A pushed value must convert to it exactly.
    """

    _model: "Model"
    _name: str
    _window: int
    _dtype: Any
    _array_dtype: Any
    _numpy_dtype: Any

    def __init__(self, model: "Model", name: str, window: int, *, dtype: Any = pl.Float64):
        if type(name) is not str or not name.isidentifier() or name.startswith("_") or name in _RESERVED:
            raise ValueError(f"{name!r} cannot name a memory column")
        if isinstance(window, bool) or not isinstance(window, numbers.Integral) or int(window) < 1:
            raise ValueError("window must be a positive integer")
        if dtype not in _DTYPES:
            raise TypeError(
                "dtype must be pl.Float64 or an integer type up to 64 bits, "
                f"got {dtype}"
            )
        self._model = model
        self._name = name
        self._window = int(window)
        self._dtype = dtype
        self._array_dtype = pl.Array(dtype, self._window)
        self._numpy_dtype = numpy_dtype(dtype)
        declared = model.__dict__.setdefault("_memories", {})
        current = declared.get(name)
        if current is not None and (current._window, current._dtype) != (self._window, dtype):
            raise ValueError(
                f"memory {name!r} is declared with window {current._window} and dtype {current._dtype}"
            )
        frame = model._frame_for_columns()
        if name in frame.columns and frame.schema[name] != self._array_dtype:
            self._converted(frame[name])  # raises when the column holds other values
        declared[name] = self
        _MEMORY_NAMES.add(name)
        ensure_memory_columns(model)

    def __repr__(self) -> str:
        return f"Memory({self._name!r}, window={self._window}, dtype={self._dtype})"

    @property
    def name(self) -> str:
        """The column that holds the memory."""
        return self._name

    @property
    def window(self) -> int:
        """The number of values each agent keeps."""
        return self._window

    @property
    def dtype(self) -> Any:
        """The Polars type of the stored values."""
        return self._dtype

    # --- writes ------------------------------------------------------------

    def push(self, values: Any, *, where: Any = None) -> None:
        """Append one value per agent; a full memory drops its oldest value.

        ``values`` is a column name, a scalar for every agent, or an array
        with one value per agent in the order of ``model.agents``. With
        ``where`` (a Boolean array with one entry per agent), only the
        selected agents' memories change. Values must convert to the
        memory's type exactly, else :class:`TypeError` is raised and no
        memory changes.
        """
        xp, data, valid, device = self._state()
        size = data.shape[0]
        incoming = self._incoming(values, size, xp, device)
        selected = self._selection(where, size, xp)
        shifted = xp.empty_like(data)
        filled = xp.empty_like(valid)
        if self._window > 1:
            shifted[:, :-1] = data[:, 1:]
            filled[:, :-1] = valid[:, 1:]
        shifted[:, -1] = incoming
        filled[:, -1] = True
        if selected is not None:
            shifted = xp.where(selected[:, None], shifted, data)
            filled = xp.where(selected[:, None], filled, valid)
        self._commit(shifted, filled, device, selected)

    def clear(self, *, where: Any = None) -> None:
        """Empty the memories of all agents, or of the agents selected by ``where``."""
        xp, data, valid, device = self._state()
        selected = self._selection(where, data.shape[0], xp)
        if selected is None:
            filled = xp.zeros_like(valid)
        else:
            filled = valid & ~selected[:, None]
        self._commit(data, filled, device, selected)

    # --- statistics --------------------------------------------------------

    def count(self):
        """Number of values each agent holds (at most ``window``)."""
        xp, _, valid, _ = self._state(read=True)
        return valid.sum(axis=1, dtype=xp.int64)

    def sum(self):
        """Sum of each agent's values, oldest first.

        The result is that of the loop ``total = 0; for v in values: total
        += v``: float64 for a float memory, adding one value at a time, so
        the CPU and the GPU agree bit for bit; int64 for an integer memory,
        exact, with :class:`OverflowError` when a sum does not fit in 64
        bits. Empty memories sum to 0.
        """
        xp, data, valid, _ = self._state(read=True)
        if self._dtype == pl.Float64:
            return self._float_sum(xp, data, valid)
        return self._int_sum(xp, data, valid)

    def mean(self, *, empty: float = float("nan")):
        """Mean of each agent's values: the sum divided by the count.

        Integer sums are divided as Python divides integers, so the result
        is correctly rounded. Agents with an empty memory get ``empty``.
        """
        xp, data, valid, _ = self._state(read=True)
        counts = valid.sum(axis=1, dtype=xp.int64)
        if self._dtype == pl.Float64:
            total = self._float_sum(xp, data, valid)
        else:
            exact = self._int_sum(xp, data, valid)
            total = exact.astype(xp.float64)
        nonempty = counts > 0
        with np.errstate(all="ignore"):
            result = xp.where(
                nonempty, total / xp.where(nonempty, counts, 1).astype(xp.float64), xp.float64(empty)
            )
        if self._dtype != pl.Float64:
            large = (exact > _EXACT_FLOAT) | (exact < -_EXACT_FLOAT)
            if bool(large.any()):
                where = to_host(xp.flatnonzero(large)).tolist()
                totals, sizes = to_host(exact).tolist(), to_host(counts).tolist()
                result[xp.asarray(where)] = xp.asarray(
                    [totals[i] / sizes[i] for i in where], dtype=xp.float64
                )
        return result

    def min(self, *, empty: Any = None):
        """Smallest of each agent's values, as Python's ``min()`` gives it.

        A value replaces the current one only when it is smaller, so a NaN
        that comes first is kept and the first of equal values (``0.0`` and
        ``-0.0``) wins. A float memory gives float64, with ``empty`` (NaN by
        default) for empty memories; an integer memory gives int64 and needs
        an integer ``empty`` when some memory is empty.
        """
        return self._extreme(empty, smallest=True)

    def max(self, *, empty: Any = None):
        """Largest of each agent's values, as Python's ``max()`` gives it. See :meth:`min`."""
        return self._extreme(empty, smallest=False)

    def last(self, *, empty: Any = None):
        """The most recent value of each agent. ``empty`` as in :meth:`min`."""
        xp, data, valid, _ = self._state(read=True)
        fill, out_dtype = self._fill(xp, valid, empty)
        out = xp.full(data.shape[0], fill, dtype=out_dtype)
        for slot in range(self._window):
            out = xp.where(valid[:, slot], data[:, slot].astype(out_dtype), out)
        return out

    # --- internals ---------------------------------------------------------

    def _converted(self, series: pl.Series) -> pl.Series:
        """``series`` in the memory's array type, or TypeError."""
        if series.dtype == pl.Null or not series.len() or series.null_count() == series.len():
            return self._empty(series.len())
        if series.dtype == self._array_dtype:
            # A missing cell is an empty memory: every slot null.
            return series.fill_null(self._empty(1)) if series.null_count() else series
        base = series.dtype.base_type() if hasattr(series.dtype, "base_type") else None
        if base in (pl.List, pl.Array):
            cells = series.to_list()
            if all(cell is None or len(cell) == self._window for cell in cells):
                flat = pl.Series(
                    [value for cell in cells if cell is not None for value in cell], strict=False
                )
                present = flat.drop_nulls()
                target = self._numpy_dtype
                if not present.len() or (
                    numpy_dtype(present.dtype) is not None
                    and array_exact(np, present.to_numpy(), target)
                ):
                    try:
                        cast = series.cast(self._array_dtype)
                    except Exception:  # pragma: no cover - lengths were checked
                        pass
                    else:
                        return cast.fill_null(self._empty(1)) if cast.null_count() else cast
        raise TypeError(
            f"column {series.name!r} holds {series.dtype} values; a memory of window "
            f"{self._window} needs lists of {self._window} {self._dtype} values"
        )

    def _empty(self, size: int) -> pl.Series:
        if not size:
            return pl.Series(self._name, [], dtype=self._array_dtype)
        # Build the null cells as one flat column: a Python list of cells
        # costs seconds at ten million agents.
        flat = pl.repeat(None, size * self._window, dtype=self._array_dtype.inner, eager=True)
        return flat.reshape((size, self._window)).cast(self._array_dtype).alias(self._name)

    def _decode(self, series: pl.Series):
        """Host arrays ``(values, valid)`` of shape ``(agents, window)``."""
        size, window = series.len(), self._window
        if not size:
            return (np.zeros((0, window), dtype=self._numpy_dtype),
                    np.zeros((0, window), dtype=np.bool_))
        if series.null_count():
            series = series.fill_null(pl.Series([[None] * window], dtype=self._array_dtype))
        try:
            # A window has at least one slot, so no array is empty.
            flat = series.arr.explode(empty_as_null=False)
        except TypeError:  # pragma: no cover - Polars without the keyword
            flat = series.arr.explode()
        valid = flat.is_not_null().to_numpy().reshape(size, window)
        values = flat.fill_null(0).to_numpy().astype(self._numpy_dtype, copy=False).reshape(size, window)
        return values, valid

    def _encode(self, values: np.ndarray, valid: np.ndarray) -> pl.Series:
        size = values.shape[0]
        if not size:
            return pl.Series(self._name, [], dtype=self._array_dtype)
        flat = pl.Series(self._name, np.ascontiguousarray(values).reshape(-1))
        missing = np.flatnonzero(~np.asarray(valid).reshape(-1))
        if len(missing):
            flat = flat.scatter(missing, None)
        return flat.reshape((size, self._window)).cast(self._array_dtype).alias(self._name)

    def _with_cells(self, series: pl.Series, rows: List[Any]) -> pl.Series:
        """``series`` with the cells at the given positions replaced (lists or None)."""
        values, valid = self._decode(self._converted(series))
        for position, cell in rows:
            if cell is None:
                valid[position] = False
                continue
            if len(cell) != self._window:
                raise ValueError(f"a cell of memory {self._name!r} needs {self._window} slots")
            valid[position] = [value is not None for value in cell]
            values[position] = [0 if value is None else value for value in cell]
        return self._encode(values, valid)

    def _host_column(self) -> pl.Series:
        """The memory column of the host table, with pending agent writes applied."""
        model = self._model
        frame = model._frame_for_columns()
        if frame.schema.get(self._name) != self._array_dtype:
            ensure_memory_columns(model)
            frame = model.population.data
        return frame[self._name]

    def _state(self, *, read: bool = False):
        """``(xp, values, valid, on_device)`` for the current memory contents."""
        model = self._model
        current = memories(model).get(self._name)
        if current is None or (current._window, current._dtype) != (self._window, self._dtype):
            raise RuntimeError(f"memory {self._name!r} is not declared on this model")
        execution = active_execution(model)
        model._contract_record_borrow(self._name)
        if execution is not None and execution.config.device == "gpu":
            model._flush_pending_writes(columns=[self._name])
            entry = execution.memory_columns.get(self._name)
            if entry is None:
                values, valid = self._decode(self._host_column())
                xp = execution.xp
                entry = execution.memory_columns[self._name] = (xp.asarray(values), xp.asarray(valid))
            return execution.xp, entry[0], entry[1], True
        values, valid = self._decode(self._host_column())
        return np, values, valid, False

    def _commit(self, values, valid, device: bool, selected) -> None:
        model = self._model
        name = self._name
        monitor = model._contract
        target_ids = None
        if monitor.active:
            ids = model.population.data["id"]
            target_ids = ids.to_list() if selected is None else ids.filter(
                pl.Series(to_host(selected))).to_list()
        execution = active_execution(model)
        if device and execution is not None:
            execution.memory_columns[name] = (values, valid)
            execution.dirty_columns.add(name)
            monitor.record_commit([name], target_ids)
            return
        frame = model._frame_for_columns()
        model._set_frame(
            frame.with_columns(self._encode(values, valid)),
            written_columns=[name],
            target_ids=target_ids,
        )

    def _selection(self, where: Any, size: int, xp):
        if where is None:
            return None
        if isinstance(where, pl.Series):
            if where.null_count():
                raise ValueError("where has missing values")
            where = where.to_numpy()
        mask = where if _is_cupy(where) else np.asarray(where)
        if mask.dtype != np.bool_ or mask.ndim != 1 or mask.shape[0] != size:
            raise ValueError(f"where must be a Boolean array with one entry per agent ({size})")
        return xp.asarray(mask)

    def _incoming(self, values: Any, size: int, xp, device: bool):
        """One value per agent in the memory's type, or TypeError/ValueError."""
        model = self._model
        if isinstance(values, str):
            if values in memories(model):
                raise ValueError(f"cannot push the memory {values!r} into another memory")
            model._flush_pending_writes(columns=[values])
            execution = active_execution(model)
            if device and execution is not None and values in execution.device_columns:
                from .device_columns import DeviceColumn

                array = DeviceColumn(model, values)._array()
            else:
                frame = model.population.data
                if values not in frame.columns:
                    raise KeyError(f"no agent column named {values!r}")
                series = frame[values]
                model._contract_record_borrow(values)
                if series.null_count():
                    raise ValueError(f"column {values!r} has missing values")
                array = series.to_numpy()
        elif isinstance(values, pl.Series):
            if values.null_count():
                raise ValueError("cannot push missing values")
            array = values.to_numpy()
        elif _is_cupy(values):
            array = values
        else:
            array = np.asarray(values)
            if array.ndim == 0:
                array = np.full(size, array[()], dtype=array.dtype)
        if array.ndim != 1 or array.shape[0] != size:
            raise ValueError(f"push needs one value per agent ({size}), got shape {array.shape}")
        if array.dtype.kind not in "biuf" or not array_exact(_array_module(array), array, self._numpy_dtype):
            raise TypeError(
                f"cannot push {array.dtype} values into the {self._dtype} memory {self._name!r} exactly"
            )
        return xp.asarray(array).astype(self._numpy_dtype, copy=False)

    def _float_sum(self, xp, data, valid):
        total = xp.zeros(data.shape[0], dtype=xp.float64)
        with np.errstate(all="ignore"):
            for slot in range(self._window):
                total = xp.where(valid[:, slot], total + data[:, slot], total)
        return total

    def _int_sum(self, xp, data, valid):
        values = data.astype(xp.int64, copy=False)
        total = xp.zeros(data.shape[0], dtype=xp.int64)
        # Integer addition is exact modulo 2**64; a sum that fits is exact.
        with np.errstate(all="ignore"):
            for slot in range(self._window):
                total = total + xp.where(valid[:, slot], values[:, slot], 0)
        if data.shape[0]:
            stored = xp.where(valid, values, 0)
            largest = max(abs(int(stored.max())), abs(int(stored.min())))
            if largest * self._window > _I64_MAX:
                rows = to_host(stored).tolist()
                for position, row in enumerate(rows):
                    exact = sum(row)
                    if exact > _I64_MAX or exact < _I64_MIN:
                        ids = self._model.population.data["id"]
                        raise OverflowError(
                            f"the memory sum of agent {ids[position]} does not fit in 64 bits"
                        )
        return total

    def _fill(self, xp, valid, empty):
        if self._dtype == pl.Float64:
            return (float("nan") if empty is None else float(empty)), xp.float64
        if valid.shape[0] and not bool(valid.any(axis=1).all()):
            if isinstance(empty, bool) or not isinstance(empty, numbers.Integral):
                raise ValueError(
                    "some memories are empty; pass an integer empty= for an integer memory"
                )
            if not _I64_MIN <= int(empty) <= _I64_MAX:
                raise OverflowError("empty must fit in 64 bits")
            return int(empty), xp.int64
        return 0, xp.int64

    def _extreme(self, empty: Any, *, smallest: bool):
        xp, data, valid, _ = self._state(read=True)
        fill, out_dtype = self._fill(xp, valid, empty)
        out = xp.full(data.shape[0], fill, dtype=out_dtype)
        have = xp.zeros(data.shape[0], dtype=xp.bool_)
        with np.errstate(all="ignore"):
            for slot in range(self._window):
                value = data[:, slot].astype(out_dtype)
                better = value < out if smallest else value > out
                take = valid[:, slot] & (~have | better)
                out = xp.where(take, value, out)
                have = have | valid[:, slot]
        return out


class AgentMemory:
    """One agent's view of a :class:`Memory`, given by ``agent.<name>``.

    It holds no values itself: each operation reads the agent's current
    cell, including writes made earlier in the step. ``push`` and ``clear``
    write the cell as an attribute assignment would.

    The statistics follow Python on the stored values (oldest first):
    ``sum()`` is ``total = 0; for v in values: total += v`` (0.0 for a float
    memory), ``mean()`` divides it by ``len()``, and ``min()``, ``max()`` and
    ``last()`` give ``empty`` (None by default) for an empty memory. They
    agree with the :class:`Memory` methods value for value.
    """

    __slots__ = ("_agent", "_memory")
    _agent: Any
    _memory: Memory

    def __init__(self, agent: Any, memory: Memory):
        object.__setattr__(self, "_agent", agent)
        object.__setattr__(self, "_memory", memory)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"{type(self).__name__!r} object attributes are read-only")

    def _cell(self) -> Optional[List[Any]]:
        from .agent import read_attribute

        cell = read_attribute(self._agent, self._memory._name)
        if cell is None:
            return None
        cell = list(cell)
        if len(cell) != self._memory._window:
            raise TypeError(
                f"the memory {self._memory._name!r} of agent {self._agent.id} holds {len(cell)} slots, "
                f"not {self._memory._window}"
            )
        return cell

    def _values(self) -> List[Any]:
        cell = self._cell()
        return [] if cell is None else [value for value in cell if value is not None]

    def _write(self, cell: List[Any]) -> None:
        from .agent import write_attribute

        write_attribute(self._agent, self._memory._name, cell)

    def push(self, value: Any) -> None:
        """Append ``value``; a full memory drops its oldest value."""
        memory = self._memory
        converted = np.asarray(value)
        if (
            converted.ndim != 0 or converted.dtype.kind not in "biuf"
            or not array_exact(np, converted, memory._numpy_dtype)
        ):
            raise TypeError(
                f"cannot push {value!r} into the {memory._dtype} memory {memory._name!r} exactly"
            )
        stored = converted.astype(memory._numpy_dtype).item()
        cell = self._cell()
        if cell is None:
            cell = [None] * memory._window
        self._write(cell[1:] + [stored])

    def clear(self) -> None:
        """Empty the memory."""
        self._write([None] * self._memory._window)

    def to_list(self) -> List[Any]:
        """The stored values, oldest first."""
        return self._values()

    def __len__(self) -> int:
        return len(self._values())

    def __iter__(self):
        return iter(self._values())

    def __getitem__(self, index):
        return self._values()[index]

    def __bool__(self) -> bool:
        return bool(self._values())

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, AgentMemory):
            other = other._values()
        if isinstance(other, (list, tuple)):
            return self._values() == list(other)
        return NotImplemented

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"AgentMemory({self._memory._name!r}, {self._values()!r})"

    def sum(self):
        """Sum of the values, oldest first (see the class description)."""
        total: Any = 0.0 if self._memory._dtype == pl.Float64 else 0
        for value in self._values():
            total += value
        if type(total) is int and not _I64_MIN <= total <= _I64_MAX:
            raise OverflowError(f"the memory sum of agent {self._agent.id} does not fit in 64 bits")
        return total

    def mean(self, *, empty: float = float("nan")):
        """Sum divided by the number of values; ``empty`` when there are none."""
        values = self._values()
        if not values:
            return empty
        return self.sum() / len(values)

    def min(self, *, empty: Any = None):
        """Smallest value as ``min()`` gives it; ``empty`` when there are none."""
        values = self._values()
        return min(values) if values else empty

    def max(self, *, empty: Any = None):
        """Largest value as ``max()`` gives it; ``empty`` when there are none."""
        values = self._values()
        return max(values) if values else empty

    def last(self, *, empty: Any = None):
        """The most recent value; ``empty`` when there are none."""
        values = self._values()
        return values[-1] if values else empty
