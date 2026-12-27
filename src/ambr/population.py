import operator
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union, TYPE_CHECKING, Type
import warnings
import polars as pl
import numpy as np

from . import base
from ._deprecation import warn_deprecated
from .base import end_active_sweep, queue_sweep_rewrites
from .gpu import host_value
from ._dtypes import partial_write_dtype, written_series


# NumPy arrays of these types give the column that a list of their values gives.
_DIRECT_TYPES = {int: np.dtype(np.int64), float: np.dtype(np.float64), bool: np.dtype(np.bool_)}


def _repeated(name: str, value: Any, count: int) -> Any:
    """A column of ``count`` times ``value``."""
    if count and (type(value) in (bool, float) or type(value) is int and abs(value) < 2**63):
        return pl.Series(name, np.full(count, value, dtype=_DIRECT_TYPES[type(value)]))
    return [value] * count


def _null_column(name: str, dtype, height: int):
    """A column of ``height`` nulls of ``dtype``, as a Series or an expression.

    Object columns are built from a list: Polars 0.20 cannot cast a literal
    to ``pl.Object``.
    """
    if dtype == pl.Object:
        return pl.Series(name, [None] * height, dtype=pl.Object)
    return pl.lit(None).cast(dtype).alias(name)

if TYPE_CHECKING:
    pass

# The column type that ``pl.DataFrame`` gives a row's value of each of these
# Python types: a row of such values lines up with columns of these types as
# it is (see Population._fits).
_ROW_TYPES = ((int, pl.Int64), (float, pl.Float64), (str, pl.Utf8), (bool, pl.Boolean))
_INT64_MIN = -(2 ** 63)
_INT64_MAX = 2 ** 63 - 1
_NO_COLUMN = object()

class Population:
    """
    Manages the columnar state of all agents using Polars DataFrames.
    Acts as the single point of truth for agent data.

    Prefer writing through the model/view API (``model.agents.col = ...``,
    ``agents.set(...)``, ``agents.commit(...)``, or ``Model._set_frame``) so
    the snapshot-view contract can observe commits. Assigning
    ``population.data = ...`` still works but is deprecated and invisible
    to ``Model.run(contract=...)``; use the view API instead.
    """

    def __init__(self, schema: Dict[str, Type] = None):
        if schema is None:
            schema = {}

        # Core columns that always exist
        self.schema = {
            'id': pl.Int64,
            'step': pl.Int64,
            **schema
        }

        # Backing store. Prefer Model._set_frame / view API over assigning
        # ``.data`` (the public setter warns; use ``replace_frame`` internally).
        self._data = pl.DataFrame(schema=self.schema)

        # Buffer for batch operations
        self._pending_updates: Dict[int, Dict[str, Any]] = {}

        # Records of the writes that Python-loop sweeps kept out of the write
        # queue, until the next flush (see ambr.base).
        self._sweep_rewrites: List[Any] = []

        # Change counts of the columns that code keeps an index of (see
        # _change_count). The dict object never changes.
        self._change_counts: Dict[str, int] = {}
        # Rows that add_agent holds back, in the order they were added: each
        # lines up with the table's columns as it is (see _fits), and
        # _write_added appends them together when code next reads the table
        # or changes it. ``_data`` is the table without them.
        self._added: List[Dict[str, Any]] = []
        # Greatest int id in ``_added``, or None when that list is empty or
        # holds an id that is not an int. ``_next_id`` reads it instead of
        # walking the list. A copy takes the same number as the copied list
        # (``__getstate__`` copies this dict). ``_write_added`` clears it.
        self._added_max_id: Optional[int] = None
        # (table, the Python type each column takes as it is or None, the
        # columns that take None) while rows wait, for the table they wait
        # for, which no other code holds.
        self._row_types: Any = None
        # Writes of ``held.columns`` that their owner queued and that belong
        # in the table before code reads it from here or changes those
        # columns or the rows directly: ``held.settle(self)`` writes them
        # (a grid's queued placements, see ambr.environments).
        self._held_writes: Any = None
        # The model's pending writes; by column, those that the last call of
        # a grid's helper left waiting there; and a weak reference to the
        # model. Code that reads the table from here, or changes it, finds
        # them in it (see _store_waiting), and a flush that raises keeps
        # them (see Model._apply_kept_writes).
        self._waiting_writes: Optional[Tuple[Dict[str, Any], Dict[str, Any], Any]] = None

        # One more than the highest id of an agent removed from the table
        # (``Agent.remove``): new agents get ids from here on, so that no id
        # names two agents.
        self._id_floor = 0
        # ``(frame, max id or None)`` for the last ``_next_id`` lookup. The
        # cache applies only while ``_data`` has not been handed out or replaced
        # by external code (``_handed_out_frame``).
        self._table_id_max: Any = None
        self._handed_out_frame: Any = None

    def __getstate__(self) -> Dict[str, Any]:
        """The state of a copy or a pickle: the table with the held writes in it.

        The held writes stay queued in a model, which holds this population
        and not the copy. The copy has its own list of held rows: a row
        added to one is not added to the other.
        """
        self._store_waiting()
        held = self._held_writes
        if held is not None:
            held.settle(self)
        return {
            **self.__dict__, "_added": list(self._added),
            "_held_writes": None, "_waiting_writes": None,
            "_table_id_max": None, "_handed_out_frame": None,
        }

    def _store_waiting(self) -> None:
        """Write the agent writes that a call of a grid's helper left waiting into the table.

        The reads and changes of the table here come after that call, which
        applies every pending write when the grid reads the table.
        """
        sweep = base._active_sweep
        if sweep is not None and sweep.noted is not None:
            end_active_sweep(self)  # its writes join the queue
        waiting = self._waiting_writes
        if waiting is not None:
            model = waiting[2]()
            if model is not None:
                model._flush_waiting_writes()

    def _before_edit(self, columns: Optional[Iterable[str]] = None) -> None:
        """End a running sweep; queue the writes sweeps kept out of the queue for ``columns``.

        Each change of existing values in the table calls this first, with
        the columns it changes (all when None), so that the queued writes
        apply after the change, as when every agent write is queued.
        """
        end_active_sweep(self)
        if self._added:
            self._write_added()
        names = None if columns is None else set(columns)
        held = self._held_writes
        if held is not None and (names is None or not held.columns.isdisjoint(names)):
            held.settle(self)
        records = self.__dict__.get("_sweep_rewrites")
        if records:
            queue_sweep_rewrites(records, names)

    def _change_count(self, column: str) -> int:
        """A count that rises whenever the rows of the table may hold other values of ``column``.

        Every change of the table through this class or the model counts
        when it may change the column's values in the rows the table has,
        remove rows or change their order. Rows added at the end
        (:meth:`add_agent`, :meth:`batch_add_agents`) do not count: the
        earlier rows keep their values unless the column's type changes. An
        index built from the column is therefore right for the rows it has
        read while the count and the column's type stay the same. The first
        call for a column starts its count. A table object edited in place
        (``frame.replace_column(...)``) is not counted.
        """
        return self._change_counts.setdefault(column, 0)

    def _count_change(self, columns: Optional[Iterable[str]] = None) -> None:
        """Count a change of ``columns``; of the rows, or of any column, when None."""
        counts = self._change_counts
        if columns is None:
            for name in counts:
                counts[name] += 1
        else:
            for name in columns:
                if name in counts:
                    counts[name] += 1

    @property
    def data(self) -> pl.DataFrame:
        """Read the agent table (single system of record)."""
        self._store_waiting()
        if self._added:
            self._write_added()
        held = self._held_writes
        if held is not None:
            held.settle(self)
        self._handed_out_frame = self._data
        self._table_id_max = None
        return self._data

    @data.setter
    def data(self, value: pl.DataFrame) -> None:
        """Direct assign is deprecated; prefer the view / ``_set_frame`` seam."""
        warn_deprecated(
            "assigning Population.data",
            "agents.set(**cols) / agents.col = values (or Model agents_df)",
            stacklevel=3,
        )
        self._store_waiting()
        self._before_edit()
        self._data = value
        self._handed_out_frame = value
        self._table_id_max = None
        if self._change_counts:
            self._count_change()

    def replace_frame(
        self,
        df: pl.DataFrame,
        columns: Optional[Iterable[str]] = None,
        *,
        changed: Optional[Iterable[str]] = None,
    ) -> None:
        """Replace the table without deprecation (Model write path only).

        ``columns`` names the columns whose values may change; None means any.
        ``changed`` names them for the change counts alone, for a caller
        that leaves ``columns`` None: the new table then has the rows of the
        old one, in their order.
        """
        self._before_edit(columns)
        if self._change_counts:
            named = columns if changed is None else changed
            # A table of another height has other rows, whatever was named.
            self._count_change(None if df.height != self._data.height else named)
        self._data = df

    @property
    def size(self) -> int:
        return len(self._data) + len(self._added)

    def _fits(self, row: Dict[str, Any]) -> bool:
        """Whether ``_align_and_concat`` would append ``row`` to the table as it is.

        It would when the table has rows, has a column for every value of
        the row, the row has an id, and each value is None for a column of
        numbers, booleans, strings or nulls, or an ``int`` for an Int64
        column, a ``float`` for a Float64 column, a ``str`` for a string
        column or a ``bool`` for a Boolean column: no column changes its
        type, no column is added, and no warning or error is raised. The
        columns the row lacks get null.
        """
        data = self._data
        if row["id"] is None:
            return False
        known = self._row_types
        if known is None or known[0] is not data:
            if not data.height:
                return False
            kinds: Dict[str, Any] = {}
            nullable = set()
            for name, dtype in data.schema.items():
                kinds[name] = None
                for kind, column_type in _ROW_TYPES:
                    if dtype == column_type:
                        kinds[name] = kind
                if dtype.is_numeric() or dtype in (pl.Boolean, pl.Utf8, pl.Null):
                    nullable.add(name)
            known = self._row_types = (data, kinds, nullable)
        _, kinds, nullable = known
        for name, value in row.items():
            kind = kinds.get(name, _NO_COLUMN)
            if value is None:
                if name not in nullable:
                    return False
            elif type(value) is not kind:
                return False
            elif kind is int:
                if not _INT64_MIN <= value <= _INT64_MAX:
                    return False
            elif kind is str:
                try:
                    value.encode()
                except UnicodeEncodeError:  # a lone surrogate: Polars raises
                    return False
        return True

    def _write_added(self) -> None:
        """Append the rows that add_agent held back to the table, in one block.

        The block has the table's columns and types: a column that a held
        row has a value for takes the values (see ``_fits``), and every
        other column is null, as ``_align_and_concat`` makes it for one row.
        """
        rows = self._added
        if not rows:
            return
        data = self._data
        count = len(rows)
        values = []
        nulls = []
        for name, dtype in data.schema.items():
            column = [row.get(name) for row in rows]
            if column.count(None) == count:
                null = _null_column(name, dtype, count)
                (values if isinstance(null, pl.Series) else nulls).append(null)
            else:
                values.append(pl.Series(name, column, dtype=dtype))
        block = pl.DataFrame(values)  # ``id`` is always among them
        if nulls:
            block = block.with_columns(nulls)
        self._data = pl.concat([data, block.select(data.columns)], how="vertical")
        self._added = []
        self._added_max_id = None
        self._row_types = None

    def _next_id(self) -> int:
        """The id of the next new agent: above every id in the table and every removed agent's id.

        The rows that ``add_agent`` holds back count as rows of the table.
        """
        data = self._data
        floor = self.__dict__.get("_id_floor", 0)
        if self.__dict__.get("_handed_out_frame") is data:
            highest = None
            if not data.is_empty() and "id" in data.columns:
                highest = data["id"].max()
        else:
            cached = self.__dict__.get("_table_id_max")
            if cached is not None and cached[0] is data:
                highest = cached[1]
            else:
                highest = None
                if not data.is_empty() and "id" in data.columns:
                    highest = data["id"].max()
                self._table_id_max = (data, highest)
        if self._added:
            held = self.__dict__.get("_added_max_id")
            if held is None:
                held = max(row["id"] for row in self._added)
            highest = held if highest is None else max(highest, held)
        return floor if highest is None else max(highest + 1, floor)

    def _align_and_concat(self, new_df: pl.DataFrame) -> pl.DataFrame:
        """``self._data`` with the rows of ``new_df`` appended, without changing either.

        A column missing on one side is null there. A column whose types
        differ keeps its type when the other side's values convert to it
        exactly, and otherwise takes the first type that holds both exactly
        (:func:`ambr._dtypes.partial_write_dtype`); TypeError is raised when
        Boolean, integer, float, datetime or duration values have none.
        Lists and arrays of these types are checked element by element.
        Columns of other types (strings, structs, objects, lists of these)
        take the existing column's type, or String with a warning when the
        new values do not convert.
        """
        if self._added:
            self._write_added()
        data = self._data
        if data.is_empty() and (
            "step" not in data.columns
            or data.schema == {"id": pl.Int64, "step": pl.Int64}
        ):
            return new_df
        if any(data.schema.get(name, dtype) != dtype != pl.Null
               for name, dtype in new_df.schema.items()):
            # The values decide the type of such a column.
            self._store_waiting()
            data = self._data

        # The table's columns in order, then the new ones in the order given,
        # so the column order does not depend on string hashing.
        all_cols = list(data.columns) + [c for c in new_df.columns if c not in data.columns]

        # Align: add the columns each side lacks as nulls
        for col in all_cols:
            if col not in data.columns:
                # Column exists in new_df but not in the table
                dtype = new_df.schema[col]
                data = data.with_columns(_null_column(col, dtype, data.height))
            if col not in new_df.columns:
                # Column exists in the table but not new_df
                dtype = data.schema[col]
                new_df = new_df.with_columns(_null_column(col, dtype, new_df.height))

        # Handle type mismatches between matching columns
        for col in all_cols:
            left_type = data.schema[col]
            right_type = new_df.schema[col]
            if left_type == right_type:
                continue
            # Promote Null to concrete type
            if left_type == pl.Null:
                data = data.with_columns(pl.col(col).cast(right_type))
                continue
            if right_type == pl.Null:
                new_df = new_df.with_columns(pl.col(col).cast(left_type))
                continue
            target = partial_write_dtype(data[col], new_df[col], col)
            if target is not None:
                # Both casts are exact.
                if left_type != target:
                    data = data.with_columns(data[col].cast(target))
                if right_type != target:
                    new_df = new_df.with_columns(new_df[col].cast(target))
                continue
            try:
                # Try casting new_df to the table's type
                new_df = new_df.with_columns(pl.col(col).cast(left_type))
            except (pl.exceptions.ComputeError, pl.exceptions.InvalidOperationError, TypeError, ValueError):
                # Last resort: cast both to String. This is
                # destructive — log a warning so the user can
                # pre-cast their input columns explicitly.
                warnings.warn(
                    f"Column {col!r} has mismatched types "
                    f"({left_type} vs {right_type}); falling back to "
                    f"String. Pre-cast your columns to avoid this.",
                    UserWarning,
                    stacklevel=2,
                )
                data = data.with_columns(pl.col(col).cast(pl.Utf8))
                new_df = new_df.with_columns(pl.col(col).cast(pl.Utf8))

        # Ensure column order matches
        new_df = new_df.select(data.columns)

        return pl.concat([data, new_df], how="vertical")

    def add_agent(self, agent_id: int, step: int = 0, **attributes):
        """Adds a single agent to the population.

        A row whose values fit the table's columns as they are (an ``int``
        for an Int64 column, a ``float`` for a Float64 column, a ``str`` for
        a string column, a ``bool`` for a Boolean column, None for a column
        of numbers, booleans or strings) is held back and appended together
        with the other held rows when the table is next read or changed;
        ``data`` and ``size`` include it at once. Any other row, and the
        first row of an empty table, is appended in this call.
        """
        waiting = self._waiting_writes
        if waiting is not None and any(
            agent_id in writes and agent_id not in writes.fresh for writes in waiting[1].values()
        ):
            # These writes belong to the rows the table has, not the new one.
            self._store_waiting()
        held = self._held_writes
        if held is not None:
            # Held writes belong to the rows the table has: one for this id
            # is not for the new row, and a value that the new row has for
            # a held column is aligned with the values of that column.
            held.settle(self, (agent_id,) if held.columns.isdisjoint(attributes) else None)
        row = {'id': agent_id, 'step': step, **attributes}

        # Ensure all schema columns are present
        for col, dtype in self.schema.items():
            if col not in row:
                row[col] = None

        if type(self) is Population and self._fits(row):
            # The row is appended when code next reads or changes the table,
            # together with the rows added until then: appending each one
            # at once costs a pass over the table's chunks per agent. A
            # subclass, whose methods may read ``_data``, appends at once.
            if not self._added:
                # As when a new table takes the old one's place: code that
                # holds the old table object does not hold the model's
                # table, and cannot change the column types that _fits read.
                self._data = self._data.clone()
                self._row_types = (self._data,) + self._row_types[1:]
            # A non-int id clears the cached maximum. Later ints do not
            # restore it, so the next id scans the buffer until it is written.
            if not (self._added and self._added_max_id is None):
                if type(agent_id) is not int:
                    self._added_max_id = None
                elif self._added_max_id is None or agent_id > self._added_max_id:
                    self._added_max_id = agent_id
            self._added.append(row)
            return
        self._row_types = None
        new_row = pl.DataFrame([row])
        self._data = self._align_and_concat(new_row)

    def batch_add_agents(self, count: int, step: int = 0, **attributes):
        """Adds multiple agents efficiently."""
        self._append_agents(count, step, attributes)

    def _append_agents(
        self, count: int, step: int, attributes: Dict[str, Any], start_id: Optional[int] = None
    ) -> None:
        """Append ``count`` new rows, with ids from ``start_id`` or the next free id on.

        ``attributes`` holds the columns by name in a dict, so that one can be
        named ``count`` or ``step``. A negative ``count`` adds no agents.
        """
        count = max(operator.index(count), 0)
        self._store_waiting()
        held = self._held_writes
        if held is not None and not held.columns.isdisjoint(attributes):
            # The new values are aligned with the values of the column.
            held.settle(self)
        if self._added:
            self._write_added()
        # New ids follow integer ids only.
        start_id = operator.index(self._next_id() if start_id is None else start_id)

        # The columns of a table without rows are integers too, as the ids of
        # a view are, though there is no value to infer that from.
        if count:
            new_data = {
                'id': pl.Series('id', np.arange(start_id, start_id + count, dtype=np.int64)),
                'step': _repeated('step', step, count),
            }
        else:
            dtype = pl.Int64 if self._data.is_empty() else None
            new_data = {name: pl.Series(name, [], dtype=dtype) for name in ('id', 'step')}

        for k, v in attributes.items():
            v = host_value(v)
            if isinstance(v, pl.Series):
                if v.len() != count:
                    raise ValueError(f"Attribute {k} length mismatch")
                # The Series keeps its type; a list would lose it (Float32,
                # small integers, nanosecond datetimes, categoricals).
                new_data[k] = v.alias(k)
            elif isinstance(v, (list, np.ndarray)):
                if len(v) != count:
                    raise ValueError(f"Attribute {k} length mismatch")
                # A list holds each value exactly (2.5 after an integer gives
                # Float64, not a Polars error or a truncation).
                if not isinstance(v, np.ndarray):
                    new_data[k] = written_series(k, v)
                elif count and type(v) is np.ndarray and v.ndim == 1 and v.dtype in _DIRECT_TYPES.values():
                    new_data[k] = pl.Series(k, v.copy())  # a Series shares the memory of its array
                else:
                    new_data[k] = list(v)
            else:
                new_data[k] = _repeated(k, v, count)

        # Fill missing schema columns
        for col in self.schema:
            if col not in new_data:
                new_data[col] = [None] * count

        new_df = pl.DataFrame(new_data)
        self._data = self._align_and_concat(new_df)

    def get_agent_value(self, agent_id: int, column: str) -> Any:
        res = self.data.filter(pl.col("id") == agent_id).select(column)
        if res.is_empty():
            raise KeyError(f"Agent {agent_id} not found")
        return res.item(0, 0)

    def set_agent_value(self, agent_id: int, column: str, value: Any):
        """Deprecated: use ``agent.<col> = value`` or ``agents.at[id].col = value``."""
        warn_deprecated(
            "Population.set_agent_value(...)",
            "agent.<col> = value or agents.at[id].set(**cols)",
        )
        self._set_agent_value(agent_id, column, value)

    def _set_agent_value(self, agent_id: int, column: str, value: Any) -> None:
        """Internal single-cell write (no deprecation warning)."""
        self._store_waiting()
        self._before_edit((column,))
        if hasattr(value, 'dtype'):  # Handle numpy scalars
            if np.issubdtype(value.dtype, np.integer):
                pl_type = pl.Int64
            elif np.issubdtype(value.dtype, np.floating):
                pl_type = pl.Float64
            else:
                pl_type = pl.Object
        else:
            pl_type = pl.Int64 if isinstance(value, int) else pl.Float64 if isinstance(value, float) else pl.Utf8 if isinstance(value, str) else pl.Object

        if column not in self._data.columns:
            self._data = self._data.with_columns(pl.lit(None).cast(pl_type).alias(column))

        self._data = self._data.with_columns(
            pl.when(pl.col("id") == agent_id)
            .then(pl.lit(value))
            .otherwise(pl.col(column))
            .alias(column)
        )
        if self._change_counts:
            self._count_change((column,))

    def batch_update(self, updates: Dict[str, Union[np.ndarray, list]], selector: Optional[pl.Expr] = None):
        """Deprecated: use ``agents.set(**cols)`` or ``agents.where(...).set(...)``."""
        warn_deprecated(
            "Population.batch_update(...)",
            "agents.set(**cols) or agents.where(expr).set(**cols)",
        )
        self._batch_update(updates, selector)

    def _batch_update(
        self,
        updates: Dict[str, Union[np.ndarray, list]],
        selector: Optional[pl.Expr] = None,
    ) -> None:
        self._store_waiting()
        self._before_edit(updates)
        held = self._held_writes
        if held is not None and selector is not None:
            held.settle(self)  # the selector may read a held column
        if selector is None:
            self._data = self._data.with_columns([
                pl.Series(k, v) for k, v in updates.items()
            ])
        else:
            cols = []
            for col, val in updates.items():
                cols.append(
                    pl.when(selector)
                    .then(val)
                    .otherwise(pl.col(col))
                    .alias(col)
                )
            self._data = self._data.with_columns(cols)
        if self._change_counts:
            self._count_change(updates)

    def batch_update_by_ids(self, ids: Union[list, np.ndarray], data: Dict[str, Union[list, np.ndarray, Any]]):
        """Deprecated: use ``agents.at[ids].set(**data)``."""
        warn_deprecated(
            "Population.batch_update_by_ids(...)",
            "agents.at[ids].set(**cols)",
        )
        self._batch_update_by_ids(ids, data)

    def _batch_update_by_ids(
        self,
        ids: Union[list, np.ndarray],
        data: Dict[str, Union[list, np.ndarray, Any]],
    ) -> None:
        self._store_waiting()
        self._before_edit(data)
        held = self._held_writes
        if held is not None:
            held.settle(self)  # the join below may repeat rows
        id_series = pl.Series("id", ids)
        count = len(ids)

        update_data = {"id": id_series}

        for col, val in data.items():
            if isinstance(val, (list, np.ndarray)):
                if len(val) != count:
                    raise ValueError(f"Value length mismatch for {col}")
                update_data[f"{col}_new"] = val
            else:
                update_data[f"{col}_new"] = [val] * count

        update_df = pl.DataFrame(update_data)

        self._data = self._data.join(update_df, on="id", how="left")

        cols = []
        for col in data.keys():
            new_col = f"{col}_new"
            cols.append(
                pl.when(pl.col(new_col).is_not_null())
                .then(pl.col(new_col))
                .otherwise(pl.col(col))
                .alias(col)
            )

        self._data = self._data.with_columns(cols).drop([f"{col}_new" for col in data.keys()])
        if self._change_counts:
            # The join may have changed the rows or their order.
            self._count_change()

    def create_batch_context(self):
        """Legacy batched-update context manager.

        .. deprecated::
            Prefer the vectorized view API:
            ``model.agents.at[ids].col = values`` or
            ``model.agents.at[ids].scatter_add(col=delta)``. The view API
            flushes through the same hash-join path but is discoverable
            via attribute access rather than a context manager.
        """
        warn_deprecated(
            "Population.create_batch_context()",
            "agents.set(**cols) / column assign",
        )
        return BatchUpdateContext(self)

class BatchUpdateContext:
    """Context manager for buffering updates to minimize DataFrame copies."""
    def __init__(self, population: Population):
        self.population = population
        self.updates: Dict[int, Dict[str, Any]] = {}

    def __enter__(self):
        return self

    def add_update(self, agent_id: int, col: str, val: Any):
        if agent_id not in self.updates:
            self.updates[agent_id] = {}
        self.updates[agent_id][col] = val

    def __exit__(self, exc_type, exc_val, exc_tb):
        if not self.updates:
            return

        ids = list(self.updates.keys())
        cols = set()
        for u in self.updates.values():
            cols.update(u.keys())

        final_data = {}
        for col in cols:
            vals = []
            for aid in ids:
                vals.append(self.updates[aid].get(col, None))
            final_data[col] = vals

        self.population._batch_update_by_ids(ids, final_data)
