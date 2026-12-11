from typing import Any, Dict, Iterable, List, Optional, Union, TYPE_CHECKING, Type
import warnings
import polars as pl
import numpy as np

from ._deprecation import warn_deprecated
from .base import end_active_sweep, queue_sweep_rewrites
from .gpu import host_value
from ._dtypes import partial_write_dtype, written_series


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

        # One more than the highest id of an agent removed from the table
        # (``Agent.remove``): new agents get ids from here on, so that no id
        # names two agents.
        self._id_floor = 0

    def _before_edit(self, columns: Optional[Iterable[str]] = None) -> None:
        """End a running sweep; queue the writes sweeps kept out of the queue for ``columns``.

        Each change of existing values in the table calls this first, with
        the columns it changes (all when None), so that the queued writes
        apply after the change, as when every agent write is queued.
        """
        end_active_sweep()
        records = self.__dict__.get("_sweep_rewrites")
        if records:
            queue_sweep_rewrites(records, None if columns is None else set(columns))

    @property
    def data(self) -> pl.DataFrame:
        """Read the agent table (single system of record)."""
        return self._data

    @data.setter
    def data(self, value: pl.DataFrame) -> None:
        """Direct assign is deprecated; prefer the view / ``_set_frame`` seam."""
        warn_deprecated(
            "assigning Population.data",
            "agents.set(**cols) / agents.col = values (or Model agents_df)",
            stacklevel=3,
        )
        self._before_edit()
        self._data = value

    def replace_frame(self, df: pl.DataFrame, columns: Optional[Iterable[str]] = None) -> None:
        """Replace the table without deprecation (Model write path only).

        ``columns`` names the columns whose values may change; None means any.
        """
        self._before_edit(columns)
        self._data = df

    @property
    def size(self) -> int:
        return len(self._data)

    def _next_id(self) -> int:
        """The id of the next new agent: above every id in the table and every removed agent's id."""
        data = self._data
        floor = self.__dict__.get("_id_floor", 0)
        if data.is_empty() or "id" not in data.columns:
            return floor
        highest = data["id"].max()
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
        data = self._data
        if data.is_empty():
            return new_df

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
        """Adds a single agent to the population."""
        row = {'id': agent_id, 'step': step, **attributes}

        # Ensure all schema columns are present
        for col, dtype in self.schema.items():
            if col not in row:
                row[col] = None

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
        named ``count`` or ``step``.
        """
        if start_id is None:
            start_id = self._next_id()
        ids = range(start_id, start_id + count)

        # The columns of a table without rows are integers too, as the ids of
        # a view are, though there is no value to infer that from.
        dtype = pl.Int64 if not count and self._data.is_empty() else None
        new_data = {
            'id': pl.Series('id', list(ids), dtype=dtype),
            'step': pl.Series('step', [step] * count, dtype=dtype),
        }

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
                new_data[k] = list(v) if isinstance(v, np.ndarray) else written_series(k, v)
            else:
                new_data[k] = [v] * count

        # Fill missing schema columns
        for col in self.schema:
            if col not in new_data:
                new_data[col] = [None] * count

        new_df = pl.DataFrame(new_data)
        self._data = self._align_and_concat(new_df)

    def get_agent_value(self, agent_id: int, column: str) -> Any:
        res = self._data.filter(pl.col("id") == agent_id).select(column)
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
        self._before_edit(updates)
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
        self._before_edit(data)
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
