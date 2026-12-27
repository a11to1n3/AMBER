"""
Environment implementations for AMBER framework.
Supports different types of spatial and network topologies.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
from types import MethodType
from itertools import compress, product
import operator
import weakref
import polars as pl
import numpy as np
import networkx as nx
from dataclasses import dataclass
from abc import ABC, abstractmethod

from . import base
from ._deprecation import warn_deprecated
from .agent import REMOVED, queue_agent_write
from .base import BaseAgent, end_active_sweep, raw_dict
from .contract import active_monitor
from .gpu import to_host
from .model import Model, _ColumnWrites, _noted
from .population import Population

try:  # optional fast path for large-N neighbour queries
    from scipy.spatial import cKDTree as _cKDTree
    _HAS_KDTREE = True
except Exception:  # pragma: no cover - scipy is an optional accelerator
    _cKDTree = None
    _HAS_KDTREE = False

_KDTREE_MIN_AGENTS = 2000  # below this, vectorized numpy brute force is faster


def _object_values(df: pl.DataFrame, column: str) -> list:
    """Values of an Object column as a list; all ``None`` when the column is missing."""
    if column in df.columns:
        return df[column].to_list()
    return [None] * df.height


def _with_object_values(df: pl.DataFrame, column: str, updates: dict) -> pl.DataFrame:
    """Return ``df`` with ``column`` set to ``updates[agent_id]`` for those agents.

    The column holds Python objects (position tuples or ``None``) and is
    rebuilt from a list, which every supported Polars version accepts:
    Polars 0.20 cannot build ``pl.lit(None, dtype=pl.Object)``. A missing
    column is created, so an environment set up before its agents were added
    still records positions.
    """
    ids = df['id'].to_list()
    current = _object_values(df, column)
    values = [updates[i] if i in updates else v for i, v in zip(ids, current)]
    return df.with_columns(pl.Series(column, values, dtype=pl.Object))

_GRID_POSITION = "grid_position"


class _GridWrites(_ColumnWrites):
    """The pending ``grid_position`` writes of a grid's occupancy helpers.

    The occupancy helpers queue each placement here, in
    ``model._pending_writes``, instead of rewriting the column at once: an
    agent reads its new position as a pending write, and the next read of
    the agent table writes the column. While only the helpers wrote here,
    the flush writes the column whole, as an Object column that holds the
    queued tuples (``whole_column``): the column that a rewrite at each
    placement gives.

    A write by other code (``agent.grid_position = ...``) comes after the
    helpers' moves, as if each move were in the table already: from then on
    ``moves`` holds the helpers' moves and ``others`` the entries of other
    code, which are all that the dict methods of other code change. The
    dict itself shows both, the other code's entry first, to the agents
    that read their position. The flush writes the moves as the Object
    column and then applies the other entries one by one, like any pending
    writes (``parts``). The next helper call flushes them and takes the
    positions they leave into the index.

    Code that reads the table from the ``Population`` itself, or changes
    positions, ids or rows there, finds each placement in the table, as
    after a rewrite at each placement: the population calls ``settle``
    first (see ``Population._held_writes``), which writes the moves at once
    and leaves the entries of other code queued.

    ``expected`` holds the table's cells as the index last saw them.
    ``written`` holds the cells the flush or ``settle`` wrote, when the
    table still had the expected ones; ``flushed`` says that the table took
    them, ``settled`` that ``settle`` wrote them while the queue stayed in
    ``model._pending_writes``, and ``count`` is the column's change count
    after that (``counts`` holds the counts). ``model`` is a weak reference
    to the model whose queue this is.
    """

    __slots__ = ("moves", "others", "expected", "written", "flushed", "settled", "counts",
                 "count", "model")

    # The columns whose direct changes come after the queued moves.
    columns = frozenset((_GRID_POSITION, "id"))

    def __init__(self, entries: Any = (), counts: Optional[Dict[str, int]] = None,
                 expected: Optional[list] = None, model: Any = None) -> None:
        super().__init__(entries, None, None)
        self.moves: Optional[Dict[Any, Any]] = None
        self.others: Optional[Dict[Any, Any]] = None
        self.expected = expected
        self.written: Optional[list] = None
        self.flushed = False
        self.settled = False
        self.counts = counts
        self.count: Optional[int] = None
        self.model = model

    @staticmethod
    def _moved(frame: pl.DataFrame, moves: Dict[Any, Any]) -> Optional[Tuple[list, list]]:
        """The column's cells in ``frame`` and the cells with ``moves``; None without an Object column."""
        if "id" not in frame.columns or _GRID_POSITION not in frame.columns:
            return None
        column = frame.get_column(_GRID_POSITION)
        if column.dtype != pl.Object:
            return None
        cells = column.to_list()
        return cells, list(map(moves.get, frame.get_column("id").to_list(), cells))

    def whole_column(self, frame: pl.DataFrame) -> Optional[pl.Series]:
        """The column with the queued positions, in ``frame`` row order.

        None when other code wrote here, or when the column does not hold
        Python objects: the flush then applies the entries one by one.
        """
        self.written = None
        moved = None if self.others is not None else self._moved(frame, self)
        if moved is None:
            return None
        cells, values = moved
        self._took(cells, values)
        return pl.Series(_GRID_POSITION, values, dtype=pl.Object)

    def _took(self, cells: list, values: list) -> None:
        """Keep ``values`` as the cells written, when they went over the expected cells.

        Rows that the table has after the expected ones were added since
        the index last read it; the index reads them itself.
        """
        expected = self.expected
        known = -1 if expected is None else len(expected)
        if len(cells) == known:
            self.written = values if cells == expected else None
        elif len(cells) > known >= 0 and cells[:known] == expected:
            self.written = values[:known]
        else:
            self.written = None

    def parts(self, frame: pl.DataFrame) -> Optional[Tuple[pl.Series, Dict[Any, Any]]]:
        """The column with the helpers' moves, and the entries of other code to apply to it."""
        moved = self._moved(frame, self.moves) if self.moves else None
        if moved is None:
            return None
        return pl.Series(_GRID_POSITION, moved[1], dtype=pl.Object), self.others

    def kept(self) -> Tuple[Dict[Any, Any], Dict[Any, Any]]:
        """The helpers' moves, which a flush that raises keeps, and the entries of other code."""
        if self.others is None:
            return self, {}
        return _GridWrites(self.moves), self.others

    def applied(self) -> None:
        self.flushed = True
        self.count = None if self.counts is None else self.counts.get(_GRID_POSITION)

    def settle(self, population: Population, ids: Any = None) -> None:
        """Write the helpers' queued moves into ``population``'s table at once.

        With ``ids``, only when one of them has a queued move. Nothing is
        written once the queue has left ``model._pending_writes``: the flush
        writes it, and a model that drops its pending writes drops these.
        """
        model = None if self.model is None else self.model()
        pending = None if model is None else model.__dict__.get("_pending_writes")
        if self.settled or type(pending) is not dict or pending.get(_GRID_POSITION) is not self:
            if population._held_writes is self:
                population._held_writes = None
            return
        moves = self if self.others is None else self.moves
        if not moves:
            return
        if ids is not None:
            try:
                if not any(agent_id in moves for agent_id in ids):
                    return
            except TypeError:  # an id that cannot be hashed has no queued move
                return
        if population._added:
            population._write_added()  # the moves may be of rows that wait to be appended
        frame = population._data
        moved = self._moved(frame, moves)
        if moved is None:
            return
        cells, values = moved
        population._data = frame.with_columns(pl.Series(_GRID_POSITION, values, dtype=pl.Object))
        population._count_change((_GRID_POSITION,))
        population._held_writes = None
        # The moves are in the table; the entries of other code stay queued.
        dict.clear(self)
        if self.others:
            self.moves.clear()
            dict.update(self, self.others)
        else:
            del pending[_GRID_POSITION]
        self._took(cells, values)
        self.settled = self.flushed = True
        self.count = None if self.counts is None else self.counts.get(_GRID_POSITION)

    def _split(self) -> Dict[Any, Any]:
        """The entries of other code, kept apart from the helpers' moves from the first one on."""
        others = self.others
        if others is None:
            self.moves = dict(self)
            others = self.others = {}
            self.changed = True
        return others

    def _show(self, key: Any) -> None:
        """Show the helpers' move for ``key`` again, if any, once other code's entry is gone."""
        if key in self.moves:
            dict.__setitem__(self, key, self.moves[key])
        else:
            dict.pop(self, key, None)

    def __setitem__(self, key: Any, value: Any) -> None:
        self._split()[key] = value
        dict.__setitem__(self, key, value)

    def __delitem__(self, key: Any) -> None:
        others = self.others
        if others and key in others:
            del others[key]
            self._show(key)
        elif not dict.__contains__(self, key):
            raise KeyError(key)

    def pop(self, key: Any, *default: Any) -> Any:
        others = self.others
        if others and key in others:
            value = others.pop(key)
            self._show(key)
            return value
        if dict.__contains__(self, key):
            return dict.__getitem__(self, key)  # a move of the helpers stays
        if default:
            return default[0]
        raise KeyError(key)

    def popitem(self) -> Tuple[Any, Any]:
        others = self.others
        if not others:
            raise KeyError("popitem(): dictionary is empty")
        key, value = others.popitem()
        self._show(key)
        return key, value

    def setdefault(self, key: Any, default: Any = None) -> Any:
        others = self.others
        if others and key in others:
            return others[key]
        self[key] = default
        return default

    def update(self, *args: Any, **kwargs: Any) -> None:
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def __ior__(self, other: Any) -> "_GridWrites":
        self.update(other)
        return self

    def clear(self) -> None:
        others = self.others
        if others:
            keys = list(others)
            others.clear()
            for key in keys:
                self._show(key)

    def __reduce__(self) -> Any:
        # A copy belongs to no index; it keeps the helpers' moves and the
        # entries of other code.
        if self.others is None:
            return _copied_writes, (dict(self), None)
        return _copied_writes, (dict(self.moves), dict(self.others))


def _copied_writes(moves: Dict[Any, Any], others: Optional[Dict[Any, Any]]) -> _GridWrites:
    writes = _GridWrites(moves)
    if others is not None:
        writes._split()
        writes.update(others)
    return writes


def _cell_number(position: Tuple, sizes: Tuple[int, ...]) -> int:
    """The row-major number of the grid cell that equals ``position``, or -1."""
    if len(position) != len(sizes):
        return -1
    number = 0
    for value, size in zip(position, sizes):
        if type(value) is not int:
            # 2.0 and True equal the cell coordinates 2 and 1; 2.5 equals none.
            try:
                whole = int(value)
                if whole != value:
                    return -1
            except (TypeError, ValueError, OverflowError):
                return -1
            value = whole
        if not 0 <= value < size:
            return -1
        number = number * size + value
    return number


def _holds_positions(dtype: Any) -> bool:
    """Whether a column of this type can hold tuples or lists; False for None, a missing column."""
    return dtype is not None and (
        dtype in (pl.Object, pl.Null) or dtype.base_type() in (pl.List, pl.Array)
    )


def _note_writes(model: Any, population: Population, pending: Dict[str, Any]) -> bool:
    """Note the agent writes that a helper call leaves waiting (see Population._waiting_writes).

    False when the call must apply them instead, as a call that reads the
    table does: for a column that the table does not have yet, which agents
    without a value of it then read as None; and when a batch, or many
    single writes, replaced values that waited.
    """
    waiting = population._waiting_writes
    if waiting is None or waiting[0] is not pending:
        waiting = population._waiting_writes = (pending, {}, weakref.ref(model))
    noted = waiting[1]
    for name, writes in pending.items():
        if name == _GRID_POSITION:
            continue
        if name not in noted:
            if name not in population._data.columns:
                return False
            pending[name] = noted[name] = _noted(writes)
        elif noted[name] is not writes:
            return False
        elif writes.fresh:
            writes.fresh.clear()
            if len(writes.replaced) > 1000 + 2 * len(writes):
                return False
    return True


class _Unindexed(Exception):
    """The table's ids or positions are not ones the index holds."""


class _Occupancy:
    """Which agent is on which cell of one grid: the index behind the occupancy helpers.

    Built from the ``id`` and ``grid_position`` columns of the agent table
    and then changed with each placement, so that a lookup does not read the
    columns. ``agents_at`` maps each position that holds an agent to its id,
    or to the ids in table row order when several agents share it (other
    code can write that); ``cell_of`` maps each placed agent to its position
    and ``rows`` each agent to its table row. The flags of the empty cells
    and their Fenwick tree, which finds the k-th empty cell in row-major
    order, are made when a helper first asks for empty cells.

    The index is that of the table's first ``height`` rows while the
    table's change counts of both columns are ``position_count`` and
    ``id_count`` (see ``Population._change_count``), the
    columns have the types ``kinds``, no frame was handed out since
    ``hand_outs``, and ``queue``, the helpers' own pending writes, are still
    pending or were flushed and nothing else. Rows added after these are
    read by :meth:`extend`. ``cells`` holds the column's cells at that
    point, to compare the table with after a hand-out.
    ``regular`` is False when the columns hold what the index does not
    (ids that repeat or are not integers, positions that are not tuples or
    lists of hashable values): the helpers then scan the table.
    """

    __slots__ = (
        "population", "dimensions", "sizes", "position_count", "id_count", "hand_outs",
        "regular", "object_column", "cells", "rows", "cell_of", "agents_at", "queue",
        "free", "tree", "free_count", "height", "kinds",
    )

    def __init__(self, population: Population, dimensions: Tuple, hand_outs: int) -> None:
        # Weak, as the index is kept in _INDEXES for as long as the grid
        # lives: the population can hold the model (in its records of
        # sweeps), and the model the grid.
        self.population = weakref.ref(population)
        self.dimensions = dimensions
        self.sizes: Tuple[int, ...] = ()
        self.position_count = population._change_count(_GRID_POSITION)
        self.id_count = population._change_count("id")
        self.hand_outs = hand_outs
        self.queue: Optional[_GridWrites] = None
        self.object_column = False
        self.cells: Optional[list] = None
        self.rows: Dict[int, int] = {}
        self.cell_of: Dict[int, Tuple] = {}
        self.agents_at: Dict[Tuple, Any] = {}
        self.free: Optional[bytearray] = None
        self.tree: Optional[List[int]] = None
        self.free_count = 0
        if population._added:
            population._write_added()
        frame = population._data
        self.height = frame.height
        self.kinds = self._kinds(frame)
        try:
            self._read(frame)
            self.regular = True
        except (_Unindexed, TypeError):
            self.regular = False

    @staticmethod
    def _kinds(frame: pl.DataFrame) -> Tuple[Any, Any]:
        """The types of the ``id`` and ``grid_position`` columns; None for a missing one."""
        schema = frame.schema
        return schema.get("id"), schema.get(_GRID_POSITION)

    def extend(self, frame: pl.DataFrame, added: Any = ()) -> bool:
        """Read the rows after the indexed ones; False when the index must be built again.

        The rows are those of ``frame`` and then ``added``, the rows that
        the population holds back until the table is next read
        (``Population._added``): each has an ``int`` id and fits the
        table's columns as they are.
        """
        start = self.height
        in_table = frame.height
        height = in_table + len(added)
        if not self.regular or height < start or self._kinds(frame) != self.kinds:
            return False
        if "id" not in frame.columns:
            return False
        ids: list = []
        if in_table > start:
            id_column = frame.get_column("id").slice(start)
            if not id_column.dtype.is_integer() or id_column.null_count():
                return False
            ids = id_column.to_list()
        waiting = added[max(start - in_table, 0):] if added else ()
        ids.extend([row["id"] for row in waiting])
        rows = self.rows
        if not rows.keys().isdisjoint(ids):
            return False
        rows.update(zip(ids, range(start, start + len(ids))))
        if len(rows) != height:
            return False
        if self.cells is not None:
            cells = frame.get_column(_GRID_POSITION).slice(start).to_list() if in_table > start else []
            cells.extend([row.get(_GRID_POSITION) for row in waiting])
            for agent_id, position in zip(ids, cells):
                if position is None:
                    continue
                kind = type(position)
                if kind is list:
                    position = tuple(position)
                elif kind is not tuple:
                    return False
                try:
                    self.move(agent_id, position)
                except TypeError:  # not hashable
                    return False
            # In place: the pending writes compare the table with this list.
            self.cells.extend(cells)
        self.height = height
        return True

    def _read(self, frame: pl.DataFrame) -> None:
        sizes = []
        for size in self.dimensions:
            size = operator.index(size)  # TypeError: not an integer
            if size < 0:
                raise _Unindexed
            sizes.append(size)
        self.sizes = tuple(sizes)
        if "id" not in frame.columns:
            if frame.height:
                raise _Unindexed
            return
        id_column = frame.get_column("id")
        if frame.height and (not id_column.dtype.is_integer() or id_column.null_count()):
            raise _Unindexed
        ids = id_column.to_list()
        self.rows = rows = dict(zip(ids, range(len(ids))))
        if len(rows) != len(ids):
            raise _Unindexed
        if _GRID_POSITION not in frame.columns:
            return
        column = frame.get_column(_GRID_POSITION)
        self.object_column = column.dtype == pl.Object
        if not _holds_positions(column.dtype):
            raise _Unindexed
        self.cells = cells = column.to_list()
        agents_at = self.agents_at
        cell_of = self.cell_of
        for agent_id, position in zip(ids, cells):
            if position is None:
                continue
            kind = type(position)
            if kind is list:
                position = tuple(position)
            elif kind is not tuple:
                raise _Unindexed
            there = agents_at.get(position)  # TypeError: not hashable
            if there is None:
                agents_at[position] = agent_id
            elif type(there) is list:
                there.append(agent_id)
            else:
                agents_at[position] = [there, agent_id]
            cell_of[agent_id] = position

    def matches(self, frame: pl.DataFrame) -> bool:
        """Whether ``frame`` still has the ids and cells that the index was built from."""
        if not self.regular or frame.height != self.height or self._kinds(frame) != self.kinds:
            return False
        if "id" in frame.columns and frame.get_column("id").to_list() != list(self.rows):
            return False
        if _GRID_POSITION not in frame.columns:
            return self.cells is None
        return self.cells is not None and frame.get_column(_GRID_POSITION).to_list() == self.cells

    def reread(self, population: Population, hand_outs: int) -> bool:
        """Take over the cells of the table; False when the index must be built again.

        That is when the table's rows are not those the index knows, or
        when many agents, an eighth of a large table, have another position:
        each of these costs more here than a row costs in a build.
        """
        if population._added:
            population._write_added()
        frame = population._data
        kinds = self._kinds(frame)
        if (
            not self.regular or self.cells is None or frame.height != self.height
            or kinds[0] != self.kinds[0] or not _holds_positions(kinds[1])
        ):
            return False
        ids = frame.get_column("id").to_list()
        if ids != list(self.rows):
            return False
        cells = frame.get_column(_GRID_POSITION).to_list()
        positions = [tuple(cell) if type(cell) is list else cell for cell in cells]
        known = map(self.cell_of.get, ids)
        try:
            changed = list(compress(zip(ids, positions), map(operator.ne, known, positions)))
            if len(changed) * 8 > len(ids) + 64:
                return False
            for agent_id, position in changed:
                if position is not None and type(position) is not tuple:
                    return False
                self.move(agent_id, position)
        except (TypeError, ValueError):  # values that cannot be hashed or compared
            return False
        self.cells = cells
        self.kinds = kinds
        self.object_column = kinds[1] == pl.Object
        self.position_count = population._change_count(_GRID_POSITION)
        self.id_count = population._change_count("id")
        self.hand_outs = hand_outs
        self.queue = None
        return True

    def first_at(self, position: Any) -> Optional[int]:
        """The agent at ``position``: the first in table order when several share it."""
        there = self.agents_at.get(position)
        return there[0] if type(there) is list else there

    def move(self, agent_id: int, position: Optional[Tuple]) -> None:
        """Record that ``agent_id`` is now at ``position``, or nowhere when None."""
        cell_of = self.cell_of
        agents_at = self.agents_at
        old = cell_of.get(agent_id)
        if old is not None:
            there = agents_at[old]
            if type(there) is list:
                there.remove(agent_id)
                if len(there) == 1:
                    agents_at[old] = there[0]
            else:
                del agents_at[old]
                if self.free is not None:
                    self._mark(old, 1)
        if position is None:
            if old is not None:
                del cell_of[agent_id]
            return
        there = agents_at.get(position)
        if there is None:
            agents_at[position] = agent_id
            if self.free is not None:
                self._mark(position, 0)
        else:
            # A shared cell keeps its agents in table row order.
            if type(there) is not list:
                there = agents_at[position] = [there]
            rows = self.rows
            row = rows[agent_id]
            at = 0
            while at < len(there) and rows[there[at]] < row:
                at += 1
            there.insert(at, agent_id)
        cell_of[agent_id] = position

    # --- empty cells --------------------------------------------------------

    def _empties(self) -> bytearray:
        """A flag for each cell in row-major order, 1 when no agent is on it."""
        free = self.free
        if free is None:
            sizes = self.sizes
            total = 1
            for size in sizes:
                total *= size
            free = bytearray(b"\x01") * total
            for position in self.agents_at:
                number = _cell_number(position, sizes)
                if number >= 0:
                    free[number] = 0
            # Fenwick tree over the flags: entry i holds the number of empty
            # cells among the i & -i cells that end at cell i (counted from 1).
            ends = np.arange(1, total + 1, dtype=np.int64)
            sums = np.concatenate(([0], np.cumsum(np.frombuffer(free, dtype=np.uint8), dtype=np.int64)))
            self.tree = [0] + (sums[ends] - sums[ends - (ends & -ends)]).tolist()
            self.free_count = int(sums[-1])
            self.free = free
        return free

    def _mark(self, position: Tuple, flag: int) -> None:
        """Set the flag of the cell that equals ``position``, if it is one."""
        number = _cell_number(position, self.sizes)
        if number < 0:
            return
        self.free[number] = flag
        change = 1 if flag else -1
        self.free_count += change
        tree = self.tree
        size = len(tree)
        at = number + 1
        while at < size:
            tree[at] += change
            at += at & -at

    def empty_cells(self) -> List[Tuple[int, ...]]:
        """Every cell without an agent, in row-major order."""
        return list(compress(product(*map(range, self.sizes)), self._empties()))

    def empty_cell(self, rank: int) -> Tuple[int, ...]:
        """The empty cell with ``rank`` empty cells before it in row-major order."""
        tree = self.tree
        length = len(tree)
        number = 0
        step = 1 << (length - 1).bit_length()
        while step:
            ahead = number + step
            if ahead < length and tree[ahead] <= rank:
                number = ahead
                rank -= tree[ahead]
            step >>= 1
        cell = []
        for size in reversed(self.sizes):
            number, value = divmod(number, size)
            cell.append(value)
        return tuple(reversed(cell))

    def empty_cells_near(self, position: Tuple[int, ...], radius: int) -> List[Tuple[int, ...]]:
        """The empty cells within ``radius`` of ``position`` on every axis, without it."""
        agents_at = self.agents_at
        spans = [
            range(max(0, value - radius), min(size - 1, value + radius) + 1)
            for value, size in zip(position, self.sizes)
        ]
        return [cell for cell in product(*spans) if cell not in agents_at and cell != position]


# The index of each grid. It is kept here and not on the environment, so that
# copies and step replays of a model, which follow the model's attributes, do
# not carry it.
_INDEXES: "weakref.WeakKeyDictionary[GridEnvironment, _Occupancy]" = weakref.WeakKeyDictionary()


def _queues_plainly(model: Any, state: Dict[str, Any]) -> bool:
    """Whether ``model`` keeps its agent table and pending writes as :class:`Model` does.

    False under contract checking, on a GPU run, and for a model class that
    replaces the table accessors or the write queue: the helpers then read
    and write the table itself.
    """
    kind = type(model)
    if (
        not isinstance(model, Model)
        or kind.agents_df is not Model.agents_df
        or kind._flush_pending_writes is not Model._flush_pending_writes
        or kind._queue_write is not queue_agent_write
        or "_queue_write" in state
    ):
        return False
    monitor = state.get("_contract")
    if monitor is None or monitor.mode != "off":
        return False
    execution = state.get("_execution")
    return execution is None or not (execution.tracked_agents or execution.config.device != "cpu")


# What the occupancy helpers use of the grid when they scan the agent table.
_SCAN_PARTS = (
    "df", "positions", "empty_positions", "get_agent_at_pos", "_normalize_pos",
    "_ensure_grid_position_column",
)


def _scans_plainly(grid: "GridEnvironment") -> bool:
    """Whether a scan of the agent table by ``grid``'s helpers gives what the index holds.

    False when its class, or the grid itself, replaces something that the
    scan uses: it may have other cells than the index (``positions``), or
    other agents on them (``get_agent_at_pos``).
    """
    if not grid.__dict__.keys().isdisjoint(_SCAN_PARTS):
        return False
    kind = type(grid)
    return kind is GridEnvironment or all(
        getattr(kind, name) is getattr(GridEnvironment, name) for name in _SCAN_PARTS
    )


@dataclass
class Position:
    """Represents a position in any topology."""
    coordinates: Tuple[float, ...]
    topology_type: str

def _extract_agent_ids(ids: Any) -> List[Any]:
    """Normalize an ID, agent, view, Series, array, or iterable into unique IDs."""
    from .sequences import _BaseView

    if ids is None:
        return []
    if isinstance(ids, BaseAgent):
        attrs = raw_dict(ids)
        aid = attrs.get("id", attrs.get(REMOVED, getattr(ids, "id", None)))
        return [] if aid is None else [aid]
    if type(ids) is bool or isinstance(ids, (str, bytes, dict)):
        raise TypeError(
            f"ids must be an agent, id, sequence, array, Series, or view, not {type(ids).__name__}"
        )
    if isinstance(ids, (int, np.integer)):
        return [int(ids)]
    if isinstance(ids, _BaseView):
        raw_items = ids._ids_series().to_list()
    elif isinstance(ids, pl.Series):
        raw_items = ids.to_list()
    elif hasattr(ids, "shape") and hasattr(ids, "dtype"):
        if np.dtype(ids.dtype).kind == "b":
            raise TypeError("ids cannot be a boolean mask")
        raw_items = np.asarray(to_host(ids)).ravel().tolist()
    else:
        try:
            raw_items = list(ids)
        except TypeError:
            raise TypeError(
                f"ids must be an agent, id, sequence, array, Series, or view, not {type(ids).__name__}"
            ) from None

    out: List[Any] = []
    seen: set = set()
    for item in raw_items:
        if isinstance(item, BaseAgent):
            attrs = raw_dict(item)
            aid = attrs.get("id", attrs.get(REMOVED, getattr(item, "id", None)))
            if aid is None:
                continue
        elif type(item) is bool:
            raise TypeError("ids sequence cannot contain bool values")
        elif isinstance(item, np.integer):
            aid = int(item)
        else:
            aid = item
        if aid not in seen:
            seen.add(aid)
            out.append(aid)
    return out


class Environment(ABC):
    """Base class for all environments."""

    def __init__(self, model):
        """Initialize environment with reference to model."""
        self.model = model
        # Fallback private store used when model doesn't expose population.
        self._df: Optional[pl.DataFrame] = None
        register = getattr(model, "_register_environment", None) if model is not None else None
        if isinstance(register, MethodType):
            register(self)

    def remove_agents(self, ids: Any) -> int:
        """Remove ``ids`` from this environment's spatial/occupancy state.

        Returns the number of agents whose placement was cleared. Subclasses
        override this hook; unknown or already-absent IDs are safe no-ops.
        """
        _ = ids
        return 0

    def _on_agents_removed(self, removed_ids: List[Any]) -> None:
        """Internal cleanup called when ``Model.remove_agents()`` commits removals."""
        if not removed_ids:
            return
        if self._df is not None and not self._df.is_empty() and "id" in self._df.columns:
            self._df = self._df.filter(~pl.col("id").is_in(removed_ids))

    @property
    def df(self) -> pl.DataFrame:
        """The model's current agent DataFrame (always fresh)."""
        if self.model is not None and hasattr(self.model, 'agents_df'):
            return self.model.agents_df
        if self._df is not None:
            return self._df
        return pl.DataFrame()

    @df.setter
    def df(self, value: pl.DataFrame) -> None:
        """Replace the model's agent DataFrame.

        Prefers a real ``model._set_frame`` bound method (the single write
        seam) so the contract monitor and pending-write buffer stay consistent.
        Falls back to a plain attribute write (mock models) or a private store.
        ``unittest.mock.Mock`` auto-creates callables for missing attrs, so we
        require a true bound method rather than ``callable(...)``.
        """
        model = self.model
        end_active_sweep(model)
        set_frame = getattr(model, '_set_frame', None) if model is not None else None
        if isinstance(set_frame, MethodType):
            # Clear any pending OOP buffer -- environment writes are authoritative.
            if hasattr(model, '_pending_writes'):
                model._pending_writes = {}
            set_frame(value)
            bump = getattr(model, '_bump_id_version', None)
            if isinstance(bump, MethodType):
                bump()
            return
        if model is not None and hasattr(model, 'agents_df'):
            # Plain attribute (e.g. Mock model) — write directly.
            object.__setattr__(model, 'agents_df', value)
            self._df = value
        else:
            self._df = value

    def _read_frame(self) -> pl.DataFrame:
        """Read the backing agent table without triggering a whole-frame contract read.

        Falls back to :attr:`df` whenever a subclass overrides ``df`` or when
        attached to a lightweight mock model without ``_agents_frame``.
        """
        if type(self).df is Environment.df:
            model = self.model
            getter = getattr(model, "_agents_frame", None) if model is not None else None
            if isinstance(getter, MethodType):
                return getter()
        return self.df

    def _write_frame(
        self,
        value: pl.DataFrame,
        *,
        changed_columns: Optional[Tuple[str, ...]] = None,
    ) -> None:
        """Write the backing agent table, narrowing ``changed_columns`` when safe."""
        if type(self).df is Environment.df:
            model = self.model
            set_frame = getattr(model, "_set_frame", None) if model is not None else None
            if isinstance(set_frame, MethodType):
                end_active_sweep(model)
                if hasattr(model, "_pending_writes"):
                    model._pending_writes = {}
                set_frame(value, changed_columns=changed_columns)
                bump = getattr(model, "_bump_id_version", None)
                if isinstance(bump, MethodType):
                    bump()
                return
        self.df = value

    @abstractmethod
    def get_neighbors(self, agent_id: int) -> List[int]:
        """Get neighboring agents for a given agent."""
        pass

    @abstractmethod
    def get_distance(self, agent1_id: int, agent2_id: int) -> float:
        """Calculate distance between two agents."""
        pass

    @abstractmethod
    def move_agent(self, agent_id: int, new_position: Position) -> None:
        """Move an agent to a new position."""
        pass

class GridEnvironment(Environment):
    """N-dimensional grid environment with discrete positions."""

    def __init__(self, model, size: Union[int, Tuple[int, ...]], torus: bool = False,
                 wrap: Optional[bool] = None):
        """
        Initialize grid environment.

        Args:
            model: Reference to the model
            size: Grid size - int for square grid or tuple for rectangular grid
            torus: Whether to wrap around grid boundaries
            wrap: Deprecated alias for ``torus``.
        """
        super().__init__(model)

        # Handle both int and tuple size formats
        if isinstance(size, int):
            self.dimensions = (size, size)
            self.size = (size, size)
        else:
            self.dimensions = size
            self.size = size

        if wrap is not None:
            warn_deprecated("GridEnvironment(wrap=...)", "torus=", stacklevel=3)
            torus = wrap
        self.torus = torus

    @property
    def wrap(self):
        """Deprecated alias for :attr:`torus`."""
        warn_deprecated("GridEnvironment.wrap", "GridEnvironment.torus", stacklevel=2)
        return self.torus

    @wrap.setter
    def wrap(self, value):
        warn_deprecated("GridEnvironment.wrap", "GridEnvironment.torus", stacklevel=2)
        self.torus = value

    @property
    def width(self):
        """Get grid width (first dimension)."""
        return self.dimensions[0]

    @property
    def height(self):
        """Get grid height (second dimension if it exists)."""
        return self.dimensions[1] if len(self.dimensions) > 1 else 1

    @property
    def positions(self):
        """Get all possible positions in the grid."""
        positions = []
        if len(self.dimensions) == 2:
            for x in range(self.dimensions[0]):
                for y in range(self.dimensions[1]):
                    positions.append((x, y))
        else:
            # For N-dimensional grids
            import itertools
            ranges = [range(dim) for dim in self.dimensions]
            positions = list(itertools.product(*ranges))
        return positions

    def get_neighbors(self, position_or_agent_id, include_diagonal=False, distance=1,
                      radius: Optional[int] = None):
        """Get neighboring positions or agents.

        Args:
            position_or_agent_id: Either a position tuple or agent ID
            include_diagonal: Whether to include diagonal neighbors
            distance: Maximum Chebyshev/orthogonal distance for neighbors
            radius: Alias for ``distance``; when set, also enables diagonal
                (Moore) neighbourhood — common Schelling-style usage.
        """
        if radius is not None:
            distance = int(radius)
            include_diagonal = True
        if isinstance(position_or_agent_id, (tuple, list)):
            # Position-based neighbor search
            position = position_or_agent_id
            neighbors = []

            if include_diagonal:
                # Include all 8 neighbors in 2D (or more in higher dimensions)
                offsets = []
                if len(self.dimensions) == 2:
                    for dx in range(-distance, distance + 1):
                        for dy in range(-distance, distance + 1):
                            if dx == 0 and dy == 0:
                                continue
                            offsets.append((dx, dy))
                else:
                    import itertools
                    ranges = [range(-distance, distance + 1) for _ in self.dimensions]
                    offsets = [offset for offset in itertools.product(*ranges)
                              if not all(o == 0 for o in offset)]
            else:
                # Only orthogonal neighbors
                offsets = []
                for dim in range(len(self.dimensions)):
                    for offset_val in range(-distance, distance + 1):
                        if offset_val == 0:
                            continue
                        offset = [0] * len(self.dimensions)
                        offset[dim] = offset_val
                        offsets.append(tuple(offset))

            seen = set()
            origin = tuple(position)
            for offset in offsets:
                new_pos = []
                valid = True
                for i, (coord, off) in enumerate(zip(position, offset)):
                    new_coord = coord + off
                    if self.torus:
                        new_coord = new_coord % self.dimensions[i]
                    elif not (0 <= new_coord < self.dimensions[i]):
                        valid = False
                        break
                    new_pos.append(new_coord)

                if not valid:
                    continue
                new_tuple = tuple(new_pos)
                # Dedup wrap-around collisions and exclude origin.
                if new_tuple == origin or new_tuple in seen:
                    continue
                seen.add(new_tuple)
                neighbors.append(new_tuple)

            return neighbors
        else:
            # Agent-based neighbor search
            agent_id = position_or_agent_id
            df = self._read_frame()
            mon = active_monitor(self.model)
            if mon is not None:
                mon.record_env_read(self, "grid", ("agent", int(agent_id)), agent_id=int(agent_id))
            if df.is_empty():
                return []

            agent_pos_rows = df.filter(pl.col('id') == agent_id)
            if agent_pos_rows.is_empty():
                return []

            agent_pos = agent_pos_rows['grid_position'].item()
            if agent_pos is None:
                return []

            neighbor_positions = self.get_neighbors(agent_pos, include_diagonal, distance)
            if mon is not None:
                for pos in neighbor_positions:
                    mon.record_env_read(self, "grid", ("cell", pos), agent_id=int(agent_id))

            # Find agents at neighbor positions (avoid Polars Object UDF inference errors).
            if 'grid_position' not in df.columns:
                return []
            by_pos: Dict[Tuple, List[int]] = {}
            for aid, p in zip(df['id'].to_list(), df['grid_position'].to_list()):
                if p is None:
                    continue
                by_pos.setdefault(self._normalize_pos(p), []).append(int(aid))
            neighbors = []
            for pos in neighbor_positions:
                neighbors.extend(by_pos.get(pos, ()))

            return neighbors

    def get_distance(self, pos1_or_agent1, pos2_or_agent2) -> float:
        """Calculate Manhattan distance between two positions or agents."""
        # Handle different input types
        if isinstance(pos1_or_agent1, (tuple, list)):
            pos1, pos2 = pos1_or_agent1, pos2_or_agent2
        else:
            # Agent IDs
            df = self._read_frame()
            mon = active_monitor(self.model)
            if mon is not None:
                mon.record_env_read(self, "grid", ("agent", int(pos1_or_agent1)), agent_id=int(pos1_or_agent1))
                mon.record_env_read(self, "grid", ("agent", int(pos2_or_agent2)), agent_id=int(pos2_or_agent2))
            if df.is_empty():
                return float('inf')

            agent1_rows = df.filter(pl.col('id') == pos1_or_agent1)
            agent2_rows = df.filter(pl.col('id') == pos2_or_agent2)

            if agent1_rows.is_empty() or agent2_rows.is_empty():
                return float('inf')

            pos1 = agent1_rows['grid_position'].item()
            pos2 = agent2_rows['grid_position'].item()

            if pos1 is None or pos2 is None:
                return float('inf')

        # Calculate Manhattan distance
        if self.torus:
            # Handle torus wrapping
            distance = 0
            for p1, p2, dim in zip(pos1, pos2, self.dimensions):
                diff = abs(p1 - p2)
                wrap_diff = dim - diff
                distance += min(diff, wrap_diff)
            return distance
        else:
            return sum(abs(p1 - p2) for p1, p2 in zip(pos1, pos2))

    def is_valid_position(self, position):
        """Check if a position is valid in the grid."""
        if len(position) != len(self.dimensions):
            return False

        for coord, dim in zip(position, self.dimensions):
            if not (0 <= coord < dim):
                return False

        return True

    def random_position(self):
        """Get a random position in the grid."""
        rng = getattr(self.model, 'rng', None) or np.random.default_rng()
        return tuple(int(rng.integers(0, dim)) for dim in self.dimensions)

    def _occupancy(self) -> Optional[_Occupancy]:
        """The index of the agents on this grid, in step with the agent table.

        None when the helpers must scan the table instead: the model does not
        keep its table and pending writes as :class:`~ambr.model.Model` does
        (see ``_queues_plainly``), the grid's class replaces a method that
        the scan uses (see ``_scans_plainly``), or the ``id`` or
        ``grid_position`` column holds what the index does not.
        """
        if not _scans_plainly(self):
            return None
        model = self.model
        state = getattr(model, "__dict__", None)
        if type(state) is not dict:
            return None
        population = state.get("population")
        pending = state.get("_pending_writes")
        if (
            type(population) is not Population
            or type(pending) is not dict
            or not _queues_plainly(model, state)
        ):
            return None
        if state.get("_pending_removals"):
            # The rows of removed agents (Agent.remove) leave the table, and
            # the index then reads the table again (see the change counts).
            model._flush_pending_writes()
            pending = state.get("_pending_writes")
        try:
            dimensions = tuple(self.dimensions)
            occupancy = _INDEXES.get(self)
        except TypeError:  # dimensions that are no sequence; a grid class without a hash
            return None
        if (
            occupancy is None
            or occupancy.population() is not population
            or occupancy.dimensions != dimensions
        ):
            return self._index(model, state, population, dimensions)
        counts = population._change_counts
        queued = pending.get(_GRID_POSITION)
        own = occupancy.queue
        if own is not None and (queued is not own or own.settled):
            # The helpers' writes left the queue, or were written while it
            # stayed (``settle``). The index is the table's when they were
            # written over the cells the index knew, and nothing has changed
            # the column or the rows since.
            if not (
                own.flushed
                and own.written is not None
                and counts[_GRID_POSITION] == own.count
                and counts["id"] == occupancy.id_count
            ):
                return self._index(model, state, population, dimensions)
            occupancy.cells = own.written
            occupancy.position_count = own.count
            occupancy.queue = own = None
        if (
            counts[_GRID_POSITION] != occupancy.position_count
            or counts["id"] != occupancy.id_count
        ):
            return self._index(model, state, population, dimensions)
        frame = population._data
        added = population._added
        if frame.height + len(added) != occupancy.height:
            # Agents were added (the counts leave that out), or removed
            # from the table object itself. The rows that the population
            # holds back are read from where it holds them.
            if not occupancy.extend(frame, added):
                return self._index(model, state, population, dimensions)
        if not occupancy.regular:
            return None
        hand_outs = state.get("_ambr_hand_outs", 0)
        if hand_outs != occupancy.hand_outs:
            # Code outside AMBER got the table object and may have changed
            # its columns in place: compare them once.
            if added:
                population._write_added()
                frame = population._data
            if not occupancy.matches(frame):
                return self._index(model, state, population, dimensions)
            occupancy.hand_outs = hand_outs
            self._keep_table(state, population)
        if bool(queued) if own is None else own.others is not None:
            # Other code queued position writes (``agent.grid_position =
            # ...``). The table takes them now, as with a call that reads
            # the table, and the index takes them from it.
            return self._index(model, state, population, dimensions)
        # Agent writes of other columns wait on: should the table refuse one
        # at the next flush, those made before this call stay.
        sweep = base._active_sweep
        if sweep is not None and sweep.model is model:
            sweep.note()  # its writes join the queue when it ends
        if len(pending) > (own is not None) and not _note_writes(model, population, pending):
            model._flush_pending_writes()
            return self._occupancy()
        return occupancy

    @staticmethod
    def _keep_table(state: Dict[str, Any], population: Population) -> None:
        """Put a copy in place of a table object that code outside AMBER got.

        That code may still hold the object and change its columns in
        place, and the index reads the table once: the first helper call
        after a hand-out compares the table with the index and then puts a
        copy in its place, which that code does not hold.
        """
        frame = population._data
        if state.get("_ambr_handed_out_frame_id") == id(frame):
            population.replace_frame(frame.clone(), ())

    def _index(self, model: Any, state: Dict[str, Any], population: Population,
               dimensions: Tuple) -> Optional[_Occupancy]:
        """Flush the pending writes and bring the index in step with the agent table, or build it."""
        model._flush_pending_writes()
        hand_outs = state.get("_ambr_hand_outs", 0)
        occupancy = _INDEXES.get(self)
        if (
            occupancy is None
            or occupancy.population() is not population
            or occupancy.dimensions != dimensions
            or not occupancy.reread(population, hand_outs)
        ):
            occupancy = _INDEXES[self] = _Occupancy(population, dimensions, hand_outs)
        if not occupancy.regular:
            return None
        self._keep_table(state, population)
        return occupancy

    def _queue_position(self, occupancy: _Occupancy, agent_id: int, pos: Optional[Tuple]) -> bool:
        """Queue ``agent_id``'s new position and record it in the index.

        False, with nothing queued, when the write must go to the table at
        once: the table has no Object column of positions yet, or other code
        has pending position writes, which the flush applies entry by entry.
        """
        queue = occupancy.queue
        if not occupancy.object_column or (queue is not None and queue.changed):
            return False
        if queue is None:
            population = occupancy.population()
            queue = _GridWrites(
                (), population._change_counts, occupancy.cells, weakref.ref(self.model)
            )
            self.model.__dict__["_pending_writes"][_GRID_POSITION] = queue
            # Code that reads or changes the table through the population
            # finds the queued positions in it (see _GridWrites.settle).
            population._held_writes = occupancy.queue = queue
        dict.__setitem__(queue, agent_id, pos)
        occupancy.move(agent_id, pos)
        return True

    def empty_positions(self) -> List[Tuple[int, int]]:
        """Return a list of empty positions."""
        mon = active_monitor(self.model)
        if mon is not None:
            mon.record_env_read(self, "grid", ("occupancy", "*"))
        occupancy = self._occupancy()
        if occupancy is not None:
            return occupancy.empty_cells()
        occupied = set()
        df = self._read_frame()
        if not df.is_empty() and 'grid_position' in df.columns:
            # Handle both list and tuple types from Polars
            occupied = {
                tuple(p) if isinstance(p, list) else p
                for p in df['grid_position'].to_list()
                if p is not None
            }

        return [pos for pos in self.positions if pos not in occupied]

    def get_random_empty_cell(self) -> Optional[Tuple[int, ...]]:
        """Return a random unoccupied cell, or ``None`` if the grid is full."""
        mon = active_monitor(self.model)
        if mon is not None:
            mon.record_env_read(self, "grid", ("occupancy", "*"))
        occupancy = self._occupancy()
        if occupancy is not None:
            occupancy._empties()
            count = occupancy.free_count
            if not count:
                return None
            rng = getattr(self.model, 'rng', None) or np.random.default_rng()
            return occupancy.empty_cell(int(rng.integers(0, count)))
        empty = self.empty_positions()
        if not empty:
            return None
        rng = getattr(self.model, 'rng', None) or np.random.default_rng()
        return empty[int(rng.integers(0, len(empty)))]

    def _normalize_pos(self, pos) -> Tuple:
        if pos is None:
            return None
        return tuple(pos) if isinstance(pos, list) else tuple(pos)

    def _grid_pos_of(self, agent_id: Any) -> Optional[Tuple]:
        df = self._read_frame()
        if df.is_empty() or 'grid_position' not in df.columns or 'id' not in df.columns:
            return None
        rows = df.filter(pl.col('id') == agent_id)
        if rows.is_empty():
            return None
        return self._normalize_pos(rows['grid_position'].item())

    def get_agent_at_pos(self, pos) -> Optional[int]:
        """Return the agent id at ``pos``, or ``None`` if empty / unknown."""
        pos = self._normalize_pos(pos)
        mon = active_monitor(self.model)
        if mon is not None:
            mon.record_env_read(self, "grid", ("cell", pos))
        occupancy = self._occupancy()
        if occupancy is not None:
            try:
                return occupancy.first_at(pos)
            except TypeError:
                pass  # a position that cannot be hashed: compare it cell by cell
        df = self._read_frame()
        if df.is_empty() or 'grid_position' not in df.columns:
            return None
        for aid, p in zip(df['id'].to_list(), df['grid_position'].to_list()):
            if p is None:
                continue
            if self._normalize_pos(p) == pos:
                return int(aid)
        return None

    def _ensure_grid_position_column(self) -> None:
        df = self._read_frame()
        if df.is_empty():
            return
        if 'grid_position' not in df.columns:
            self._write_frame(
                df.with_columns(pl.Series('grid_position', [None] * df.height, dtype=pl.Object)),
                changed_columns=('grid_position',),
            )

    def add_agent_from_id(self, agent_id: int, pos) -> None:
        """Place (or move) agent ``agent_id`` onto ``pos`` (must be empty or same agent)."""
        pos = self._normalize_pos(pos)
        if not self.is_valid_position(pos):
            raise ValueError(f"invalid grid position {pos!r}")
        if isinstance(agent_id, np.integer):
            agent_id = int(agent_id)
        mon = active_monitor(self.model)
        old_pos = self._grid_pos_of(agent_id) if mon is not None else None
        occupancy = self._occupancy() if type(agent_id) is int else None
        if occupancy is not None and occupancy.object_column:
            try:
                occupant = occupancy.first_at(pos)
            except TypeError:
                occupancy = None
            else:
                if occupant is not None and occupant != agent_id:
                    raise ValueError(f"position {pos} already occupied by agent {occupant}")
                if agent_id not in occupancy.rows:
                    raise KeyError(f"agent {agent_id} not in model population")
                if self._queue_position(occupancy, agent_id, pos):
                    return
        occupant = self.get_agent_at_pos(pos)
        if occupant is not None and occupant != agent_id:
            raise ValueError(f"position {pos} already occupied by agent {occupant}")
        self._ensure_grid_position_column()
        df = self._read_frame()
        if df.is_empty() or agent_id not in df['id'].to_list():
            raise KeyError(f"agent {agent_id} not in model population")
        self._write_frame(
            _with_object_values(df, 'grid_position', {int(agent_id): pos}),
            changed_columns=('grid_position',),
        )
        if mon is not None:
            aid = int(agent_id)
            if old_pos is not None and old_pos != pos:
                mon.record_env_write(self, "grid", ("cell", old_pos), agent_id=aid, vacate=True)
            mon.record_env_write(self, "grid", ("cell", pos), agent_id=aid)
            mon.record_env_write(self, "grid", ("agent", aid), agent_id=aid)

    def add_agent(self, agent, pos) -> None:
        """Place an :class:`~ambr.agent.Agent` (or raw id) at ``pos``."""
        agent_id = getattr(agent, 'id', agent)
        self.add_agent_from_id(int(agent_id), pos)

    def remove_agent_from_pos(self, pos) -> Optional[int]:
        """Clear occupancy at ``pos``. Returns the agent id that was there, if any."""
        pos = self._normalize_pos(pos)
        mon = active_monitor(self.model)
        agent_id = self.get_agent_at_pos(pos)
        if mon is not None:
            mon.record_env_write(self, "grid", ("cell", pos), agent_id=agent_id)
            if agent_id is not None:
                mon.record_env_write(self, "grid", ("agent", int(agent_id)), agent_id=int(agent_id))
        if agent_id is None:
            return None
        occupancy = self._occupancy()
        if occupancy is not None and self._queue_position(occupancy, agent_id, None):
            return agent_id
        self._write_frame(
            _with_object_values(self._read_frame(), 'grid_position', {int(agent_id): None}),
            changed_columns=('grid_position',),
        )
        return agent_id

    def remove_agents(self, ids: Any) -> int:
        """Clear grid cells for all listed live agents in one bulk pass.

        Duplicate, unknown, or unplaced IDs are safe no-ops. Returns the count
        of agents whose grid cell was cleared.
        """
        id_list = _extract_agent_ids(ids)
        if not id_list:
            return 0
        df = self._read_frame()
        if df.is_empty() or "grid_position" not in df.columns or "id" not in df.columns:
            return 0
        wanted = set(id_list)
        old_positions: Dict[Any, Any] = {}
        for aid, pos in zip(df["id"].to_list(), _object_values(df, "grid_position")):
            if aid in wanted and pos is not None:
                old_positions[int(aid) if isinstance(aid, np.integer) else aid] = pos
        if not old_positions:
            return 0
        occupancy = self._occupancy()
        if occupancy is not None and occupancy.object_column:
            queued_all = True
            for aid in old_positions:
                if type(aid) is not int or not self._queue_position(occupancy, aid, None):
                    queued_all = False
                    break
            if not queued_all:
                df = self._read_frame()
                self._write_frame(
                    _with_object_values(df, "grid_position", {aid: None for aid in old_positions}),
                    changed_columns=("grid_position",),
                )
        else:
            self._write_frame(
                _with_object_values(df, "grid_position", {aid: None for aid in old_positions}),
                changed_columns=("grid_position",),
            )
        mon = active_monitor(self.model)
        if mon is not None:
            for aid, old_pos in old_positions.items():
                mon.record_env_write(self, "grid", ("cell", old_pos), agent_id=aid, vacate=True)
                mon.record_env_write(self, "grid", ("agent", aid), agent_id=aid, vacate=True)
        return len(old_positions)

    def _on_agents_removed(self, removed_ids: List[Any]) -> None:
        try:
            _INDEXES.pop(self, None)
        except TypeError:
            pass
        super()._on_agents_removed(removed_ids)

    def get_empty_cells_in_radius(self, pos, radius: int) -> List[Tuple]:
        """Empty cells within Chebyshev distance ``radius`` of ``pos`` (excl. ``pos``)."""
        pos = self._normalize_pos(pos)
        radius = int(radius)
        mon = active_monitor(self.model)
        if (
            mon is not None
            and pos is not None
            and len(pos) == len(self.dimensions)
            and all(isinstance(value, (int, np.integer)) for value in pos)
            and (2 * radius + 1) ** len(self.dimensions) <= 121
        ):
            pos_int = tuple(int(v) for v in pos)
            spans = [
                range(max(0, value - radius), min(int(dim) - 1, value + radius) + 1)
                for value, dim in zip(pos_int, self.dimensions)
            ]
            candidates = [cell for cell in product(*spans) if cell != pos_int]
            for cell in candidates:
                mon.record_env_read(self, "grid", ("cell", cell))
            occupied = set()
            df = self._read_frame()
            if not df.is_empty() and 'grid_position' in df.columns:
                occupied = {
                    tuple(p) if isinstance(p, list) else p
                    for p in df['grid_position'].to_list()
                    if p is not None
                }
            return [cell for cell in candidates if cell not in occupied]
        if mon is not None:
            mon.record_env_read(self, "grid", ("occupancy", "*"))
        occupancy = self._occupancy()
        if (
            occupancy is not None
            and pos is not None
            and len(pos) == len(occupancy.sizes)
            and all(type(value) is int for value in pos)
        ):
            return occupancy.empty_cells_near(pos, radius)
        empty = self.empty_positions()
        out = []
        for cell in empty:
            if cell == pos:
                continue
            if max(abs(a - b) for a, b in zip(cell, pos)) <= radius:
                out.append(cell)
        return out

    def move_agent(self, agent_id: int, new_position: Position) -> None:
        """Move an agent to a new grid position."""
        if new_position.topology_type != 'grid':
            raise ValueError("Position must be of type 'grid'")

        # Validate position
        if len(new_position.coordinates) != len(self.dimensions):
            raise ValueError("Position dimensions don't match grid dimensions")

        coords = list(new_position.coordinates)
        for i, (coord, dim) in enumerate(zip(coords, self.dimensions)):
            if not (0 <= coord < dim):
                if not self.torus:
                    raise ValueError("Position out of bounds")
                coords[i] = coord % dim

        # Update agent position
        if isinstance(agent_id, np.integer):
            agent_id = int(agent_id)
        new_pos = tuple(coords)
        mon = active_monitor(self.model)
        old_pos = self._grid_pos_of(agent_id) if mon is not None else None
        occupancy = self._occupancy() if type(agent_id) is int else None
        if occupancy is not None and agent_id in occupancy.rows:
            try:
                hash(new_pos)
            except TypeError:
                pass
            else:
                if self._queue_position(occupancy, agent_id, new_pos):
                    return
        df = self._read_frame()
        if not df.is_empty():
            self._write_frame(
                _with_object_values(df, 'grid_position', {int(agent_id): new_pos}),
                changed_columns=('grid_position',),
            )
            if mon is not None:
                aid = int(agent_id)
                if old_pos is not None and old_pos != new_pos:
                    mon.record_env_write(self, "grid", ("cell", old_pos), agent_id=aid, vacate=True)
                mon.record_env_write(self, "grid", ("cell", new_pos), agent_id=aid)
                mon.record_env_write(self, "grid", ("agent", aid), agent_id=aid)

class SpaceEnvironment(Environment):
    """N-dimensional continuous space environment."""

    def __init__(self, model, bounds: List[Tuple[float, float]], torus: bool = False):
        """
        Initialize continuous space environment.

        Args:
            model: Reference to the model
            bounds: List of (min, max) tuples for each dimension
            torus: Whether space wraps around boundaries
        """
        super().__init__(model)
        self.bounds = bounds
        self.dimensions = len(bounds)
        self.torus = torus

        # Initialise space-specific columns on the environment's frame. Chain
        # both onto self.df so neither overwrites the other (the previous code
        # re-read model.agents_df for the second column, dropping the first).
        if model is not None and hasattr(model, 'agents_df'):
            self.df = model.agents_df
            if 'space_position' not in self.df.columns:
                self.df = self.df.with_columns(
                    pl.Series('space_position', [None] * self.df.height, dtype=pl.Object)
                )
            if 'space_distance' not in self.df.columns:
                self.df = self.df.with_columns(
                    pl.lit(0.0).alias('space_distance')
                )

    def positions_array(self):
        """Return ``(ids, positions)`` over agents that have a position set.

        ``ids`` is shape ``(M,)``, ``positions`` is ``(M, d)``. The single place
        the tuple-valued ``space_position`` column is unpacked into a contiguous
        matrix for vectorized distance queries.
        """
        mon = active_monitor(self.model)
        if mon is not None:
            mon.record_env_read(self, "space", ("positions", "*"))
        df = self._read_frame()
        # Skip unplaced agents in Python: on an Object column, Polars 0.20's
        # is_not_null() reports None values as present.
        placed = [(i, p) for i, p in zip(df['id'].to_list(), _object_values(df, 'space_position'))
                  if p is not None] if not df.is_empty() else []
        if not placed:
            return np.empty(0, dtype=np.int64), np.empty((0, self.dimensions))
        ids = np.asarray([i for i, _ in placed], dtype=np.int64)
        pos = np.asarray([p for _, p in placed], dtype=np.float64)
        return ids, pos

    def _position_of(self, agent_id):
        """The agent's position, or ``None`` when it is unknown or unplaced."""
        df = self._read_frame()
        if df.is_empty() or 'space_position' not in df.columns:
            return None
        rows = df.filter(pl.col('id') == agent_id)
        return None if rows.is_empty() else rows['space_position'].item()

    def _distances_to(self, query, pos):
        """Vectorized Euclidean distances from ``query`` (d,) to ``pos`` (M, d).

        Torus-aware: under ``self.torus`` each per-axis gap is
        ``min(|delta|, range - |delta|)``.
        """
        diff = np.abs(pos - np.asarray(query, dtype=np.float64))
        if self.torus:
            ranges = np.array([mx - mn for mn, mx in self.bounds], dtype=np.float64)
            diff = np.minimum(diff, ranges - diff)
        return np.sqrt(np.einsum('ij,ij->i', diff, diff))

    def get_neighbors(self, pos_or_agent_id, radius: float) -> List[int]:
        """Get agents within ``radius`` of a position or an agent (vectorized).

        Replaces the former per-row Python loop / ``map_elements`` scan with a
        single numpy pass, plus an optional scipy KD-tree for large populations.
        Semantics are preserved: the queried agent is included (distance
        ``0 <= radius``) and agents without a position are skipped.
        """
        mon = active_monitor(self.model)
        if mon is not None and not isinstance(pos_or_agent_id, (list, tuple)):
            mon.record_env_read(
                self, "space", ("agent", int(pos_or_agent_id)), agent_id=int(pos_or_agent_id)
            )
        ids, pos = self.positions_array()
        if ids.size == 0:
            return []

        if isinstance(pos_or_agent_id, (list, tuple)):
            query = pos_or_agent_id
        else:
            query = self._position_of(pos_or_agent_id)
            if query is None:
                return []

        # Large-N, non-torus: KD-tree. Otherwise: vectorized brute force.
        if _HAS_KDTREE and not self.torus and ids.size >= _KDTREE_MIN_AGENTS:
            tree = _cKDTree(pos)
            idx = np.sort(np.asarray(
                tree.query_ball_point(np.asarray(query, dtype=np.float64), radius),
                dtype=np.int64,
            ))
            return ids[idx].tolist()
        dists = self._distances_to(query, pos)
        return ids[dists <= radius].tolist()

    def set_position(self, agent_ids, coords) -> None:
        """Vectorized position write for many agents at once.

        ``agent_ids`` is shape ``(M,)``; ``coords`` is ``(M, d)`` (or ``(d,)``
        for a single agent). A bulk alternative to repeated :meth:`move_agent`.
        """
        df = self._read_frame()
        if df.is_empty():
            return
        coords = np.asarray(coords, dtype=np.float64)
        if coords.ndim == 1:
            coords = coords[None, :]
        agent_ids = np.asarray(agent_ids).ravel()
        mapping = {int(i): tuple(float(c) for c in row)
                   for i, row in zip(agent_ids, coords)}
        self._write_frame(
            _with_object_values(df, 'space_position', mapping),
            changed_columns=('space_position',),
        )
        mon = active_monitor(self.model)
        if mon is not None:
            if len(agent_ids) <= 2048:
                for raw_id in agent_ids.tolist():
                    aid = int(raw_id)
                    mon.record_env_write(self, "space", ("agent", aid), agent_id=aid)
            else:
                uniq, counts = np.unique(agent_ids, return_counts=True)
                dups = uniq[counts > 1]
                for raw_id in dups.tolist():
                    aid = int(raw_id)
                    mon.record_env_write(self, "space", ("agent", aid), agent_id=aid)
                    mon.record_env_write(self, "space", ("agent", aid), agent_id=aid)
                mon.record_env_write(self, "space", ("positions", "*"))

    def remove_agents(self, ids: Any) -> int:
        """Clear continuous-space positions for all listed live agents.

        Duplicate, unknown, or unplaced IDs are safe no-ops. Returns the count
        of agents whose position was cleared.
        """
        id_list = _extract_agent_ids(ids)
        if not id_list:
            return 0
        df = self._read_frame()
        if df.is_empty() or "space_position" not in df.columns or "id" not in df.columns:
            return 0
        wanted = set(id_list)
        cleared: List[Any] = []
        for aid, pos in zip(df["id"].to_list(), _object_values(df, "space_position")):
            if aid in wanted and pos is not None:
                cleared.append(int(aid) if isinstance(aid, np.integer) else aid)
        if not cleared:
            return 0
        self._write_frame(
            _with_object_values(df, "space_position", {aid: None for aid in cleared}),
            changed_columns=("space_position",),
        )
        mon = active_monitor(self.model)
        if mon is not None:
            for aid in cleared:
                mon.record_env_write(self, "space", ("agent", aid), agent_id=aid, vacate=True)
        return len(cleared)

    def get_distance(self, pos1_or_agent1, pos2_or_agent2) -> float:
        """Calculate Euclidean distance between two positions or agents."""
        # Handle different input types
        if isinstance(pos1_or_agent1, (tuple, list)):
            pos1, pos2 = pos1_or_agent1, pos2_or_agent2
            return self._calculate_distance(pos1, pos2)
        else:
            # Agent IDs
            mon = active_monitor(self.model)
            if mon is not None:
                mon.record_env_read(
                    self, "space", ("agent", int(pos1_or_agent1)), agent_id=int(pos1_or_agent1)
                )
                mon.record_env_read(
                    self, "space", ("agent", int(pos2_or_agent2)), agent_id=int(pos2_or_agent2)
                )
            pos1 = self._position_of(pos1_or_agent1)
            pos2 = self._position_of(pos2_or_agent2)
            if pos1 is None or pos2 is None:
                return float('inf')

            return self._calculate_distance(pos1, pos2)

    def is_valid_position(self, position):
        """Check if a position is within bounds."""
        if len(position) != self.dimensions:
            return False

        for coord, (min_val, max_val) in zip(position, self.bounds):
            if not (min_val <= coord <= max_val):
                return False

        return True

    def random_position(self):
        """Get a random position within bounds."""
        rng = getattr(self.model, 'rng', None) or np.random.default_rng()

        position = []
        for min_val, max_val in self.bounds:
            coord = rng.uniform(min_val, max_val)
            position.append(coord)

        return position



    def move_agent(self, agent_id: int, new_position: Position) -> None:
        """Move an agent to a new continuous position."""
        if new_position.topology_type != 'space':
            raise ValueError("Position must be of type 'space'")

        # Validate position
        if len(new_position.coordinates) != self.dimensions:
            raise ValueError("Position dimensions don't match space dimensions")

        coords = list(new_position.coordinates)
        for i, (coord, (min_val, max_val)) in enumerate(zip(coords, self.bounds)):
            if self.torus:
                # Wrap coordinates for torus topology
                range_size = max_val - min_val
                coords[i] = min_val + ((coord - min_val) % range_size)
            elif not (min_val <= coord <= max_val):
                raise ValueError("Position out of bounds")

        # Update agent position. set_position normalises to an Object column,
        # avoiding dtype conflicts between list- and object-typed positions.
        self.set_position([agent_id], [tuple(coords)])

    def _calculate_distance(self, pos1: Tuple[float, ...], pos2: Tuple[float, ...]) -> float:
        """Calculate Euclidean distance between two positions."""
        if self.torus:
            # Handle torus wrapping
            distance_squared = 0
            for p1, p2, (min_val, max_val) in zip(pos1, pos2, self.bounds):
                range_size = max_val - min_val
                diff = abs(p1 - p2)
                wrap_diff = range_size - diff
                min_diff = min(diff, wrap_diff)
                distance_squared += min_diff ** 2
            return np.sqrt(distance_squared)
        else:
            return np.sqrt(sum((p1 - p2) ** 2 for p1, p2 in zip(pos1, pos2)))

class NetworkEnvironment(Environment):
    """Graph-based network environment."""

    def __init__(self, model, graph: Optional[nx.Graph] = None):
        """
        Initialize network environment.

        Args:
            model: Reference to the model
            graph: Optional initial network graph
        """
        super().__init__(model)
        if graph is not None:
            self.graph = graph
        else:
            self.graph = nx.Graph()

        # Initialise network-specific columns on the model's DataFrame if needed.
        # Chain both onto df so the second column doesn't drop the first (the
        # previous code re-read model.agents_df for each, losing node_id).
        if model is not None and hasattr(model, 'agents_df'):
            df = model.agents_df
            if 'node_id' not in df.columns:
                df = df.with_columns(pl.lit(None, dtype=pl.Int64).alias('node_id'))
            if 'network_distance' not in df.columns:
                df = df.with_columns(pl.lit(0.0).alias('network_distance'))
            self.df = df

    @property
    def nodes(self):
        """Get all nodes in the network."""
        mon = active_monitor(self.model)
        if mon is not None:
            mon.record_env_read(self, "network", ("nodes", "*"))
        return list(self.graph.nodes())

    @property
    def edges(self):
        """Get all edges in the network."""
        mon = active_monitor(self.model)
        if mon is not None:
            mon.record_env_read(self, "network", ("edges", "*"))
        return list(self.graph.edges())

    def _edge_key(self, n1: Any, n2: Any) -> Tuple[Any, Any]:
        if self.graph.is_directed():
            return (n1, n2)
        try:
            return (n1, n2) if n1 <= n2 else (n2, n1)
        except TypeError:
            return (n1, n2)

    def add_node(self, node_id, **attr):
        """Add a node to the network."""
        self.graph.add_node(node_id, **attr)
        mon = active_monitor(self.model)
        if mon is not None:
            mon.record_env_write(self, "network", ("node", node_id))
            for key in attr:
                mon.record_env_write(self, "network", ("node_attr", (node_id, key)))

    def remove_node(self, node_id):
        """Remove a node from the network."""
        mon = active_monitor(self.model)
        neighbors = (
            list(self.graph.neighbors(node_id))
            if mon is not None and self.graph.has_node(node_id)
            else []
        )
        self.graph.remove_node(node_id)
        if mon is not None:
            mon.record_env_write(self, "network", ("node", node_id))
            for nb in neighbors:
                mon.record_env_write(self, "network", ("adj", nb), vacate=True)

    def set_node_attr(
        self, node_or_agent_id, key: str, value: Any, *, as_node: bool = False
    ) -> None:
        """Set attribute ``key`` on a network node (agent-first unless ``as_node``)."""
        mon = active_monitor(self.model)
        if not as_node and mon is not None:
            is_agent, node_id = self._agent_node_id(node_or_agent_id)
            if is_agent:
                mon.record_env_read(self, "network", ("agent", node_or_agent_id))
                if node_id is None:
                    raise KeyError(f"agent {node_or_agent_id!r} is not placed on a node")
            else:
                node_id = node_or_agent_id
        else:
            node_id, ok = self._resolve_to_node(node_or_agent_id, as_node=as_node)
            if not ok or node_id is None:
                raise KeyError(f"agent {node_or_agent_id!r} is not placed on a node")
        if not self.graph.has_node(node_id):
            raise KeyError(f"node {node_id!r} does not exist in network")
        self.graph.nodes[node_id][key] = value
        if mon is not None:
            mon.record_env_write(self, "network", ("node_attr", (node_id, key)))

    def get_node_attr(
        self, node_or_agent_id, key: str, default: Any = None, *, as_node: bool = False
    ) -> Any:
        """Get attribute ``key`` from a network node (agent-first unless ``as_node``)."""
        mon = active_monitor(self.model)
        if not as_node and mon is not None:
            is_agent, node_id = self._agent_node_id(node_or_agent_id)
            if is_agent:
                mon.record_env_read(self, "network", ("agent", node_or_agent_id))
                if node_id is None:
                    raise KeyError(f"agent {node_or_agent_id!r} is not placed on a node")
            else:
                node_id = node_or_agent_id
        else:
            node_id, ok = self._resolve_to_node(node_or_agent_id, as_node=as_node)
            if not ok or node_id is None:
                raise KeyError(f"agent {node_or_agent_id!r} is not placed on a node")
        if not self.graph.has_node(node_id):
            raise KeyError(f"node {node_id!r} does not exist in network")
        if mon is not None:
            mon.record_env_read(self, "network", ("node_attr", (node_id, key)))
        return self.graph.nodes[node_id].get(key, default)

    def _population_df(self) -> Optional[pl.DataFrame]:
        """Live population frame when available (prefer ``model._agents_frame``)."""
        return self._read_frame()

    def _agent_node_id(self, agent_id) -> tuple:
        """Resolve agent → graph node without crashing on missing columns.

        Returns ``(is_agent, node_id)``:

        * ``is_agent=False`` — no matching agent row; caller may use graph-node path
        * ``is_agent=True, node_id=None`` — agent exists but is unplaced / no
          ``node_id`` column yet (do **not** fall through to graph node ``id``)
        * ``is_agent=True, node_id=<int>`` — agent placed on that node
        """
        df = self._population_df()
        if df is None or df.is_empty() or "id" not in df.columns:
            return False, None
        rows = df.filter(pl.col("id") == agent_id)
        if rows.is_empty():
            return False, None
        if "node_id" not in rows.columns:
            return True, None
        node_id = rows["node_id"].item()
        return True, node_id

    def _resolve_to_node(self, node_or_agent_id, *, as_node: bool = False):
        """Map agent-or-node id → graph node id (agent-first unless ``as_node``).

        Returns ``(resolved, ok)`` where ``ok=False`` means unplaced agent
        (caller should not treat the raw id as a graph node).
        """
        if as_node:
            return node_or_agent_id, True
        is_agent, node_id = self._agent_node_id(node_or_agent_id)
        if is_agent:
            return node_id, node_id is not None
        return node_or_agent_id, True

    def get_neighbors(self, node_or_agent_id, *, as_node: bool = False) -> List[int]:
        """Get neighboring **nodes** or **agents** in the network.

        When agent and graph node IDs overlap (common with ``0..n-1``), agent
        identity wins unless ``as_node=True``:

        * **Agent path** (default if ``id`` is a known agent): return neighbor
          **agent ids** (via their ``node_id`` placement). Unplaced agents /
          missing ``node_id`` column → empty list (never crash, never treat as
          graph node).
        * **Node path** (``as_node=True``, or id is not a population agent):
          return neighbor **graph node ids**.
        """
        mon = active_monitor(self.model)
        if not as_node:
            is_agent, node_id = self._agent_node_id(node_or_agent_id)
            if is_agent:
                if mon is not None:
                    mon.record_env_read(self, "network", ("agent", node_or_agent_id))
                if node_id is None or not self.graph.has_node(node_id):
                    return []
                if mon is not None:
                    mon.record_env_read(self, "network", ("adj", node_id))
                neighbor_nodes = list(self.graph.neighbors(node_id))
                if mon is not None:
                    for nb in neighbor_nodes:
                        mon.record_env_read(self, "network", ("node_agents", nb))
                df = self._population_df()
                if (
                    df is None
                    or df.is_empty()
                    or "node_id" not in df.columns
                    or "id" not in df.columns
                ):
                    return []
                return df.filter(pl.col("node_id").is_in(neighbor_nodes))[
                    "id"
                ].to_list()

        if mon is not None:
            mon.record_env_read(self, "network", ("adj", node_or_agent_id))
        if self.graph.has_node(node_or_agent_id):
            return list(self.graph.neighbors(node_or_agent_id))
        return []

    def get_distance(
        self, node1_or_agent1, node2_or_agent2, *, as_node: bool = False
    ) -> float:
        """Shortest-path distance (agent-first; see :meth:`get_neighbors`)."""
        mon = active_monitor(self.model)
        if mon is not None:
            if not as_node:
                is_a1, node1 = self._agent_node_id(node1_or_agent1)
                is_a2, node2 = self._agent_node_id(node2_or_agent2)
                if is_a1:
                    mon.record_env_read(self, "network", ("agent", node1_or_agent1))
                if is_a2:
                    mon.record_env_read(self, "network", ("agent", node2_or_agent2))
                ok1 = (not is_a1) or node1 is not None
                ok2 = (not is_a2) or node2 is not None
                if not is_a1:
                    node1 = node1_or_agent1
                if not is_a2:
                    node2 = node2_or_agent2
            else:
                node1, ok1 = node1_or_agent1, True
                node2, ok2 = node2_or_agent2, True
            mon.record_env_read(self, "network", ("topology", "*"))
        else:
            node1, ok1 = self._resolve_to_node(node1_or_agent1, as_node=as_node)
            node2, ok2 = self._resolve_to_node(node2_or_agent2, as_node=as_node)
        if not ok1 or not ok2 or node1 is None or node2 is None:
            return float("inf")
        if not self.graph.has_node(node1) or not self.graph.has_node(node2):
            return float("inf")
        try:
            return nx.shortest_path_length(self.graph, node1, node2)
        except nx.NetworkXNoPath:
            return float("inf")

    def get_degree(self, node_or_agent_id, *, as_node: bool = False):
        """Degree of a node or agent (agent-first unless ``as_node``)."""
        mon = active_monitor(self.model)
        if not as_node:
            is_agent, node_id = self._agent_node_id(node_or_agent_id)
            if is_agent:
                if mon is not None:
                    mon.record_env_read(self, "network", ("agent", node_or_agent_id))
                    if node_id is not None:
                        mon.record_env_read(self, "network", ("adj", node_id))
                if node_id is None or not self.graph.has_node(node_id):
                    return 0
                return self.graph.degree(node_id)
        if mon is not None:
            mon.record_env_read(self, "network", ("adj", node_or_agent_id))
        if self.graph.has_node(node_or_agent_id):
            return self.graph.degree(node_or_agent_id)
        return 0

    def get_clustering(self, node_or_agent_id=None, *, as_node: bool = False):
        """Clustering coefficient (agent-first unless ``as_node``)."""
        mon = active_monitor(self.model)
        if node_or_agent_id is None:
            if mon is not None:
                mon.record_env_read(self, "network", ("topology", "*"))
            return nx.average_clustering(self.graph)
        if not as_node:
            is_agent, node_id = self._agent_node_id(node_or_agent_id)
            if is_agent:
                if mon is not None:
                    mon.record_env_read(self, "network", ("agent", node_or_agent_id))
                if node_id is None or not self.graph.has_node(node_id):
                    return 0.0
                if mon is not None:
                    mon.record_env_read(self, "network", ("adj", node_id))
                    for nb in self.graph.neighbors(node_id):
                        mon.record_env_read(self, "network", ("adj", nb))
                return nx.clustering(self.graph, node_id)
        if mon is not None:
            mon.record_env_read(self, "network", ("adj", node_or_agent_id))
            if self.graph.has_node(node_or_agent_id):
                for nb in self.graph.neighbors(node_or_agent_id):
                    mon.record_env_read(self, "network", ("adj", nb))
        if self.graph.has_node(node_or_agent_id):
            return nx.clustering(self.graph, node_or_agent_id)
        return 0.0

    def random_node(self):
        """Get a random node from the network."""
        if not self.graph.nodes():
            return None
        rng = getattr(self.model, 'rng', None) or np.random.default_rng()
        nodes = self.nodes
        return nodes[int(rng.integers(0, len(nodes)))]

    def move_agent(self, agent_id: int, new_position: Position) -> None:
        """Move an agent to a new node in the network."""
        if new_position.topology_type != 'network':
            raise ValueError("Position must be of type 'network'")

        # Validate node exists
        new_node = new_position.coordinates[0]
        if not self.graph.has_node(new_node):
            raise ValueError("Node does not exist in network")

        # Update agent position
        mon = active_monitor(self.model)
        old_node = self._agent_node_id(agent_id)[1] if mon is not None else None
        df = self._read_frame()
        if not df.is_empty():
            if 'node_id' not in df.columns:  # environment created before its agents
                df = df.with_columns(pl.lit(None, dtype=pl.Int64).alias('node_id'))
            self._write_frame(
                df.with_columns([
                    pl.when(pl.col('id') == agent_id)
                    .then(pl.lit(new_node))
                    .otherwise(pl.col('node_id'))
                    .alias('node_id')
                ]),
                changed_columns=('node_id',),
            )
            if mon is not None:
                aid = int(agent_id)
                mon.record_env_write(self, "network", ("agent", aid), agent_id=aid)
                if old_node is not None and old_node != new_node:
                    mon.record_env_write(
                        self, "network", ("node_agents", old_node), agent_id=aid, vacate=True
                    )
                mon.record_env_write(
                    self, "network", ("node_agents", new_node), agent_id=aid, vacate=True
                )

    def remove_agents(self, ids: Any, *, remove_nodes: bool = False) -> int:
        """Unplace listed agents from their network nodes in one bulk pass.

        Shared graph nodes are preserved by default; pass ``remove_nodes=True``
        to also delete the occupied nodes from ``self.graph``. Duplicate,
        unknown, or unplaced IDs are safe no-ops. Returns the count of agents
        whose placement was cleared.
        """
        id_list = _extract_agent_ids(ids)
        if not id_list:
            return 0
        df = self._read_frame()
        if df.is_empty() or "node_id" not in df.columns or "id" not in df.columns:
            return 0
        wanted = set(id_list)
        old_nodes: Dict[Any, Any] = {}
        for aid, node in zip(df["id"].to_list(), df["node_id"].to_list()):
            if aid in wanted and node is not None:
                old_nodes[int(aid) if isinstance(aid, np.integer) else aid] = node
        if not old_nodes:
            return 0
        cleared_ids = list(old_nodes)
        updated = df.with_columns(
            pl.when(pl.col("id").is_in(cleared_ids))
            .then(pl.lit(None, dtype=df.schema["node_id"]))
            .otherwise(pl.col("node_id"))
            .alias("node_id")
        )
        self._write_frame(updated, changed_columns=("node_id",))
        mon = active_monitor(self.model)
        if mon is not None:
            for aid, old_node in old_nodes.items():
                mon.record_env_write(self, "network", ("agent", aid), agent_id=aid, vacate=True)
                mon.record_env_write(
                    self, "network", ("node_agents", old_node), agent_id=aid, vacate=True
                )
        if remove_nodes:
            for node_id in dict.fromkeys(old_nodes.values()):
                if self.graph.has_node(node_id):
                    self.remove_node(node_id)
        return len(old_nodes)

    def add_edge(
        self, node1_or_agent1, node2_or_agent2, *, as_node: bool = False, **attr
    ) -> None:
        """Add an edge between two nodes or agents (agent-first unless ``as_node``)."""
        mon = active_monitor(self.model)
        if as_node:
            self.graph.add_edge(node1_or_agent1, node2_or_agent2, **attr)
            if mon is not None:
                ek = self._edge_key(node1_or_agent1, node2_or_agent2)
                mon.record_env_write(self, "network", ("edge", ek))
                mon.record_env_write(self, "network", ("adj", node1_or_agent1), vacate=True)
                mon.record_env_write(self, "network", ("adj", node2_or_agent2), vacate=True)
            return
        is_a1, n1 = self._agent_node_id(node1_or_agent1)
        is_a2, n2 = self._agent_node_id(node2_or_agent2)
        if is_a1 or is_a2:
            # Agent mode: both endpoints must be known, placed agents.
            if not is_a1 or not is_a2:
                raise ValueError("One or both agents not found")
            if n1 is None or n2 is None:
                raise ValueError("Both agents must be assigned to nodes")
            self.graph.add_edge(n1, n2, **attr)
            if mon is not None:
                mon.record_env_read(self, "network", ("agent", node1_or_agent1))
                mon.record_env_read(self, "network", ("agent", node2_or_agent2))
                ek = self._edge_key(n1, n2)
                mon.record_env_write(self, "network", ("edge", ek))
                mon.record_env_write(self, "network", ("adj", n1), vacate=True)
                mon.record_env_write(self, "network", ("adj", n2), vacate=True)
        else:
            self.graph.add_edge(node1_or_agent1, node2_or_agent2, **attr)
            if mon is not None:
                ek = self._edge_key(node1_or_agent1, node2_or_agent2)
                mon.record_env_write(self, "network", ("edge", ek))
                mon.record_env_write(self, "network", ("adj", node1_or_agent1), vacate=True)
                mon.record_env_write(self, "network", ("adj", node2_or_agent2), vacate=True)

    def remove_edge(
        self, node1_or_agent1, node2_or_agent2, *, as_node: bool = False
    ) -> None:
        """Remove an edge between two nodes or agents (agent-first unless ``as_node``)."""
        mon = active_monitor(self.model)
        if as_node:
            self.graph.remove_edge(node1_or_agent1, node2_or_agent2)
            if mon is not None:
                ek = self._edge_key(node1_or_agent1, node2_or_agent2)
                mon.record_env_write(self, "network", ("edge", ek))
                mon.record_env_write(self, "network", ("adj", node1_or_agent1), vacate=True)
                mon.record_env_write(self, "network", ("adj", node2_or_agent2), vacate=True)
            return
        is_a1, n1 = self._agent_node_id(node1_or_agent1)
        is_a2, n2 = self._agent_node_id(node2_or_agent2)
        if is_a1 or is_a2:
            if not is_a1 or not is_a2:
                raise ValueError("One or both agents not found")
            if n1 is None or n2 is None:
                raise ValueError("Both agents must be assigned to nodes")
            self.graph.remove_edge(n1, n2)
            if mon is not None:
                mon.record_env_read(self, "network", ("agent", node1_or_agent1))
                mon.record_env_read(self, "network", ("agent", node2_or_agent2))
                ek = self._edge_key(n1, n2)
                mon.record_env_write(self, "network", ("edge", ek))
                mon.record_env_write(self, "network", ("adj", n1), vacate=True)
                mon.record_env_write(self, "network", ("adj", n2), vacate=True)
        else:
            self.graph.remove_edge(node1_or_agent1, node2_or_agent2)
            if mon is not None:
                ek = self._edge_key(node1_or_agent1, node2_or_agent2)
                mon.record_env_write(self, "network", ("edge", ek))
                mon.record_env_write(self, "network", ("adj", node1_or_agent1), vacate=True)
                mon.record_env_write(self, "network", ("adj", node2_or_agent2), vacate=True)
