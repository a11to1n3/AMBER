"""Agent networks stored as compressed sparse row arrays.

A :class:`Network` holds edges between agent ids. Its aggregations over a
column (:meth:`~Network.sum`, :meth:`~Network.mean`, :meth:`~Network.min`,
:meth:`~Network.max`, :meth:`~Network.count`) return one value per agent,
aligned with the rows of ``model.agents``: NumPy arrays on the CPU and CuPy
arrays during ``model.gpu().run()``.

Each aggregation is defined by a Python loop over the agent's neighbours in
order, and the CPU and GPU give that loop's result bit for bit. Neighbours
are visited in the order networkx lists them for a graph built by the same
edge additions: each agent's neighbours in the order their edges were first
added. Sums add one value at a time (``total += x[j]``, with no fused
multiply-add), so they do not depend on the device.
"""

from __future__ import annotations

import functools
import itertools
import numbers
import weakref
from dataclasses import dataclass
from types import MethodType
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .contract import active_monitor
from .gpu import to_host

_DIRECTIONS = ("out", "in")
_I64_MAX = (1 << 63) - 1
_EXACT_FLOAT = 1 << 53

# Row-indexed arrays built for the current population, per network. Kept
# outside the network so the replay snapshot of model state does not copy them.
_ROW_CACHE: "weakref.WeakKeyDictionary[Network, Dict[str, Any]]" = weakref.WeakKeyDictionary()
# Every edit takes a new stamp, so a cache built before a replay restored an
# older edge set never matches a later edit.
_STAMPS = itertools.count(1)


@dataclass(eq=False)
class _Entries:
    """Adjacency entries: ``rows[k]`` has neighbour ``cols[k]``.

    The entries of a row are stored in neighbour order: an edit keeps that
    order (a new edge goes after every existing entry). Arrays are never
    changed in place; edits build new arrays. A dataclass, so the replay
    snapshot records and restores its fields.
    """

    rows: np.ndarray
    cols: np.ndarray
    weights: Optional[np.ndarray]

    @classmethod
    def empty(cls, weighted: bool) -> "_Entries":
        ints = np.empty(0, dtype=np.int64)
        return cls(ints, ints.copy(), np.empty(0, dtype=np.float64) if weighted else None)

    def select(self, mask) -> "_Entries":
        return _Entries(
            self.rows[mask], self.cols[mask], None if self.weights is None else self.weights[mask],
        )

    def extend(self, rows, cols, weights) -> "_Entries":
        return _Entries(
            np.concatenate([self.rows, rows]), np.concatenate([self.cols, cols]),
            None if self.weights is None else np.concatenate([self.weights, weights]),
        )


def _as_ids(values: Any, name: str) -> np.ndarray:
    array = np.asarray(to_host(values))
    if array.ndim == 0:
        array = array.reshape(1)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.dtype == object and array.size:
        if not all(isinstance(v, numbers.Integral) and not isinstance(v, bool) for v in array):
            raise TypeError(f"{name} must hold integer agent ids")
        if any(v < -(1 << 63) or v > _I64_MAX for v in array):
            raise OverflowError(f"{name} holds an id outside the signed 64-bit range")
        return array.astype(np.int64)
    if array.size == 0:
        return np.empty(0, dtype=np.int64)
    if array.dtype.kind == "u":
        if int(array.max()) > _I64_MAX:
            raise OverflowError(f"{name} holds an id outside the signed 64-bit range")
    elif array.dtype.kind != "i":
        raise TypeError(f"{name} must hold integer agent ids, not {array.dtype}")
    # Always a copy: the network never shares memory with the caller's array.
    return np.array(array, dtype=np.int64)


def _as_weights(values: Any, size: int) -> Optional[np.ndarray]:
    if values is None:
        return None
    array = np.asarray(to_host(values))
    if array.ndim == 0:
        array = np.full(size, array)
    if array.shape != (size,):
        raise ValueError(f"weights must have one value per edge ({size}), got shape {array.shape}")
    if array.dtype.kind not in "biuf":
        raise TypeError(f"weights must be numbers, not {array.dtype}")
    return np.array(array, dtype=np.float64)


def _pair_codes(*pairs: Tuple[np.ndarray, np.ndarray]) -> Tuple[np.ndarray, ...]:
    """One integer per (a, b) pair, equal exactly when the pairs are equal."""
    parts = [array for pair in pairs for array in pair]
    filled = [p for p in parts if len(p)]
    if not filled:
        return tuple(np.empty(0, dtype=np.int64) for _ in pairs)
    if min(int(p.min()) for p in filled) >= 0 and max(int(p.max()) for p in filled) < (1 << 31):
        return tuple((a << 32) | b for a, b in pairs)
    _, inverse = np.unique(np.concatenate(parts), return_inverse=True)
    inverse = inverse.astype(np.int64).ravel()
    size = int(inverse.max()) + 1
    codes = []
    offset = 0
    for a, b in pairs:
        ia = inverse[offset: offset + len(a)]
        offset += len(a)
        ib = inverse[offset: offset + len(b)]
        offset += len(b)
        codes.append(ia * size + ib)
    return tuple(codes)


def _first_and_last(keys: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Drop repeated keys: the indices to keep and the index giving each one's value.

    A repeated key keeps its first occurrence and takes the value of its
    last. The kept indices are in their original order. None when no key
    repeats.
    """
    ordered = np.sort(keys)
    repeated = ordered[1:][ordered[1:] == ordered[:-1]]
    if not len(repeated):
        return None
    repeated = np.unique(repeated)
    involved = np.flatnonzero(_lookup(repeated, keys)[1])
    order = involved[np.argsort(keys[involved], kind="stable")]
    grouped = keys[order]
    starts = np.flatnonzero(np.concatenate([[True], grouped[1:] != grouped[:-1]]))
    ends = np.concatenate([starts[1:], [len(order)]]) - 1
    first, last = order[starts], order[ends]
    keep = np.ones(len(keys), dtype=bool)
    keep[involved] = False
    keep[first] = True
    kept = np.flatnonzero(keep)
    take = kept.copy()
    take[np.searchsorted(kept, first)] = last
    return kept, take


def _stable_order(rows: np.ndarray) -> np.ndarray:
    """Indices that sort ``rows``, keeping equal rows in their stored order."""
    size = len(rows)
    if size and size < (1 << 32) and int(rows.min()) >= 0 and int(rows.max()) < (1 << 31):
        # Each key is unique, so the fast unstable sort gives the stable order.
        keyed = np.sort((rows.astype(np.int64) << 32) | np.arange(size, dtype=np.int64))
        return keyed & 0xFFFFFFFF
    return np.argsort(rows, kind="stable")


def _member(keys: np.ndarray, pool: np.ndarray) -> np.ndarray:
    """Whether each key is in ``pool``."""
    if not len(pool) or not len(keys):
        return np.zeros(len(keys), dtype=bool)
    if len(keys) <= 32:
        return np.array([bool((pool == key).any()) for key in keys.tolist()], dtype=bool)
    ordered = np.sort(pool)
    return _lookup(ordered, keys)[1]


def _lookup(sorted_keys: np.ndarray, keys: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Positions of ``keys`` in ``sorted_keys`` and whether each was found."""
    if not len(sorted_keys):
        return np.zeros(len(keys), dtype=np.int64), np.zeros(len(keys), dtype=bool)
    index = np.searchsorted(sorted_keys, keys)
    clipped = np.minimum(index, len(sorted_keys) - 1)
    return clipped, sorted_keys[clipped] == keys


def _quiet(method):
    """Run without NumPy floating-point warnings; the Python loop gives inf or NaN silently."""

    @functools.wraps(method)
    def wrapper(*args, **kwargs):
        with np.errstate(all="ignore"):
            return method(*args, **kwargs)

    return wrapper


def _is_cupy(array: Any) -> bool:
    return type(array).__module__.split(".")[0] == "cupy"


class Network:
    """Edges between agents, stored as compressed sparse row arrays.

    ``sources``, ``targets`` and ``weights`` give the initial edges, in the
    order they are added. An undirected network (the default) treats
    ``(a, b)`` and ``(b, a)`` as one edge. Adding an edge that exists keeps
    its position and takes the new weight, as networkx does.

    Edges refer to agent ids. Aggregations cover the agents in
    ``model.agents``; edges to agents that are not in the population are
    ignored, and agents without edges have no neighbours.
    """

    def __init__(
        self,
        model: Any,
        sources: Any = (),
        targets: Any = (),
        weights: Any = None,
        *,
        directed: bool = False,
    ):
        self.model = model
        self._directed = bool(directed)
        self._weighted = False
        self._version = next(_STAMPS)
        self._out = _Entries.empty(False)
        self._in = _Entries.empty(False) if self._directed else None
        register = getattr(model, "_register_environment", None) if model is not None else None
        if isinstance(register, MethodType):
            register(self)
        self.add_edges(sources, targets, weights)

    # --- construction -------------------------------------------------------

    @classmethod
    def from_networkx(cls, model: Any, graph: Any, *, weight: Optional[str] = None) -> "Network":
        """Build a network from a networkx graph whose nodes are agent ids.

        Each agent's neighbours keep the order of ``graph.adj``. With
        ``weight="weight"`` (or another edge attribute name) the edges take
        that attribute, 1.0 where it is missing.
        """
        if graph.is_multigraph():
            raise TypeError("multigraphs are not supported; convert to nx.Graph or nx.DiGraph")
        for node in graph.nodes:
            if not isinstance(node, numbers.Integral) or isinstance(node, bool):
                raise TypeError(f"network nodes must be integer agent ids, got {node!r}")
        network = cls(model, directed=graph.is_directed())
        network._weighted = weight is not None

        def entries(adjacency) -> _Entries:
            rows, cols, values = [], [], []
            for node, neighbours in adjacency:
                for other, data in neighbours.items():
                    rows.append(node)
                    cols.append(other)
                    if weight is not None:
                        values.append(data.get(weight, 1.0))
            count = len(rows)
            return _Entries(
                _as_ids(np.array(rows, dtype=object), "nodes") if count else np.empty(0, np.int64),
                _as_ids(np.array(cols, dtype=object), "nodes") if count else np.empty(0, np.int64),
                None if weight is None else _as_weights(np.array(values, dtype=float), count),
            )

        network._out = entries(graph.adjacency())
        if network._directed:
            network._in = entries(graph.pred.items())
        network._version = next(_STAMPS)
        return network

    def to_networkx(self) -> Any:
        """The network as a networkx ``Graph`` or ``DiGraph`` with agent ids as nodes.

        Every agent in the population is a node. Edges keep their weights
        (as the ``weight`` attribute when the network is weighted).
        """
        import networkx as nx

        mon = active_monitor(self.model)
        if mon is not None:
            mon.record_env_read(self, "network", ("topology", "*"))
        graph = nx.DiGraph() if self._directed else nx.Graph()
        frame = self.model._frame_for_columns()
        if "id" in frame.columns:
            graph.add_nodes_from(int(i) for i in frame["id"].to_list())
        out = self._out
        order = _stable_order(out.rows)
        rows, cols = out.rows[order].tolist(), out.cols[order].tolist()
        if out.weights is None:
            graph.add_edges_from(zip(rows, cols))
        else:
            weights = out.weights[order].tolist()
            graph.add_weighted_edges_from(zip(rows, cols, weights))
        return graph

    # --- structure ----------------------------------------------------------

    @property
    def directed(self) -> bool:
        """True when edges have a direction."""
        return self._directed

    @property
    def weighted(self) -> bool:
        """True when edges carry weights."""
        return self._weighted

    @property
    def num_edges(self) -> int:
        """Number of edges (an undirected edge counts once)."""
        mon = active_monitor(self.model)
        if mon is not None:
            mon.record_env_read(self, "network", ("topology", "*"))
        out = self._out
        if self._directed:
            return int(len(out.rows))
        return int(np.count_nonzero(out.rows <= out.cols))

    def _canonical(self, a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self._directed:
            return a, b
        return np.minimum(a, b), np.maximum(a, b)

    def _entry_sets(self):
        sets = [("out", self._out)]
        if self._in is not None:
            sets.append(("in", self._in))
        return sets

    def add_edges(self, sources: Any, targets: Any, weights: Any = None) -> None:
        """Add edges from ``sources[k]`` to ``targets[k]`` in order.

        An edge that already exists keeps its position among each agent's
        neighbours and takes the new weight; without ``weights`` it keeps its
        weight, and new edges of a weighted network get 1.0. Weights given to
        an unweighted network make it weighted, with weight 1.0 on the
        existing edges.
        """
        sources = _as_ids(sources, "sources")
        targets = _as_ids(targets, "targets")
        if sources.shape != targets.shape:
            raise ValueError("sources and targets must have the same length")
        values = _as_weights(weights, len(sources))
        if values is not None and not self._weighted:
            self._make_weighted()
            self._version = next(_STAMPS)
        if not len(sources):
            return
        # Without weights, new edges of a weighted network get 1.0 and edges
        # that exist keep theirs, as networkx keeps an existing edge's data.
        keep_weights = values is None and self._weighted
        if keep_weights:
            values = np.ones(len(sources), dtype=np.float64)

        a, b = self._canonical(sources, targets)
        out = self._out
        existing = out.rows <= out.cols if not self._directed else slice(None)
        new_keys, old_keys = _pair_codes((a, b), (out.rows[existing], out.cols[existing]))

        # Repeated edges in one call: the first keeps the position, the last
        # gives the weight.
        repeats = _first_and_last(new_keys)
        if repeats is not None:
            keep, take = repeats
            a, b = a[keep], b[keep]
            sources, targets, keys = sources[keep], targets[keep], new_keys[keep]
            if values is not None:
                values = values[take]
        else:
            keys = new_keys

        present = _member(keys, old_keys)
        if values is not None and present.any() and not keep_weights:
            self._update_weights(a[present], b[present], values[present])
        fresh = ~present
        if fresh.any():
            self._append(sources[fresh], targets[fresh], None if values is None else values[fresh])
        self._version = next(_STAMPS)
        mon = active_monitor(self.model)
        if mon is not None:
            if len(a) > 256:
                mon.record_env_write(self, "network", ("topology", "*"))
            else:
                for u, v in zip(a.tolist(), b.tolist()):
                    mon.record_env_write(self, "network", ("edge", (u, v)))
                    mon.record_env_write(self, "network", ("adj", u), vacate=True)
                    mon.record_env_write(self, "network", ("adj", v), vacate=True)

    def _make_weighted(self) -> None:
        self._weighted = True
        for name, entries in self._entry_sets():
            setattr(self, f"_{name}", _Entries(
                entries.rows, entries.cols, np.ones(len(entries.rows), dtype=np.float64),
            ))

    def _update_weights(self, a, b, values) -> None:
        for name, entries in self._entry_sets():
            rows, cols = (entries.rows, entries.cols) if name == "out" else (entries.cols, entries.rows)
            ea, eb = self._canonical(rows, cols)
            update_keys, entry_keys = _pair_codes((a, b), (ea, eb))
            order = np.argsort(update_keys, kind="stable")
            position, found = _lookup(update_keys[order], entry_keys)
            weights = entries.weights.copy()
            weights[found] = values[order][position[found]]
            setattr(self, f"_{name}", _Entries(entries.rows, entries.cols, weights))

    def _append(self, sources, targets, values) -> None:
        if self._in is not None:
            self._out = self._out.extend(sources, targets, values)
            self._in = self._in.extend(targets, sources, values)
            return
        # Each edge adds an entry to both ends (one for a self-loop). Entries
        # go in edge order, so every row keeps its neighbours in that order.
        rows = np.stack([sources, targets], axis=1).ravel()
        cols = np.stack([targets, sources], axis=1).ravel()
        keep = np.ones(len(rows), dtype=bool)
        keep[1::2] = sources != targets
        self._out = self._out.extend(
            rows[keep], cols[keep], None if values is None else np.repeat(values, 2)[keep],
        )

    def remove_edges(self, sources: Any, targets: Any) -> None:
        """Remove the edges from ``sources[k]`` to ``targets[k]``; missing edges are ignored."""
        sources = _as_ids(sources, "sources")
        targets = _as_ids(targets, "targets")
        if sources.shape != targets.shape:
            raise ValueError("sources and targets must have the same length")
        if not len(sources):
            return
        a, b = self._canonical(sources, targets)
        for name, entries in self._entry_sets():
            rows, cols = (entries.rows, entries.cols) if name == "out" else (entries.cols, entries.rows)
            ea, eb = self._canonical(rows, cols)
            removed, entry_keys = _pair_codes((a, b), (ea, eb))
            setattr(self, f"_{name}", entries.select(~np.isin(entry_keys, removed)))
        self._version = next(_STAMPS)
        mon = active_monitor(self.model)
        if mon is not None:
            if len(a) > 256:
                mon.record_env_write(self, "network", ("topology", "*"))
            else:
                for u, v in zip(a.tolist(), b.tolist()):
                    mon.record_env_write(self, "network", ("edge", (u, v)))
                    mon.record_env_write(self, "network", ("adj", u), vacate=True)
                    mon.record_env_write(self, "network", ("adj", v), vacate=True)

    def _drop_incident_edges(self, agent_ids: np.ndarray) -> int:
        """Remove all edges touching ``agent_ids``; returns removed edge count."""
        if agent_ids.size == 0:
            return 0
        out = self._out
        before_edges = (
            int(len(out.rows))
            if self._directed
            else int(np.count_nonzero(out.rows <= out.cols))
        )
        changed = False
        for name, entries in self._entry_sets():
            if len(entries.rows) == 0:
                continue
            drop = np.isin(entries.rows, agent_ids) | np.isin(entries.cols, agent_ids)
            if bool(drop.any()):
                setattr(self, f"_{name}", entries.select(~drop))
                changed = True
        if not changed:
            return 0
        self._version = next(_STAMPS)
        _ROW_CACHE.pop(self, None)
        after_out = self._out
        after_edges = (
            int(len(after_out.rows))
            if self._directed
            else int(np.count_nonzero(after_out.rows <= after_out.cols))
        )
        return before_edges - after_edges

    def remove_agents(self, ids: Any) -> int:
        """Remove all edges incident to ``ids``; returns the number of edges removed."""
        from .environments import _extract_agent_ids

        raw_ids = [
            int(aid)
            for aid in _extract_agent_ids(ids)
            if type(aid) is int or isinstance(aid, np.integer)
        ]
        if not raw_ids:
            return 0
        removed = self._drop_incident_edges(np.asarray(raw_ids, dtype=np.int64))
        mon = active_monitor(self.model)
        if removed and mon is not None:
            mon.record_env_write(self, "network", ("topology", "*"))
        return removed

    def _on_agents_removed(self, removed_ids: Any) -> None:
        """Prune edges incident to agents removed by ``Model.remove_agents()``."""
        int_ids = [
            int(aid)
            for aid in removed_ids
            if type(aid) is int or isinstance(aid, np.integer)
        ]
        if int_ids:
            self._drop_incident_edges(np.asarray(int_ids, dtype=np.int64))

    # --- rows of the current population -------------------------------------

    def _entries(self, direction: str) -> _Entries:
        if direction not in _DIRECTIONS:
            raise ValueError(f"direction must be 'out' or 'in', got {direction!r}")
        if direction == "in" and self._in is not None:
            return self._in
        return self._out

    def _rows(self, direction: str) -> Dict[str, Any]:
        """CSR arrays over the population's rows, cached until edges or rows change."""
        frame = self.model._frame_for_columns()
        ids = (
            frame["id"].to_numpy().astype(np.int64, copy=False)
            if "id" in frame.columns and frame.height else np.empty(0, dtype=np.int64)
        )
        cache = _ROW_CACHE.setdefault(self, {})
        cached = cache.get(direction)
        if (
            cached is not None
            and cached["version"] == self._version
            and len(cached["ids"]) == len(ids)
            and np.array_equal(cached["ids"], ids)
        ):
            return cached

        entries = self._entries(direction)
        size = len(ids)
        if size and ids[0] == 0 and ids[-1] == size - 1 and np.array_equal(ids, np.arange(size)):
            # Agent ids 0..N-1 are their own row positions.
            keep = (entries.rows >= 0) & (entries.rows < size) & (entries.cols >= 0) & (entries.cols < size)
            rows, cols = entries.rows[keep], entries.cols[keep]
        else:
            order = np.argsort(ids, kind="stable")
            sorted_ids = ids[order]
            row_at, row_ok = _lookup(sorted_ids, entries.rows)
            col_at, col_ok = _lookup(sorted_ids, entries.cols)
            keep = row_ok & col_ok
            rows = order[row_at[keep]] if size else np.empty(0, dtype=np.int64)
            cols = order[col_at[keep]] if size else np.empty(0, dtype=np.int64)
        # Entries are stored in neighbour order, so a stable sort by row keeps it.
        perm: Any = slice(None)
        if len(rows) and not bool((rows[1:] >= rows[:-1]).all()):
            perm = _stable_order(rows)
        rows, cols = rows[perm].astype(np.int64), cols[perm].astype(np.int64)
        weights = None if entries.weights is None else entries.weights[keep][perm]
        counts = np.bincount(rows, minlength=size).astype(np.int64)
        indptr = np.zeros(size + 1, dtype=np.int64)
        np.cumsum(counts, out=indptr[1:])
        built = {
            "version": self._version, "ids": ids, "indptr": indptr, "indices": cols,
            "rows": rows, "weights": weights, "counts": counts, "device": None,
        }
        cache[direction] = built
        return built

    def _device_rows(self, rows: Dict[str, Any]) -> Dict[str, Any]:
        import cupy as cp

        if rows["device"] is None:
            rows["device"] = {
                "indptr": cp.asarray(rows["indptr"]),
                "indices": cp.asarray(rows["indices"]),
                "weights": None if rows["weights"] is None else cp.asarray(rows["weights"]),
                "counts": cp.asarray(rows["counts"]),
            }
        return rows["device"]

    def neighbors(self, agent_id: Any, *, direction: str = "out") -> list:
        """Ids of the agent's neighbours in the population, in order.

        ``direction="in"`` gives the agents with an edge to this agent
        (for a directed network; an undirected one has a single direction).
        """
        from ._id_index import resolve_position

        mon = active_monitor(self.model)
        if mon is not None:
            mon.record_env_read(self, "network", ("adj", int(agent_id)), agent_id=int(agent_id))
        rows = self._rows(direction)
        ids = rows["ids"]
        try:
            position = resolve_position(self.model, self.model.population.data, int(agent_id))
        except (KeyError, IndexError):
            raise KeyError(f"agent {agent_id!r} is not in the population") from None
        start, stop = rows["indptr"][position], rows["indptr"][position + 1]
        return ids[rows["indices"][start:stop]].tolist()

    # --- aggregation --------------------------------------------------------

    def _on_device(self) -> bool:
        """True during a GPU run on CuPy (a CPU stand-in for CuPy computes on the host)."""
        execution = getattr(self.model, "_execution", None)
        return (
            execution is not None and execution.config.device == "gpu"
            and getattr(execution.xp, "__name__", "") == "cupy"
        )

    def _values(self, column: Any, size: int):
        """The values to aggregate, aligned with the population's rows."""
        model = self.model
        if isinstance(column, str):
            from .execution import active_execution

            model._flush_pending_writes(columns=[column])
            execution = active_execution(model)
            if (
                execution is not None and execution.config.device == "gpu"
                and column in execution.device_columns
            ):
                from .device_columns import DeviceColumn

                return DeviceColumn(model, column)._array()
            frame = model._agents_frame()
            if column not in frame.columns:
                raise KeyError(f"no agent column named {column!r}")
            series = frame[column]
            model._contract_record_borrow(column)
            if series.null_count():
                raise ValueError(f"column {column!r} has missing values")
            values = series.to_numpy()
        else:
            values = column if _is_cupy(column) else np.asarray(column)
        if values.ndim != 1 or len(values) != size:
            raise ValueError(f"values must have one entry per agent ({size}), got shape {values.shape}")
        if values.dtype.kind not in "biuf":
            raise TypeError(f"cannot aggregate values of type {values.dtype}")
        return values

    def _prepare(self, column: Any, direction: str):
        mon = active_monitor(self.model)
        if mon is not None:
            mon.record_env_read(self, "network", ("topology", "*"))
        rows = self._rows(direction)
        values = self._values(column, len(rows["ids"]))
        gpu = self._on_device() or _is_cupy(values)
        if gpu:
            import cupy as xp
        else:
            xp = np
            values = to_host(values)
        values = xp.asarray(values)
        kind = values.dtype.kind
        if kind == "u":
            if values.size and int(values.max()) > _I64_MAX:
                raise OverflowError("values above the signed 64-bit range cannot be aggregated")
            values = values.astype(xp.int64)
        elif kind == "i":
            values = values.astype(xp.int64, copy=False)
        elif kind == "f":
            values = values.astype(xp.float64, copy=False)
        return rows, values, xp, gpu

    def count(self, *, direction: str = "out"):
        """Number of neighbours of each agent in the population."""
        mon = active_monitor(self.model)
        if mon is not None:
            mon.record_env_read(self, "network", ("topology", "*"))
        rows = self._rows(direction)
        if self._on_device():
            return self._device_rows(rows)["counts"].copy()
        return rows["counts"].copy()

    @_quiet
    def sum(self, column: Any, *, weighted: bool = False, direction: str = "out"):
        """Sum of a column over each agent's neighbours.

        ``column`` is a column name or an array with one value per agent.
        The result is that of the loop::

            total = 0
            for j in neighbours:          # in order
                total += x[j]             # or x[j] * weight when weighted

        Integer and Boolean columns give exact integer sums (an
        :class:`OverflowError` is raised when one does not fit in 64 bits),
        float columns and weighted sums give float64.
        """
        rows, values, xp, gpu = self._prepare(column, direction)
        weights = self._weights_for(rows, weighted, gpu)
        if values.dtype.kind == "f" or weights is not None:
            return self._float_sum(rows, values.astype(xp.float64, copy=False), weights, gpu)
        return self._int_sum(rows, values.astype(xp.int64, copy=False), gpu)

    @_quiet
    def mean(
        self, column: Any, *, weighted: bool = False, direction: str = "out", empty: float = float("nan"),
    ):
        """Mean of a column over each agent's neighbours.

        The sum (see :meth:`sum`) divided by the number of neighbours, or by
        the sum of the edge weights when ``weighted``. Agents without
        neighbours (or whose weights sum to zero) get ``empty``.
        """
        rows, values, xp, gpu = self._prepare(column, direction)
        weights = self._weights_for(rows, weighted, gpu)
        counts = self._device_rows(rows)["counts"] if gpu else rows["counts"]
        if weights is not None:
            total = self._float_sum(rows, values.astype(xp.float64, copy=False), weights, gpu)
            ones = xp.ones(len(weights), dtype=xp.float64)
            denominator = self._float_sum(rows, ones, weights, gpu, gather=False)
        elif values.dtype.kind == "f":
            total = self._float_sum(rows, values, None, gpu)
            denominator = counts.astype(xp.float64)
        else:
            exact = self._int_sum(rows, values.astype(xp.int64, copy=False), gpu)
            total = exact.astype(xp.float64)
            denominator = counts.astype(xp.float64)
        empty_rows = denominator == 0
        result = xp.where(empty_rows, xp.float64(empty), total / xp.where(empty_rows, 1.0, denominator))
        if weights is None and values.dtype.kind != "f":
            # Integer totals beyond 2**53 are divided exactly, as Python divides ints.
            large = (exact > _EXACT_FLOAT) | (exact < -_EXACT_FLOAT)
            if bool(large.any()):
                where = to_host(xp.flatnonzero(large)).tolist()
                totals, sizes = to_host(exact).tolist(), to_host(counts).tolist()
                fixed = [totals[i] / sizes[i] for i in where]
                result[xp.asarray(where)] = xp.asarray(fixed, dtype=xp.float64)
        return result

    @_quiet
    def min(self, column: Any, *, direction: str = "out", empty: Any = None):
        """Smallest value of a column over each agent's neighbours, as ``min()`` gives it.

        Ties and NaN follow Python's ``min`` over the neighbours in order:
        a value replaces the current one only when it is smaller. Float
        columns give float64, with ``empty`` (NaN by default) for agents
        without neighbours. Integer and Boolean columns keep their kind; give
        an integer ``empty`` when some agent has no neighbours.
        """
        return self._extreme(column, direction, empty, smallest=True)

    @_quiet
    def max(self, column: Any, *, direction: str = "out", empty: Any = None):
        """Largest value of a column over each agent's neighbours, as ``max()`` gives it.

        See :meth:`min`.
        """
        return self._extreme(column, direction, empty, smallest=False)

    # --- kernels -------------------------------------------------------------

    def _weights_for(self, rows, weighted: bool, gpu: bool):
        if not weighted:
            return None
        if not self._weighted:
            raise ValueError("the network has no edge weights")
        return self._device_rows(rows)["weights"] if gpu else rows["weights"]

    def _float_sum(self, rows, values, weights, gpu: bool, *, gather: bool = True):
        size = len(rows["ids"])
        if gpu:
            import cupy as cp

            device = self._device_rows(rows)
            out = cp.empty(size, dtype=cp.float64)
            if size:
                kernel = _kernel("sum_f64")
                kernel(
                    ((size + 255) // 256,), (256,),
                    (device["indptr"], device["indices"], values,
                     weights if weights is not None else values, np.int32(weights is not None),
                     np.int32(gather), out, np.int64(size)),
                )
            return out
        if gather:
            products = values[rows["indices"]]
            if weights is not None:
                products = products * weights
        else:
            products = values
            if weights is not None:
                products = weights.copy()
        # bincount adds each entry to its row in order, starting from 0.0.
        return np.bincount(rows["rows"], weights=products, minlength=size).astype(np.float64)

    def _int_sum(self, rows, values, gpu: bool):
        size = len(rows["ids"])
        if gpu:
            import cupy as cp

            device = self._device_rows(rows)
            out = cp.empty(size, dtype=cp.int64)
            if size:
                _kernel("sum_i64")(
                    ((size + 255) // 256,), (256,),
                    (device["indptr"], device["indices"], values, out, np.int64(size)),
                )
            counts = device["counts"]
            xp = cp
        else:
            out = np.zeros(size, dtype=np.int64)
            # Integer addition is exact modulo 2**64, so the order does not matter.
            np.add.at(out, rows["rows"], values[rows["indices"]])
            counts = rows["counts"]
            xp = np
        if size and len(values):
            largest = max(abs(int(values.max())), abs(int(values.min())))
            limit = largest * int(counts.max())
            if limit > _I64_MAX:
                self._check_int_overflow(rows, values, xp, largest)
        return out

    @staticmethod
    def _check_int_overflow(rows, values, xp, largest: int) -> None:
        counts = to_host(rows["counts"])
        risky = np.flatnonzero(counts * float(largest) > _I64_MAX / 2)
        if not len(risky):
            return
        host = to_host(values).tolist()
        indptr, indices = rows["indptr"], rows["indices"]
        for position in risky.tolist():
            total = sum(host[j] for j in indices[indptr[position]:indptr[position + 1]].tolist())
            if total > _I64_MAX or total < -(1 << 63):
                raise OverflowError(
                    f"the neighbour sum of agent {int(rows['ids'][position])} does not fit in 64 bits"
                )

    def _extreme(self, column: Any, direction: str, empty: Any, *, smallest: bool):
        rows, values, xp, gpu = self._prepare(column, direction)
        size = len(rows["ids"])
        counts = self._device_rows(rows)["counts"] if gpu else rows["counts"]
        kind = values.dtype.kind
        has_empty = bool((counts == 0).any()) if size else False
        if kind == "f":
            fill = float("nan") if empty is None else float(empty)
        elif has_empty:
            if empty is None or not isinstance(empty, numbers.Integral):
                raise ValueError(
                    "some agents have no neighbours; pass an integer empty= for an integer column"
                )
            fill = int(empty)
            if kind == "b" and fill not in (0, 1):
                raise ValueError("empty must be 0, 1, True or False for a Boolean column")
        else:
            fill = 0
        if gpu:
            import cupy as cp

            device = self._device_rows(rows)
            out = cp.empty(size, dtype=values.dtype)
            if size:
                name = {"f": "f64", "i": "i64", "b": "bool"}[kind]
                _kernel(f"{'min' if smallest else 'max'}_{name}")(
                    ((size + 255) // 256,), (256,),
                    (device["indptr"], device["indices"], values, out, np.int64(size)),
                )
            out[counts == 0] = fill
            return out
        out = np.full(size, fill, dtype=values.dtype)
        nonempty = rows["counts"] > 0
        if not nonempty.any():
            return out
        starts = rows["indptr"][:-1][nonempty]
        gathered = values[rows["indices"]]
        if kind != "f":
            reduce = np.minimum if smallest else np.maximum
            out[nonempty] = reduce.reduceat(gathered, starts)
            return out
        # Python's min keeps the first value until a smaller one comes: NaN
        # wins only as the first value, and the first of equal values (0.0
        # and -0.0) is kept.
        ignore_nan = np.fmin if smallest else np.fmax
        best = ignore_nan.reduceat(gathered, starts)
        first = gathered[starts]
        best = np.where(np.isnan(first), first, best)
        zero = best == 0
        if zero.any():
            positions = np.where(gathered == 0, np.arange(len(gathered)), len(gathered))
            first_zero = np.minimum.reduceat(positions, starts)
            best = np.where(zero, gathered[np.minimum(first_zero, len(gathered) - 1)], best)
        out[nonempty] = best
        return out


# --- CUDA kernels -----------------------------------------------------------

_KERNEL_SOURCE = r"""
extern "C" __global__ void ambr_net_sum_f64(
    const long long* indptr, const long long* indices, const double* x, const double* w,
    const int weighted, const int gather, double* out, const long long n)
{
    long long row = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    double total = 0.0;
    for (long long k = indptr[row]; k < indptr[row + 1]; ++k) {
        double value = gather ? x[indices[k]] : 1.0;
        if (weighted) value = gather ? __dmul_rn(value, w[k]) : w[k];
        total = __dadd_rn(total, value);
    }
    out[row] = total;
}

extern "C" __global__ void ambr_net_sum_i64(
    const long long* indptr, const long long* indices, const long long* x,
    long long* out, const long long n)
{
    long long row = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    unsigned long long total = 0;
    for (long long k = indptr[row]; k < indptr[row + 1]; ++k) {
        total += (unsigned long long)x[indices[k]];
    }
    out[row] = (long long)total;
}

#define AMBR_EXTREME(NAME, TYPE, OP)                                              \
extern "C" __global__ void NAME(                                                 \
    const long long* indptr, const long long* indices, const TYPE* x,             \
    TYPE* out, const long long n)                                                 \
{                                                                                 \
    long long row = (long long)blockIdx.x * blockDim.x + threadIdx.x;            \
    if (row >= n) return;                                                         \
    long long start = indptr[row], stop = indptr[row + 1];                        \
    if (start == stop) return;                                                    \
    TYPE best = x[indices[start]];                                                \
    for (long long k = start + 1; k < stop; ++k) {                                \
        TYPE value = x[indices[k]];                                               \
        if (value OP best) best = value;                                          \
    }                                                                             \
    out[row] = best;                                                              \
}

AMBR_EXTREME(ambr_net_min_f64, double, <)
AMBR_EXTREME(ambr_net_max_f64, double, >)
AMBR_EXTREME(ambr_net_min_i64, long long, <)
AMBR_EXTREME(ambr_net_max_i64, long long, >)
AMBR_EXTREME(ambr_net_min_bool, bool, <)
AMBR_EXTREME(ambr_net_max_bool, bool, >)
"""

_MODULE = None


def _kernel(name: str):
    global _MODULE
    import cupy as cp

    if _MODULE is None:
        _MODULE = cp.RawModule(code=_KERNEL_SOURCE, options=("--fmad=false",))
    return _MODULE.get_function(f"ambr_net_{name}")
