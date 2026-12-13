"""The 8-neighbor grid Schelling uses."""

from __future__ import annotations

import itertools
import random
from typing import Any

import numpy as np

from ambr.agent import Agent as _AmbrAgent
from ambr.agent import instance_dict
from ambr.mesa import Agent

_AMBR_AGENT_SETATTR = _AmbrAgent.__setattr__

_Random = random.Random

# Mesa's 2D Moore offsets, in the order the neighborhood walks them.
_MOORE = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1), (0, 1),
    (1, -1), (1, 0), (1, 1),
)


class Cell:
    """One coordinate on a grid, and the agents standing on it."""

    def __init__(
        self,
        coordinate: tuple[int, ...],
        *,
        capacity: int | None,
        random: _Random,
        grid: OrthogonalMooreGrid | None = None,
    ) -> None:
        self.coordinate = coordinate
        self.capacity = capacity
        self.random = random
        self._mesa_grid = grid
        self.connections: dict[tuple[int, ...], Cell] = {}
        self._agents: list[CellAgent] = []
        self._empty = True
        self._empty_layer: np.ndarray | None = None
        # Neighborhoods are fixed once the grid has connected its cells.
        self._neighborhoods: dict[tuple[int, bool], _Neighborhood] = {}

    @property
    def empty(self) -> bool:
        if self._empty_layer is None:
            return self._empty
        return bool(self._empty_layer[self.coordinate])

    @empty.setter
    def empty(self, value: bool) -> None:
        self._empty = value
        if self._empty_layer is not None:
            self._empty_layer[self.coordinate] = value

    @property
    def is_empty(self) -> bool:
        return len(self._agents) == 0

    @property
    def agents(self) -> list[CellAgent]:
        return list(self._agents)

    def add_agent(self, agent: CellAgent) -> None:
        if self.capacity is not None and len(self._agents) >= self.capacity:
            raise Exception("ERROR: Cell is full")
        self._agents.append(agent)
        self.empty = False

    def remove_agent(self, agent: CellAgent) -> None:
        self._agents.remove(agent)
        self.empty = self.is_empty

    @property
    def neighborhood(self) -> _Neighborhood:
        """The Moore neighborhood at radius 1 without the center cell."""
        return self.get_neighborhood(radius=1, include_center=False)

    def get_neighborhood(self, radius: int = 1, include_center: bool = False) -> _Neighborhood:
        """Cells within ``radius`` links, in the order Mesa walks them."""
        if radius < 1:
            raise ValueError("radius must be at least 1")
        key = (radius, include_center)
        cached = self._neighborhoods.get(key)
        if cached is not None:
            return cached
        if radius == 1:
            cells = list(self.connections.values())
            if include_center:
                cells.append(self)
            found = _Neighborhood(cells)
            self._neighborhoods[key] = found
            return found
        visited = {self}
        current = list(self.connections.values())
        cells: list[Cell] = []
        for neighbor in current:
            if neighbor not in visited:
                visited.add(neighbor)
                cells.append(neighbor)
        for _ in range(radius - 1):
            nxt: list[Cell] = []
            for item in current:
                for neighbor in item.connections.values():
                    if neighbor not in visited:
                        visited.add(neighbor)
                        nxt.append(neighbor)
                        cells.append(neighbor)
            current = nxt
            if not current:
                break
        if include_center:
            cells.append(self)
        found = _Neighborhood(cells)
        self._neighborhoods[key] = found
        return found


class _Neighborhood:
    """The cells a neighborhood walk found, and the agents on them now."""

    def __init__(self, cells: list[Cell]) -> None:
        self._cells = cells

    def __iter__(self):
        return iter(self._cells)

    def __len__(self) -> int:
        return len(self._cells)

    @property
    def cells(self) -> list[Cell]:
        return list(self._cells)

    @property
    def agents(self) -> list[CellAgent]:
        return [agent for cell in self._cells for agent in cell._agents]


class _EmptyMask:
    def __init__(self, data: np.ndarray) -> None:
        self.data = data


class OrthogonalMooreGrid:
    """An 8-neighbor grid. ``select_random_empty_cell`` matches Mesa 3.5.4."""

    def __init__(
        self,
        dimensions: tuple[int, ...] | list[int],
        torus: bool = False,
        capacity: int | None = None,
        random: _Random | None = None,
    ) -> None:
        if len(dimensions) != 2:
            raise TypeError("ambr.mesa.OrthogonalMooreGrid is a 2D grid")
        if not all(isinstance(dim, int) and dim > 0 for dim in dimensions):
            raise ValueError("Dimensions must be a list of positive integers.")
        self.dimensions = tuple(dimensions)
        self.torus = torus
        self.capacity = capacity
        self.random = random if random is not None else _Random()
        self._try_random = True
        coordinates = list(itertools.product(*(range(dim) for dim in self.dimensions)))
        self._cells = {
            coord: Cell(coord, capacity=capacity, random=self.random, grid=self)
            for coord in coordinates
        }
        self._celllist = list(self._cells.values())
        self._connect()
        mask = np.full(self.dimensions, True, dtype=bool)
        self.empty = _EmptyMask(mask)
        for cell in self._celllist:
            cell._empty_layer = mask

    def _connect(self) -> None:
        width, height = self.dimensions
        for cell in self._celllist:
            row, col = cell.coordinate
            for offset in _MOORE:
                nrow, ncol = row + offset[0], col + offset[1]
                if self.torus:
                    nrow, ncol = nrow % width, ncol % height
                if 0 <= nrow < width and 0 <= ncol < height:
                    cell.connections[offset] = self._cells[(nrow, ncol)]

    @property
    def all_cells(self) -> tuple[Cell, ...]:
        return tuple(self._celllist)

    def select_random_empty_cell(self) -> Cell:
        """Fifty uniform tries, then one index in the empty mask."""
        cells = self._celllist
        if self._try_random:
            for _ in range(50):
                cell = self.random.choice(cells)
                if cell.is_empty:
                    return cell
        empty_layer = self.empty.data
        empty_indices = np.flatnonzero(empty_layer)
        try:
            chosen = self.random.choice(empty_indices)
        except IndexError as exc:
            raise ValueError(
                "Grid is completely full. No empty cells available. "
                "Cannot select a random empty cell."
            ) from exc
        return self._cells[np.unravel_index(chosen, empty_layer.shape)]


class CellAgent(Agent):
    """An agent that occupies one cell. Assigning ``cell`` moves it."""

    def remove(self) -> None:
        self._place(None)
        super().remove()

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "cell":
            self._place(value)
            return
        _AMBR_AGENT_SETATTR(self, name, value)

    @property
    def cell(self) -> Cell | None:
        return instance_dict(self).get("_mesa_cell")

    def _place(self, cell: Cell | None) -> None:
        old = instance_dict(self).get("_mesa_cell")
        if cell is old:
            return
        if cell is not None:
            cell.add_agent(self)
        if old is not None:
            old.remove_agent(self)
        object.__setattr__(self, "_mesa_cell", cell)
        coord = None if cell is None else tuple(cell.coordinate)
        _AMBR_AGENT_SETATTR(self, "grid_position", coord)
        if cell is None:
            return
        model = instance_dict(self).get("model")
        if model is not None and not model.__dict__.get("_ambr_mesa_view_ready"):
            _register_view_grid(model, cell)


def _register_view_grid(model: Any, cell: Cell) -> None:
    """Put a grid environment on ``model`` so ``am.animate`` can read its size.

    The viewer looks for a :class:`ambr.environments.GridEnvironment` attribute.
    It then draws ``grid_position``. The Mesa grid stays the object the model
    stored, so its methods stay the Mesa methods.
    """
    if getattr(model, "_ambr_mesa_view_ready", False):
        return
    grid = cell._mesa_grid
    if grid is None:
        return
    from ambr.environments import GridEnvironment

    for value in vars(model).values():
        if isinstance(value, GridEnvironment):
            model._ambr_mesa_view_ready = True
            return
    model._ambr_mesa_view = GridEnvironment(model, grid.dimensions, torus=grid.torus)
    model._ambr_mesa_view_ready = True
