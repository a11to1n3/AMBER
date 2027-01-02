"""What :func:`ambr.animate` needs to record a Mesa model."""

from __future__ import annotations

from enum import Enum
from types import SimpleNamespace
from typing import Any, Callable, Iterable

import numpy as np
import polars as pl


class MesaRun:
    """Gives the viewer a Mesa model in the form of an AMBER model.

    ``fields`` are the agent attributes the player draws, and ``every_field``
    asks for all attributes, for a color function of the agent table.
    """

    def __init__(self, model: Any, fields: Iterable[str], every_field: bool) -> None:
        self.model = model
        self.fields = list(dict.fromkeys(fields))
        self.every_field = every_field
        self.p = {"steps": 100}
        steps = getattr(model, "steps", None)  # Mesa 4 counts in ``time`` only
        self.t = int(model.time if steps is None else steps)
        self._step_observers: list[Callable[[Any], None]] = []
        self._stop_requested = False
        self._held_grid: Any = None

    def _ambr_mesa_environments(self) -> dict[str, Any]:
        """The model's grid, space and network, under the names the viewer uses."""
        found: dict[str, Any] = {}
        grid, environment = _active_grid(self.model, held=self._held_grid)
        if grid is not None:
            found["grid"] = environment
            if _owned_grid(self.model, _grids(self.model)) is not None:
                self._held_grid = grid
        for value in vars(self.model).values():
            kind, environment = _environment(value)
            if kind and kind != "grid":
                found.setdefault(kind, environment)
        return found

    def property_layers(self) -> dict[str, np.ndarray]:
        """A copy of every PropertyLayer on the model, by name."""
        return _property_layers(self.model)

    def run(self, steps: int | None = None) -> dict[str, Any]:
        """Step to ``steps``, or until the model sets ``running`` to false."""
        self._observe()
        for _ in range(self.t, self.p["steps"] if steps is None else steps):
            self.model.step()
            self.t += 1
            self._stop_requested = not self.model.running
            self._observe()
            if self._stop_requested:
                break
        return {"model": self._reporters()}

    def _observe(self) -> None:
        for observer in list(self._step_observers):
            observer(self)

    @property
    def agents_df(self) -> pl.DataFrame:
        """One row per agent: its id, its class, its place and the fields asked for."""
        # Agents that stay on their cell, such as patches of grass, come first
        # and are drawn under the others.
        agents = list(self.model.agents)
        fixed = {cls: any(base.__name__ == "FixedAgent" for base in cls.__mro__)
                 for cls in set(map(type, agents))}
        agents.sort(key=lambda agent: not fixed[type(agent)])
        columns = {
            "id": pl.Series("id", [agent.unique_id for agent in agents], dtype=pl.Int64),
            "agent_class": pl.Series("agent_class", [type(agent).__name__ for agent in agents],
                                     dtype=pl.Utf8),
        }
        places = self._ambr_mesa_environments()
        for kind, name in (("grid", "grid_position"), ("space", "space_position"),
                           ("network", "node_id")):
            if kind in places:
                spots = [_spot(agent) for agent in agents]
                columns[name] = pl.Series(name, spots if kind == "network" else [
                    None if spot is None else [float(part) for part in spot] for spot in spots])
                break
        fields = list(self.fields)
        if self.every_field:
            fields += [name for agent in agents for name in vars(agent) if name[0] != "_"]
        for name in dict.fromkeys(fields):
            if name in columns or (places and name in ("x", "y")):
                continue
            series = _plain(name, [getattr(agent, name, None) for agent in agents])
            if series is not None:
                columns[name] = series
        return pl.DataFrame(list(columns.values()))

    def _reporters(self) -> pl.DataFrame | None:
        """The model reporters of the model's data collector, by step."""
        for value in vars(self.model).values():
            reported = getattr(value, "model_vars", None)
            if isinstance(reported, dict) and reported:
                length = max(map(len, reported.values()))
                first = self.t - length + 1
                if first < 0:  # more than one entry per step
                    return None
                columns = [_plain(name, values) for name, values in reported.items()
                           if len(values) == length and name != "t"]
                return pl.DataFrame([pl.Series("t", range(first, self.t + 1), dtype=pl.Int64),
                                     *(column for column in columns if column is not None)])
        return None


def _property_layers(model: Any) -> dict[str, np.ndarray]:
    """Copies of the PropertyLayers on ``model`` and on its grids, by name."""
    found: dict[str, np.ndarray] = {}
    for value in vars(model).values():
        for name, data in _layers_on(value).items():
            found.setdefault(name, data)
        data = _layer_data(value)
        if data is not None:
            found.setdefault(str(value.name), data)
    return found


def _layers_on(holder: Any) -> dict[str, np.ndarray]:
    """Copies of the PropertyLayers registered on one grid, by name."""
    found: dict[str, np.ndarray] = {}

    def take(layer: Any) -> None:
        data = _layer_data(layer)
        if data is None:
            return
        found.setdefault(str(layer.name), data)

    registered = getattr(holder, "_mesa_property_layers", None)
    if isinstance(registered, dict):
        for layer in registered.values():
            take(layer)
    classic = getattr(holder, "properties", None)
    if isinstance(classic, dict):
        for layer in classic.values():
            take(layer)
    return found


def _grids(model: Any) -> list[tuple[Any, Any]]:
    """Every Mesa grid on ``model``, in attribute order, with its viewer size."""
    found: list[tuple[Any, Any]] = []
    seen: set[int] = set()
    for value in vars(model).values():
        kind, environment = _environment(value)
        if kind == "grid" and id(value) not in seen:
            seen.add(id(value))
            found.append((value, environment))
    return found


def _owns_cell(grid: Any, cell: Any) -> bool:
    """Whether ``cell`` is one of ``grid``'s cells."""
    cells = getattr(grid, "_cells", None)
    if isinstance(cells, dict):
        return any(held is cell for held in cells.values())
    held = getattr(grid, "all_cells", None)
    if held is None:
        return False
    try:
        return any(item is cell for item in held)
    except TypeError:
        return False


def _owned_grid(model: Any, grids: list[tuple[Any, Any]]) -> tuple[Any, Any] | None:
    """The grid that holds every placed cell agent, when that grid is unique."""
    owners: list[Any] = []
    for agent in getattr(model, "agents", []):
        cell = getattr(agent, "cell", None)
        if cell is None:
            continue
        matches = [grid for grid, _environment in grids if _owns_cell(grid, cell)]
        if len(matches) != 1:
            return None
        if matches[0] not in owners:
            owners.append(matches[0])
    if len(owners) != 1:
        return None
    grid = owners[0]
    return next(item for item in grids if item[0] is grid)


def _has_cell_agents(model: Any) -> bool:
    """Whether any agent is placed on a cell."""
    return any(getattr(agent, "cell", None) is not None for agent in getattr(model, "agents", []))


def _active_grid(model: Any, held: Any = None) -> tuple[Any, Any] | tuple[None, None]:
    """The grid ``animate`` places agents on, and its viewer environment.

    When every agent with a cell sits on one grid, that grid is used even if
    another grid was assigned first. If those agents are gone, ``held`` keeps
    the grid already chosen for this recording. Otherwise the first grid is
    kept, which is the placement rule already used for Mesa models.
    """
    grids = _grids(model)
    owned = _owned_grid(model, grids)
    if owned is not None:
        grid, environment = owned
        return grid, environment
    if held is not None and not _has_cell_agents(model):
        for grid, environment in grids:
            if grid is held:
                return grid, environment
    if grids:
        return grids[0]
    return None, None


def _layer_data(layer: Any) -> np.ndarray | None:
    """The array of a Mesa PropertyLayer, or None when ``layer`` is something else."""
    data = getattr(layer, "data", None)
    name = getattr(layer, "name", None)
    if not isinstance(data, np.ndarray) or not isinstance(name, str):
        return None
    if not (hasattr(layer, "dimensions") or (hasattr(layer, "width") and hasattr(layer, "height"))):
        return None
    return np.array(data, copy=True)


def background_cells(model: Any) -> Callable[[Any], np.ndarray] | None:
    """A ``cells`` reader for the first 2D user PropertyLayer, or None."""
    if _background_layer(model) is None:
        return None

    def read(run: Any) -> np.ndarray:
        mesa_model = getattr(run, "model", model)
        held = getattr(run, "_held_grid", None)
        found = _background_layer(mesa_model, held=held)
        if found is None:
            raise ValueError("the Mesa model's PropertyLayer is no longer on the grid")
        return found

    return read


def _registered_layer_ids(model: Any) -> set[int]:
    """Ids of PropertyLayers registered on any grid of ``model``."""
    found: set[int] = set()
    for value in vars(model).values():
        registered = getattr(value, "_mesa_property_layers", None)
        if isinstance(registered, dict):
            found.update(id(layer) for layer in registered.values())
        classic = getattr(value, "properties", None)
        if isinstance(classic, dict):
            found.update(id(layer) for layer in classic.values())
    return found


def _background_layer(model: Any, held: Any = None) -> np.ndarray | None:
    """The first 2D user PropertyLayer on the active grid, matching its size."""
    grid, environment = _active_grid(model, held=held)
    if grid is None or environment is None:
        return None
    size = (int(environment.width), int(environment.height))
    for name, data in _layers_on(grid).items():
        if name != "empty" and data.ndim == 2 and tuple(data.shape) == size:
            return data
    registered = _registered_layer_ids(model)
    for value in vars(model).values():
        if id(value) in registered:
            continue
        data = _layer_data(value)
        if data is None:
            continue
        if str(value.name) != "empty" and data.ndim == 2 and tuple(data.shape) == size:
            return data
    return None


def _environment(value: Any) -> tuple[str | None, Any]:
    """What kind of Mesa space ``value`` is, and its size."""
    if hasattr(value, "G"):
        return "network", SimpleNamespace(graph=value.G)
    if hasattr(value, "all_cells") and hasattr(value, "dimensions"):
        size = tuple(int(width) for width in value.dimensions)
        return "grid", SimpleNamespace(dimensions=size, width=size[0], height=size[-1])
    if hasattr(value, "active_agents") and hasattr(value, "dimensions"):
        bounds = [(float(low), float(high)) for low, high in np.asarray(value.dimensions)]
        return "space", SimpleNamespace(dimensions=len(bounds), bounds=bounds)
    if hasattr(value, "x_min") and hasattr(value, "y_max"):
        bounds = [(value.x_min, value.x_max), (value.y_min, value.y_max)]
        return "space", SimpleNamespace(dimensions=2, bounds=bounds)
    if hasattr(value, "out_of_bounds") and hasattr(value, "width"):
        size = (int(value.width), int(value.height))
        return "grid", SimpleNamespace(dimensions=size, width=size[0], height=size[1])
    return None, None


def _spot(agent: Any) -> Any:
    """Where an agent is: its cell, its ``pos``, or its position in a continuous space."""
    cell = getattr(agent, "cell", None)
    if cell is not None:
        return cell.coordinate
    spot = getattr(agent, "pos", None)
    return getattr(agent, "position", None) if spot is None else spot


def _plain(name: str, values: list[Any]) -> pl.Series | None:
    """A column of numbers, Booleans or strings, or None for values of other types."""
    plain = [value.name if isinstance(value, Enum) else
             value.item() if isinstance(value, np.generic) else value for value in values]
    kinds = {type(value) for value in plain if value is not None}
    if not kinds or not (kinds <= {int, float, bool} or kinds == {str}):
        return None
    if len(kinds) > 1:
        plain = [None if value is None else float(value) for value in plain]
    return pl.Series(name, plain)
