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

    def _ambr_mesa_environments(self) -> dict[str, Any]:
        """The model's grid, space and network, under the names the viewer uses."""
        found: dict[str, Any] = {}
        for value in vars(self.model).values():
            kind, environment = _environment(value)
            if kind:
                found.setdefault(kind, environment)
        return found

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


def _environment(value: Any) -> tuple[str | None, Any]:
    """What kind of Mesa space ``value`` is, and its size."""
    if hasattr(value, "G"):
        return "network", SimpleNamespace(graph=value.G)
    if hasattr(value, "all_cells") and hasattr(value, "dimensions"):
        size = tuple(int(width) for width in value.dimensions)
        return "grid", SimpleNamespace(dimensions=size, width=size[0], height=size[-1],
                                       torus=bool(getattr(value, "torus", False)))
    if hasattr(value, "active_agents") and hasattr(value, "dimensions"):
        bounds = [(float(low), float(high)) for low, high in np.asarray(value.dimensions)]
        return "space", SimpleNamespace(dimensions=len(bounds), bounds=bounds,
                                        torus=bool(getattr(value, "torus", False)))
    if hasattr(value, "x_min") and hasattr(value, "y_max"):
        bounds = [(value.x_min, value.x_max), (value.y_min, value.y_max)]
        return "space", SimpleNamespace(dimensions=2, bounds=bounds,
                                        torus=bool(getattr(value, "torus", False)))
    if hasattr(value, "out_of_bounds") and hasattr(value, "width"):
        size = (int(value.width), int(value.height))
        return "grid", SimpleNamespace(dimensions=size, width=size[0], height=size[1],
                                       torus=bool(getattr(value, "torus", False)))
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
