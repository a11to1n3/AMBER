#!/usr/bin/env python3
"""Sugarscape with constant growback: agents that harvest, starve and die.

This is the model of chapter II of Epstein and Axtell's *Growing Artificial
Societies*. Sugar grows on the cells of a square grid that wraps around at
its edges, up to a capacity that is highest on two hills. Every agent has a
``vision``, a ``metabolism`` and a stock of ``sugar``. At each step the
agents act one after another, in a random order. An agent

1. looks along the row and the column of its cell, as far as ``vision``
   cells in each of the four directions, and picks the free cell with the
   most sugar, the nearest one when several have the most; it stays where it
   is when no cell in sight has more sugar than its own;
2. moves there and takes all the sugar of the cell;
3. uses up ``metabolism`` units of its sugar, and dies when none is left.

Then the sugar of every cell grows back by ``growback`` units, up to the
capacity of the cell.

``Forager`` is an agent class with these rules as one method. An agent that
dies leaves ``self.agents`` with ``self.agents.pop(index)``; its row stays
in the agent table, with ``alive`` set to False. The model keeps the sugar,
the capacity and the occupied cells as arrays, so an agent reads the cells in
its sight without a search of the agent table.
"""

from __future__ import annotations

import ambr as am
import numpy as np

# East, west, north and south.
DIRECTIONS = np.array([(1, 0), (-1, 0), (0, 1), (0, -1)])


def sugar_hills(size: int, top: int = 4) -> np.ndarray:
    """The sugar capacity of every cell: two hills on a square of ``size``.

    A cell at a summit holds ``top`` units. The capacity falls by one unit
    for every ``size / 10`` cells of distance from the nearer summit, down
    to zero.
    """
    y, x = np.mgrid[0:size, 0:size]
    capacity = np.zeros((size, size))
    for summit_x, summit_y in ((0.3 * size, 0.3 * size), (0.7 * size, 0.7 * size)):
        distance = np.hypot(x - summit_x, y - summit_y)
        capacity = np.maximum(capacity, top - np.floor(distance / (size / 10)))
    return capacity.astype(np.int64)


class Forager(am.Agent):
    def step(self):
        model = self.model
        size = model.p.size
        here_x, here_y, vision = self.x, self.y, self.vision

        # The best cell so far is the agent's own. A cell in sight replaces
        # it when it is free and has more sugar, or as much and is nearer.
        # The four directions are tried in a random order, so that of two
        # equally good cells at the same distance either can be picked.
        x, y, most, nearest = here_x, here_y, model.sugar[here_y, here_x], 0
        for dx, dy in model.rng.permutation(DIRECTIONS):
            for distance in range(1, vision + 1):
                there_x = (here_x + dx * distance) % size
                there_y = (here_y + dy * distance) % size
                if model.occupied[there_y, there_x]:
                    continue
                sugar = model.sugar[there_y, there_x]
                if sugar > most or (sugar == most and distance < nearest):
                    x, y, most, nearest = there_x, there_y, sugar, distance

        model.occupied[here_y, here_x] = False
        model.occupied[y, x] = True
        self.x, self.y = x, y

        model.sugar[y, x] = 0
        self.harvest = most
        self.sugar += most - self.metabolism
        if self.sugar <= 0:
            model.occupied[y, x] = False
            self.alive = False
            # pop leaves the row in the table; self.remove() would not.
            model.agents.pop(model.agents.index(self))


class SugarscapeModel(am.Model):
    """Agents on a sugar landscape that grows back at a constant rate."""

    params = {
        "size": (int, 50),
        "n": (int, 400),
        "max_vision": (int, 6),
        "max_metabolism": (int, 4),
        "growback": (int, 1),
        "steps": (int, 100),
        "seed": (int, 0),
    }

    def landscape(self) -> np.ndarray:
        """The sugar capacity of every cell, as ``capacity[y, x]``."""
        return sugar_hills(self.p.size)

    def setup(self):
        p, rng = self.p, self.rng
        self.capacity = self.landscape()
        self.sugar = self.capacity.copy()
        if p.n > p.size * p.size:
            raise ValueError(f"n={p.n} exceeds grid capacity {p.size * p.size}")
        # Every agent gets a different cell.
        cells = rng.permutation(p.size * p.size)[: p.n]
        x, y = cells % p.size, cells // p.size
        self.occupied = np.zeros((p.size, p.size), dtype=bool)
        self.occupied[y, x] = True
        self.add_agents(
            p.n,
            agent_class=Forager,
            x=x,
            y=y,
            vision=rng.integers(1, p.max_vision + 1, size=p.n),
            metabolism=rng.integers(1, p.max_metabolism + 1, size=p.n),
            sugar=rng.integers(5, 26, size=p.n),
            harvest=0,
            alive=True,
        )

    def living(self):
        """The agents that are alive."""
        agents = self.agents
        if len(agents) == 0:  # a run with n=0
            return agents
        return agents.where(agents.alive)

    def grow_back(self):
        self.sugar = np.minimum(self.sugar + self.p.growback, self.capacity)

    def step(self):
        self.activate_agents(mode="random")
        self.grow_back()

    def update(self):
        living = self.living()
        vision, metabolism = living.numpy("vision", "metabolism")
        self.record_model("agents", len(living))
        self.record_model("mean_vision", float(vision.mean()) if len(living) else 0.0)
        self.record_model(
            "mean_metabolism", float(metabolism.mean()) if len(living) else 0.0
        )
        self.record_model("sugar_on_grid", int(self.sugar.sum()))


def main():
    model = SugarscapeModel({"seed": 1, "show_progress": False})
    results = model.run()
    print(results.model.tail(3).to_dicts())
    first, last = results.model.row(0, named=True), results.model.row(-1, named=True)
    for name in ("agents", "mean_vision", "mean_metabolism"):
        print(f"{name}: {first[name]:.4g} after step 1, {last[name]:.4g} after step {model.t}")


if __name__ == "__main__":
    main()
