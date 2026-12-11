#!/usr/bin/env python3
"""Conway's Game of Life, with the step as array operations.

Every cell of a grid is alive or dead. At each step a cell counts the live
cells among the eight cells around it. A live cell with two or three live
neighbours stays alive, a dead cell with exactly three live neighbours
becomes alive, and every other cell is dead at the next step. All cells
change at the same time.

The agent table has one row per cell, with the columns ``x``, ``y`` and
``alive``, in the order of the cells of the grid row by row. A step reads
``alive`` as one array, counts the neighbours of all cells at once, and writes
the new column back with ``agents.set()``.
"""

from __future__ import annotations

import ambr as am
import numpy as np


def live_neighbours(alive: np.ndarray, torus: bool = True) -> np.ndarray:
    """For every cell of a 2-D grid, the number of live cells around it.

    With ``torus`` the grid wraps around: the cells of the right edge are
    next to those of the left edge, and likewise top and bottom. Without it,
    the cells beyond an edge count as dead.
    """
    height, width = alive.shape
    # One more ring of cells around the grid: copies of the opposite edges
    # for a torus, dead cells otherwise.
    ringed = np.pad(alive.astype(np.int64), 1, mode="wrap" if torus else "constant")
    count = np.zeros((height, width), dtype=np.int64)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            if (dx, dy) != (1, 1):
                count += ringed[dy:dy + height, dx:dx + width]
    return count


def next_generation(alive: np.ndarray, torus: bool = True) -> np.ndarray:
    """The grid one step later."""
    near = live_neighbours(alive, torus)
    return (near == 3) | (alive & (near == 2))


class LifeModel(am.Model):
    """The Game of Life on a grid of ``width`` by ``height`` cells.

    The run starts from the live cells listed in ``cells`` as ``(x, y)``
    pairs, or, when ``cells`` is None, from a random grid in which each cell
    is alive with the probability ``density``.
    """

    params = {
        "width": (int, 64),
        "height": (int, 64),
        "density": (float, 0.3),
        "cells": (list, None),
        "torus": (bool, True),
        "steps": (int, 100),
        "seed": (int, 0),
    }
    model_reporters = {
        "alive": lambda m: int(m.agents.numpy("alive").sum()),
    }

    def setup(self):
        width, height = self.p.width, self.p.height
        if self.p.cells is None:
            alive = self.rng.random((height, width)) < self.p.density
        else:
            alive = np.zeros((height, width), dtype=bool)
            for x, y in self.p.cells:
                alive[y, x] = True
        y, x = np.divmod(np.arange(width * height), width)
        self.add_agents(width * height, x=x, y=y, alive=alive.ravel())

    def grid(self) -> np.ndarray:
        """The column ``alive`` as an array with one row per row of the grid."""
        return self.agents.numpy("alive").reshape(self.p.height, self.p.width)

    def step(self):
        self.agents.set(alive=next_generation(self.grid(), self.p.torus).ravel())


def main():
    model = LifeModel({"seed": 1, "show_progress": False})
    results = model.run()
    print(results.model.tail(3).to_dicts())
    print("live cells after", model.t, "steps:", int(model.grid().sum()))


if __name__ == "__main__":
    main()
