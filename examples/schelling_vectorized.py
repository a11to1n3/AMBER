#!/usr/bin/env python3
"""Schelling's model of segregation, written as column operations.

Households of two groups live on a square grid, at most one per cell. A
household is happy when at least ``want_similar`` of its neighbours (the up
to eight cells around it) are of its own group; a household with no
neighbours is happy. At every step the unhappy households move, each to a
different empty cell picked at random, and then every household looks at its
neighbours again. If there are fewer empty cells than unhappy households, a
random choice of the households moves.

The agent table has one row per household, with the columns ``x``, ``y``,
``group`` and ``happy``. A step reads these columns as NumPy arrays, works on
all households at once, and writes the changed columns back with
``agents.set()``. No line of the step runs once per household.

``segregation_model.py`` is the same model with a method that runs once per
household.
"""

from __future__ import annotations

import ambr as am
import numpy as np


def share_similar(x, y, group, size: int, n_groups: int = 2) -> np.ndarray:
    """For every household, the share of its neighbours that are of its group.

    A household with no neighbours gets 1.0.
    """
    # One layer per group, with an empty rim so that edge cells need no
    # special case: board[g, y + 1, x + 1] is 1 where a household of group g
    # lives.
    board = np.zeros((n_groups, size + 2, size + 2), dtype=np.int64)
    board[group, y + 1, x + 1] = 1
    near = np.zeros((n_groups, size, size), dtype=np.int64)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            if (dx, dy) != (1, 1):
                near += board[:, dy:dy + size, dx:dx + size]
    same = near[group, y, x]
    total = near[:, y, x].sum(axis=0)
    return np.where(total > 0, same / np.maximum(total, 1), 1.0)


class SchellingModel(am.Model):
    """Schelling segregation on a grid, one step in column operations."""

    params = {
        "grid_size": (int, 20),
        "n": (int, 300),
        "want_similar": (float, 0.5),
        "steps": (int, 30),
        "seed": (int, 0),
    }
    model_reporters = {
        "happy_frac": lambda m: float(m.agents.numpy("happy").mean()),
    }

    def setup(self):
        size, n = self.p.grid_size, self.p.n
        if n > size * size:
            raise ValueError(f"n={n} exceeds grid capacity {size * size}")
        # Every household gets a different cell.
        cells = self.rng.permutation(size * size)[:n]
        x, y = cells % size, cells // size
        group = self.rng.integers(0, 2, size=n)
        happy = share_similar(x, y, group, size) >= self.p.want_similar
        self.add_agents(n, x=x, y=y, group=group, happy=happy)

    def step(self):
        size = self.p.grid_size
        x, y, group, happy = (
            self.agents.numpy(name).copy() for name in ("x", "y", "group", "happy")
        )

        # The unhappy households move, each to a different empty cell. If
        # there are more of them than empty cells, a random choice moves.
        occupied = np.zeros(size * size, dtype=bool)
        occupied[y * size + x] = True
        empty = self.rng.permutation(np.flatnonzero(~occupied))
        movers = np.flatnonzero(~happy)
        if movers.size > empty.size:
            movers = self.rng.choice(movers, size=empty.size, replace=False)
        cells = empty[: movers.size]
        x[movers], y[movers] = cells % size, cells // size

        happy = share_similar(x, y, group, size) >= self.p.want_similar
        self.agents.set(x=x, y=y, happy=happy)


def main():
    model = SchellingModel(
        {
            "grid_size": 50,
            "n": 2000,
            "want_similar": 0.5,
            "steps": 30,
            "seed": 1,
            "show_progress": False,
        }
    )
    results = model.run()
    print(results.model.tail().to_dicts())
    print("final happy_frac:", float(results.model["happy_frac"][-1]))


if __name__ == "__main__":
    main()
