#!/usr/bin/env python3
"""Schelling's model of segregation, with a method that runs per household.

The model is the one in ``schelling_vectorized.py``: households of
``n_groups`` groups on a square grid, at most one per cell, and a household
is happy when at least ``want_similar`` of its neighbours are of its own
group. Here every household is an object. ``Household.look_around`` and
``Household.move`` are ordinary Python methods, and the unhappy households
move one after another, so a household can take the cell that another one
has just left.

The agent table still has one row per household (``x``, ``y``, ``group``,
``happy``, ``share_similar``). The model also keeps ``board``, an array with
the group of the household in every cell, so that a household finds its
neighbours without a search.
"""

from __future__ import annotations

import ambr as am
import numpy as np

EMPTY = -1


class Household(am.Agent):
    def look_around(self):
        """Work out the share of neighbours of the same group."""
        # ``board`` has a rim of empty cells, so the cell (x, y) is at
        # board[y + 1, x + 1] and this is the block of 3 by 3 cells around it.
        near = self.model.board[self.y:self.y + 3, self.x:self.x + 3]
        neighbours = int((near != EMPTY).sum()) - 1
        similar = int((near == self.group).sum()) - 1
        self.share_similar = similar / neighbours if neighbours else 1.0
        self.happy = self.share_similar >= self.model.p.want_similar

    def move(self):
        """Move to an empty cell picked at random."""
        model = self.model
        if not model.empty:
            return
        pick = int(model.rng.integers(len(model.empty)))
        new_x, new_y = model.empty[pick]
        model.empty[pick] = (self.x, self.y)
        model.board[self.y + 1, self.x + 1] = EMPTY
        model.board[new_y + 1, new_x + 1] = self.group
        self.x, self.y = new_x, new_y


class SegregationModel(am.Model):
    """Schelling segregation with one method call per household."""

    params = {
        "size": (int, 20),
        "density": (float, 0.8),
        "n_groups": (int, 2),
        "want_similar": (float, 0.3),
        "steps": (int, 20),
        "seed": (int, 0),
    }
    model_reporters = {
        "happy_frac": lambda m: float(m.agents.numpy("happy").mean()),
        "mean_share_similar": lambda m: float(
            m.agents.numpy("share_similar").mean()
        ),
    }

    def setup(self):
        size = self.p.size
        n = int(size * size * self.p.density)
        # Every household gets a different cell; the other cells are empty.
        cells = self.rng.permutation(size * size)
        x, y = cells[:n] % size, cells[:n] // size
        group = self.rng.integers(0, self.p.n_groups, size=n)

        self.add_agents(
            n,
            agent_class=Household,
            x=x,
            y=y,
            group=group,
            happy=False,
            share_similar=0.0,
        )

        self.board = np.full((size + 2, size + 2), EMPTY, dtype=np.int64)
        self.board[y + 1, x + 1] = group
        self.empty = [(int(c % size), int(c // size)) for c in cells[n:]]
        self.agents.look_around()

    def step(self):
        unhappy = [agent for agent in self.agents if not agent.happy]
        self.rng.shuffle(unhappy)
        for agent in unhappy:
            agent.move()
        self.agents.look_around()


def main():
    model = SegregationModel(
        {
            "size": 30,
            "density": 0.8,
            "want_similar": 0.5,
            "steps": 20,
            "seed": 0,
            "show_progress": False,
        }
    )
    results = model.run()
    print(results.model.tail(3).to_dicts())
    print("final happy_frac:", float(results.model["happy_frac"][-1]))


if __name__ == "__main__":
    main()
