#!/usr/bin/env python3
"""Two of Mesa's own examples, each with one step written in AMBER columns.

``ConwaysGameOfLife`` and ``Schelling`` are examples that ship with Mesa 3.
``ColumnLife`` and ``ColumnSchelling`` are the same Mesa models with one call
replaced: :func:`ambr.mesa.columns` hands the agents over as columns, and one
block applies the rule to all of them at once. The agents, the grid and the
data collector stay Mesa's. For the same seed, both versions of a model have
the same state after every step.

Needs Mesa: ``pip install 'ambr[mesa]'``.
"""

from __future__ import annotations

import time

import numpy as np
from mesa.examples.basic.conways_game_of_life.model import ConwaysGameOfLife
from mesa.examples.basic.schelling.model import Schelling, SchellingScenario

from ambr.mesa import columns

AROUND = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]


class ColumnLife(ConwaysGameOfLife):
    """Mesa's Game of Life with its step in columns."""

    def step(self):
        with columns(self.agents, "state") as a:
            # The example has one agent per cell, created cell by cell.
            alive = a.numpy("state").reshape(self.grid.dimensions)
            near = sum(np.roll(alive, shift, axis=(0, 1)) for shift in AROUND)
            a.state = ((near == 3) | (alive & (near == 2))).astype(int).ravel()


class ColumnSchelling(Schelling):
    """Mesa's Schelling model with ``assign_state()`` in columns, for a radius of 1.

    The unhappy households still move one after another, as in Mesa's example.
    """

    def step(self):
        self.happy = 0
        self.agents.shuffle_do("step")
        self.assign_states()
        self.datacollector.collect(self)
        self.running = self.happy < len(self.agents)

    def assign_states(self):
        """What ``self.agents.do("assign_state")`` does."""
        width, height = self.grid.dimensions
        with columns(
            self.agents, "type", "homophily", "happy",
            x=lambda agent: agent.cell.coordinate[0],
            y=lambda agent: agent.cell.coordinate[1],
        ) as a:
            x, y, group = a.numpy("x"), a.numpy("y"), a.numpy("type")
            # One layer per group with an empty rim, and a 1 where a household
            # of that group lives.
            board = np.zeros((2, width + 2, height + 2), dtype=int)
            board[group, x + 1, y + 1] = 1
            near = sum(np.roll(board, shift, axis=(1, 2)) for shift in AROUND)[:, x + 1, y + 1]
            same, total = near[group, np.arange(len(a))], near.sum(axis=0)
            share = np.where(total > 0, same / np.maximum(total, 1), 0.0)
            a.happy = share >= a.numpy("homophily")
            self.happy = int(a.happy.sum())


def life(model_class, side=100, seed=1):
    return model_class(width=side, height=side, rng=seed)


def schelling(model_class, side=100, seed=1):
    return model_class(SchellingScenario(width=side, height=side, homophily=0.5, rng=seed))


def state(model):
    """The place of every agent and the value that its rule sets."""
    return [(agent.cell.coordinate, agent.happy if hasattr(agent, "happy") else agent.state)
            for agent in model.agents]


def main(side=100, steps=20):
    for build, theirs, ours in ((life, ConwaysGameOfLife, ColumnLife),
                                (schelling, Schelling, ColumnSchelling)):
        models = [build(theirs, side), build(ours, side)]
        milliseconds = []
        for model in models:
            started = time.perf_counter()
            for _ in range(steps):
                model.step()
            milliseconds.append(1000 * (time.perf_counter() - started) / steps)
        print(f"{theirs.__name__}, {len(models[0].agents):,} agents: "
              f"{milliseconds[0]:.1f} ms per step in Mesa, {milliseconds[1]:.1f} ms with columns, "
              f"same state: {state(models[0]) == state(models[1])}")


if __name__ == "__main__":
    main()
