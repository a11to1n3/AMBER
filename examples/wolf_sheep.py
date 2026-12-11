#!/usr/bin/env python3
"""Wolf-sheep predation: animals that are born and die during the run.

Sheep and wolves walk on a square grid that wraps around at its edges. Grass
grows on the cells. At every step

1. each sheep walks to one of the eight cells around it, which costs one
   unit of energy, and eats the grass of the cell it reaches if the grass is
   grown; a sheep whose energy is below zero dies, and any other sheep gives
   birth with the probability ``sheep_reproduce``;
2. each wolf walks in the same way and eats one sheep of the cell it
   reaches, if there is one; it dies and gives birth by the same rules, with
   ``wolf_reproduce``;
3. grass that was eaten ``grass_regrowth`` steps ago is grown again.

A parent gives half of its energy to its young, which starts on the parent's
cell and acts from the next step on.

``Sheep`` and ``Wolf`` are agent classes, and the model keeps both in
``self.agents``. Each class sets the column ``kind`` in its ``setup``, and
``self.agents.where(self.agents.kind == "sheep")`` selects one kind. An
animal that dies leaves the list with ``self.agents.pop(index)``; its row
stays in the agent table, with ``alive`` set to False. The young of a step
are added with one ``add_agents`` call per kind. The grass is an array of the
model.
"""

from __future__ import annotations

import ambr as am
import numpy as np

# The eight cells around a cell.
MOVES = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)]


class Animal(am.Agent):
    """What sheep and wolves have in common."""

    def walk(self):
        """Go to one of the eight cells around, for one unit of energy."""
        model = self.model
        dx, dy = MOVES[model.rng.integers(len(MOVES))]
        self.x = (self.x + dx) % model.p.size
        self.y = (self.y + dy) % model.p.size
        self.energy -= 1.0

    def die(self):
        self.alive = False
        # pop takes the animal out of the list and leaves its row in the
        # table; self.remove() would take the row out as well.
        agents = self.model.agents
        agents.pop(agents.index(self))

    def breed(self, chance):
        """With the probability ``chance``, give half of the energy to a young."""
        model = self.model
        if model.rng.random() < chance:
            self.energy /= 2.0
            model.young.append((self.x, self.y, self.energy))


class Sheep(Animal):
    def setup(self):
        self.kind = "sheep"

    def step(self):
        model = self.model
        self.walk()
        if model.regrow[self.y, self.x] == 0:
            model.regrow[self.y, self.x] = model.p.grass_regrowth
            self.energy += model.p.sheep_gain
        if self.energy < 0:
            self.die()
        else:
            self.breed(model.p.sheep_reproduce)


class Wolf(Animal):
    def setup(self):
        self.kind = "wolf"

    def step(self):
        model = self.model
        self.walk()
        prey = model.flock.get((self.x, self.y))
        if prey:
            model.agents.by_id(prey.pop()).die()
            self.energy += model.p.wolf_gain
        if self.energy < 0:
            self.die()
        else:
            self.breed(model.p.wolf_reproduce)


class WolfSheepModel(am.Model):
    """Sheep eat grass, wolves eat sheep, and both breed and die."""

    params = {
        "size": (int, 40),
        "sheep": (int, 120),
        "wolves": (int, 25),
        "sheep_gain": (float, 4.0),
        "wolf_gain": (float, 20.0),
        "sheep_reproduce": (float, 0.04),
        "wolf_reproduce": (float, 0.05),
        "grass_regrowth": (int, 20),
        "steps": (int, 300),
        "seed": (int, 0),
    }

    def setup(self):
        p, rng = self.p, self.rng
        # regrow[y, x] is the number of steps until the grass of the cell is
        # grown; 0 means it is grown. Half of the cells start with grass.
        self.regrow = np.where(
            rng.random((p.size, p.size)) < 0.5,
            0,
            rng.integers(1, p.grass_regrowth + 1, size=(p.size, p.size)),
        )
        self.young = []
        self.flock = {}
        for agent_class, n, gain in (
            (Sheep, p.sheep, p.sheep_gain),
            (Wolf, p.wolves, p.wolf_gain),
        ):
            self.add_agents(
                n,
                agent_class=agent_class,
                x=rng.integers(0, p.size, size=n),
                y=rng.integers(0, p.size, size=n),
                energy=rng.random(n) * 2.0 * gain,
                alive=True,
            )

    def living(self, kind):
        """The living animals of one kind."""
        agents = self.agents
        if len(agents) == 0:  # a run that starts without animals
            return agents
        return agents.where((agents.kind == kind) & agents.alive)

    def add_young(self, agent_class):
        """Add the young that the animals of this step gave birth to."""
        if self.young:
            x, y, energy = (list(column) for column in zip(*self.young))
            self.add_agents(
                len(self.young), agent_class=agent_class, x=x, y=y, energy=energy,
                alive=True,
            )
            self.young.clear()

    def step(self):
        self.living("sheep").step()
        self.add_young(Sheep)

        # The ids of the sheep on every cell that has sheep, for the wolves.
        sheep = self.living("sheep")
        self.flock = {}
        x, y = sheep.numpy("x", "y")
        for sheep_id, cell in zip(sheep.ids.to_list(), zip(x.tolist(), y.tolist())):
            self.flock.setdefault(cell, []).append(sheep_id)
        self.living("wolf").step()
        self.add_young(Wolf)

        self.regrow = np.maximum(self.regrow - 1, 0)

    def update(self):
        self.record_model("sheep", len(self.living("sheep")))
        self.record_model("wolves", len(self.living("wolf")))
        self.record_model("grass", int((self.regrow == 0).sum()))


def main():
    model = WolfSheepModel({"seed": 1, "show_progress": False})
    results = model.run()
    print(results.model.tail(3).to_dicts())
    counts = results.model
    print(
        "sheep between", counts["sheep"].min(), "and", counts["sheep"].max(),
        "| wolves between", counts["wolves"].min(), "and", counts["wolves"].max(),
    )


if __name__ == "__main__":
    main()
