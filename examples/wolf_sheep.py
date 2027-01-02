#!/usr/bin/env python3
"""Wolf-sheep predation: animals that are born and die during the run.

Sheep and wolves walk on a square grid that wraps around at its edges. Grass
grows on the cells. At every step

1. each sheep walks to one of the eight cells around it, which costs one
   unit of energy, and eats the grass of the cell it reaches if the grass is
   grown; a sheep whose energy is below zero dies, and any other sheep gives
   birth with the probability ``sheep_reproduce``;
2. each wolf walks in the same way and eats one living sheep of the cell it
   reaches, if there is one; it dies and gives birth by the same rules, with
   ``wolf_reproduce``;
3. grass that was eaten ``grass_regrowth`` steps ago is grown again.

A parent gives half of its energy to its young, which starts on the parent's
cell. The dead leave the model and the young join it when the step ends, so
a young acts, and can be eaten, from the next step on.

``Sheep`` and ``Wolf`` are agent classes, and the model keeps both in
``self.agents``; ``self.agents.of_type(Sheep)`` lists the sheep. An animal
dies with ``model.remove_agents()`` and is born with ``model.spawn_agents()``:
within a step both calls only note the change, and the model makes all of
them when the step ends. Every random choice is a keyed draw, ``draw()``, so
it depends on the seed, the step and the animal, and not on who acted before.

The model has its step twice: ``step_oop()`` calls the animals one after
another, and ``step_vectorized()`` moves all animals of a kind at once with
arrays. ``compare()`` runs both with ``am.compare_modes()`` and checks that
they give the same animals and the same grass after every step. The grass is
an array of the model.

    python examples/wolf_sheep.py
    python examples/wolf_sheep.py --animate wolf_sheep.html
"""

from __future__ import annotations

import argparse
import sys

import ambr as am
import numpy as np

# The eight cells around a cell.
MOVES = np.array(
    [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)]
)


def place_on_cell(cell: np.ndarray, ids: np.ndarray, youngest_first: bool = False) -> np.ndarray:
    """The place of every animal among the animals of its cell, from 0 on.

    The animals of a cell are counted from the lowest id, which is the oldest
    animal, or with ``youngest_first`` from the highest.
    """
    count = len(cell)
    place = np.zeros(count, dtype=np.int64)
    if count:
        order = np.lexsort((-ids if youngest_first else ids, cell))
        sorted_cell = cell[order]
        first = np.concatenate(([True], sorted_cell[1:] != sorted_cell[:-1]))
        start = np.maximum.accumulate(np.where(first, np.arange(count), 0))
        place[order] = np.arange(count) - start
    return place


class Animal(am.Agent):
    """What sheep and wolves have in common."""

    def walk(self):
        """Go to one of the eight cells around, for one unit of energy."""
        model = self.model
        dx, dy = MOVES[int(self.draw("walk") * len(MOVES))]
        self.x = (self.x + dx) % model.p.size
        self.y = (self.y + dy) % model.p.size
        self.energy -= 1.0

    def die_or_breed(self, chance):
        """Die without energy; else, with the probability ``chance``, give half of it to a young."""
        model = self.model
        if self.energy < 0:
            model.remove_agents(self)
        elif self.draw("breed") < chance:
            self.energy /= 2.0
            model.spawn_agents(
                1, agent_class=type(self), x=self.x, y=self.y, energy=self.energy
            )


class Sheep(Animal):
    def step(self):
        model = self.model
        self.walk()
        if model.regrow[self.y, self.x] == 0:
            model.regrow[self.y, self.x] = model.p.grass_regrowth
            self.energy += model.p.sheep_gain
        self.die_or_breed(model.p.sheep_reproduce)


class Wolf(Animal):
    def step(self):
        model = self.model
        self.walk()
        prey = model.flock.get((self.x, self.y))
        if prey:
            model.remove_agents(prey.pop())
            self.energy += model.p.wolf_gain
        self.die_or_breed(model.p.wolf_reproduce)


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
            )

    def step_oop(self):
        self.agents.of_type(Sheep).step()

        # The ids of the living sheep on every cell that has some, for the
        # wolves. A sheep that starved in this step is in the list until the
        # step ends, with an energy below zero.
        sheep = self.agents.of_type(Sheep)
        self.flock = {}
        x, y, energy = sheep.numpy("x", "y", "energy")
        for sheep_id, cell, left in zip(
            sheep.ids.to_list(), zip(x.tolist(), y.tolist()), energy.tolist()
        ):
            if left >= 0:
                self.flock.setdefault(cell, []).append(sheep_id)
        self.agents.of_type(Wolf).step()

        self.regrow = np.maximum(self.regrow - 1, 0)

    def walk(self, animals):
        """Move the animals; return their ids, their new cells and their energy."""
        size = self.p.size
        ids = animals.ids.to_numpy()
        x, y, energy = animals.numpy("x", "y", "energy")
        dx, dy = MOVES[(animals.draw("walk") * len(MOVES)).astype(np.int64)].T
        x, y = (x + dx) % size, (y + dy) % size
        animals.x, animals.y = x, y
        return ids, x, y, energy - 1.0

    def die_or_breed(self, animals, kind, ids, x, y, energy, chance):
        """Note the deaths and the births of the animals; return who lives."""
        living = energy >= 0
        parent = living & (animals.draw("breed") < chance)
        energy[parent] /= 2.0
        animals.energy = energy
        self.remove_agents(ids[~living])
        self.spawn_agents(
            int(parent.sum()),
            agent_class=kind,
            x=x[parent],
            y=y[parent],
            energy=energy[parent],
        )
        return living

    def step_vectorized(self):
        p = self.p
        sheep_cell = sheep_ids = np.empty(0, dtype=np.int64)

        sheep = self.agents.of_type(Sheep)
        if len(sheep):
            sheep_ids, x, y, energy = self.walk(sheep)
            sheep_cell = y * p.size + x
            # Of the sheep that reach a cell, the oldest finds the grass.
            grazing = (place_on_cell(sheep_cell, sheep_ids) == 0) & (self.regrow[y, x] == 0)
            self.regrow[y[grazing], x[grazing]] = p.grass_regrowth
            energy[grazing] += p.sheep_gain
            living = self.die_or_breed(sheep, Sheep, sheep_ids, x, y, energy, p.sheep_reproduce)
            sheep_ids, sheep_cell = sheep_ids[living], sheep_cell[living]

        wolves = self.agents.of_type(Wolf)
        if len(wolves):
            wolf_ids, x, y, energy = self.walk(wolves)
            wolf_cell = y * p.size + x
            # prey[cell, k] is the id of the k-th youngest living sheep of
            # the cell, or -1. The k-th oldest wolf of the cell eats it.
            turn = place_on_cell(sheep_cell, sheep_ids, youngest_first=True)
            prey = np.full((p.size * p.size, int(turn.max(initial=0)) + 2), -1)
            prey[sheep_cell, turn] = sheep_ids
            turn = np.minimum(place_on_cell(wolf_cell, wolf_ids), prey.shape[1] - 1)
            eaten = prey[wolf_cell, turn]
            self.remove_agents(eaten[eaten >= 0])
            energy[eaten >= 0] += p.wolf_gain
            self.die_or_breed(wolves, Wolf, wolf_ids, x, y, energy, p.wolf_reproduce)

        self.regrow = np.maximum(self.regrow - 1, 0)

    def update(self):
        self.record_model("sheep", len(self.agents.of_type(Sheep)))
        self.record_model("wolves", len(self.agents.of_type(Wolf)))
        self.record_model("grass", int((self.regrow == 0).sum()))


def wolf_ids(model) -> np.ndarray:
    """The ids of the wolves, in the order of the agent table."""
    return model.agents.of_type(Wolf).ids.to_numpy()


def compare(parameters=None, steps: int = 60):
    """Run both steps of the model and compare them after every step.

    The agent table has no column for the kind of an animal, so the ids of
    the wolves and the grass are compared as ``state``.
    """
    return am.compare_modes(
        WolfSheepModel,
        {"seed": 1, **(parameters or {})},
        against="vectorized",
        reference="oop",
        steps=steps,
        state=lambda model: {"regrow": model.regrow, "wolves": wolf_ids(model)},
    )


def animate(path, parameters=None):
    """Record a run and write it to ``path`` as one HTML file to open in a browser."""
    model = WolfSheepModel({"seed": 1, "show_progress": False, **(parameters or {})})
    recording = am.animate(
        model,
        color=lambda table: np.isin(table["id"].to_numpy(), wolf_ids(model)),
        palette={False: "#3b6fb6", True: "#d9822b"},
        labels={False: "sheep", True: "wolf"},
        cells=lambda model: (model.regrow == 0).T,
        cells_palette={False: "#efe9dc", True: "#cfe3b4"},
        grid=(model.p.size, model.p.size),
        periodic=True,
        chart=["sheep", "wolves"],
        title="Wolf-sheep predation",
    )
    return recording.save(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--animate",
        metavar="FILE",
        help="also record the run and write it to this HTML file",
    )
    args = parser.parse_args([] if argv is None else argv)

    print(compare().describe())

    model = WolfSheepModel({"seed": 1, "show_progress": False})
    results = model.run()
    print(results.model.tail(3).to_dicts())
    counts = results.model
    print(
        "sheep between", counts["sheep"].min(), "and", counts["sheep"].max(),
        "| wolves between", counts["wolves"].min(), "and", counts["wolves"].max(),
    )

    if args.animate:
        print("wrote", animate(args.animate))


if __name__ == "__main__":
    main(sys.argv[1:])
