"""Forest fire on a 60 x 60 lattice, recorded for the browser player.

The docs build runs this file and saves ``recording`` as
``viewer/forest_fire.html`` next to the built pages.
"""

import numpy as np

import ambr as am

TREE, BURNING, BURNED = 0, 1, 2
NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1))


class ForestFire(am.Model):
    def setup(self):
        size = self.p.get("size", 60)
        trees = self.rng.random((size, size)) < self.p.get("density", 0.6)
        x, y = np.nonzero(trees)
        self.add_agents(len(x), x=x, y=y, condition=np.where(x == 0, BURNING, TREE))
        self.tree_at = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(x, y))}

    def step(self):
        condition = self.agents.numpy("condition").copy()
        x, y = self.agents.numpy("x"), self.agents.numpy("y")
        burning = np.flatnonzero(condition == BURNING)
        for i in burning:
            for dx, dy in NEIGHBOURS:
                j = self.tree_at.get((int(x[i]) + dx, int(y[i]) + dy))
                if j is not None and condition[j] == TREE:
                    condition[j] = BURNING
        condition[burning] = BURNED
        self.agents.set(condition=condition)
        self.record_model("burning", int((condition == BURNING).sum()))
        self.record_model("burned", int((condition == BURNED).sum()))


recording = am.animate(
    ForestFire({"seed": 1}),
    steps=80,
    color="condition",
    palette={TREE: "forestgreen", BURNING: "orangered", BURNED: "dimgray"},
    labels={TREE: "tree", BURNING: "burning", BURNED: "burned"},
    title="Forest fire",
    fps=15,
)
