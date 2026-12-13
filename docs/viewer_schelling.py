"""Schelling model run on ambr.mesa and recorded for the browser player."""

from __future__ import annotations

import ambr as am
import ambr.mesa as mesa
from ambr.mesa.discrete_space import CellAgent, OrthogonalMooreGrid


class SchellingAgent(CellAgent):
    def __init__(self, model, cell, agent_type, homophily=0.4, radius=1):
        super().__init__(model)
        self.cell = cell
        self.type = agent_type
        self.homophily = homophily
        self.radius = radius
        self.happy = False

    def assign_state(self):
        neighbors = list(self.cell.get_neighborhood(radius=self.radius).agents)
        if neighbors:
            similar = sum(1 for neighbor in neighbors if neighbor.type == self.type)
            self.happy = (similar / len(neighbors)) >= self.homophily
        else:
            self.happy = False
        if self.happy:
            self.model.happy += 1

    def step(self):
        if not self.happy:
            self.cell = self.model.grid.select_random_empty_cell()


class Schelling(mesa.Model):
    def __init__(self, width=18, height=18, density=0.8, minority_pc=0.45, rng=42):
        super().__init__(rng=rng)
        self.grid = OrthogonalMooreGrid((width, height), random=self.random, capacity=1)
        self.happy = 0
        for cell in self.grid.all_cells:
            if self.random.random() < density:
                agent_type = 1 if self.random.random() < minority_pc else 0
                SchellingAgent(self, cell, agent_type)
        self.agents.do("assign_state")

    def step(self):
        self.happy = 0
        self.agents.shuffle_do("step")
        self.agents.do("assign_state")


recording = am.animate(
    Schelling(),
    steps=15,
    color="type",
    palette={0: "#0072B2", 1: "#D55E00"},
    labels={0: "group 0", 1: "group 1"},
    title="Schelling (ambr.mesa)",
    fps=6,
)
