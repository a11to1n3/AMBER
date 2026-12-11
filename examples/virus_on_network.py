#!/usr/bin/env python3
"""A virus on a network: susceptible, infected and resistant nodes.

The model follows NetLogo's "Virus on a Network". The nodes of a random
network are computers, and a link joins two computers that exchange data.
Every node is susceptible, infected or resistant. At each step

1. every infected node passes the virus to each of its susceptible
   neighbours with the probability ``spread_chance``;
2. every infected node runs a virus check with the probability
   ``check_frequency``; a check removes the virus with the probability
   ``recovery_chance``, and a node that got rid of the virus becomes
   resistant with the probability ``gain_resistance`` and is susceptible
   again otherwise.

A node infected at a step starts to infect others and to run checks at the
next step. A resistant node stays resistant.

The network is an ``am.NetworkEnvironment``. The agent table has one row per
node, with the columns ``node_id`` and ``state``, and the agent with the id
``i`` sits on node ``i``. The model reads the links of the network once, as
two arrays with one entry per link and direction, and a step works on all
links and all nodes at once.
"""

from __future__ import annotations

import ambr as am
import networkx as nx
import numpy as np

SUSCEPTIBLE, INFECTED, RESISTANT = 0, 1, 2


class VirusOnNetworkModel(am.Model):
    """A virus that spreads along the links of a random network."""

    params = {
        "n": (int, 200),
        "avg_degree": (float, 4.0),
        "initial_infected": (int, 3),
        "spread_chance": (float, 0.15),
        "check_frequency": (float, 0.4),
        "recovery_chance": (float, 0.3),
        "gain_resistance": (float, 0.4),
        "steps": (int, 100),
        "seed": (int, 0),
    }

    def make_graph(self) -> nx.Graph:
        """A random network in which a node has ``avg_degree`` links on average."""
        n = self.p.n
        chance = min(self.p.avg_degree / max(n - 1, 1), 1.0)
        return nx.erdos_renyi_graph(n, chance, seed=int(self.rng.integers(2**31)))

    def setup(self):
        n = self.p.n
        graph = self.make_graph()
        state = np.full(n, SUSCEPTIBLE)
        state[self.rng.choice(n, size=self.p.initial_infected, replace=False)] = INFECTED
        self.add_agents(n, node_id=np.arange(n), state=state)
        self.network = am.NetworkEnvironment(self, graph)

        # Every link as two entries, one per direction, since the virus can
        # pass either way: the node source[i] can infect the node target[i].
        ends = np.array(self.network.edges, dtype=np.int64).reshape(-1, 2)
        self.source = np.concatenate([ends[:, 0], ends[:, 1]])
        self.target = np.concatenate([ends[:, 1], ends[:, 0]])

    def step(self):
        p, rng = self.p, self.rng
        state = self.agents.numpy("state").copy()
        infected = state == INFECTED

        # The links from an infected node to a susceptible one, and those of
        # them along which the virus passes.
        open_links = infected[self.source] & (state[self.target] == SUSCEPTIBLE)
        passes = rng.random(int(open_links.sum())) < p.spread_chance
        caught = self.target[open_links][passes]

        # The infected nodes that run a check, those that get rid of the
        # virus, and those of them that become resistant.
        checked = infected & (rng.random(p.n) < p.check_frequency)
        cleared = checked & (rng.random(p.n) < p.recovery_chance)
        resistant = cleared & (rng.random(p.n) < p.gain_resistance)

        state[caught] = INFECTED
        state[cleared] = SUSCEPTIBLE
        state[resistant] = RESISTANT
        self.agents.set(state=state)

    def update(self):
        state = self.agents.numpy("state")
        self.record_model("susceptible", int((state == SUSCEPTIBLE).sum()))
        self.record_model("infected", int((state == INFECTED).sum()))
        self.record_model("resistant", int((state == RESISTANT).sum()))


def main():
    model = VirusOnNetworkModel({"seed": 1, "show_progress": False})
    results = model.run()
    print(results.model.tail(3).to_dicts())
    infected = results.model["infected"]
    print(
        "most infected nodes at one step:", infected.max(),
        "at step", int(results.model["t"][infected.arg_max()]),
    )


if __name__ == "__main__":
    main()
