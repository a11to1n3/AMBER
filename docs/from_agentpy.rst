Coming from AgentPy
===================

.. meta::
   :description: Move an agent-based model from AgentPy 0.1.5 to AMBER. Six demos from the AgentPy model library, each beside the AMBER program and the result both produce.

This page is for readers who have written a model with
`AgentPy <https://agentpy.readthedocs.io/>`_.
The last release is 0.1.5 (December 2021).
A model from that release maps onto AMBER with the names below.

The six sections are the demos in the `AgentPy model library <https://agentpy.readthedocs.io/en/latest/model_library.html>`_.
Each section shows the AgentPy program, the AMBER program, and what the two runs produce for the parameters in the code.
The random number generators differ, so one seed is not one sequence.
The printed line is seed 1, one draw.
The range in the text is seeds 1 to 5.
For every quantity compared below, the gap between the two means sits inside the wider of the two ranges.

The gallery also includes a Game of Life, a wolf-sheep model, and Sugarscape, from other tutorials.

How the names map
-----------------

* ``self.p``, ``self.t``, ``setup``, ``step``, ``update``, and ``run`` keep the same roles. ``run`` calls ``end`` when the model defines it.
* ``AgentList(model, n, AgentType)`` creates the agents. A method call on the list runs that method on every agent.
* ``agents.random()`` returns an agent id. ``agents.random_agent()`` returns the agent.
* ``record_model(key, value)`` stores a model value for the current step. ``record(key, value)`` is the deprecated spelling and still requires the value. AgentPy's ``record(key)`` reads the attribute of that name.
* AgentPy runs ``update`` at step 0 and after every step. AMBER runs ``update`` only after a step. A value from before the first step is computed at the end of ``setup``.
* ``self.stop()`` ends the run after the current step in both. ``results.info["steps"]`` gives the number of steps taken.
* ``results.model`` is a Polars table of the recorded model values. ``results.agents`` is the agents at the end of the run.
* A coordinate or an array stored on an agent comes back as a list. Use ``tuple`` before a coordinate is a dictionary key, and ``numpy.asarray`` before arithmetic on an array. A float stays a float.
* The grid programs below keep a dictionary from coordinate to agent, as the :doc:`examples/index` gallery does. The flocking program uses ``SpaceEnvironment``. The virus program uses ``NetworkEnvironment``.
* ``Experiment`` takes ``model_type`` and ``sample``. ``Sample`` walks its input lists in lockstep. A full grid of parameters is ``grid_search``.
* AMBER prints no progress line unless the parameters set ``show_progress`` to true. The AgentPy programs pass ``display=False`` for the same quiet output.
* :doc:`quickstart` writes a step as operations on columns. :doc:`going_faster` covers ``vectorize`` and ``gpu``.

Wealth transfer
---------------

Every agent starts with one coin. At each step, every agent who still has a coin gives one coin to an agent picked at random.
The notebook uses 100 agents, 100 steps, and seed 42.
The runs here use the same size and vary the seed.
The printed line is the Gini coefficient after the last step, then the number of coins.
The Gini function is Warren Weckesser's mean absolute difference, the formula in the notebook.

`Wealth transfer <https://agentpy.readthedocs.io/en/latest/agentpy_wealth_transfer.html>`_ in AgentPy:

.. code-block:: python

   # AgentPy 0.1.5 model library, BSD-3-Clause.
   # Copyright (c) 2020-2021 Joël Foramitti.
   # https://agentpy.readthedocs.io/en/latest/agentpy_wealth_transfer.html
   # The license is at the bottom of this page.

   import agentpy as ap
   import numpy as np


   def gini(wealth):
       values = np.asarray(wealth, dtype=float)
       mad = np.abs(np.subtract.outer(values, values)).mean()
       return 0.5 * mad / np.mean(values)


   class WealthAgent(ap.Agent):
       def setup(self):
           self.wealth = 1

       def wealth_transfer(self):
           if self.wealth > 0:
               partner = self.model.agents.random()
               partner.wealth += 1
               self.wealth -= 1


   class WealthModel(ap.Model):
       def setup(self):
           self.agents = ap.AgentList(self, self.p.agents, WealthAgent)

       def step(self):
           self.agents.wealth_transfer()

       def update(self):
           self.record("Gini Coefficient", gini(self.agents.wealth))

       def end(self):
           self.agents.record("wealth")


   def main(seed=1):
       model = WealthModel({"agents": 100, "steps": 100, "seed": seed})
       results = model.run(display=False)
       series = results.variables.WealthModel["Gini Coefficient"]
       coins = sum(agent.wealth for agent in model.agents)
       return float(series.iloc[-1]), int(coins)


   if __name__ == "__main__":
       last, coins = main()
       print(f"{last:.3f} {coins}")

.. code-block:: text

   0.624 100

The same rules in AMBER:

.. code-block:: python

   import ambr as am
   import numpy as np


   def gini(wealth):
       values = np.asarray(wealth, dtype=float)
       mad = np.abs(np.subtract.outer(values, values)).mean()
       return 0.5 * mad / np.mean(values)


   class WealthAgent(am.Agent):
       def setup(self):
           self.wealth = 1

       def wealth_transfer(self):
           if self.wealth > 0:
               partner = self.model.agents.random_agent()
               partner.wealth += 1
               self.wealth -= 1


   class WealthModel(am.Model):
       def setup(self):
           self.agents = am.AgentList(self, self.p.agents, WealthAgent)

       def step(self):
           self.agents.wealth_transfer()

       def update(self):
           self.record_model("gini", gini(self.agents.wealth))


   def main(seed=1):
       model = WealthModel({"agents": 100, "steps": 100, "seed": seed})
       results = model.run()
       series = results.model["gini"].to_list()
       coins = sum(agent.wealth for agent in model.agents)
       return float(series[-1]), int(coins)


   if __name__ == "__main__":
       last, coins = main()
       print(f"{last:.3f} {coins}")

.. code-block:: text

   0.657 100

``AgentList.random`` returns an id in AMBER, so the transfer asks for ``random_agent``.
``record_model`` takes the key and the value. The recorded name is ``gini``.
AgentPy also records a row at step 0, when every agent has one coin and the coefficient is 0.
The printed number is the last row in both programs.
AMBER's first row is the coefficient after step 1.

Across seeds 1 to 5 the last Gini coefficient is 0.624 to 0.693 in AgentPy and 0.601 to 0.679 in AMBER.
Every run ends with the 100 coins it started with.

The gallery :ref:`wealth model <example-wealth>` gives every agent 10 coins.

Virus spread
------------

People sit on a Watts-Strogatz network. An infected person infects each susceptible neighbor with probability 0.3, then recovers with probability 0.1.
The notebook uses 1,000 people and stops when the infection is gone.
The runs here use 200 people and 80 steps.
Both programs pass the model seed to ``watts_strogatz_graph``. The notebook leaves that graph unseeded.
The printed line is the number of edges, the final share who are infected or recovered, and the highest infected share during the run.

`Virus spread <https://agentpy.readthedocs.io/en/latest/agentpy_virus_spread.html>`_ in AgentPy:

.. code-block:: python

   # AgentPy 0.1.5 model library, BSD-3-Clause.
   # Copyright (c) 2020-2021 Joël Foramitti.
   # https://agentpy.readthedocs.io/en/latest/agentpy_virus_spread.html
   # The license is at the bottom of this page.

   import agentpy as ap
   import networkx as nx


   class Person(ap.Agent):
       def setup(self):
           self.condition = 0

       def being_sick(self):
           rng = self.model.random
           for other in self.network.neighbors(self):
               if other.condition == 0 and self.p.infection_chance > rng.random():
                   other.condition = 1
           if self.p.recovery_chance > rng.random():
               self.condition = 2


   class VirusModel(ap.Model):
       def setup(self):
           graph = nx.watts_strogatz_graph(
               self.p.population,
               self.p.number_of_neighbors,
               self.p.network_randomness,
               seed=self.p.seed,
           )
           self.agents = ap.AgentList(self, self.p.population, Person)
           self.network = self.agents.network = ap.Network(self, graph)
           self.network.add_agents(self.agents, self.network.nodes)
           infected = int(self.p.initial_infection_share * self.p.population)
           self.agents.random(infected).condition = 1
           self.edges = graph.number_of_edges()

       def update(self):
           for index, key in enumerate(("S", "I", "R")):
               count = len(self.agents.select(self.agents.condition == index))
               self[key] = count / self.p.population
               self.record(key)
           if self.I == 0:
               self.stop()

       def step(self):
           self.agents.select(self.agents.condition == 1).being_sick()

       def end(self):
           self.report("final", self.I + self.R)
           self.report("peak", max(self.log["I"]))


   def main(seed=1):
       model = VirusModel(
           {
               "population": 200,
               "infection_chance": 0.3,
               "recovery_chance": 0.1,
               "initial_infection_share": 0.1,
               "number_of_neighbors": 2,
               "network_randomness": 0.5,
               "steps": 80,
               "seed": seed,
           }
       )
       model.run(display=False)
       return model.edges, float(model.reporters["final"]), float(model.reporters["peak"])


   if __name__ == "__main__":
       edges, final, peak = main()
       print(f"{edges} {final:.3f} {peak:.3f}")

.. code-block:: text

   200 0.680 0.305

The same rules in AMBER:

.. code-block:: python

   import ambr as am
   import networkx as nx


   class Person(am.Agent):
       def setup(self):
           self.condition = 0

       def being_sick(self):
           rng = self.model.rng
           for other_id in self.model.network.get_neighbors(self.id):
               other = self.model.by_id[other_id]
               if other.condition == 0 and self.p.infection_chance > rng.random():
                   other.condition = 1
           if self.p.recovery_chance > rng.random():
               self.condition = 2


   class VirusModel(am.Model):
       def setup(self):
           n = int(self.p.population)
           graph = nx.watts_strogatz_graph(
               n,
               int(self.p.number_of_neighbors),
               float(self.p.network_randomness),
               seed=int(self.p.seed),
           )
           self.agents = am.AgentList(self, n, Person)
           self.by_id = {agent.id: agent for agent in self.agents}
           for index, agent in enumerate(self.agents):
               agent.node_id = index
           self.network = am.NetworkEnvironment(self, graph)
           infected = int(self.p.initial_infection_share * n)
           roster = list(self.agents)
           chosen = self.rng.choice(len(roster), size=infected, replace=False)
           for index in chosen:
               roster[int(index)].condition = 1
           self.edges = graph.number_of_edges()
           self.history = []
           self._tally()

       def _tally(self):
           counts = [0, 0, 0]
           for agent in self.agents:
               counts[agent.condition] += 1
           n = len(self.agents)
           self.history.append(counts[1] / n)
           self.shares = [count / n for count in counts]

       def step(self):
           sick = [agent for agent in self.agents if agent.condition == 1]
           for agent in sick:
               agent.being_sick()

       def update(self):
           self._tally()
           if self.shares[1] == 0:
               self.stop()

       def end(self):
           self.final = self.shares[1] + self.shares[2]
           self.peak = max(self.history)


   def main(seed=1):
       model = VirusModel(
           {
               "population": 200,
               "infection_chance": 0.3,
               "recovery_chance": 0.1,
               "initial_infection_share": 0.1,
               "number_of_neighbors": 2,
               "network_randomness": 0.5,
               "steps": 80,
               "seed": seed,
           }
       )
       model.run()
       return model.edges, float(model.final), float(model.peak)


   if __name__ == "__main__":
       edges, final, peak = main()
       print(f"{edges} {final:.3f} {peak:.3f}")

.. code-block:: text

   200 0.680 0.295

``NetworkEnvironment`` reads ``node_id``, so each agent is placed on the graph node with the same index.
``get_neighbors`` then returns agent ids.
The initial infected people are chosen from ``list(self.agents)``. Indexing the ``AgentList`` itself looks up ids, which is a different order.
AgentPy draws those people with ``agents.random`` and draws infections with ``model.random``.
AMBER draws them with ``model.rng``.
The tally in AMBER runs at the end of ``setup``, which is the same moment as AgentPy's step-0 ``update``.

Every run has 200 edges, because this Watts-Strogatz graph has ``population * number_of_neighbors / 2`` edges.
Matching edge counts come from the parameters. The programs can still build different graphs.
Across seeds 1 to 5 the final infected-or-recovered share is 0.500 to 0.755 in AgentPy and 0.565 to 0.760 in AMBER.
The peak infected share is 0.205 to 0.360 in AgentPy and 0.240 to 0.370 in AMBER.
On every seed the final share is at least the peak. Recovery moves a person from infected to recovered, and the final share counts both.

The gallery :ref:`virus spread <example-virus-spread>` is a spatial epidemic.
:ref:`Virus on a network <example-virus-on-network>` adds a virus check, and a cleared person can become resistant.

Flocking
--------

Each boid has a unit velocity. It steers toward the center of its neighbors within 10, away from neighbors within 3, toward their average velocity, and away from the border.
The notebook uses 200 boids, 200 steps, and seed 123, with these radii and strengths.
The runs here use 80 boids and the same 200 steps.
The parameter ``seperation_strength`` keeps the notebook's spelling.
The printed line is the polarization before any step and after the last step.
Polarization is the length of the mean unit velocity. It is 0 when the headings cancel and 1 when they agree.

`Flocking behavior <https://agentpy.readthedocs.io/en/latest/agentpy_flocking.html>`_ in AgentPy:

.. code-block:: python

   # AgentPy 0.1.5 model library, BSD-3-Clause.
   # Copyright (c) 2020-2021 Joël Foramitti.
   # https://agentpy.readthedocs.io/en/latest/agentpy_flocking.html
   # The license is at the bottom of this page.

   import agentpy as ap
   import numpy as np


   def normalize(vector):
       norm = np.linalg.norm(vector)
       if norm == 0:
           return vector
       return vector / norm


   class Boid(ap.Agent):
       def setup(self):
           self.velocity = normalize(self.model.nprandom.random(self.p.ndim) - 0.5)

       def setup_pos(self, space):
           self.space = space
           self.neighbors = space.neighbors
           self.pos = space.positions[self]

       def update_velocity(self):
           pos = self.pos
           ndim = self.p.ndim
           neighbors = self.neighbors(self, distance=self.p.outer_radius)
           count = len(neighbors)
           neighbor_pos = np.array(neighbors.pos)
           neighbor_vel = np.array(neighbors.velocity)
           if count > 0:
               center = np.sum(neighbor_pos, 0) / count
               cohesion = (center - pos) * self.p.cohesion_strength
               average = np.sum(neighbor_vel, 0) / count
               alignment = (average - self.velocity) * self.p.alignment_strength
           else:
               cohesion = np.zeros(ndim)
               alignment = np.zeros(ndim)
           separation = np.zeros(ndim)
           for other in self.neighbors(self, distance=self.p.inner_radius):
               separation -= other.pos - pos
           separation *= self.p.seperation_strength
           border = np.zeros(ndim)
           margin = self.p.border_distance
           strength = self.p.border_strength
           for i in range(ndim):
               if pos[i] < margin:
                   border[i] += strength
               elif pos[i] > self.space.shape[i] - margin:
                   border[i] -= strength
           self.velocity += cohesion + separation + alignment + border
           self.velocity = normalize(self.velocity)

       def update_position(self):
           self.space.move_by(self, self.velocity)


   class BoidsModel(ap.Model):
       def setup(self):
           self.space = ap.Space(self, shape=[self.p.size] * self.p.ndim)
           self.agents = ap.AgentList(self, self.p.population, Boid)
           self.space.add_agents(self.agents, random=True)
           self.agents.setup_pos(self.space)
           self.start_order = self.order()

       def step(self):
           self.agents.update_velocity()
           self.agents.update_position()

       def order(self):
           velocities = np.array([agent.velocity for agent in self.agents])
           return float(np.linalg.norm(velocities.mean(axis=0)))


   def main(seed=1):
       model = BoidsModel(
           {
               "size": 50,
               "seed": seed,
               "steps": 200,
               "ndim": 2,
               "population": 80,
               "inner_radius": 3,
               "outer_radius": 10,
               "border_distance": 10,
               "cohesion_strength": 0.005,
               "seperation_strength": 0.1,
               "alignment_strength": 0.3,
               "border_strength": 0.5,
           }
       )
       model.run(display=False)
       return model.start_order, model.order()


   if __name__ == "__main__":
       start, end = main()
       print(f"{start:.3f} {end:.1f}")

.. code-block:: text

   0.068 0.9

The same rules in AMBER:

.. code-block:: python

   import ambr as am
   import numpy as np


   def normalize(vector):
       norm = float(np.linalg.norm(vector))
       if norm == 0.0:
           return vector
       return vector / norm


   class Boid(am.Agent):
       def setup(self):
           self.velocity = normalize(self.model.rng.random(self.p.ndim) - 0.5)

       def setup_pos(self):
           self.pos = self.model.positions[self.id]

       def _neighbors(self, distance):
           found = self.model.space.get_neighbors(
               tuple(self.model.pos_copy[self.id]), distance
           )
           by_id = self.model.by_id
           return [by_id[agent_id] for agent_id in found if agent_id != self.id]

       def update_velocity(self):
           pos = np.asarray(self.model.pos_copy[self.id], dtype=float)
           self.velocity = np.asarray(self.model.vel_copy[self.id], dtype=float)
           ndim = self.p.ndim
           neighbors = self._neighbors(self.p.outer_radius)
           count = len(neighbors)
           if count > 0:
               center = np.sum([self.model.pos_copy[other.id] for other in neighbors], 0) / count
               cohesion = (center - pos) * self.p.cohesion_strength
               average = np.sum([self.model.vel_copy[other.id] for other in neighbors], 0) / count
               alignment = (average - self.velocity) * self.p.alignment_strength
           else:
               cohesion = np.zeros(ndim)
               alignment = np.zeros(ndim)
           separation = np.zeros(ndim)
           for other in self._neighbors(self.p.inner_radius):
               separation -= np.asarray(self.model.pos_copy[other.id], dtype=float) - pos
           separation *= self.p.seperation_strength
           border = np.zeros(ndim)
           margin = self.p.border_distance
           strength = self.p.border_strength
           for i in range(ndim):
               if pos[i] < margin:
                   border[i] += strength
               elif pos[i] > self.p.size - margin:
                   border[i] -= strength
           self.velocity += cohesion + separation + alignment + border
           self.velocity = normalize(self.velocity)
           self.model.vel_copy[self.id] = self.velocity

       def update_position(self):
           pos = np.asarray(self.pos, dtype=float) + np.asarray(self.velocity, dtype=float)
           size = float(self.p.size)
           for i in range(len(pos)):
               if pos[i] > size:
                   pos[i] = size
               elif pos[i] < 0:
                   pos[i] = 0
           self.pos = pos
           self.model.positions[self.id] = pos


   class BoidsModel(am.Model):
       def setup(self):
           ndim = int(self.p.ndim)
           n = int(self.p.population)
           self.agents = am.AgentList(self, n, Boid)
           self.by_id = {agent.id: agent for agent in self.agents}
           bounds = [(0.0, float(self.p.size))] * ndim
           self.space = am.SpaceEnvironment(self, bounds)
           coords = self.rng.random((n, ndim)) * float(self.p.size)
           ids = [agent.id for agent in self.agents]
           self.space.set_position(ids, coords)
           self.positions = {agent_id: coords[index].copy() for index, agent_id in enumerate(ids)}
           self.agents.setup_pos()
           self.start_order = self.order()

       def step(self):
           self.pos_copy = {}
           self.vel_copy = {}
           for agent in self.agents:
               self.pos_copy[agent.id] = agent.pos
               self.vel_copy[agent.id] = agent.velocity
           self.agents.update_velocity()
           self.agents.update_position()
           ids = [agent.id for agent in self.agents]
           coords = np.array([agent.pos for agent in self.agents])
           self.space.set_position(ids, coords)

       def order(self):
           velocities = np.array([agent.velocity for agent in self.agents])
           return float(np.linalg.norm(velocities.mean(axis=0)))


   def main(seed=1):
       model = BoidsModel(
           {
               "size": 50,
               "seed": seed,
               "steps": 200,
               "ndim": 2,
               "population": 80,
               "inner_radius": 3,
               "outer_radius": 10,
               "border_distance": 10,
               "cohesion_strength": 0.005,
               "seperation_strength": 0.1,
               "alignment_strength": 0.3,
               "border_strength": 0.5,
           }
       )
       model.run()
       return model.start_order, model.order()


   if __name__ == "__main__":
       start, end = main()
       print(f"{start:.3f} {end:.1f}")

.. code-block:: text

   0.031 0.9

AgentPy's ``Space.neighbors`` omits the boid itself.
``SpaceEnvironment.get_neighbors`` includes the boid, so the AMBER rule drops that id.
A position or a velocity stored on the agent comes back as a list, so the AMBER rule converts both with ``numpy.asarray`` before the arithmetic.
Reading a neighbor's position or velocity looks the value up in the agent table.
Each step copies the lists once and passes the copied position to ``get_neighbors``.
AgentPy's ``move_by`` clamps a boid to the space. The AMBER rule clamps in ``update_position``.
The starting polarization is stored at the end of ``setup``, before any step. AgentPy's ``update`` at step 0 is empty, so the boids are still on their starting headings.
Both programs print the end to one decimal, because the value depends on the processor and the NumPy version.
Both can change how the last digit of a sum is rounded, and in this model such a difference grows from step to step.

Across seeds 1 to 5 the ending polarization is 0.876 to 0.937 in AgentPy and 0.623 to 0.927 in AMBER on a computer with an Apple processor.
On a second computer, with an x86 processor, it is 0.223 to 0.945 in AgentPy and 0.717 to 0.925 in AMBER.
On every seed the flock is more aligned at the end than at the start.
On both computers the wider range contains the gap between the means.

The gallery :ref:`flocking model <example-flocking>` is a Reynolds flock on a square, written as one method broadcast to every boid.

Segregation
-----------

People of two groups occupy 95 percent of a grid. A person wants at least 30 percent of their neighbors to share their group, and moves to a random empty cell until that holds.
Neighbors include the diagonal cells.
The notebook uses a 50 by 50 grid and 50 steps.
The runs here use a 20 by 20 grid and 30 steps.
The printed line is the mean share of similar neighbors before anyone moves, and the same mean after the last step, each rounded to two decimals. That rounding is the notebook's ``get_segregation``.

`Segregation <https://agentpy.readthedocs.io/en/latest/agentpy_segregation.html>`_ in AgentPy:

.. code-block:: python

   # AgentPy 0.1.5 model library, BSD-3-Clause.
   # Copyright (c) 2020-2021 Joël Foramitti.
   # https://agentpy.readthedocs.io/en/latest/agentpy_segregation.html
   # The license is at the bottom of this page.

   import agentpy as ap


   class Person(ap.Agent):
       def setup(self):
           self.grid = self.model.grid
           self.random = self.model.random
           self.group = self.random.choice(range(self.p.n_groups))
           self.share_similar = 0
           self.happy = False

       def update_happiness(self):
           neighbors = self.grid.neighbors(self)
           similar = len([other for other in neighbors if other.group == self.group])
           count = len(neighbors)
           self.share_similar = similar / count if count > 0 else 0
           self.happy = self.share_similar >= self.p.want_similar

       def find_new_home(self):
           spot = self.random.choice(self.model.grid.empty)
           self.grid.move_to(self, spot)


   class SegregationModel(ap.Model):
       def setup(self):
           side = self.p.size
           n = self.n = int(self.p.density * (side ** 2))
           self.grid = ap.Grid(self, (side, side), track_empty=True)
           self.agents = ap.AgentList(self, n, Person)
           self.grid.add_agents(self.agents, random=True, empty=True)
           self.agents.update_happiness()
           self.start = self.get_segregation()

       def update(self):
           self.agents.update_happiness()
           self.unhappy = self.agents.select(self.agents.happy == False)
           if len(self.unhappy) == 0:
               self.stop()

       def step(self):
           self.unhappy.find_new_home()

       def get_segregation(self):
           return round(sum(self.agents.share_similar) / self.n, 2)

       def end(self):
           self.report("segregation", self.get_segregation())


   def main(seed=1):
       model = SegregationModel(
           {
               "want_similar": 0.3,
               "n_groups": 2,
               "density": 0.95,
               "size": 20,
               "steps": 30,
               "seed": seed,
           }
       )
       model.run(display=False)
       return float(model.start), float(model.reporters["segregation"])


   if __name__ == "__main__":
       start, end = main()
       print(f"{start:.2f} {end:.2f}")

.. code-block:: text

   0.50 0.78

The same rules in AMBER:

.. code-block:: python

   import ambr as am


   class Person(am.Agent):
       def update_happiness(self):
           x, y = self.pos
           similar = 0
           occupied = 0
           for dx in (-1, 0, 1):
               for dy in (-1, 0, 1):
                   if dx == 0 and dy == 0:
                       continue
                   other = self.model.cells.get((x + dx, y + dy))
                   if other is None:
                       continue
                   occupied += 1
                   if other.group == self.group:
                       similar += 1
           self.share_similar = similar / occupied if occupied else 0
           self.happy = self.share_similar >= self.p.want_similar

       def find_new_home(self):
           empty = self.model.empty
           spot = empty[int(self.model.rng.integers(0, len(empty)))]
           old = tuple(self.pos)
           self.model.cells.pop(old)
           empty.remove(spot)
           empty.append(old)
           self.pos = spot
           self.model.cells[spot] = self


   class SegregationModel(am.Model):
       def setup(self):
           side = int(self.p.size)
           n = self.n = int(self.p.density * side * side)
           coords = [(x, y) for x in range(side) for y in range(side)]
           pick = self.rng.choice(len(coords), size=n, replace=False)
           self.cells = {}
           self.empty = [pos for pos in coords]
           self.agents = am.AgentList(self, n, Person)
           for agent, index in zip(self.agents, pick):
               pos = coords[int(index)]
               agent.pos = pos
               agent.group = int(self.rng.integers(0, self.p.n_groups))
               self.cells[pos] = agent
               self.empty.remove(pos)
           self.agents.update_happiness()
           self.start = self.segregation()

       def step(self):
           unhappy = [agent for agent in self.agents if not agent.happy]
           for agent in unhappy:
               agent.find_new_home()

       def update(self):
           self.agents.update_happiness()
           if all(agent.happy for agent in self.agents):
               self.stop()

       def segregation(self):
           return round(sum(agent.share_similar for agent in self.agents) / self.n, 2)


   def main(seed=1):
       model = SegregationModel(
           {
               "want_similar": 0.3,
               "n_groups": 2,
               "density": 0.95,
               "size": 20,
               "steps": 30,
               "seed": seed,
           }
       )
       model.run()
       return float(model.start), float(model.segregation())


   if __name__ == "__main__":
       start, end = main()
       print(f"{start:.2f} {end:.2f}")

.. code-block:: text

   0.50 0.74

The grid is a dictionary of cells. A coordinate stored on the agent comes back as a list, so the move converts it with ``tuple`` before using it as a key.
The eight surrounding cells are the neighbors AgentPy's grid uses by default.
Happiness is set at the end of ``setup``. AgentPy's ``update`` also runs before the first step, on the same placement, and sets the same happiness.
Both programs stop when everyone is happy.

Across seeds 1 to 5 the ending mean is 0.73 to 0.78 in AgentPy and 0.74 to 0.82 in AMBER.
On every seed the ending mean is at least the starting mean.

The gallery :ref:`segregation model <example-segregation>` is Schelling's model on a board, with its own move rule.

Forest fire
-----------

A share of the cells hold a tree. The trees whose second coordinate is 0 or 1 start on fire. Each step, a burning tree sets fire to its eight neighbors and then burns out.
That second-coordinate slice is the notebook's ``forest.agents[0:size, 0:2]``.
The number of trees is ``int(density * size * size)``.
The notebook uses density 0.6 on a 50 by 50 grid for 100 steps, and it sets no seed.
The runs here keep the density and use a 25 by 25 grid for 80 steps.
The printed line is the share of trees that have burned out.

`Forest fire <https://agentpy.readthedocs.io/en/latest/agentpy_forest_fire.html>`_ in AgentPy:

.. code-block:: python

   # AgentPy 0.1.5 model library, BSD-3-Clause.
   # Copyright (c) 2020-2021 Joël Foramitti.
   # https://agentpy.readthedocs.io/en/latest/agentpy_forest_fire.html
   # The license is at the bottom of this page.

   import agentpy as ap


   class ForestModel(ap.Model):
       def setup(self):
           n_trees = int(self.p["Tree density"] * (self.p.size ** 2))
           trees = self.agents = ap.AgentList(self, n_trees)
           self.forest = ap.Grid(self, [self.p.size] * 2, track_empty=True)
           self.forest.add_agents(trees, random=True, empty=True)
           self.agents.condition = 0
           burning = self.forest.agents[0 : self.p.size, 0:2]
           burning.condition = 1

       def step(self):
           burning = self.agents.select(self.agents.condition == 1)
           for tree in burning:
               for neighbor in self.forest.neighbors(tree):
                   if neighbor.condition == 0:
                       neighbor.condition = 1
               tree.condition = 2
           if len(burning) == 0:
               self.stop()

       def end(self):
           burned = len(self.agents.select(self.agents.condition == 2))
           self.report("burned", burned / len(self.agents))


   def main(seed=1):
       model = ForestModel(
           {"Tree density": 0.6, "size": 25, "steps": 80, "seed": seed}
       )
       model.run(display=False)
       return float(model.reporters["burned"])


   if __name__ == "__main__":
       print(f"{main():.3f}")

.. code-block:: text

   1.000

The same rules in AMBER:

.. code-block:: python

   import ambr as am


   class Tree(am.Agent):
       pass


   class ForestModel(am.Model):
       def setup(self):
           size = int(self.p.size)
           n_trees = int(self.p.density * size * size)
           coords = [(x, y) for x in range(size) for y in range(size)]
           pick = self.rng.choice(len(coords), size=n_trees, replace=False)
           self.cells = {}
           self.agents = am.AgentList(self, n_trees, Tree)
           for agent, index in zip(self.agents, pick):
               pos = coords[int(index)]
               agent.pos = pos
               agent.condition = 0
               self.cells[pos] = agent
           for agent in self.agents:
               if agent.pos[1] < 2:
                   agent.condition = 1

       def step(self):
           burning = [tree for tree in self.agents if tree.condition == 1]
           if not burning:
               self.stop()
           for tree in burning:
               x, y = tree.pos
               for dx in (-1, 0, 1):
                   for dy in (-1, 0, 1):
                       if dx == 0 and dy == 0:
                           continue
                       neighbor = self.cells.get((x + dx, y + dy))
                       if neighbor is not None and neighbor.condition == 0:
                           neighbor.condition = 1
               tree.condition = 2


   def main(seed=1):
       model = ForestModel({"density": 0.6, "size": 25, "steps": 80, "seed": seed})
       model.run()
       burned = sum(tree.condition == 2 for tree in model.agents) / len(model.agents)
       return float(burned)


   if __name__ == "__main__":
       print(f"{main():.3f}")

.. code-block:: text

   0.981

``AgentList`` needs an agent class when it creates agents, so the trees are a ``Tree`` subclass.
The parameter is named ``density`` so it can be read as ``self.p.density``. The notebook's key is ``Tree density``.
The fire starts on the cells with second coordinate 0 or 1, the cells in the notebook's slice.
Both programs stop when no tree is burning.

At density 0.6 both programs burn 0.981 to 1.000 of the trees.
The fire reaches almost every tree, so the figure sits above the density where the fire dies out.

The gallery :ref:`forest fire <example-forest-fire>` lights the left edge and spreads to the four orthogonal neighbors.

Button network
--------------

The model starts with ``n`` buttons and no threads. Each step tries ``int(n * speed)`` times to tie two random buttons, and every try counts, including a try that repeats an existing thread.
The notebook sweeps 100, 1,000, and 10,000 buttons for 30 steps at speed 0.05.
The runs here use 100 buttons, that speed, and 30 steps.
The printed line is the largest connected component as a share of the buttons, before any thread and after the last step.

`Button network <https://agentpy.readthedocs.io/en/latest/agentpy_button_network.html>`_ in AgentPy:

.. code-block:: python

   # AgentPy 0.1.5 model library, BSD-3-Clause.
   # Copyright (c) 2020-2021 Joël Foramitti.
   # https://agentpy.readthedocs.io/en/latest/agentpy_button_network.html
   # The license is at the bottom of this page.

   import agentpy as ap
   import networkx as nx


   class ButtonModel(ap.Model):
       def setup(self):
           self.buttons = ap.Network(self)
           self.agents = ap.AgentList(self, self.p.n)
           self.buttons.add_agents(self.agents)
           self.agents.node = self.buttons.nodes
           self.threads = 0

       def update(self):
           clusters = nx.connected_components(self.buttons.graph)
           biggest = max(len(group) for group in clusters) / self.p.n
           self.record("max_cluster_size", biggest)

       def step(self):
           for _ in range(int(self.p.n * self.p.speed)):
               self.buttons.graph.add_edge(*self.agents.random(2).node)
               self.threads += 1


   def main(seed=1):
       model = ButtonModel({"n": 100, "speed": 0.05, "steps": 30, "seed": seed})
       results = model.run(display=False)
       series = results.variables.ButtonModel["max_cluster_size"]
       return float(series.iloc[0]), float(series.iloc[-1])


   if __name__ == "__main__":
       start, end = main()
       print(f"{start:.2f} {end:.2f}")

.. code-block:: text

   0.01 0.96

The same rules in AMBER:

.. code-block:: python

   import ambr as am
   import networkx as nx


   class ButtonModel(am.Model):
       def setup(self):
           n = int(self.p.n)
           self.graph = nx.empty_graph(n)
           self.threads = 0
           self.start_giant = 1.0 / n

       def step(self):
           n = int(self.p.n)
           for _ in range(int(n * self.p.speed)):
               a, b = self.rng.choice(n, size=2, replace=False)
               self.graph.add_edge(int(a), int(b))
               self.threads += 1

       def giant(self):
           clusters = nx.connected_components(self.graph)
           return max(len(group) for group in clusters) / int(self.p.n)


   def main(seed=1):
       model = ButtonModel({"n": 100, "speed": 0.05, "steps": 30, "seed": seed})
       model.run()
       return float(model.start_giant), float(model.giant())


   if __name__ == "__main__":
       start, end = main()
       print(f"{start:.2f} {end:.2f}")

.. code-block:: text

   0.01 0.94

AgentPy picks two agents with ``agents.random(2)`` and ties their graph nodes.
AMBER picks two node ids with ``model.rng``.
The starting share is recorded by AgentPy's step-0 ``update``. AMBER stores it at the end of ``setup``, before any thread, which is the same moment. It is one button out of ``n``.

Every run starts at 0.01.
Across seeds 1 to 5 the ending share is 0.91 to 0.96 in AgentPy and 0.92 to 0.97 in AMBER.

The gallery :ref:`button network <example-button-network>` adds one thread per step.

License of the AgentPy programs
-------------------------------

The AgentPy programs on this page are adapted from the model library of AgentPy 0.1.5.
The paper is Foramitti, J. (2021). AgentPy: A package for agent-based modeling in Python. Journal of Open Source Software, 6(62), 3065.
https://doi.org/10.21105/joss.03065

The programs are covered by the following license.

::

   BSD 3-Clause License

   Copyright (c) 2020-2021 Joël Foramitti

   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions are met:

   1. Redistributions of source code must retain the above copyright notice, this
      list of conditions and the following disclaimer.

   2. Redistributions in binary form must reproduce the above copyright notice,
      this list of conditions and the following disclaimer in the documentation
      and/or other materials provided with the distribution.

   3. Neither the name of the copyright holder nor the names of its
      contributors may be used to endorse or promote products derived from
      this software without specific prior written permission.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
   AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
   IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
   DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
   FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
   DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
   SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
   CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
   OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
   OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
