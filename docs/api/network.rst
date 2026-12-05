Networks
========

:class:`ambr.Network` stores edges between agents as compressed sparse row
(CSR) arrays. Aggregating a column over each agent's neighbours is a pass
over those arrays on the CPU, or a CUDA kernel with one thread per agent
during ``model.gpu().run()``, and returns one value per agent, aligned with
the rows of ``model.agents``.

.. versionadded:: 0.8.0

.. code-block:: python

   import networkx as nx
   import ambr as am

   class Opinions(am.Model):
       def setup(self):
           n = self.p["n"]
           self.add_agents(n, opinion=self.rng.uniform(-1, 1, n))
           graph = nx.watts_strogatz_graph(n, 6, 0.1, seed=self.p["seed"])
           self.network = am.Network.from_networkx(self, graph)

       def step(self):
           mean = self.network.mean("opinion", empty=0.0)
           self.agents.opinion = 0.5 * self.agents.array("opinion") + 0.5 * mean

   model = Opinions({"n": 10_000, "steps": 50, "seed": 1, "show_progress": False})
   model.run()  # model.gpu().run() computes the means on the GPU

Building a network
------------------

* ``am.Network(model, sources, targets, weights=None, directed=False)`` adds
  the edges ``sources[k] -> targets[k]`` in order.
* ``am.Network.from_networkx(model, graph, weight=None)`` takes a networkx
  ``Graph`` or ``DiGraph`` whose nodes are agent ids. With ``weight="weight"``
  (or another attribute name), edges take that attribute, 1.0 where it is
  missing.
* :meth:`~ambr.Network.add_edges` and :meth:`~ambr.Network.remove_edges`
  change the edges during a run. Adding an edge that exists keeps its place
  and takes the new weight, or keeps its weight when none is given, as in
  networkx.
* :meth:`~ambr.Network.to_networkx` returns a networkx graph with every
  agent as a node.

Edges refer to agent ids. Aggregations cover the agents in the population:
edges to agents that are not in it are ignored, and an agent that later takes
an id has that id's edges.

Aggregations
------------

``sum``, ``mean``, ``min``, ``max`` and ``count`` take a column name, or an
array with one value per agent, and return a NumPy array on the CPU or a CuPy
array during a GPU run. For a directed network, ``direction="out"`` (the
default) aggregates over the agents an agent has edges to, and
``direction="in"`` over the agents with edges to it.

Each result is defined by a Python loop over the agent's neighbours in
order: the order in which networkx lists them for a graph built by the same
edge additions.

.. code-block:: python

   total = 0
   for j in neighbours:         # in order
       total += x[j]            # x[j] * weight with weighted=True

``mean`` divides the total by the number of neighbours (or by the sum of the
weights) and gives ``empty`` (NaN by default) to agents without neighbours.
``min`` and ``max`` give what Python's ``min()`` and ``max()`` give over the
neighbours in order, including for NaN and for ``0.0`` and ``-0.0``.

The CPU and the GPU give that loop's result bit for bit. Float sums add one
value at a time without fused multiply-add, so their last digits do not
depend on the device. Integer and Boolean sums are exact; a sum that does not
fit in 64 bits raises :class:`OverflowError`. Integer means divide the exact
total as Python divides integers. ``min`` and ``max`` of an integer or Boolean
column keep its type, so pass an integer ``empty`` when some agent has no
neighbours.

The GPU kernel runs one thread per agent, so a few agents with very many
neighbours take longer than a vendor sparse routine would.

Relation to NetworkEnvironment
------------------------------

:class:`ambr.NetworkEnvironment` keeps a networkx graph and answers
per-agent queries (neighbours, shortest paths, clustering) through it. Use
:class:`ambr.Network` for aggregations over many agents at once.

API
---

.. autoclass:: ambr.Network
   :members:
