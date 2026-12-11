Virus on a network
==================

.. meta::
   :description: A virus on a network in AMBER ABM: susceptible, infected and resistant nodes on an am.NetworkEnvironment, with a step on all links at once.

.. image:: images/virus_on_network.gif
   :alt: Nodes of a network changing from susceptible to infected to resistant, with a chart of the three counts
   :width: 720

200 nodes with 4 links each on average; 3 nodes are infected at the start.

The model
---------

The model follows "Virus on a Network" of NetLogo's library. The nodes of a
random network are computers, and a link joins two computers that exchange
data. Every node is susceptible, infected or resistant. At each step

1. every infected node passes the virus to each of its susceptible neighbours
   with the probability ``spread_chance``;
2. every infected node runs a virus check with the probability
   ``check_frequency``; a check removes the virus with the probability
   ``recovery_chance``, and a node that got rid of the virus becomes
   resistant with the probability ``gain_resistance`` and is susceptible
   again otherwise.

A node infected at a step starts to infect others and to run checks at the
next step. A resistant node stays resistant.

NetLogo's model links nodes that are near each other, and its nodes run the
check on a timer. Its default parameters are different.

The virus spreads from the first infected nodes through the network. As more
nodes become resistant it finds fewer nodes to pass to, and it dies out
before it has reached every node.

:doc:`index` also has a virus model in which people move in a square and
infect those near them (``examples/virus_spread_simulation.py``). Here the
nodes stay where they are, and the links say who can infect whom.

The code
--------

Full code: `examples/virus_on_network.py <https://github.com/a11to1n3/AMBER/blob/main/examples/virus_on_network.py>`_.

The network is an :class:`~ambr.NetworkEnvironment` around a networkx graph.
The agent table has one row per node, with the columns ``node_id`` and
``state``, and the agent with the id ``i`` sits on node ``i``.

.. literalinclude:: ../../examples/virus_on_network.py
   :pyobject: VirusOnNetworkModel.setup

``self.network.graph`` is the networkx graph, and
``self.network.get_neighbors(i)`` returns the neighbours of the agent ``i``.
That call finds the agent's node with a search of the agent table, so the
model does not ask for the neighbours of each node at each step. It reads the
links once, as the arrays ``source`` and ``target`` with one entry per link
and direction, and a step works on all links and all nodes at once:

.. literalinclude:: ../../examples/virus_on_network.py
   :pyobject: VirusOnNetworkModel.step

The network comes from a method of the model, which a subclass can replace:

.. literalinclude:: ../../examples/virus_on_network.py
   :pyobject: VirusOnNetworkModel.make_graph

Run it
------

.. code-block:: bash

   python examples/virus_on_network.py

The script prints the three counts of the last steps, and the largest number
of infected nodes with its step. The names and defaults of the parameters
are in ``VirusOnNetworkModel.params``.

What to change
--------------

The numbers below are from runs of 100 steps with the seeds 0 to 4. With the
default parameters at most 91 to 110 of the 200 nodes are infected at the
same step, and at step 100 no more than one node is infected and 136 to 145
are resistant.

**Take the resistance away.** With ``"gain_resistance": 0.0`` no node becomes
resistant and the virus stays: 139 to 150 nodes are infected at step 100.

**Make the virus pass less often.** With ``"spread_chance": 0.03`` few nodes
catch it. With the seeds 0 to 99 at most 7 nodes are infected at the same
step in 80 runs, and at most 26 in the others.

**Change the number of links.** With ``"avg_degree": 1.0`` the network is in
small pieces and at most 6 nodes are infected at the same step; with
``"avg_degree": 8.0`` at most 144 to 157 are.

**Change the network.** This subclass puts the nodes on a ring, each linked
to its four nearest nodes, with a few links across the ring. The virus then
spreads more slowly: at most 58 to 82 nodes are infected at the same step,
and that step is between 40 and 65, where it is between 16 and 25 on the
random network.

.. code-block:: python

   class SmallWorld(VirusOnNetworkModel):
       def make_graph(self):
           seed = int(self.rng.integers(2**31))
           return nx.watts_strogatz_graph(self.p.n, 4, 0.05, seed=seed)
