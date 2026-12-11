Sugarscape
==========

.. meta::
   :description: Sugarscape with constant growback in AMBER ABM: agents that move to the richest cell in sight, harvest, and die when their sugar runs out.

.. image:: images/sugarscape.gif
   :alt: Agents gathering on two hills of sugar, with a chart of the falling number of agents
   :width: 720

400 agents at the start, on a grid of 50 by 50 cells with two hills of sugar.

The model
---------

This is the model of chapter II of Epstein and Axtell's *Growing Artificial
Societies* (1996). Sugar grows on the cells of a square grid that wraps
around at its edges, up to a capacity that is highest on two hills. Every
agent has a ``vision`` of 1 to 6 cells, a ``metabolism`` of 1 to 4 units of
sugar per step, and a stock of ``sugar``. At each step the agents act one
after another, in a random order. An agent

1. looks along the row and the column of its cell, as far as ``vision`` cells
   in each of the four directions, and picks the free cell with the most
   sugar, the nearest one when several have the most; it stays where it is
   when no cell in sight has more sugar than its own;
2. moves there and takes all the sugar of the cell;
3. uses up ``metabolism`` units of its sugar, and dies when none is left.

Then the sugar of every cell grows back by ``growback`` units, up to the
capacity of the cell.

The agents gather on the hills. Those that see far and need little are more
likely to stay alive, so the mean vision of the living rises and their mean
metabolism falls. Most deaths come in the first 25 steps, of agents that find
less sugar within their sight than they need. After that the number of agents
stays nearly the same.

The code
--------

Full code: `examples/sugarscape.py <https://github.com/a11to1n3/AMBER/blob/main/examples/sugarscape.py>`_.

The rule is one method of the agent class. The model keeps three arrays with
a value per cell, ``sugar``, ``capacity`` and ``occupied``, so an agent reads
the cells in its sight by their indices, without a search of the agent table.

.. literalinclude:: ../../examples/sugarscape.py
   :pyobject: Forager

An agent that dies leaves ``self.agents`` with ``agents.pop()``, which leaves
its row in the agent table, and the column ``alive`` tells the rows of the dead
from those of the living. The model's reporters read the living agents:

.. literalinclude:: ../../examples/sugarscape.py
   :pyobject: SugarscapeModel.living

``activate_agents(mode="random")`` calls ``step`` on every agent, in an order
drawn from ``self.rng``. Each agent sees the cells that the agents before it
have left and emptied.

.. literalinclude:: ../../examples/sugarscape.py
   :pyobject: SugarscapeModel.step

.. literalinclude:: ../../examples/sugarscape.py
   :pyobject: SugarscapeModel.grow_back

The landscape is made by a function and is not a copy of the book's. The
model takes it from its method ``landscape``:

.. literalinclude:: ../../examples/sugarscape.py
   :pyobject: sugar_hills

Run it
------

.. code-block:: bash

   python examples/sugarscape.py

The script prints the last rows of the recorded values, and the number of
agents, their mean vision and their mean metabolism after the first and
after the last step. The names and defaults of the parameters are in
``SugarscapeModel.params``.

What to change
--------------

The numbers below are from the run of the picture, which has the seed 1 and
100 steps, with one parameter changed at a time. In that run 217 of the 400
agents are alive after step 100. From the first step to the last, the mean
vision of the living rises from 3.44 to 3.78 and their mean metabolism falls
from 2.46 to 1.70.

**Change how fast the sugar grows back.** With ``"growback": 4`` every cell
is full again at each step, and 238 agents are alive.

**Change how far the agents see.** With ``"max_vision": 1`` 182 agents are
alive, and with ``"max_vision": 10`` 222.

**Change how much they need.** With ``"max_metabolism": 2`` 341 agents are
alive.

**Start with more or fewer agents.** Of 1,000 agents (``"n": 1000``) 428 are
alive, and of 100 agents 62.

**Change the landscape.** A subclass can return any array of capacities from
``landscape``, as ``capacity[y, x]``. This one has a single hill in the
middle, on which 125 agents are alive:

.. code-block:: python

   class OneHill(SugarscapeModel):
       def landscape(self):
           size = self.p.size
           y, x = np.mgrid[0:size, 0:size]
           distance = np.hypot(x - size / 2, y - size / 2)
           return np.maximum(4 - distance // 5, 0).astype(np.int64)
