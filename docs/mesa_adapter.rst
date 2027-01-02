Speeding up a Mesa model
========================

.. meta::
   :description: Run one step of a Mesa model on AMBER columns with ambr.mesa.columns, keep the rest of the model, and watch a Mesa model in the browser player.

AMBER can run one step of a Mesa model on whole columns while the rest of the
model stays as it is. This helps a model that spends its time on a rule that
every agent applies to the same state of the world, such as counting
neighbours. Mesa's Game of Life with 10,000 cells then takes 0.77 ms per step
instead of 11 ms.

.. code-block:: bash

   pip install 'ambr[mesa]'

This installs Mesa 3.2 or later, which needs Python 3.11 or later. To write a
whole model in AMBER, see :doc:`from_mesa`.

One step in columns
-------------------

Conway's Game of Life is one of the examples that ship with Mesa. In each
step every cell counts its living neighbours, and then all cells change
together. ``ColumnLife`` is the same Mesa model with another ``step()``:

.. code-block:: python

   import numpy as np
   from ambr.mesa import columns
   from mesa.examples.basic.conways_game_of_life.model import ConwaysGameOfLife

   AROUND = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]

   class ColumnLife(ConwaysGameOfLife):
       def step(self):
           with columns(self.agents, "state") as a:
               alive = a.numpy("state").reshape(self.grid.dimensions)
               near = sum(np.roll(alive, shift, axis=(0, 1)) for shift in AROUND)
               a.state = ((near == 3) | (alive & (near == 2))).astype(int).ravel()

   for model_class in (ConwaysGameOfLife, ColumnLife):
       model = model_class(width=100, height=100, rng=1)
       for _ in range(20):
           model.step()
       print(model_class.__name__, sum(cell.state for cell in model.agents), "cells alive")

.. code-block:: text

   ConwaysGameOfLife 1521 cells alive
   ColumnLife 1521 cells alive

``columns(self.agents, "state")`` reads ``state`` from every agent into a
column. Inside the block, ``a`` is an :class:`~ambr.AgentList`: ``a.state`` is
the whole column and ``a.numpy("state")`` the same values as a NumPy array.
When the block ends, each changed value is assigned to its agent. The grid,
the data collector and the dashboard see ordinary Mesa agents.

* An attribute named in quotes is read, and its changes are written back.
* A function gives a column that is only read, such as the place of an agent:
  ``x=lambda agent: agent.cell.coordinate[0]``.
* A column that the block adds, such as ``a.happy = share >= 0.5``, becomes an
  attribute of the agents.
* Row ``i`` is the ``i``-th agent of the collection, and ``a.ids`` are the row
  numbers. The collection can be a part of the agents, such as
  ``self.agents_by_type[Sheep]``.
* A column holds numbers, Booleans or strings.
* Agents are moved, added and removed outside the block.
* If the block raises an exception, no agent is changed.

When the results stay the same
------------------------------

A block applies a rule to all agents at once. The results equal those of
Mesa's loop if no agent in the loop sees a change made by another agent in the
same loop. The Game of Life is such a model, and so is the check in
Schelling's model of whether a household is content.

In other loops an agent sees what earlier agents did, as in the wealth
exchange on :doc:`from_mesa`, where a coin can be passed on several times in
one step. In columns all agents give at the same time, and the model is a
different one.

How much time it saves
----------------------

Reading the attributes and assigning the changes takes time for every agent.
A block saves time when the rule itself costs more than that. The table
compares two of Mesa's examples with the same models after one step was moved
into columns. In the Game of Life the block replaces the whole step. In
Schelling's model it replaces the check of the neighbours, and the households
still move one after another.

.. list-table:: Milliseconds per step over the 20 steps of a run (median of five runs)
   :header-rows: 1
   :widths: 28 18 18 24
   :class: wrap-cells

   * - Model
     - Agents
     - Mesa
     - Mesa with ``columns``
   * - Game of Life
     - 100
     - 0.11
     - 0.27
   * - Game of Life
     - 900
     - 0.92
     - 0.34
   * - Game of Life
     - 10,000
     - 11
     - 0.77
   * - Game of Life
     - 90,000
     - 110
     - 5.2
   * - Schelling
     - 78
     - 0.11
     - 0.48
   * - Schelling
     - 717
     - 1.1
     - 1.1
   * - Schelling
     - 7,974
     - 14
     - 8.1
   * - Schelling
     - 72,012
     - 200
     - 98

With 10,000 cells or more the Game of Life runs 14 to 20 times faster, and
with about 8,000 households or more Schelling's model runs 1.7 to 2.1 times
faster. With about 100 agents Mesa alone is faster. In every run both versions
of a model ended in the same state.

The times are from an Apple M2 Pro with Python 3.13 and Mesa 3.5.4.
`examples/mesa_with_columns.py <https://github.com/a11to1n3/AMBER/blob/main/examples/mesa_with_columns.py>`_
has both models, and ``benchmarks/run_mesa_columns.py`` times them.

Watching a Mesa model
---------------------

:func:`ambr.animate` runs a Mesa model and records it for the browser player
described on :doc:`viewer`. The model needs no changes:

.. literalinclude:: viewer_schelling.py
   :language: python
   :start-at: from mesa.examples

.. raw:: html

   <iframe src="viewer/schelling.html" title="Schelling player"
           style="width:100%;height:602px;border:0" loading="lazy"></iframe>

The player takes the places of the agents from Mesa's cell grids, networks and
continuous spaces, the background from a ``PropertyLayer`` on the grid, and
the lines of the chart from the model's ``DataCollector``. The recording ends
early when the model sets ``running`` to false, as this one does once every
household is content.

A Mesa 3 model with a property layer needs no extra drawing argument:

.. code-block:: python

   import mesa
   from mesa.discrete_space import CellAgent, OrthogonalMooreGrid

   import ambr as am

   class Grower(CellAgent):
       def step(self):
           self.cell.sugar += 1

   class Field(mesa.Model):
       def __init__(self):
           super().__init__(rng=1)
           self.grid = OrthogonalMooreGrid((4, 3), torus=False, random=self.random)
           self.grid.create_property_layer("sugar", default_value=0.0)
           for cell in list(self.grid.all_cells)[:3]:
               Grower(self).cell = cell

       def step(self):
           self.agents.do("step")

   recording = am.animate(Field(), steps=2, cells_cmap="cividis")
   print(recording.document["cells"]["width"], recording.document["cells"]["height"])

.. code-block:: text

   4 3

``animate`` draws the first two-dimensional layer on that grid other than
Mesa's occupancy layer ``empty``. A layer on another grid is left undrawn,
including an alias of that layer stored on the model. When every agent with
a cell sits on one grid, that grid is the one drawn, even if another grid
was assigned first. That recording keeps the same grid if the last of those
agents is removed. If agents sit on more than one grid, or the agents have
no cells, the first grid is used, as for Mesa placement in general. When
``cells_palette`` and ``cells_cmap`` are omitted, a numeric background uses
the gray color map and a string or boolean background uses gray category
colors. Pass ``cells=`` to draw another array.

Importing Mesa through AMBER
----------------------------

``ambr.mesa`` is Mesa itself with ``columns`` added: ``ambr.mesa.Model`` is
``mesa.Model``, and ``ambr.mesa.discrete_space`` is ``mesa.discrete_space``. A
model gives the same results in the same time with ``import mesa`` and with
``import ambr.mesa as mesa``, so its imports need no change.

Such a model is run as in Mesa, with ``model.step()``, and its values are read
from its ``DataCollector``. The methods ``run()``, ``record_model()`` and
``gpu()`` belong to models written with ``am.Model``.

API
---

.. autofunction:: ambr.mesa.columns
