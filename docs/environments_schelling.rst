Environments & Schelling
========================

AMBER ships three environment types:

* :class:`~ambr.GridEnvironment` — discrete lattice (Schelling, CA, grids)
* :class:`~ambr.SpaceEnvironment` — continuous 2D space
* :class:`~ambr.NetworkEnvironment` — graph / network topologies

This page builds Schelling's model of segregation on a grid in two ways, and
then lists the occupancy helpers of :class:`~ambr.GridEnvironment`.

The model
---------

Households of two groups live on a square grid, at most one per cell. A
household is happy when at least ``want_similar`` of its neighbours, the
households in the up to eight cells around it, are of its own group. A
household with no neighbours is happy. At every step the unhappy households
move to empty cells picked at random.

Both versions keep one row per household in the agent table, with the
integer columns ``x`` and ``y`` for its cell, ``group``, and ``happy``.
:doc:`examples/index` shows a run of the model.

As column operations
--------------------

Full code: ``examples/schelling_vectorized.py``.

The share of neighbours of the same group is worked out for all households
at once. ``board`` has one layer per group and a 1 in every cell where a
household of that group lives; adding up the eight shifted copies of
``board`` gives, for every cell, the number of neighbours of each group.

.. literalinclude:: ../examples/schelling_vectorized.py
   :pyobject: share_similar

A step reads the columns as NumPy arrays, moves unhappy households to
different empty cells, works out who is happy at the new positions, and
writes the three changed columns back. No line of it runs once per
household.

.. literalinclude:: ../examples/schelling_vectorized.py
   :pyobject: SchellingModel.step

The households move at the same time, so a cell that one of them leaves is
free only from the next step on. When there are fewer empty cells than
unhappy households, a random choice of the households moves and the others
stay for that step.

With a method per household
---------------------------

Full code: ``examples/segregation_model.py``.

Here every household is an object, created with
``add_agents(agent_class=Household, ...)``, and its two rules are ordinary
methods. The model keeps ``board``, an array with the group of the household
in every cell and a rim of empty cells, and ``empty``, the list of empty
cells. A household finds its neighbours by reading the block of 3 by 3 cells
around its own cell.

.. literalinclude:: ../examples/segregation_model.py
   :pyobject: Household

The step calls ``move`` for the unhappy households in a random order and then
``look_around`` for all of them:

.. literalinclude:: ../examples/segregation_model.py
   :pyobject: SegregationModel.step

The unhappy households move one after another, so a household can take the
cell that another one has just left. On the same layout both versions give
every household the same share of neighbours of its group.

Which one to use
----------------

The first version does a fixed number of array operations per step, whatever
the number of households. The second one runs Python code for every
household at every step, and is the one to start from when a rule is easier
to write for one agent than for all of them. :doc:`going_faster` describes
the ways to move a rule from the second form to the first.

Grid occupancy helpers
----------------------

:class:`~ambr.GridEnvironment` stores one position per agent in the column
``grid_position`` of the agent table (an object column of tuples) and offers
these helpers:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Helper
     - Role
   * - ``add_agent_from_id(id, pos)`` / ``add_agent(agent, pos)``
     - Place or move an agent onto a cell
   * - ``remove_agent_from_pos(pos)``
     - Clear a cell; returns the agent id that left
   * - ``get_agent_at_pos(pos)``
     - Occupant id or ``None``
   * - ``get_random_empty_cell()``
     - Uniform empty cell (uses ``model.rng`` when present)
   * - ``get_empty_cells_in_radius(pos, radius)``
     - Empty Moore neighbourhood
   * - ``get_neighbors(pos, radius=1)``
     - Moore ring of cells (alias of distance-based neighbours)
   * - ``empty_positions()``
     - All unoccupied cells

The grid keeps an index of its cells: the agent on each cell, the cell of
each agent, and the empty cells. The time of ``get_agent_at_pos``, of a
placement and of a removal does not depend on the number of agents.
``get_random_empty_cell``, and the record of the empty cells at a placement
or removal, take a number of steps that grows with the logarithm of the
number of cells; ``get_empty_cells_in_radius`` reads the cells within the
radius, and ``empty_positions`` lists every empty cell of the grid.

A placement, a move or a removal is queued like an agent attribute write.
``agent.grid_position``, the other helpers, ``model.agents_df`` and
``model.population.data`` give the new position at once: the
``grid_position`` column takes the queued positions when the agent table is
next read, or changed through the model or its population.

Other code can change the positions too: ``agents.set(grid_position=...)``,
``agent.grid_position = ...``, ``model.agents_df = ...``, and agents added to
or removed from the model. The next helper call then reads the ``id`` and
``grid_position`` columns once and answers from them; agents added with
``add_agents`` or ``add_agent`` cost a read of the new rows only. A frame
returned by ``model.agents_df`` can be edited in place, so the first helper
call after each read of ``model.agents_df`` compares the two columns with
the index once and then gives the model a copy of the frame; later edits of
the returned frame do not change the model. A loop that reads
``model.agents_df`` between helper calls therefore reads the two columns
once per pass, and a loop that calls only the helpers does not read them.

In a run with a contract mode other than ``'off'``, on a GPU run, on a
subclass of ``GridEnvironment`` that replaces ``positions``,
``empty_positions``, ``get_agent_at_pos`` or ``df``, and when the ``id``
column holds values that repeat or are not integers or ``grid_position``
holds values that are not tuples or lists, each helper call reads the two
columns of the agent table.

A helper still runs as one Python call per agent. A rule that runs for every
agent at every step is fastest with integer position columns, as in the
first version above.

Related examples
----------------

* ``examples/schelling_vectorized.py`` — Schelling's model as column operations
* ``examples/segregation_model.py`` — the same model with a method per household
* ``examples/forest_fire_simulation.py`` — another grid model with ``x`` and ``y`` columns
* ``examples/smac_calibration_advanced.py`` — multi-objective SMAC calibration
  of a Schelling model that uses the occupancy helpers

Tests: ``tests/test_example_models.py`` and ``tests/test_grid_schelling_helpers.py``.
``tests/test_grid_occupancy_index.py`` gives a grid with the index and a grid
that reads the agent table the same random calls and compares their answers.
