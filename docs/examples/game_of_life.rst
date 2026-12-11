Game of Life
============

.. meta::
   :description: Conway's Game of Life in AMBER ABM: one agent per cell, and a step that counts the neighbours of all cells at once with NumPy.

.. image:: images/game_of_life.gif
   :alt: Live cells on a grid thinning out from a random start into small patterns, some of which move
   :width: 408

A grid of 64 by 64 cells that wraps around at its edges; at the start 30% of
the cells are alive.

The model
---------

Conway's Game of Life is a cellular automaton. Every cell of a grid is alive
or dead, and at each step a cell counts the live cells among the eight cells
around it:

- a live cell with two or three live neighbours stays alive;
- a dead cell with exactly three live neighbours becomes alive;
- every other cell is dead at the next step.

All cells change at the same time. A random grid thins out into patterns that
stay as they are, such as a block of four cells, patterns that repeat, such
as the blinker of three cells in a row, and gliders, which travel across the
grid.

The code
--------

Full code: `examples/game_of_life.py <https://github.com/a11to1n3/AMBER/blob/main/examples/game_of_life.py>`_.

The agent table has one row per cell, with the columns ``x``, ``y`` and
``alive``. The rows are in the order of the cells of the grid, row by row, so
the column ``alive`` reshaped to ``height`` by ``width`` is the grid.

.. literalinclude:: ../../examples/game_of_life.py
   :pyobject: LifeModel.setup

The neighbours of all cells are counted at once. The grid gets one more ring
of cells around it, and the eight shifted copies of the ringed grid add up
to the number of live neighbours of every cell.

.. literalinclude:: ../../examples/game_of_life.py
   :pyobject: live_neighbours

The rule is one line of array operations, and a step writes its result back
as the new column. No line of the step runs once per cell.

.. literalinclude:: ../../examples/game_of_life.py
   :pyobject: next_generation

.. literalinclude:: ../../examples/game_of_life.py
   :pyobject: LifeModel.step

Run it
------

.. code-block:: bash

   python examples/game_of_life.py

The script prints the number of live cells after the last steps. ``main()``
at its end creates the model from a dictionary of parameters; the names and
defaults are in ``LifeModel.params``.

What to change
--------------

**Start from a pattern.** ``cells`` lists the cells that are alive at the
start. These five are a glider, which is the same shape one cell further
along both axes after every four steps:

.. code-block:: python

   LifeModel({
       "width": 9, "height": 7, "steps": 40,
       "cells": [(1, 0), (2, 1), (0, 2), (1, 2), (2, 2)],
   })

**Close the edges.** With ``"torus": False`` the cells beyond an edge count
as dead. The glider above then runs into the edge and ends as a block of
four cells.

**Change the density.** On the default grid, 205 to 539 cells are alive
after 100 steps when 30% are alive at the start (seeds 0 to 99). With
``"density": 0.9`` no cell is alive after 98 of the 100 runs, and with
``"density": 0.05`` at most 136 are alive.

**Change the rule.** In the variant called HighLife a dead cell with six live
neighbours becomes alive as well. Replace the last line of
``next_generation``:

.. code-block:: python

   return (near == 3) | (~alive & (near == 6)) | (alive & (near == 2))
