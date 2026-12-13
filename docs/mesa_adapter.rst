Mesa adapter
============

.. meta::
   :description: Run an unchanged Mesa 3 model on AMBER with ambr.mesa, including the wealth exchange and Schelling.

``ambr.mesa`` is an experimental Mesa 3 compatibility adapter for trying
existing Mesa models (including the wealth exchange and Schelling) on AMBER
before rewriting them into native vectorized AMBER. It is not a full Mesa
backend: grid operations run in Python on CPU rather than AMBER's columnar or
GPU engine. The model class body stays as written; change the import to
``import ambr.mesa as mesa``.

You can try both the wealth exchange and Schelling in the browser without
installing anything:
`open the Mesa adapter notebook in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/from_mesa.ipynb>`_.

What runs
---------

``Agent`` is an :class:`~ambr.Agent`. A new agent takes the next id from the
agent table. ``unique_id`` is that id. The first agent is 0. Mesa's own
counter starts at 1. This adapter does not keep a second counter.

``Model.random`` is the ``random.Random`` AMBER seeds from an integer
``rng`` or ``seed``. ``agents.do("step")`` calls the agent list. The wealth
exchange on the :doc:`from_mesa` page is batched automatically.
``shuffle_do`` shuffles that same random stream and then calls each agent,
so a shuffled exchange is not batched.

``run_for(n)`` runs ``n`` more steps. It does not read ``running``. A second
call runs ``n`` steps past the current one. Mesa 3.5.4 ``run_for`` does the
same. ``run_model()`` steps the model while ``running`` is true.

``from ambr.mesa.discrete_space import Cell, CellAgent, OrthogonalMooreGrid``
and ``from ambr.mesa.experimental.scenarios import Scenario`` load the same
classes as the attributes on ``ambr.mesa``.

Recorded tables
---------------

``DataCollector`` records model reporters (also exposed on ``model_vars``) and
agent reporters. When pandas imports, both methods return a pandas DataFrame.
Model reporters are columns, with a default index. Agent reporters are
indexed by ``Step`` and ``AgentID``. ``Step`` is ``model.time``. ``AgentID``
is ``unique_id``. On those pandas frames, ``.tolist()``, ``.tail()``,
``.plot()``, and ``.to_csv()`` work as in Mesa.

When pandas is not installed, both methods return a Polars DataFrame where
``Step`` and ``AgentID`` stay columns of the agent frame, and Polars methods
such as ``.to_list()`` apply instead of ``.tolist()``.

Agent-type reporters and tables raise ``NotImplementedError``.

The grid and the viewer
-----------------------

``OrthogonalMooreGrid`` is a 2D grid of 8 neighbors. ``CellAgent`` moves
when ``cell`` is assigned. The new cell accepts the agent before the old
cell removes it. The move writes ``grid_position``. It does not write ``x``
or ``y``, so a model that already uses those names keeps them. The first
placement also attaches a :class:`~ambr.GridEnvironment` so
:func:`ambr.animate` can read the grid size. The Mesa grid object stays the
one the model stored.

``select_random_empty_cell`` tries 50 uniform cells with the grid's
``random.Random``, then takes one flat index of the empty mask.

``am.animate(model, steps=4)`` records the setup frame and one frame per
step. For an 8 by 6 Schelling grid the recording's grid is ``[8, 6]``.

An unchanged Mesa 3 Schelling run (18 × 18 grid, 15 steps) recorded with
``am.animate``:

.. raw:: html

   <iframe src="viewer/schelling.html" title="Schelling player"
           style="width:100%;height:602px;border:0" loading="lazy"></iframe>

What does not run
-----------------

The installed Schelling file imports ``mesa.discrete_space`` and
``mesa.experimental.scenarios``. Point those imports at ``ambr.mesa``.
Von Neumann grids, hex grids, and property layers other than the empty mask
are outside this module.

The wealth tutorial on :doc:`from_mesa` uses ``do``, not ``shuffle_do``.
With ``n=100``, ``rng=42`` and 50 steps, both frameworks end on the same
wealth and the same richest-agent series. With ``rng=42``, a 12 by 12 grid,
and 4 steps, Schelling ends on the same homes and the same happy-agent series.

Measured run times
------------------

Each time is the median of five runs, after one warmup of each side. A run
builds the model and calls ``run_for``. The runs alternated which side went
first. Python 3.13.14, Mesa 3.5.4, Apple M2 Pro, 10 cores. The one-minute
load average was 2.74 at the start and 2.43 at the end.

The models are the wealth exchange and Schelling from the adapter tests,
including their reporters. ``ambr.mesa`` was faster on the wealth model and
slower on Schelling.

.. list-table:: Seconds for construction and ``run_for``
   :header-rows: 1
   :widths: 42 18 18 22

   * - Run
     - Mesa 3.5.4
     - ``ambr.mesa``
     - Ratio
   * - Wealth, 10,000 agents, 50 steps
     - 0.269
     - 0.241
     - 0.893
   * - Wealth, 100,000 agents, 50 steps
     - 3.03
     - 2.41
     - 0.796
   * - Schelling, 30 by 30, 20 steps
     - 0.0264
     - 0.0576
     - 2.18
   * - Schelling, 100 by 100, 20 steps
     - 0.383
     - 0.659
     - 1.72

Mesa's ranges were 0.267 to 0.326, 3.01 to 3.05, 0.0256 to 0.0267, and
0.368 to 0.389 seconds. The ``ambr.mesa`` ranges were 0.239 to 0.264, 2.40
to 2.44, 0.0572 to 0.0583, and 0.645 to 0.719 seconds, in the same order.
One Mesa sample of the 10,000-agent wealth run was 0.326 seconds. The other
four samples of that run were 0.267 to 0.274 seconds.

On one run of 100,000 agents and 50 steps, outside those five, the
one-minute load average was 2.49. ``run_for`` took 2.62 seconds in
``ambr.mesa``. The exchange took 1.24 seconds as 50 batches.
``DataCollector.collect`` took 1.38 seconds. On the Mesa run, ``do`` took
1.90 seconds and ``collect`` took 1.73 seconds.
``get_agent_vars_dataframe`` then took 0.084 seconds in ``ambr.mesa`` and
1.50 seconds in Mesa, for 5,000,000 rows.

A 10-step run of that model, also outside those five, spent 0.310 seconds
in ``collect`` and 0.028 seconds in ``get_agent_vars_dataframe`` for
1,000,000 rows. The Mesa run spent 0.334 seconds in ``collect`` and 0.277
seconds building that frame.

Without a collector, five alternating runs of the exchange at 100,000 agents
took 1.34 seconds in ``ambr.mesa``, from 1.32 to 1.37, and 1.53 seconds in
Mesa, from 1.46 to 1.58. At 10,000 agents the same exchange took 0.138
seconds, from 0.136 to 0.140, against Mesa's 0.136, from 0.133 to 0.140.
The medians differ by 0.0020 seconds, which is smaller than Mesa's range.

Schelling's happiness check reads neighbours in Python. On one 100 by 100
run of 20 steps, outside those five, the one-minute load average was 5.61.
``assign_state`` took 0.441 seconds of the 0.664 seconds in ``run_for``.
The move took 0.111 seconds. ``collect`` took 0.085 seconds. Mesa's check
took 0.211 seconds, its move 0.066 seconds, and its ``collect`` 0.087
seconds.
