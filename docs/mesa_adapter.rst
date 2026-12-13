Mesa adapter
============

.. meta::
   :description: Run an unchanged Mesa 3 model on AMBER with ambr.mesa, including the wealth exchange and Schelling.

``ambr.mesa`` runs a Mesa 3 model class on AMBER. The class body stays as
written. The import is ``import ambr.mesa as mesa``.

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
same. The call that stops when ``running`` is false is ``run_model``.

``from ambr.mesa.discrete_space import Cell, CellAgent, OrthogonalMooreGrid``
and ``from ambr.mesa.experimental.scenarios import Scenario`` load the same
classes as the attributes on ``ambr.mesa``.

Recorded tables
---------------

``DataCollector`` records model reporters and agent reporters. When pandas
imports, both methods return a pandas DataFrame. Model reporters are
columns, with a default index. Agent reporters are indexed by ``Step`` and
``AgentID``. ``Step`` is ``model.time``. ``AgentID`` is ``unique_id``.
``.tolist()``, ``.tail()``, ``.plot()``, and ``.to_csv()`` work on those
frames.

When pandas is not installed, both methods return a polars DataFrame.
``Step`` and ``AgentID`` stay columns of the agent frame.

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
first. Python 3.13, Mesa 3.5.4, Apple M2 Pro. The load average at the start
was 2.5 on 10 cores.

The models are the wealth exchange and Schelling from the adapter tests,
including their reporters. ``ambr.mesa`` was slower in each case.

.. list-table:: Seconds for construction and ``run_for``
   :header-rows: 1
   :widths: 42 18 18 22

   * - Run
     - Mesa 3.5.4
     - ``ambr.mesa``
     - ``ambr.mesa`` / Mesa
   * - Wealth, 10,000 agents, 50 steps
     - 0.269
     - 0.833
     - 3.09
   * - Wealth, 100,000 agents, 50 steps
     - 2.82
     - 8.32
     - 2.95
   * - Schelling, 30 by 30, 20 steps
     - 0.0284
     - 0.190
     - 6.71
   * - Schelling, 100 by 100, 20 steps
     - 0.343
     - 2.17
     - 6.34

Mesa's ranges were 0.268 to 0.272, 2.77 to 2.83, 0.0277 to 0.0296, and
0.339 to 0.382 seconds. The ``ambr.mesa`` ranges were 0.822 to 0.835, 8.24
to 8.38, 0.186 to 0.198, and 2.11 to 2.21 seconds, in the same order.

The reporter accounts for most of the wealth time. On one run of 100,000
agents, outside those five, ``DataCollector.collect`` took 6.7 seconds of
the 7.7 seconds in ``run_for``. The exchange ran as 50 batches and took 0.9
seconds. On a Mesa run of the same model, ``do`` took 1.3 seconds and
``collect`` took 1.4 seconds.

Without a collector, five alternating runs of the exchange at 100,000 agents
took 1.44 seconds in ``ambr.mesa`` (1.44 to 1.47) and 1.46 seconds in Mesa
(1.44 to 1.48). The gap between the medians is smaller than Mesa's range.
At 10,000 agents the same exchange took 0.145 seconds (0.144 to 0.147)
against Mesa's 0.132 (0.130 to 0.133). That gap is larger than either range.

Schelling's happiness check reads neighbours and stays in the Python loop.
On one 100 by 100 run, outside those five, that check took 1.7 seconds of
2.1. The move took 0.16 seconds. Mesa's check took 0.18 seconds on its run.
