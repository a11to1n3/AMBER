Quick Start Guide
=================

.. meta::
   :description: Build a first agent-based model in Python with AMBER ABM: a small wealth model, its results, and a version that runs 100,000 agents with column operations.

This guide builds one small model, runs it, and then makes it run faster.
You can also `run it on Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/quickstart.ipynb>`_
without installing anything.

Coming from Mesa? See :doc:`from_mesa`. Coming from AgentPy? See
:doc:`from_agentpy`.

Your first model
----------------

Every agent starts with 10 coins. At each step, every agent that has a coin
gives one to a random agent.

.. code-block:: python

   import ambr as am
   import numpy as np

   class WealthAgent(am.Agent):
       def setup(self):
           self.wealth = 10

       def step(self):
           # Give one coin to a random agent.
           if self.wealth > 0:
               recipient = self.model.agents.random_agent()
               recipient.wealth += 1
               self.wealth -= 1

   class WealthModel(am.Model):
       def setup(self):
           self.add_agents(self.p.n, agent_class=WealthAgent)

       def step(self):
           self.agents.step()

       def update(self):
           wealth = np.sort(self.agents.wealth.to_numpy())
           richest = wealth[-(len(wealth) // 10):]
           self.record_model("richest_share", richest.sum() / wealth.sum())

   results = WealthModel({"n": 1_000, "steps": 200, "seed": 42}).run()
   share = results.model["richest_share"]
   print(f"The richest 10% own {share[0]:.0%} of the coins after step 1, {share[-1]:.0%} after step {len(share)}")

.. code-block:: text

   The richest 10% own 12% of the coins after step 1, 28% after step 200

Everyone starts equal and every recipient is picked at random, yet inequality
grows.

* ``WealthAgent`` describes one agent: ``setup()`` runs when the agent is
  created, and ``step()`` is its rule.
* ``WealthModel`` describes the model: ``setup()`` creates the agents, and
  ``step()`` runs once per step. ``self.agents.step()`` calls every agent's
  ``step()``.
* ``agents.random_agent()`` returns a random agent, which can be the agent
  that gives the coin.
* ``update()`` runs after each step. ``record_model`` stores a value for that
  step. A model that has nothing left to do can end its run with
  ``self.stop()``.
* The dictionary holds the parameters. ``steps`` and ``seed`` set how long the
  model runs and make it repeatable; ``n`` is our own, read as ``self.p.n``.
* ``results.model`` has one row per step, and ``results.agents`` one row per
  agent, as it is at the end of the run. Both are Polars DataFrames; with
  ``ambr[pandas]`` installed, ``results.model.to_pandas()`` gives a pandas
  DataFrame.

To plot the result, install ``ambr[viz]`` and add::

   import matplotlib.pyplot as plt

   am.plot_timeseries(results, ["richest_share"])
   plt.show()

The same model with column operations
-------------------------------------

The first version runs ``step()`` for one agent at a time, which takes a
while with many agents. ``step_vectorized()`` moves all the coins at once:

.. code-block:: python

   class ColumnWealthModel(WealthModel):
       def step_vectorized(self):
           donors = self.agents.where(self.agents.wealth > 0)
           donors.wealth -= 1
           recipients = self.rng.choice(self.agents.ids.to_numpy(), size=len(donors))
           self.agents.at[recipients].scatter_add(wealth=1)

   results = ColumnWealthModel({"n": 100_000, "steps": 200, "seed": 42}).run()

``run()`` uses ``step_vectorized()`` when a model has one. On an Apple M2 Pro
this run takes about a second, and the same run of ``WealthModel`` about half
a minute.

The two versions differ in one way. In ``step()`` the agents act one after
another, so a coin received early in a step can be given away later in that
step. In ``step_vectorized()`` they all give at the same time.

AMBER stores the agents in a Polars DataFrame, and column operations select
the rows to change:

* ``self.agents``: all agents
* ``self.agents.where(condition)``: the agents that match a condition
* ``self.agents.at[ids]``: the agents with these ids

Reading ``view.col`` gives a column, and ``view.col = value`` writes one.
``scatter_add`` adds up repeated ids, so an agent picked twice gets two coins.

A rule that only changes the agent's own fields needs no second version:
AMBER batches it automatically. See :doc:`going_faster`.

Choosing how a model runs
-------------------------

::

   results = model.run()                  # CPU: step_vectorized() if defined, else step()
   results = model.cpu(mode="oop").run()  # CPU: step_oop() if defined, else step()
   results = model.gpu().run()            # NVIDIA GPU: step_vectorized() if defined, else step()

GPU runs need an **NVIDIA GPU and CuPy** (not Apple Metal/MPS), and
``am.GPU_AVAILABLE`` is ``True`` when both are found. Numba speeds up column
writes on a CPU, including Macs::

   pip install 'ambr[perf]'

To see what this machine can use::

   am.print_status()
   print(am.recommend(100_000))

Canonical verbs (learn these)
-----------------------------

Prefer this small surface; everything else is a legacy alias or an internal
helper scheduled for removal in 1.0.

.. list-table::
   :header-rows: 1
   :widths: 22 38 40

   * - Role
     - Canonical
     - Avoid / deprecated
   * - Device / mode
     - ``model.cpu(mode=...).run()`` / ``model.gpu().run()``
     - ``run(backend=...)`` (use ``device=`` or fluent placement)
   * - Select
     - ``agents`` / ``.where`` / ``.at``
     - ``agents.select`` (use ``where`` / ``at`` / ``[mask]``)
   * - Write
     - ``view.col = …`` / ``view.set(…)``
     - ``update_agent_data``, ``batch_update_agents``, ``Population.batch_*``
   * - Accumulate
     - ``view.scatter_add(…)``
     - double-assigning the same cell/column in one step
   * - Array kernels
     - ``agents.borrow`` / ``agents.commit``
     - maintaining a parallel NumPy buffer by hand
   * - Create
     - ``add_agents(n, **cols)``
     - per-agent ``Agent`` + ``add_agent`` loops (unless you need OOP)
   * - Metrics
     - ``record_model`` / ``model_reporters``
     - ``model.record`` (alias of ``record_model``)

**Efficiency note.** Batch performance comes from using these verbs (one
columnar write per step), not from extra public ``batch_*`` methods. Subset
``set`` / ``scatter_add`` / tensor ``commit`` are the hot paths that stay
optimized; aliases only forward to the same seams.

Understanding the results
-------------------------

The model returns a dictionary with three keys:

* ``agents`` — a Polars DataFrame of agent state at the end of the run
* ``model`` — a Polars DataFrame of the model-level metrics you reported
* ``info`` — a Python dict of run provenance (``steps``, ``run_time``,
  ``run_uuid``, ``model_class``, ``parameters``, ``seed``,
  ``execution_lane``, library versions, …). Not a DataFrame.

.. code-block:: python

   print("Agent data shape:", results['agents'].shape)
   print("Agent columns:", results['agents'].columns)
   print("Simulation info:", results['info'])

Filtering and conditional updates
---------------------------------

``where`` accepts either an attribute-predicate (``self.agents.wealth > 0``)
or a raw Polars expression (``pl.col('wealth') > 0``). Both lower to the
same filter:

.. code-block:: python

   import polars as pl

   # Attribute-predicate form — the most common
   wealthy = self.agents.where(self.agents.wealth > 100)

   # Polars expression form — useful when chaining multiple conditions
   rich_adults = self.agents.where((pl.col('wealth') > 100) & (pl.col('age') >= 18))

   # Mark the wealthy with a tag column — created on first assignment
   wealthy.tag = 'rich'

Adding spatial structure
------------------------

Let's enhance the model with a 20×20 grid:

.. code-block:: python

   import ambr as am

   class SpatialWealthModel(am.Model):
       def setup(self):
           self.grid = am.GridEnvironment(self, size=(20, 20))

           n = 200
           # Place agents randomly on the grid (sampled with replacement)
           xs = self.rng.integers(0, 20, size=n)
           ys = self.rng.integers(0, 20, size=n)
           self.add_agents(
               n,
               wealth=self.rng.integers(1, 10, size=n),
               x=xs,
               y=ys,
           )

       def step(self):
           # Same "donor gives $1" idiom as before.
           donors = self.agents.where(self.agents.wealth > 0)
           donors.wealth -= 1
           ids = self.agents.ids.to_numpy()
           recipients = self.rng.choice(ids, size=len(donors))
           self.agents.at[recipients].scatter_add(wealth=1)

   spatial_model = SpatialWealthModel({'steps': 50, 'seed': 42, 'show_progress': False})
   spatial_results = spatial_model.run()

Model-level analytics
---------------------

Aggregate metrics go through ``self.record_model`` (often inside ``update()``)
or a class-level ``model_reporters`` dict. Values written inside ``step()`` /
``step_vectorized()`` are **retained**; on duplicate keys the later stage
wins: ``step()`` → declarative ``model_reporters`` → ``update()``.

.. code-block:: python

   import ambr as am
   import numpy as np

   class AnalyticalWealthModel(am.Model):
       def setup(self):
           self.add_agents(100, wealth=self.rng.integers(1, 10, size=100))

       def step(self):
           donors = self.agents.where(self.agents.wealth > 0)
           donors.wealth -= 1
           ids = self.agents.ids.to_numpy()
           recipients = self.rng.choice(ids, size=len(donors))
           self.agents.at[recipients].scatter_add(wealth=1)

       def update(self):
           # Post-step aggregates (update wins over reporters / step on the
           # same key). Prefer model_reporters for simple declarative metrics.
           wealth = self.agents.wealth
           self.record_model('mean_wealth', float(wealth.mean()))
           self.record_model('wealth_std', float(wealth.std() or 0.0))
           self.record_model('gini', self._gini(wealth.to_numpy()))

       @staticmethod
       def _gini(values):
           if values.size == 0 or values.sum() == 0:
               return 0.0
           sorted_vals = np.sort(values)
           n = len(sorted_vals)
           cum = np.cumsum(sorted_vals)
           return (n + 1 - 2 * cum.sum() / cum[-1]) / n

   results = AnalyticalWealthModel(
       {'steps': 50, 'seed': 42, 'show_progress': False}
   ).run()
   print(results.model.tail(3).to_dicts())

When per-agent loops are OK
---------------------------

The view API isn't mandatory — you can still write OOP-style agents for
behaviours that genuinely don't vectorize (graph traversal, bespoke
scheduling). Assigning ``agent.col = value`` writes through the same batched
flush path, so you won't pay a per-call DataFrame clone:

.. code-block:: python

   import ambr as am

   class Walker(am.Agent):
       def step(self):
           # Per-agent behaviour — appropriate when the logic depends on
           # this specific agent's neighbourhood in a way that can't be
           # expressed as a single Polars expression.
           neighbours = self.get_neighbors()
           self.neighbour_count = neighbours.height

In general: reach for ``self.agents.where(...).col = ...`` first. Fall
back to per-agent style only when the logic is inherently sequential or
needs side effects on external state.

Next Steps
----------

* :doc:`tutorial` — the longer-form walkthrough
* :doc:`going_faster` — Numba, ``cpu()`` / ``gpu()``, array kernels, ensemble
* :doc:`api/sequences` — the full view API reference
* ``examples/`` — worked models you can copy from

Key concepts
------------

* **Views are always DataFrame-backed** on CPU. ``self.agents.wealth`` is a
  Polars Series read from ``self.agents_df``; under ``model.gpu().run()``
  numeric columns are device-resident for the step body.
* **Bulk create with** ``add_agents``. Avoid ``Agent(self, i); add_agent(agent)``
  loops unless you actually need a Python class per agent.
* **Use** ``scatter_add`` **for resource flow.** ``view.col = ...`` handles
  deterministic updates; use ``scatter_add`` when ids may repeat and you
  want the deltas to sum.
* **Place with** ``cpu()`` / ``gpu()`` **before** ``run()`` (or pass
  ``device=`` / ``mode=`` to ``run``). Prefer fluent placement over legacy
  ``backend=``.
* **Reproducibility** comes from ``self.rng`` and ``self.random``,
  both seeded from ``parameters['seed']``. Use them in ``setup()`` too: a
  generator of your own with the same seed, such as
  ``np.random.default_rng(self.p.seed)``, repeats the numbers that
  ``self.rng`` draws.
