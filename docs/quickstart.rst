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

The main operations
-------------------

.. list-table::
   :header-rows: 1
   :widths: 22 38 40

   * - Task
     - Use
     - Instead of
   * - Choose the device
     - ``model.cpu(mode=...).run()`` / ``model.gpu().run()``
     - ``run(backend=...)``
   * - Select agents
     - ``agents.where(...)`` / ``agents.at[ids]`` / ``agents[mask]``
     - ``agents.select``
   * - Write columns
     - ``view.col = ...`` / ``view.set(...)``
     - ``update_agent_data``, ``batch_update_agents``, ``Population.batch_*``
   * - Add up amounts
     - ``view.scatter_add(...)``
     - writing the same column twice in one step
   * - Compute with arrays
     - ``agents.borrow`` / ``agents.commit``
     - a second copy of the columns in NumPy arrays
   * - Create agents
     - ``add_agents(n, **cols)``
     - ``Agent`` and ``add_agent`` in a loop
   * - Record values
     - ``record_model`` / ``model_reporters``
     - ``model.record``

The older names in the last column still work. They give a
``DeprecationWarning`` that says what to use. To turn these warnings off, set
the environment variable ``AMBER_SUPPRESS_DEPRECATIONS=1``.

A model runs fastest when each step writes a column once, for all its agents,
and not once for each agent.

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
   import numpy as np

   class SpatialWealthModel(am.Model):
       def setup(self):
           self.grid = am.GridEnvironment(self, size=(20, 20))
           n = 200
           # Place agents on distinct cells of the grid.
           cells = [(x, y) for x in range(20) for y in range(20)]
           chosen = self.rng.choice(len(cells), size=n, replace=False)
           xs = np.array([cells[i][0] for i in chosen])
           ys = np.array([cells[i][1] for i in chosen])
           self.add_agents(
               n,
               wealth=self.rng.integers(1, 10, size=n),
               x=xs,
               y=ys,
           )
           for agent_id, x, y in zip(self.agents.ids.to_list(), xs, ys):
               self.grid.add_agent_from_id(agent_id, (int(x), int(y)))

       def step(self):
           # Each donor with wealth > 0 pays $1 to a random occupied neighbor cell.
           donors = self.agents.where(self.agents.wealth > 0)
           paid = []
           recipients = []
           for agent_id, x, y in zip(
               donors.ids.to_list(), donors.x.to_list(), donors.y.to_list()
           ):
               neighbours = [
                   occ
                   for cell in self.grid.get_neighbors((int(x), int(y)), radius=1)
                   if (occ := self.grid.get_agent_at_pos(cell)) is not None
               ]
               if neighbours:
                   paid.append(agent_id)
                   recipients.append(int(self.rng.choice(neighbours)))
           if paid:
               self.agents.at[paid].wealth -= 1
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
  ``device=`` / ``mode=`` to ``run``).
* **Reproducibility** comes from ``self.rng`` and ``self.random``,
  both seeded from ``parameters['seed']``. Use them in ``setup()`` too: a
  generator of your own with the same seed, such as
  ``np.random.default_rng(self.p.seed)``, repeats the numbers that
  ``self.rng`` draws.
