Experiment
==========

.. automodule:: ambr.experiment
   :members:
   :undoc-members:
   :show-inheritance:

Tools for sequential parameter sweeps. **Parallelism is not automatic** —
see :class:`~ambr.performance.ParallelRunner` (CPU processes) and
:class:`~ambr.gpu_ensemble.GPUEnsembleRunner` (GPU batches).

Experiment class
----------------

.. autoclass:: ambr.Experiment
   :members:
   :undoc-members:

Canonical usage::

   import ambr as am
   from ambr import Experiment, Sample, IntRange

   class MyModel(am.Model):
       model_reporters = {"n": lambda m: len(m.agents)}
       def setup(self):
           self.add_agents(int(self.p.get("n_agents", 50)), wealth=1)
       def step_vectorized(self):
           pass

   sample = Sample(
       {
           "n_agents": IntRange(20, 60),  # start inclusive, end exclusive
           "steps": 10,
           "seed": [0, 1, 2],
           "show_progress": False,
       },
       n=6,  # number of combinations to draw
   )
   experiment = Experiment(
       model_type=MyModel,
       sample=sample,
       iterations=1,
   )
   results = experiment.run()
   # results is a dict:
   #   info       — Python dict (provenance / metadata), not a Polars frame
   #   parameters — Polars frame of sampled combinations
   #   agents     — Polars frame (concatenated end-of-run agent tables)
   #   model      — Polars frame (model-level time series across runs)
   print(results["info"])
   print(results["model"].head().to_dicts())

Legacy kwargs ``model_class=`` / ``parameters=`` still work with a
``DeprecationWarning`` (removed in **1.0**).

Repeated runs
~~~~~~~~~~~~~

``iterations=k`` runs every parameter combination ``k`` times. When the
combination holds a ``seed``, the ``k`` runs differ from each other and the
experiment returns the same frames every time it runs:

* iteration 0 runs with the given seed, so it equals a single run of the
  model with that seed;
* iteration ``i >= 1`` runs with ``iteration_seeds(seed, k)[i]``, a seed
  derived from the given seed and ``i``. The model reads it as
  ``self.p.seed``.

.. code-block:: python

   import ambr as am
   import polars as pl

   class Giver(am.Agent):
       def setup(self):
           self.wealth = 1

       def step(self):
           if self.wealth > 0:
               other = self.model.agents.random_agent()
               other.wealth += 1
               self.wealth -= 1

   class WealthModel(am.Model):
       model_reporters = {"richest": lambda m: m.agents.wealth.max()}

       def setup(self):
           self.add_agents(self.p.n, agent_class=Giver)

       def step(self):
           self.agents.step()

   params = {"n": 40, "seed": 7, "steps": 15}
   results = am.Experiment(WealthModel, am.Sample(params, n=1), iterations=3).run()

   # One row per combination; run_seeds lists the seed of each iteration.
   print(results["parameters"].to_dicts())
   # [{'n': 40, 'seed': 7, 'steps': 15, 'run_seeds': [7, 3618983171, 3831650445]}]

   # Every row of the model and agents frames names its run.
   last = results["model"].filter(pl.col("t") == 15)
   print(last.select("iteration", "run_seed", "richest").to_dicts())

   # A single run with a run_seed repeats that iteration.
   again = WealthModel({**params, "seed": 3831650445}).run()
   third = results["model"].filter(pl.col("iteration") == 2)
   assert again["model"]["richest"].to_list() == third["richest"].to_list()

.. list-table::
   :header-rows: 1
   :widths: 18 22 60

   * - Column
     - Frames
     - Content
   * - ``seed``
     - ``parameters``, ``model``, ``agents``
     - The given seed of the combination.
   * - ``iteration``
     - ``model``, ``agents``
     - Number of the run within its combination, from 0.
   * - ``run_seed``
     - ``model``, ``agents``
     - The seed the run used.
   * - ``run_seeds``
     - ``parameters``
     - The seeds of the combination's runs, in iteration order.

A combination without a ``seed`` (or with ``seed=None``) runs every
iteration from fresh entropy: the runs differ, and no run can be repeated.
Its ``run_seed`` and ``run_seeds`` are null, and the columns are absent when
no combination holds a seed. With ``iterations=1`` the run uses the given
seed and the frames have no ``iteration``, ``run_seed`` or ``run_seeds``
column.

:func:`~ambr.grid_search`, :func:`~ambr.random_search` and
:func:`~ambr.bayesian_optimization` average their ``iterations`` over the
same seeds. :class:`~ambr.performance.ParallelRunner` runs the parameter
dicts it is given and derives no seeds;
``runner.run_with_seeds(params, am.iteration_seeds(seed, k))`` runs the
replicates of an experiment in processes.

.. autofunction:: ambr.iteration_seeds

Sample class
------------

.. autoclass:: ambr.Sample
   :members:
   :undoc-members:

``Sample(parameters, n)`` requires **both** the parameter map and ``n``
(number of combinations). Combinations are available as
``sample.combinations`` (list of dicts).

**Sampling is not a full Cartesian product and not independent random
draws.** For each index ``i`` in ``0..n-1``:

* **Fixed scalars** are copied into every combination.
* **Lists** are **cycled by index** (``value_list[i % len]``). Multiple list
  parameters stay **aligned by index** — they are not crossed.
* **IntRange** values are **deterministically spread** across
  ``[start, end)`` (middle value when ``n == 1``).

For a true factorial grid use :func:`~ambr.grid_search` / your own product;
for independent random samples use :func:`~ambr.random_search`.

IntRange class
--------------

.. autoclass:: ambr.IntRange
   :members:
   :undoc-members:

Python ``range`` semantics: ``start`` inclusive, ``end`` exclusive
(``IntRange(1, 10)`` → values ``1..9``).
