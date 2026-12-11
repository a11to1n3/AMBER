Run results
===========

Containers returned by :meth:`ambr.Model.run`.

.. autoclass:: ambr.results.RunResults
   :members:
   :undoc-members:
   :show-inheritance:

Cookbook
--------

Attribute access (AgentPy-shaped)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

::

   results = model.run()
   results.agents          # same as results['agents']
   results.model           # model-level time series (Polars)
   results.info            # provenance: versions, seed, UUID, lane, …
   print(results.keys_overview())

``results.agents`` holds the agents that are in the model when the run
ends: an agent removed with ``agent.remove()`` is not in it. With
``agent_reporters``, ``results["agent_vars"]`` has a row per agent for each
step at whose end the agent was in the model.

Group / aggregate with Polars
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

::

   import polars as pl

   # last total_wealth per seed after an Experiment
   final = (
       experiment_results["model"]
       .group_by("seed")
       .agg(pl.col("total_wealth").last())
   )

Save / load
~~~~~~~~~~~

::

   results.save("artifacts/run_seed0")
   restored = am.RunResults.load("artifacts/run_seed0")
   assert restored.model.height == results.model.height

Compared to AgentPy ``DataDict``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - AgentPy
     - AMBER
   * - ``results.variables.Model``
     - ``results.model`` (Polars DataFrame)
   * - ``results.variables.Agent``
     - opt-in ``agent_reporters`` → long ``agent_vars``
   * - ``results.info``
     - ``results.info`` provenance dict (versions, seed, UUID, lane, …)
   * - save/load helpers
     - :meth:`~ambr.results.RunResults.save` / ``load``
   * - Sobol / arrange APIs
     - use Polars / external SALib as needed

See also :doc:`../from_agentpy`.
