Roadmap to 1.0
==============

Status: **0.10.0** is the current release. This page lists what each release
up to ``1.0.0`` should contain and what is out of scope. Nothing listed under
“Remove in 1.0” is deleted until the ``1.0.0`` tag.

Goals for 1.0
-------------

1. **Honest claims** — README and docs fences and the GPU claim verification
   script stay green, and every performance claim names the build, hardware
   and protocol it was measured with.
2. **Exact by default** — for every rule AMBER batches, a batched CPU or GPU
   run gives the same agent table as the Python loop
   (``run(auto_batch=False)``). Anything that trades exactness for speed is
   opt-in and documented as such.
3. **Stable public surface** — :doc:`public_api` + :doc:`versioning`.
4. **Legacy purge** — remove every entry in
   :mod:`ambr.deprecation_inventory`.
5. **Paper and package.** :doc:`benchmarks` says the arXiv table measured
   an earlier release at a smaller population.

Version train
-------------

==========  ================================================================
Version     Intent
==========  ================================================================
0.4.x       Honesty, activation, viz, RunResults I/O (**done**)
0.5.x       Integrity, RunResults, release gates (**done**)
0.6.0       Automatic batching, keyed draws, CPU sweep certificates (**done**)
0.6.1       CuPy column writes; replay that leaves the run unchanged (**done**)
0.7.0       Keyed counter-based generator for the timed GPU paths (**done**)
0.7.1       Correctness fixes and batching diagnostics (**done**)
0.8.0       Agent memory and networks that stay in columns (**done**;
            conda-forge package pending)
0.9.0       Agents that leave, a faster Python loop, branched batching and a
            browser player (**done**)
0.9.1       A sequential gift to one random partner (**done**)
0.9.2       Experimental Mesa 3 adapter, AgentPy demos, and pickling/sweep fixes
            (**done**)
0.10.0      Runs that end early, more random draws on the GPU, faster large
            models and ten case studies (**done**)
0.11.0      Batched helper calls; reference models; API freeze candidate
1.0.0       Delete deprecated aliases; SemVer post-1.0 rules apply
==========  ================================================================

0.7.1 — correctness and diagnostics (done)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Writing ``None`` through a view (``agents.where(...).col = None``) stores
  nulls. In 0.7.0 it stores values such as 0, NaN or ``True`` instead.
* Column assignment gives the same column on CPU and GPU. In 0.7.0,
  assigning 300 to a UInt8 column stores 44 on GPU and 300 as Int64 on CPU,
  and assigning 2.5 to an Int64 column stores 2 on GPU and 2.5 as Float64 on
  CPU.
* ``results.info["auto_batch"]`` names, for each agent method that ran in the
  Python loop, the reason and the source line. It reports counts only in
  0.7.0.
* ``ambr.compare_modes()`` compares the agent table after every step between
  the Python loop and a batched or GPU run of the same model.
* Swapped-order replay recognises more values it can compare or restore, so
  models that hold a ``np.dtype``, a ``slice``, a ufunc, a Polars data type,
  a ``functools.partial`` or a dataclass inside a plain object keep their
  replay witnesses, and enum members' attributes are restored. In 0.7.0 these
  values make the replay skip the swap. Polars expressions still make it skip
  the swap: comparing two expressions would require serialising them, which
  pickles any Python function they hold.

0.8.0 — agent memory and networks that stay in columns (done)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* :class:`ambr.Memory` keeps each agent's last ``window`` values in one
  ``Array(dtype, window)`` column, with vectorized pushes and rolling
  statistics that give the result of the Python loop bit for bit on CPU and
  GPU. It replaces ``deque`` attributes, which are stored as Python objects,
  always run in the Python loop and make the replay skip the swap.
* :class:`ambr.Network` stores edges between agents as compressed sparse row
  arrays. ``sum``, ``mean``, ``min``, ``max`` and ``count`` over each
  agent's neighbours run as one pass over those arrays on the CPU or as a
  CUDA kernel on the GPU, in networkx neighbour order, so they give the
  result of the Python loop bit for bit. Networks convert to and from
  networkx.
* Batched agent methods keep the agent ids and the per-agent checks between
  calls, and on the CPU a sweep that updates every agent writes whole
  columns. The changelog gives the timings.
* Package metadata names the project “AMBER ABM” to set it apart from the
  AMBER molecular dynamics suite. A conda-forge recipe is in
  ``packaging/conda-forge/recipe.yaml``; the conda-forge package is still to
  be submitted.

0.9.0 — agents that leave, a faster Python loop and a browser player (done)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``agent.remove()`` takes an agent's row out of the agent table,
  ``agents.of_type(AgentClass)`` selects the agents of one class, and
  ``add_agents`` returns the agents it made.
* Own-field rules with ``if``/``elif``/``else`` branches, local variables,
  comparisons and arithmetic batch as column operations on CPU and GPU and
  give the agent table of the Python loop.
* The Python loop keeps the columns a sweep reads and writes,
  ``GridEnvironment`` keeps an index of its cells, and ``add_agent`` appends
  its rows together. Models that run in parallel threads give the results
  they give alone. The changelog gives the timings.
* ``Experiment(..., iterations=k)`` runs ``k`` different replicates of a
  seeded combination, and a default ``seed`` that a model class declares
  seeds its runs.
* A method call on a whole agent list, such as ``agents.step()``, calls the
  agents the list holds when it starts.
* ``ambr.animate`` records a run and plays it in a browser.
* Reference models with pages and tests: Game of Life, wolf-sheep,
  Sugarscape and a virus on a network, next to the Schelling examples, and
  :doc:`from_mesa`, a guide for Mesa users.

0.9.1 — a sequential gift pass (done)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* An agent method that gives a positive integer constant from one of its own
  Int64 fields to one agent runs as one sequential pass when automatic
  batching is on. The pass makes the same draws and leaves the same values
  as the Python loop.

0.9.2 — experimental Mesa 3 adapter and AgentPy demos (done)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``ambr.mesa`` adds an experimental Mesa 3 compatibility adapter for trying
  existing Mesa 3 model classes on AMBER (``import ambr.mesa as mesa``),
  with :doc:`mesa_adapter`.
* ``docs/from_agentpy.rst`` presents six side-by-side AgentPy 0.1.5 and AMBER
  demos across seeds 1 to 5 and drops the earlier paper-versus-package audit
  page.
* ``NPRandomCompat`` (``src/ambr/base.py``) supports ``pickle`` and
  ``copy.deepcopy``, ``Population._next_id()`` caches maximum ids per frame,
  and Python-loop sweeps flush named pending-only columns on entry.

0.10.0 — runs that end early, more GPU draws and ten case studies (done)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``self.stop()`` ends a run after the current step.
* In a GPU run, ``self.rng`` has more of the draws of NumPy's generator,
  among them ``normal``, ``shuffle`` and ``choice`` with weights or without
  replacement, and ``self.agents.array`` returns a device array for every
  numeric column and for Boolean columns without nulls.
* GPU runs give the results of CPU runs when a step adds agents or replaces
  the agent table, when a batched method sets a Boolean attribute, and for
  ``scatter_max``. The changelog names the errors of earlier releases.
* Adding agents and reading or writing whole columns take less time in models
  with millions of agents. The changelog gives a timing.
* Ten case studies (:doc:`science/index`) use AMBER models to answer research
  questions, with a script, a notebook and a record of the full run each.

0.11.0 — batched helper calls, reference models, API freeze candidate
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Batch own-field rules that call pure helper methods, lowered to masked
  column operations on CPU and GPU. Batched results stay identical to the
  Python loop. Operations whose results differ between CPU, GPU and Python
  in the last digits, such as ``math.exp``, batch only when the user opts in.
* Extend the reference models (Epstein civil violence, spatial SEIR and a
  limit order book among them) into the batching coverage suite. Each model
  states what ``contract="check"`` reported for it; most will not earn the
  order-independence certificate, whose rule class is narrow.
* API freeze: the deprecation inventory and migration guide below.

After 1.0 (research, not scheduled)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Conflict-free wave execution for models whose agents act one at a time,
  such as bilateral trade: partition conflicting activations into waves that
  touch disjoint rows, and check each wave with the activation monitor.
  Partners would be chosen from the state at the start of a wave, so this is
  a different activation scheme from sequential activation and would be a
  separately named mode.
* GPU back ends other than NVIDIA CUDA, through the Python array API.
* Live browser dashboards that change a model while it runs, in a separate
  package. ``ambr.animate`` plays runs it has recorded.

Remove in 1.0 (inventory)
-------------------------

See :doc:`deprecations` and :mod:`ambr.deprecation_inventory`
(``DEPRECATIONS_TO_REMOVE_IN_1_0``). Tests enforce that every
``warn_deprecated(...)`` call site is listed.

Soft legacy **kept** unless a later decision says otherwise:

* ``self.rng`` / ``self.random`` (canonical)
* ``self.nprandom`` (compat shim — prefer ``rng``)

Out of scope for 1.0
--------------------

Explicit **non-goals** (will not block 1.0):

* Full Mesa Solara / browser dashboard product
* GPU back ends other than NVIDIA CUDA (Apple Metal / MPS, AMD ROCm)
* Distributed multi-node runtime
* Bit-identical CPU ↔ GPU trajectories for all models
* Contract proving activation-schedule confluence
* Running conflicting activations in parallel (see “After 1.0”)
* Mesa-complete space API (hex multi-grid property layers) unless demanded

Checklist before tagging 1.0.0
------------------------------

* [ ] ``tests/test_deprecation_inventory.py`` green
* [ ] No remaining ``warn_deprecated`` call sites (inventory empty after purge)
* [ ] Doc fences + README smokes green
* [ ] ``scripts/run_gpu_claims.py`` green on CUDA hardware
* [ ] Batched and GPU runs of the reference models match the Python loop at
  every step (``compare_modes``)
* [ ] CHANGELOG ``v1.0.0`` with migration notes

Contributors: prefer canonical APIs only in new code and examples.
