Roadmap to 1.0
==============

Status: **0.8.0** is the current release. This page lists what each release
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
5. **One story** — package docs are the software source of truth
   (:doc:`paper_and_package`).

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
0.9.0       Broader exact batching; API freeze candidate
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

0.9.0 — broader exact batching and API freeze candidate
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Batch own-field rules with ``if``/``elif``/``else`` branches and calls to
  pure helper methods, lowered to masked column operations on CPU and GPU.
  Batched results stay identical to the Python loop. Operations whose results
  differ between CPU, GPU and Python in the last digits, such as ``math.exp``,
  batch only when the user opts in.
* A collection of reference models (Schelling, Sugarscape, Epstein civil
  violence, spatial SEIR and a limit order book among them) that also serves
  as the batching coverage suite. Each model states what
  ``contract="check"`` reported for it; most will not earn the
  order-independence certificate, whose rule class is narrow.
* A thin adapter for Mesa 3 ``Agent``, ``Model`` and ``AgentSet.do`` /
  ``shuffle_do``, with a migration guide.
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
* Interactive browser visualisation of large populations, in a separate
  package.

Remove in 1.0 (inventory)
-------------------------

See :doc:`deprecations` and :mod:`ambr.deprecation_inventory`
(``DEPRECATIONS_TO_REMOVE_IN_1_0``). Tests enforce that every
``warn_deprecated(...)`` call site is listed.

Soft legacy **kept** unless a later 0.9 decision says otherwise:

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
* [ ] :doc:`paper_and_package` reviewed
* [ ] CHANGELOG ``v1.0.0`` with migration notes

Contributors: prefer canonical APIs only in new code and examples.
