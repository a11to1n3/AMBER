Benchmarks & Performance
========================

AMBER stores the population in a columnar Polars DataFrame and automatically
batches supported ordinary agent methods. The explicit vectorized lane
(``step_vectorized`` / legacy ``step``) runs on GPU via ``model.gpu().run()``
(:doc:`api/gpu`) with device-resident columns when **NVIDIA + CuPy** are
available (not Apple Metal/MPS). Published AMBER (GPU) rows may use an
explicit ``approve_fast_path(evidence)`` label before placement; the label is
**caller provenance**, not a runtime certificate. Batched calibration is
separate (:doc:`api/gpu_ensemble`).

The full suite lives under ``benchmarks/`` (see ``benchmarks/README.md``).
Default CI has no CUDA; re-check GPU claim samples on a GPU host with
``python scripts/run_gpu_claims.py``. Large multi-framework runs use
``python benchmarks/run_all_frameworks.py``.

Mesa-style agent code
---------------------

``benchmarks/run_mesa_style.py`` times models written the way Mesa models are
written: an agent class with a ``step()`` method, activated once per step in
creation order (``self.agents.step()`` in AMBER, ``self.agents.do("step")`` in
Mesa 3). Both frameworks run the same agent code. The own-field rule
(``if self.wealth > 0.5: self.wealth = self.wealth * 0.99``, ``else:
self.wealth = self.wealth + 0.1``) runs as column operations in AMBER. The
random-partner exchange gives one unit of wealth to an agent drawn with
``model.random.choice`` from a list of the same agents in the same order.
``run()`` applies that exchange as one sequential pass per step, with the
same draws as the Python loop. ``run(auto_batch=False)`` stays one Python
call per agent.

The figure below is a measurement of AMBER 0.9.0 at commit ``9242652``,
before that pass. From 10,000 agents up, AMBER ran the own-field rule 2.9–4.5
times faster than Mesa 3.5.4: 0.19 s instead of 0.76 s at 100,000 agents. The
exchange ran about three times slower than in Mesa: 4.8 s instead of 1.7 s at
100,000 agents. In the Python loop, each write of an agent field and each
read of ``model.random`` cost more in AMBER than a plain attribute access
does in Mesa. Both frameworks seeded ``model.random`` as ``random.Random(42)``,
and all lanes ended in the same final state in every case. See
``benchmarks/README.md`` for the table and the commands.

.. figure:: ../benchmarks/results/mesa_style.svg
   :alt: Log-log end-to-end time of AMBER and Mesa for an own-field rule and a random-partner exchange.

   Medians and min–max whiskers from five timed runs after two warm-ups at
   seed 42. All runs cover 50 steps from construction through the read of
   every agent's final wealth, on an Apple M2 Pro with AMBER 0.9.0 at commit
   ``9242652``. In panel (b) the two AMBER lines coincide: at that commit the
   exchange ran in the Python loop with or without automatic batching.

Schelling examples
------------------

``benchmarks/run_schelling_examples.py`` times a step of the Schelling
example that ships with Mesa 3 and of AMBER's two Schelling examples,
``examples/schelling_vectorized.py`` and ``examples/segregation_model.py``.
The three models differ in detail, so the runner compares what a step costs
and not the states. :doc:`from_mesa` has the table, and
``benchmarks/README.md`` the protocol and the command.

AMBER 0.8.0 and 0.9.0
---------------------

On the four matched-rule workloads, AMBER 0.9.0 at commit ``9242652`` runs the
loop CPU mode 2.17 to 3.36 times faster than AMBER 0.8.0 in every case that
completed from 1,000 to 1 million agents: 68.2 s instead of 226.0 s for wealth
transfer at 1 million agents. Vectorized CPU mode runs at 0.95 to 1.09 times
the speed of 0.8.0 and GPU mode at 0.99 to 1.04 times. Both versions end in
the same final state in every case that completed. The runs used a workstation
with an Intel Core i9-11900KF and an RTX 3090. See ``benchmarks/README.md`` for
the table, the machine and the protocol.

Matched-rule framework scaling
--------------------------------

The Round 75 campaign compared three AMBER ``0.5.2+fix.11`` execution modes
with AgentPy, Agents.jl, FLAME GPU 2, Melodie, Mesa, mesa-frames, and SimPy.
The four workloads span 1,000 to 10 million agents on a Threadripper PRO
7965WX and RTX 5090. See ``benchmarks/README.md`` for timing samples and
protocol details.

.. figure:: ../benchmarks/results/framework_scaling_fix11.svg
   :alt: Log-log end-to-end scaling across four workloads for AMBER and seven peers.

   Medians and min–max whiskers from five timed runs after two warm-ups at
   seed 42. All runs cover 50 steps from construction through final host
   export. Lines end at the last completed population before a budget stop.

AMBER 0.6.0 automatic batching
------------------------------

The release benchmark used the same integer aging and keyed random-walk
declarations on scalar CPU, default CPU, and an RTX 5090. The four cases
covered 1,000 and 10,000 agents over 20 steps. Final agent tables matched
in all 84 runs, including warm-ups.

.. figure:: ../benchmarks/results/automatic_batching_0_6_0.svg
   :alt: End-to-end time by workload, population and execution mode.

   Medians and min–max whiskers from six timed runs per case and mode at
   one seed. End-to-end time includes the final host export.

Historical explicit GPU comparison at 10M
------------------------------------------

**Source of truth** (committed JSON, all 10 samples retained — no outlier
trim): ``benchmarks/results/benchmark_results_snapshot_correct_10run_10m.json``
and ``benchmarks/results/summary_table_snapshot_correct_10run_10m.md``.

**Protocol:** NVIDIA RTX 5090; 10M agents; 50 steps; 10 runs; one untimed
warm-up; timed scope = construct + setup + steps + assemble. Implementation
comparison under that protocol — not byte-identical dynamics across frameworks.

================  =============  =============  ==============================
Model             AMBER (GPU)    FLAME GPU 2    Speedup (FLAME / AMBER)
================  =============  =============  ==============================
Wealth            94 ms          194 ms         ~2.05×
Random walk       80 ms          161 ms         ~2.00×
SIR (cell-list)   2.08 s         3.68 s         ~1.77×
Schelling         295 ms         18.7 s         ~63× (setup-inclusive; exploratory)
================  =============  =============  ==============================

- **Wealth / walk / SIR** are the comparable headline class (~1.8–2.1×).
- **Schelling** includes heavy Python-side setup in the FLAME harness; do not
  treat ~63× as a pure step-kernel speedup.
- Multi-framework scale-out charts (Mesa, mesa-frames, Agents.jl, …) under
  ``benchmarks/results/summary_table.md`` are **exploratory** (trimmed means,
  older stack in places). Missing cells (OOM / budget) are not zeros.
- **Reproduce:**
  ``python benchmarks/run_all_frameworks.py --agents 10000000 --steps 50 --runs 10 --frameworks "AMBER (GPU)" "FLAME GPU 2"``
- Production-scale SIR infection draws in the benchmark GPU kernels use a
  **pair-keyed SplitMix64 counter tape** (``global_seed``, step, unordered
  agent pair). The pure-Python reference is locked in
  ``tests/test_sir_counter_tape.py``. This is a benchmark/internal path, not a
  change to the public ``Model.step_vectorized`` API.

The exploratory multi-framework scaling plot is archived in
``benchmarks/README.md`` alongside its own timing protocol.

Calibration throughput
----------------------

For derivative-free calibration, the GPU *ensemble* axis batches ``B``
simulations of ``N`` agents into one device pass
(:func:`ambr.gpu_ensemble.smac_batch_calibrate`). Reported speedups in older
notes (e.g. “hundreds of times vs the slowest peer”) are **task- and
stack-specific** exploratory results — not part of the snapshot_correct 10M
headline table above. Prefer re-running the ensemble benchmarks on your host
before citing absolute throughput.
