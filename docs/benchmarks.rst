Benchmarks & Performance
========================

AMBER stores the population in a columnar Polars DataFrame and automatically
batches supported ordinary agent methods. The explicit vectorized lane
(``step_vectorized`` or ``step``) runs on GPU via ``model.gpu().run()``
(:doc:`api/gpu`) with device-resident columns when **NVIDIA + CuPy** are
available (not Apple Metal/MPS). Batched calibration is separate
(:doc:`api/gpu_ensemble`).

The full suite lives under ``benchmarks/`` (see ``benchmarks/README.md``).
The default tests do not run on a GPU. On a machine with NVIDIA and CuPy,
run ``python scripts/run_gpu_claims.py``. Large multi-framework runs use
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

The figure below is a measurement of AMBER 0.9.2 at commit ``9e5f99e``. From
10,000 agents up, AMBER ran the own-field rule 2.9–4.4 times faster than
Mesa 3.5.4: 0.19 s instead of 0.71 s at 100,000 agents. It ran the exchange
1.1–1.7 times faster than Mesa from 10,000 agents up: 1.1 s instead of 1.4 s
at 100,000 agents. With 1,000 agents Mesa was faster on both workloads. With
``auto_batch=False`` each agent is one Python call, and AMBER was slower than
Mesa on both workloads at every size: each write of an agent field and each
read of ``model.random`` costs more in AMBER than a plain attribute access
does in Mesa. Both frameworks seeded ``model.random`` as ``random.Random(42)``,
and all lanes ended in the same final state in every case. See
``benchmarks/README.md`` for the table and the commands.

.. figure:: ../benchmarks/results/mesa_style.svg
   :alt: Log-log end-to-end time of AMBER and Mesa for an own-field rule and a random-partner exchange.

   Medians and min–max whiskers from five timed runs after two warm-ups at
   seed 42. All runs cover 50 steps from construction through the read of
   every agent's final wealth, on an Apple M2 Pro with AMBER 0.9.2 at commit
   ``9e5f99e``.

Schelling examples
------------------

``benchmarks/run_schelling_examples.py`` times a step of the Schelling
example that ships with Mesa 3 and of AMBER's two Schelling examples,
``examples/schelling_vectorized.py`` and ``examples/segregation_model.py``.
The three models differ in detail, so the runner compares what a step costs
and not the states. :doc:`from_mesa` has the table, and
``benchmarks/README.md`` the protocol and the command.

Mesa models with one step in columns
------------------------------------

``benchmarks/run_mesa_columns.py`` times two examples that ship with Mesa, the
Game of Life and Schelling's model, next to the same Mesa models with one step
in an ``ambr.mesa.columns`` block. Both versions of a model must end in the
same state. :doc:`mesa_adapter` has the table, and ``benchmarks/README.md``
the protocol and the command.

Column and GPU modes next to Mesa
---------------------------------

On the four matched-rule workloads, AMBER 0.9.2 was timed in its column mode
(``cpu(mode="vectorized")``) and on the GPU (each benchmark model's own CuPy
step loop), next to Mesa 3.5.4 from 1,000 to 1 million agents. At 100,000
agents the column mode ran 6.8 to 85 times faster than Mesa and the GPU 110
to 761 times faster. At 1 million agents, on the three workloads that Mesa
finished within the 600-second guard, the column mode ran 18 to 76 times
faster and the GPU 920 to 2,338 times faster. The guard stopped Mesa's SIR
after 4 of its 50 steps. With 1,000 agents Mesa was faster than the column
mode on SIR (0.20 s instead of 0.39 s) and than the GPU on Schelling (0.083 s
instead of 0.090 s). Before timing, Mesa's port passed the 1,007 shared-draw
cases of the framework comparison and AMBER's three modes the 1,007
mode-agreement cases. The runs used a workstation with an Intel Core
i9-11900KF and an RTX 3090; Mesa ran on Python 3.12, which Mesa 3.5 needs, and
AMBER on Python 3.11. See ``benchmarks/README.md`` for the table and the
protocol.

Matched-rule framework scaling
--------------------------------

AMBER 0.9.2 from PyPI was timed in three execution modes, next to AgentPy,
Agents.jl, FLAME GPU 2, Melodie, Mesa, mesa-frames, and SimPy. The four
workloads span 1,000 to 10 million agents on an AMD EPYC 7K62 and an RTX
5090. Agents.jl was the fastest with 1,000 and 10,000 agents; from 100,000
agents AMBER on the GPU was the fastest on all four workloads. See
``benchmarks/README.md`` for the samples and the protocol. It also keeps the
records of earlier releases.

.. figure:: ../benchmarks/results/framework_scaling_0_9_2.svg
   :alt: Log-log end-to-end scaling across four workloads for AMBER and seven peers.

   Medians and min–max whiskers from five timed runs after two warm-ups at
   seed 42. All runs cover 50 steps from construction through final host
   export. Lines end at the last completed population before a budget stop.
