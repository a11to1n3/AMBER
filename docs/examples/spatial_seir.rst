Spatial SEIR at scale
=====================

.. meta::
   :description: Vectorized cell-binned Spatial SEIR epidemic running 100,000+ agents and a 60-run parameter sweep in seconds with AMBER ABM.

Every agent moves in continuous 2D space on a torus and checks exposure against
currently infected agents inside the same spatial cell. Binning coordinates
with ``numpy.bincount`` keeps each step :math:`O(N)`, allowing 100,000+ agents
and multi-seed :class:`~ambr.Experiment` parameter sweeps to run in seconds on
CPU.

.. raw:: html

   <iframe src="../viewer/spatial_seir.html" title="Spatial SEIR player"
           style="width:100%;height:602px;border:0" loading="lazy"></iframe>

The player above leaves trails and cues off. Agents wrap on ``[0, world)``,
and the model has no :class:`~ambr.SpaceEnvironment`, so ``animate`` does not
see the wrap. To draw trails, pass ``trails=`` and ``periodic=True``. See
:doc:`../viewer`.

- Script: `examples/spatial_seir.py <https://github.com/a11to1n3/AMBER/blob/main/examples/spatial_seir.py>`_
- Notebook: `examples/spatial_seir_sweep.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/spatial_seir_sweep.ipynb>`_
  (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/spatial_seir_sweep.ipynb>`__)

.. code-block:: bash

   python examples/spatial_seir.py

Model rules
-----------

``SpatialSEIR`` stores agent coordinates ``x`` and ``y`` plus integer compartment
``state`` in AMBER's Polars table and updates all agents together in
``step()``:

.. literalinclude:: ../../examples/spatial_seir.py
   :pyobject: SpatialSEIR

At each step, agents take Gaussian steps wrapped on ``[0, world)``, count
infected occupants per cell via ``np.bincount``, draw one uniform threshold per
agent, and advance ``S -> E -> I -> R`` with one ``agents.set(...)`` write.

Parameter sweep with Experiment
-------------------------------

``run_sweep`` crosses vaccination coverage ``vax_rate`` against per-contact
transmission probability ``beta`` across ``iterations=5`` independent
derived seeds via :class:`~ambr.Experiment`, then summarizes mean and standard
deviation of peak infected and final attack rate in Polars:

.. literalinclude:: ../../examples/spatial_seir.py
   :pyobject: run_sweep

Measured timings and sweep output
---------------------------------

Measured on an Apple M2 Pro (ARM64), Python 3.13.14, Polars 2.2.0,
NumPy 2.5.5, AMBER 0.9.2 (median of three runs after one warmup for 100k and
the sweep; single timed run at 1,000,000 agents):

* **100,000 agents × 80 steps** (``world=100``, ``cells=50``,
  ``vax_rate=0.2``, ``beta=0.35``): **0.318 s** median (0.317–0.323 s);
  peak infected = 35,811, final attack rate = 100.0%.
* **1,000,000 agents × 40 steps** (``world=200``, ``cells=100``,
  ``initial_infected=200``): **1.739 s**; peak infected = 382,128.
* **60-run seeded sweep** (12 ``vax_rate × beta`` combinations × 5 seeds,
  10,000 agents × 60 steps each): **2.046 s** median (2.016–2.094 s). At
  ``beta=0.15``, raising ``vax_rate`` from ``0.0`` to ``0.6`` drops mean attack
  rate from 93.7% to 27.3% and mean peak infected from 2,269 to 229.
