Calibration with Simulation-Based Inference (``sbi``)
=====================================================

Fitting an agent-based model to data with full posterior uncertainty requires
thousands of forward runs. AMBER's :class:`~ambr.GPUEnsembleRunner` evaluates
batches of ``(B, N)`` simulations in a single device pass, making it a natural
simulator backend for Neural Posterior Estimation (``NPE``) in the
`sbi <https://sbi-dev.github.io/sbi/>`_ library.

Install
-------

.. code-block:: bash

   pip install 'ambr[sbi]'
   # plus a CUDA-matched CuPy wheel for GPU ensembles, e.g. cupy-cuda13x

Neither ``torch`` nor ``sbi`` is imported on ``import ambr``; both are loaded
only when :func:`~ambr.sbi_batch_calibrate` is called.

Running simulations in chunks: ``batch_simulate``
-------------------------------------------------

:func:`~ambr.batch_simulate` works with or without ``torch`` and ``sbi``. It
accepts a 1D ``(D,)`` or 2D ``(M, D)`` parameter array (NumPy, list, CuPy, or
PyTorch tensor), runs ``batch_size`` simulations per device pass, applies your
``summary_fn(trajectories)``, and returns a ``float32`` NumPy array:

.. code-block:: python

   import numpy as np
   import ambr as am

   def sir_summary(traj):
       i_frac = am.to_host(traj["I_frac"])
       steps = i_frac.shape[1]
       idx = np.linspace(0, steps - 1, 6, dtype=int)
       return np.column_stack(
           [i_frac.max(axis=1), i_frac.argmax(axis=1) / max(steps - 1, 1), i_frac[:, idx]]
       ).astype(np.float32)

   theta = np.array([[0.25, 0.10], [0.35, 0.12]], dtype=np.float32)
   x = am.batch_simulate(
       am.BatchedWellMixedSIR(),
       theta,
       ["beta", "gamma"],
       sir_summary,
       n_agents=1_000,
       steps=30,
       batch_size=64,
       fixed_params={"i0_frac": 0.02},
       seed=0,
   )
   print({"shape": x.shape, "dtype": str(x.dtype)})

Amortized and sequential NPE: ``sbi_batch_calibrate``
-----------------------------------------------------

:func:`~ambr.sbi_batch_calibrate` draws parameter vectors from a uniform prior,
runs them through :func:`~ambr.batch_simulate`, trains an ``sbi`` normalizing
flow (``density_estimator="nsf"`` by default), and returns an
:class:`~ambr.SBICalibrationResult` with posterior samples, summary statistics,
timing breakdown, and the trained ``posterior`` object:

.. code-block:: python

   import numpy as np
   import ambr as am

   def sir_summary(traj):
       i_frac = am.to_host(traj["I_frac"])
       steps = i_frac.shape[1]
       idx = np.linspace(0, steps - 1, 6, dtype=int)
       return np.column_stack(
           [i_frac.max(axis=1), i_frac.argmax(axis=1) / max(steps - 1, 1), i_frac.mean(axis=1), i_frac[:, idx]]
       ).astype(np.float32)

   model = am.BatchedWellMixedSIR()
   observed = am.batch_simulate(
       model, [0.30, 0.10], ["beta", "gamma"], sir_summary,
       n_agents=2_000, steps=40, fixed_params={"i0_frac": 0.01}, seed=100,
   )
   result = am.sbi_batch_calibrate(
       model,
       {"beta": (0.10, 0.55), "gamma": (0.04, 0.25)},
       sir_summary,
       observed,
       n_agents=2_000,
       steps=40,
       num_simulations=200,
       rounds=1,          # amortized NPE; use rounds=2+ for sequential NPE
       batch_size=128,
       fixed_params={"i0_frac": 0.01},
       num_posterior_samples=200,
       training_kwargs={"max_num_epochs": 15},
       seed=42,
   )
   print(result.posterior_mean, result.credible_interval(0.05))

* **Amortized inference (``rounds=1``):** once trained, you can evaluate a new
  observation ``new_obs`` in milliseconds with zero additional simulations:
  ``result.posterior.sample((2000,), x=torch.tensor(new_obs, dtype=torch.float32))``.
* **Sequential NPE (``rounds > 1``):** focuses later simulation rounds around
  ``observed`` when the prior is wide and you only need the posterior for one
  dataset.
* **Posterior predictive check:** sample parameters from ``result.samples`` and
  run them back through :class:`~ambr.GPUEnsembleRunner` to compare simulated
  envelopes against the observed trajectory.

Benchmarks and calibration check
--------------------------------

Recorded with ``python benchmarks/run_sbi_benchmark.py`` on a Colab Tesla T4
(Python 3.13.18, CuPy 14.0.1, PyTorch 2.14.1+cu130, ``sbi`` 0.28.1; full JSON
in ``benchmarks/results/sbi_calibration.json``).

**Simulator throughput** (``BatchedWellMixedSIR``, 60 steps, median of 3 runs):

.. list-table::
   :header-rows: 1

   * - Agents (``N``)
     - Sims (``M``)
     - Serial CPU (ms/sim)
     - Batched CPU (s)
     - Batched GPU (s)
     - GPU vs serial
     - Peak pool (MB)
   * - 1,000
     - 256
     - 3.47
     - 0.19
     - 0.028
     - 31.5×
     - 7.2
   * - 10,000
     - 256
     - 9.67
     - 1.86
     - 0.080
     - 30.9×
     - 38.0
   * - 100,000
     - 256
     - 70.16
     - 20.74
     - 0.466
     - 38.5×
     - 321.5
   * - 10,000
     - 2,000
     - 9.68
     - 14.07
     - 0.439
     - 44.1×
     - 38.0

On ``N=10,000, M=2,048``, throughput rises from ``1,158 sims/s``
(``batch_size=32``, 8.1 MB) to ``4,487 sims/s`` (``batch_size=256``, 38.0 MB)
and ``5,112 sims/s`` (``batch_size=1024``, 140.5 MB).

**Density estimator and ``sbi_device``** (2,000 sims × 10,000 agents,
``sim_seconds ≈ 0.54s``):

.. list-table::
   :header-rows: 1

   * - Estimator
     - ``sbi_device``
     - Train (s)
     - 2k-sample query (ms)
     - ``|beta err|``
     - ``|gamma err|``
   * - ``zuko_maf``
     - ``cpu``
     - 16.5
     - 6.5
     - 0.0010
     - 0.0010
   * - ``maf``
     - ``cuda``
     - 22.8
     - 7.5
     - 0.0027
     - 0.0005
   * - ``maf``
     - ``cpu``
     - 26.9
     - 9.6
     - 0.0037
     - 0.0004
   * - ``zuko_nsf``
     - ``cuda``
     - 38.0
     - 11.6
     - 0.0039
     - 0.0002
   * - ``zuko_nsf``
     - ``cpu``
     - 42.1
     - 18.3
     - 0.0034
     - 0.0002
   * - ``nsf``
     - ``cpu``
     - 80.4
     - 27.5
     - 0.0032
     - 0.0003
   * - ``nsf``
     - ``cuda``
     - 94.6
     - 43.4
     - 0.0049
     - 0.0004

For small normalizing flows, keeping ``sbi_device="cpu"`` is often faster than
``"cuda"``; pass ``density_estimator="zuko_maf"`` when training speed matters
most.

**Empirical calibration (100 held-out prior draws, 4,000 × 10,000-agent sims):**
Simulation took ``0.98s``; all 100 amortized posteriors (1,000 draws each) were
queried in ``3.46s`` (``34.6 ms`` each):

.. list-table::
   :header-rows: 1

   * - Parameter
     - 50% CI
     - 90% CI
     - 95% CI
     - Pearson ``r``
     - Contraction
     - SBC KS ``p``
   * - ``beta``
     - 0.51
     - 0.88
     - 0.92
     - 0.9899
     - 0.9821
     - 0.9984
   * - ``gamma``
     - 0.53
     - 0.91
     - 0.95
     - 0.9745
     - 0.9524
     - 0.7511
   * - ``R0``
     - 0.55
     - 0.89
     - 0.94
     - 0.9993
     - —
     - —

**Comparison with ``smac_batch_calibrate``** (2-parameter SIR, 10,000 agents):
``sbi`` (2,000 sims, full amortized posterior, ``nsf``) finished in ``95.8s``
with ``|beta err| = 0.0050`` and ``|gamma err| = 0.0004``, while SMAC
(512 sims, single point estimate, 8 × 64) took ``111.7s`` with
``|beta err| = 0.0123`` and ``|gamma err| = 0.0016``.

Interactive notebook
--------------------

* Script: ``examples/sbi_epidemic_calibration.py`` (pass ``--small`` for a quick run)
* Notebook: `examples/sbi_epidemic_calibration.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/sbi_epidemic_calibration.ipynb>`_
  (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/sbi_epidemic_calibration.ipynb>`__,
  requests a T4 GPU)

API reference
-------------

See :doc:`api/gpu_ensemble` for full parameter documentation for
:func:`~ambr.batch_simulate`, :class:`~ambr.SBICalibrationResult`, and
:func:`~ambr.sbi_batch_calibrate`.
