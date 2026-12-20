Calibration with Simulation-Based Inference (``sbi``)
======================================================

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
