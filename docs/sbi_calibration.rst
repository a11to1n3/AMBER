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
   * - ``zuko_maf``
     - ``cuda``
     - 26.9
     - 7.3
     - 0.0043
     - 0.0001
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

On Colab T4, CPU and CUDA are within ~20% for ``maf``, ``zuko_nsf``, and
``nsf`` (with ``maf`` and ``zuko_nsf`` slightly faster on CUDA), while
``zuko_maf`` is ~60% slower on CUDA (26.9 s vs. 16.5 s); most of the ~5.7×
gap between ``zuko_maf`` (16.5 s) and ``nsf`` (94.6 s) comes from spline
flows (``nsf``) being slower to train than ``maf``. Because default flows are small neural
networks, GPU training only beats a fast desktop CPU with large batches,
high-dimensional inputs, or larger embedding networks. Pass
``density_estimator="zuko_maf"`` or ``"maf"`` for fast compact summaries, and
``"nsf"`` when posteriors are skewed or bimodal.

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

Calibrating any ``am.Model`` subclass
-------------------------------------

Pass any :class:`~ambr.Model` subclass (not an instance) directly to
:func:`~ambr.batch_simulate` or :func:`~ambr.sbi_batch_calibrate` to calibrate
ordinary AMBER models without rewriting them into ``(B, N)`` tensor form.
Set ``n_workers > 1`` to parallelize across CPU processes (the model class and
``summary_fn`` must be defined at module scope), or ``model_device="gpu"`` for
large single-run GPU models:

.. code-block:: python

   import numpy as np
   import ambr as am

   class SimpleSIR(am.Model):
       def setup(self):
           n = int(self.p.n)
           status = np.zeros(n, dtype=np.int8)
           status[: max(1, int(0.05 * n))] = 1
           self.add_agents(n, status=status)

       def step_vectorized(self):
           st = self.agents.numpy("status").copy()
           p_inf = float(self.p.beta) * float((st == 1).mean())
           st[(st == 0) & (self.rng.random(len(st)) < p_inf)] = 1
           st[(st == 1) & (self.rng.random(len(st)) < float(self.p.gamma))] = 2
           self.agents.set(status=st)

       def update(self):
           st = self.agents.numpy("status")
           self.record_model("i_frac", float((st == 1).mean()))

   def summarize_run(results):
       curve = results.model["i_frac"].to_numpy()
       return np.array([curve.max(), curve.mean()], dtype=np.float32)

   x = am.batch_simulate(
       SimpleSIR,
       np.array([[0.30, 0.10], [0.45, 0.08]], dtype=np.float32),
       ["beta", "gamma"],
       summarize_run,
       n_agents=200,
       steps=20,
       seed=0,
   )
   print({"shape": x.shape})

Network and spatial GPU templates
---------------------------------

In addition to :class:`~ambr.BatchedWellMixedSIR`, AMBER ships two ready-made
``(B, N)`` templates that run on CuPy (GPU) or NumPy (CPU):

* :class:`~ambr.BatchedNetworkSIR` — SIR contagion on a static sparse network
  built from an :class:`~ambr.Network`, :class:`~ambr.NetworkEnvironment`,
  NetworkX graph, ``(src, dst)`` tuple, ``(E, 2)`` edge list, or classmethods
  ``erdos_renyi``, ``watts_strogatz``, and ``barabasi_albert``. Uses
  ``scipy.sparse`` on CPU (with a pure-NumPy fallback) and
  ``cupyx.scipy.sparse`` on GPU.
* :class:`~ambr.BatchedSpatialSEIR` — cell-binned 2D torus SEIR epidemic with
  Gaussian movement and optional per-run ``vax_rate`` and ``move_sigma``.

.. code-block:: python

   import numpy as np
   import ambr as am

   theta = np.array([[0.15, 0.10], [0.35, 0.08]], dtype=np.float32)
   net_model = am.BatchedNetworkSIR.erdos_renyi(500, avg_degree=6.0, seed=0)
   x_net = am.batch_simulate(
       net_model, theta, ["beta", "gamma"],
       lambda tr: np.column_stack([am.to_host(tr["I_frac"]).max(axis=1)]),
       n_agents=500, steps=25, fixed_params={"i0_frac": 0.02}, seed=0,
   )

   spatial_model = am.BatchedSpatialSEIR(world=50.0, cells=20)
   theta_seir = np.array([[0.35, 0.25, 0.10], [0.50, 0.25, 0.10]], dtype=np.float32)
   x_spatial = am.batch_simulate(
       spatial_model, theta_seir, ["beta", "sigma", "gamma"],
       lambda tr: np.column_stack([am.to_host(tr["I_frac"]).max(axis=1)]),
       n_agents=1_000, steps=25, fixed_params={"i0_frac": 0.02}, seed=0,
   )
   print({"net_shape": x_net.shape, "spatial_shape": x_spatial.shape})

Economics and social dynamics templates
---------------------------------------

For non-epidemic calibration and parameter sweeps, AMBER also ships three
``(B, N)`` templates that run on CuPy (GPU) or NumPy (CPU):

* :class:`~ambr.BatchedWealth` — staged wealth-conserving kinetic exchange with
  per-run ``saving_propensity`` and ``transfer_fraction`` (records ``gini``,
  ``mean_wealth``, ``top10_share``, ``bottom50_share``).
* :class:`~ambr.BatchedOpinion` — symmetric Deffuant–Weisbuch
  bounded-confidence pairwise opinion dynamics with per-run ``epsilon``, ``mu``,
  and optional ``noise_sigma`` (records ``opinion_std``, ``opinion_mean``,
  ``opinion_range``, ``n_clusters``).
* :class:`~ambr.BatchedSchelling` — 2D torus Schelling segregation on a
  ``grid_size × grid_size`` lattice with collision-free relocation and per-run
  ``threshold``, ``density``, and ``minority_frac`` (records ``similarity``,
  ``unsatisfied_frac``).

.. code-block:: python

   import numpy as np
   import ambr as am

   x_wealth = am.batch_simulate(
       am.BatchedWealth(), np.array([[0.0], [0.6]], dtype=np.float32),
       ["saving_propensity"],
       lambda tr: np.column_stack([am.to_host(tr["gini"])[:, -1]]),
       n_agents=200, steps=15, seed=0,
   )
   x_opinion = am.batch_simulate(
       am.BatchedOpinion(), np.array([[0.15], [0.40]], dtype=np.float32),
       ["epsilon"],
       lambda tr: np.column_stack([am.to_host(tr["n_clusters"])[:, -1]]),
       n_agents=200, steps=20, seed=0,
   )
   x_schelling = am.batch_simulate(
       am.BatchedSchelling(grid_size=12), np.array([[0.25], [0.50]], dtype=np.float32),
       ["threshold"],
       lambda tr: np.column_stack([am.to_host(tr["similarity"])[:, -1]]),
       n_agents=144, steps=15, seed=0,
   )
   print({"wealth": x_wealth.shape, "opinion": x_opinion.shape, "schelling": x_schelling.shape})

Stochastic extinction and time-series embeddings
------------------------------------------------

When initial seeding is small, outbreaks can randomly die out early even when
``R0 > 1``, creating skewed or bimodal posteriors. Two complementary options
work well with :func:`~ambr.sbi_batch_calibrate`:

1. **Include final outbreak size and an extinction flag:** All three batched
   epidemic templates (:class:`~ambr.BatchedWellMixedSIR`,
   :class:`~ambr.BatchedNetworkSIR`, and :class:`~ambr.BatchedSpatialSEIR`)
   record ``S_frac``, ``I_frac``, and ``R_frac`` uniformly, so
   ``final_size = 1.0 - S_frac[:, -1]`` and
   ``is_extinct = (final_size < 0.01).astype(np.float32)`` cleanly separate
   early die-outs from epidemic waves. Pair these summaries with
   ``density_estimator="nsf"`` for better uncertainty coverage on extinct runs.
2. **Pass the raw time series with an embedding network:** Any
   ``sbi.neural_nets`` config object passed to ``density_estimator`` goes
   straight through to ``sbi``'s ``NPE`` trainer, so you can train a
   ``CausalCNNEmbedding`` jointly with the flow on the full ``I_frac`` curve:

.. code-block:: python

   import numpy as np
   import ambr as am
   from sbi.neural_nets import NSFConfig, embedding_nets

   def raw_curve(traj):
       return am.to_host(traj["I_frac"]).astype(np.float32)

   model = am.BatchedNetworkSIR.erdos_renyi(400, avg_degree=6.0, seed=0)
   observed = am.batch_simulate(
       model, [0.06, 0.12], ["beta", "gamma"], raw_curve,
       n_agents=400, steps=20, fixed_params={"i0_frac": 0.01}, seed=7,
   )
   emb = embedding_nets.CausalCNNEmbedding(
       input_shape=(20,), num_conv_layers=2, pool_kernel_size=2, output_dim=8,
   )
   result = am.sbi_batch_calibrate(
       model,
       {"beta": (0.02, 0.10), "gamma": (0.06, 0.24)},
       raw_curve,
       observed,
       n_agents=400,
       steps=20,
       num_simulations=40,
       batch_size=40,
       fixed_params={"i0_frac": 0.01},
       num_posterior_samples=100,
       density_estimator=NSFConfig(embedding_net=emb, z_score_condition="none"),
       training_kwargs={"max_num_epochs": 3},
       seed=42,
   )
   print(result.posterior_mean)

On a 5,000-node ``BatchedNetworkSIR`` regime with ~35% early extinctions
(4,000 training sims in 0.62 s on an RTX 3090, 200 held-out draws,
``sbi`` 0.28.1), adding ``final_outbreak_size`` and ``is_extinct`` to the 9
hand-crafted summaries cut epidemic RMSE by ~40% with ``NSF`` (``beta``:
0.00431 → 0.00259; ``gamma``: 0.01733 → 0.00930) and kept extinction-subset
95% CI coverage at 0.913/0.913 (vs. 0.870/0.884 for ``MAF``), while default
``CausalCNNEmbedding`` hit the 150-epoch cap and likely benefits from more
simulations or training epochs.

Multi-channel trajectories such as ``(B, C, T)`` are also preserved end to end:
return ``np.stack([am.to_host(traj["I_frac"]), am.to_host(traj["R_frac"])], axis=1)``
from ``summary_fn`` and pass a channel-first embedding such as
``CausalCNNEmbedding(input_shape=(T,), in_channels=2, ...)`` directly into
:func:`~ambr.sbi_batch_calibrate`.

Interactive notebooks
---------------------

* Well-mixed SIR quickstart: ``examples/sbi_epidemic_calibration.py`` (pass
  ``--small`` for a quick run) and
  `examples/sbi_epidemic_calibration.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/sbi_epidemic_calibration.ipynb>`_
  (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/sbi_epidemic_calibration.ipynb>`__,
  requests a T4 GPU).
* Stochastic-extinction network benchmark (``BatchedNetworkSIR``):
  ``examples/sbi_network_extinction.py`` (pass ``--small`` for a quick CPU run)
  and
  `examples/sbi_network_extinction.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/sbi_network_extinction.ipynb>`_
  (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/sbi_network_extinction.ipynb>`__,
  requests a T4 GPU). Compares 9 vs. 11 summaries (``+ final_outbreak_size``,
  ``+ is_extinct``) and ``CausalCNNEmbedding`` (including 2-channel
  ``[I_frac, R_frac]``) across ``MAF`` and ``NSF``.

API reference
-------------

See :doc:`api/gpu_ensemble` for full parameter documentation for
:func:`~ambr.batch_simulate`, :class:`~ambr.SBICalibrationResult`, and
:func:`~ambr.sbi_batch_calibrate`.
