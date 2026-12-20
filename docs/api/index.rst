API Reference
=============

These pages describe the classes and functions of AMBER. The supported names
are those in ``ambr.__all__`` and the ones described here. Modules and methods
whose names start with an underscore can change without notice.

Core Components
---------------

.. toctree::
   :maxdepth: 2

   model
   agent
   memory
   population
   environments
   network
   sequences
   scheduling
   viewer
   viz

Utilities
---------

.. toctree::
   :maxdepth: 2

   optimization
   experiment
   base
   results
   performance

Advanced
--------

.. toctree::
   :maxdepth: 2

   contract
   compare
   tensor_lane
   lanes
   gpu
   gpu_ensemble

Quick Reference
---------------

**Core Classes:**

* :class:`ambr.Model` - Base class for user models (``setup`` / ``step`` / ``run``)
* :class:`ambr.Agent` - User-facing agent (``setup``, DataFrame-synced attributes)
* :class:`ambr.BaseModel` / :class:`ambr.BaseAgent` - Low-level primitives (prefer ``Model`` / ``Agent``)
* :class:`ambr.Population` - SoA memory manager for high-performance state handling
* :class:`ambr.RunResults` - Dict-like ``model.run()`` result with attribute access

**Environments:**

* :class:`ambr.GridEnvironment` - 2D grid-based spatial environment
* :class:`ambr.SpaceEnvironment` - Continuous 2D space environment
* :class:`ambr.NetworkEnvironment` - Graph/network-based environment

**Data Structures:**

* :class:`ambr.AgentList` - List-like container for agents with additional functionality
* :class:`ambr.Memory` - Fixed-window agent memory stored as one array column
* :class:`ambr.Network` - CSR agent network for fast neighbour aggregations

**Optimization:**

* :func:`ambr.grid_search` - Exhaustive parameter space search
* :func:`ambr.random_search` - Random parameter sampling
* :func:`ambr.bayesian_optimization` - SMAC RandomForest Bayesian optimization

**Experiments:**

* :class:`ambr.Experiment` - Framework for running multiple model configurations
* :class:`ambr.Sample` - Parameter sampling for experiments
* :class:`ambr.IntRange` - Integer range specification for parameters

**Snapshot-view contract:**

* :class:`ambr.contract.ContractCertificate` - Per-step **operational** monitor
  record from ``model.run(contract=...)`` (not a schedule proof)

**Mode comparison:**

* :func:`ambr.compare_modes` / :meth:`ambr.Model.compare_modes` - compare the
  agent table of a batched, vectorised or GPU run with the Python loop after
  setup and after every step; see :doc:`compare`

**Tensor lane:**

* :func:`ambr.tensor_lane.borrow_numeric` - Zero-copy borrow of a numeric column
* :func:`ambr.tensor_lane.commit_columns` - Atomic write-back of derived columns

**Speed lanes:**

* :func:`ambr.print_status` / :func:`ambr.recommend` - machine/lane status and hints
* :class:`ambr.ArrayKernelModel` - single-run CuPy/NumPy array model
* Optional ``pip install 'ambr[perf]'`` (Numba) for CPU scatter JIT

**Device placement & lanes:**

* :meth:`ambr.Model.cpu` / :meth:`ambr.Model.gpu` - Device placement for
  vectorized hooks and automatic batching of eligible agent rules.
  GPU runs require NVIDIA and CuPy. See :doc:`gpu` and :doc:`../going_faster`.
* :meth:`ambr.Model.vectorize` - Select vectorized execution on the current device.
* :meth:`ambr.Model.approve_fast_path` / :meth:`ambr.Model.revoke_fast_path_approval`
  - opt-in private GPU loop; **caller-attested** label only
* ``ambr.EXECUTION_DEVICES`` / ``EXECUTION_MODES`` / ``ExecutionConfig``

**GPU & calibration:**

* :func:`ambr.gpu.get_array_module` - CuPy/NumPy array module
* :class:`ambr.GPUEnsembleRunner` - Batched (B × N) ensemble (NumPy fallback)
* :class:`ambr.BatchedWellMixedSIR` - Reference well-mixed SIR batched model
* :func:`ambr.smac_batch_calibrate` - SMAC over a batched ensemble
  (``ambr[advanced]``)
* :func:`ambr.batch_simulate` - chunked batched-ensemble simulator (no extra
  dependency)
* :func:`ambr.sbi_batch_calibrate` / :class:`ambr.SBICalibrationResult` -
  amortized and sequential NPE with ``sbi`` over a batched ensemble
  (``ambr[sbi]``); see :doc:`../sbi_calibration`

**Activation, viewer and plots:**

* :func:`ambr.activate` / :meth:`ambr.Model.activate_agents` - OOP activation
  helpers (not a schedule proof); see :doc:`scheduling`
* :func:`ambr.animate` / :class:`ambr.viewer.Recording` - run and record an
  AMBER or Mesa model for the three.js browser player; see :doc:`viewer`
* :func:`ambr.mesa.columns` - run one step of a Mesa model on AMBER columns;
  see :doc:`../mesa_adapter`
* :func:`ambr.plot_timeseries` / :func:`ambr.plot_grid` - matplotlib helpers;
  see :doc:`viz`
