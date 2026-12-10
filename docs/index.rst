AMBER ABM Documentation
=======================

**AMBER ABM** (Agent-based Modeling with Blazingly Efficient Records) is a powerful Python framework for building and running agent-based models. It provides a comprehensive toolkit for researchers and practitioners to create complex simulations with ease. It is unrelated to the Amber molecular dynamics package.

.. image:: https://github.com/a11to1n3/AMBER/actions/workflows/ci.yml/badge.svg
   :target: https://github.com/a11to1n3/AMBER/actions/workflows/ci.yml
   :alt: CI Status

.. image:: https://codecov.io/gh/a11to1n3/AMBER/branch/main/graph/badge.svg
   :target: https://codecov.io/gh/a11to1n3/AMBER
   :alt: Coverage

.. image:: https://img.shields.io/pypi/v/ambr.svg
   :target: https://pypi.org/project/ambr/
   :alt: PyPI Version

.. image:: https://img.shields.io/pypi/pyversions/ambr.svg
   :target: https://pypi.org/project/ambr/
   :alt: Python Versions

Features
--------

* **AgentPy-shaped OOP + vectorized lanes** on the same model (see
  :doc:`from_agentpy` and :doc:`going_faster`)
* **Vectorized view API**: ``where`` / ``at`` / ``set`` / ``scatter_add`` —
  do not mutate ``agents.array(...)`` in place on CPU
* **Snapshot-view contract**: opt-in **operational** monitor (not a schedule
  proof; default ``off``)
* **CPU acceleration**: optional Numba (``pip install 'ambr[perf]'``) —
  recommended on Mac / no-CUDA
* **Device placement**: Keras-style ``model.cpu(mode=...).run()`` /
  ``model.gpu().run()`` (GPU is **vectorized-only**, **NVIDIA + CuPy** only —
  not Apple Metal/MPS); see :doc:`going_faster`
* **GPU ensemble**: ``GPUEnsembleRunner`` for many short runs; parallelism is
  **never** automatic from a single ``.run()``
* **OOP activation helpers**: ``activate_agents("random"|"sequential"|"simultaneous")``
* **Viz helpers**: ``plot_timeseries`` / ``plot_grid`` (``ambr[viz]``)
* **Environments**: grid, continuous space, and network topologies
* **Optimization**: grid / random / Bayesian (SMAC) and GPU-batched calibration
* **RunResults**: attribute or dict access; ``save`` / ``load``
* **Reproducible**: seeded ``self.rng``; see :doc:`reproducibility`

Quick Start
-----------

Install AMBER using pip:

.. code-block:: bash

   pip install ambr

Create your first model. Every agent starts with 10 coins, and at each step
every agent that has a coin gives one to a random agent:

.. code-block:: python

   import ambr as am
   import numpy as np

   class WealthAgent(am.Agent):
       def setup(self):
           self.wealth = 10

       def step(self):
           # Give one coin to a random agent.
           if self.wealth > 0:
               recipient = self.model.agents.by_id(self.model.agents.random())
               recipient.wealth += 1
               self.wealth -= 1

   class WealthModel(am.Model):
       def setup(self):
           self.add_agents(self.p.n, agent_class=WealthAgent)

       def step(self):
           self.agents.step()

       def update(self):
           wealth = np.sort(self.agents.wealth.to_numpy())
           richest = wealth[-(len(wealth) // 10):]
           self.record_model("richest_share", richest.sum() / wealth.sum())

   results = WealthModel({"n": 1_000, "steps": 200, "seed": 42}).run()
   share = results.model["richest_share"]
   print(f"The richest 10% own {share[0]:.0%} of the coins after step 1, {share[-1]:.0%} after step {len(share)}")

.. code-block:: text

   The richest 10% own 12% of the coins after step 1, 29% after step 200

Everyone starts equal and every recipient is picked at random, yet inequality
grows. :doc:`quickstart` explains this model and makes it run faster.

For more examples, check the ``examples/`` directory in the repository.
See :doc:`changelog` for **0.8.0** (agent memory and networks stored in
columns, faster batched sweeps), **0.7.1** (column writes that keep values exact on
CPU and GPU, fallback reasons, ``compare_modes``, replay witnesses),
**0.7.0** (keyed counter-based GPU draws), **0.6.1** (GPU column writes from CuPy arrays,
activation replay that leaves the run unchanged, certificate scope),
**0.6.0** (automatic batching, keyed draws, and supported CPU sweep
certificates), **0.5.2** (counter-tape spec 2, contract scope,
activation replay) and **0.5.0** (step-data integrity, versioned RunResults,
strict optimization, extras / first-run honesty; GPU claims verified locally).
Earlier 0.4.x notes: 0.4.7 label scrub; 0.4.6 doc-fence CI / RunResults I/O /
1.0 prep; 0.4.5 ``ambr[gpu]``; 0.4.4 lanes and the operational contract.

Table of Contents
-----------------

.. toctree::
   :maxdepth: 2
   :caption: User Guide

   installation
   quickstart
   from_agentpy
   comparison
   going_faster
   environments_schelling
   tutorial
   reproducibility
   paper_and_package
   versioning
   public_api
   roadmap_1_0
   release_gates
   benchmarks
   examples/index

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api/index

.. toctree::
   :maxdepth: 1
   :caption: Development

   contributing
   deprecations
   changelog

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
