AMBER ABM: agent-based modeling in Python
=========================================

.. meta::
   :description: AMBER ABM is a Python framework for agent-based modeling. Agents are stored in a Polars table, and the same model runs as a Python loop, as batched column operations, or on an NVIDIA GPU.

**AMBER ABM** (Agent-based Modeling with Blazingly Efficient Records) is a
Python framework for agent-based modeling. It keeps the whole population in
one Polars table, and each agent object is a view of its row. The same model
can therefore run agent by agent, as whole-column operations on CPU, or on an
NVIDIA GPU through CuPy. It is unrelated to the Amber molecular dynamics
package.

.. image:: examples/images/models.gif
   :alt: A forest fire spreading, two groups of households sorting into clusters, and boids forming flocks
   :target: examples/index.html
   :align: center

Three of the example models, each drawn from the states that AMBER recorded.
:doc:`examples/index` shows all of them.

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

* **Automatic batching** of supported agent rules on CPU and GPU, such as
  own-field updates with ``if``/``elif``/``else`` over integer, float and
  Boolean fields, bounded random walks, and, on CPU, a gift of a constant
  to one agent drawn with ``model.random.choice``, with the Python loop's
  results (:doc:`which rules <going_faster>`).
* **Column operations** when you want them: ``agents.where(...)``,
  ``agents.at[ids].scatter_add(...)`` and a ``step_vectorized()`` hook.
* **Order checks**: ``contract="check"`` reports activation races, replays a
  reported pair in swapped order to confirm it, and certifies order
  independence for supported CPU sweeps (:doc:`contract <api/contract>`).
* **Reproducible randomness**: a seeded ``self.rng`` and keyed
  ``self.draw("event")`` values that do not depend on activation order. The
  four timed GPU benchmark models use a counter-based generator internally
  (:doc:`keyed GPU draws <api/gpu>`).
* **Many runs and calibration**: ``Experiment``, ``ParallelRunner``, grid,
  random and SMAC search, ``GPUEnsembleRunner`` for many runs in one GPU
  pass, ``smac_batch_calibrate``, and Simulation-Based Inference with
  ``batch_simulate`` / ``sbi_batch_calibrate``
  (:doc:`SBI guide <sbi_calibration>`).
* **Spaces, networks and memory**: grid, continuous and network
  environments, CSR ``am.Network`` for fast neighbor operations, and
  fixed-window per-agent ``am.Memory``.
* **Mode parity**: ``am.compare_modes(Model, params)`` checks step-by-step
  agreement across Python loop, vectorized CPU, and GPU runs.
* **Browser viewer**: ``am.animate(model, steps=...)`` records AMBER or
  Mesa models and plays them in Jupyter or a saved HTML file (three.js).
  Trails and cues are off unless asked for. A wrapping model with no grid or
  space torus needs ``periodic=True`` when trails are on. ``Recording.save``
  also writes a GIF or an MP4; see :doc:`viewer`.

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
               recipient = self.model.agents.random_agent()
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

   The richest 10% own 12% of the coins after step 1, 28% after step 200

Everyone starts equal and every recipient is picked at random, yet inequality
grows. :doc:`quickstart` explains this model and makes it run faster.

You can `run this example on Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/quickstart.ipynb>`_
without installing anything. More models are in :doc:`examples/index`.
:doc:`science/index` uses AMBER to answer research questions, such as where
measles would spread, whether chance alone can drive the lynx cycle and why
wild days on the stock market cluster. The
:doc:`changelog` lists what each release changed.

Table of Contents
-----------------

.. toctree::
   :maxdepth: 2
   :caption: User Guide

   installation
   quickstart
   viewer
   from_agentpy
   from_mesa
   mesa_adapter
   comparison
   going_faster
   sbi_calibration
   data_pipelines
   hybrid_llm
   environments_schelling
   tutorial
   reproducibility
   benchmarks
   examples/index

.. toctree::
   :maxdepth: 2
   :caption: Case studies

   science/index

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api/index

.. toctree::
   :maxdepth: 1
   :caption: Development

   contributing
   changelog

Citation
--------

If you use AMBER in research, please cite the
`AMBER paper <https://arxiv.org/abs/2601.16292>`_ (accepted to Findings of
AAMAS 2027):

.. code-block:: bibtex

   @misc{pham2026ambercolumnarframeworkagentbased,
         title={AMBER: A Columnar Framework for Agent-Based Modelling at Scale},
         author={Anh-Duy Pham and Phuc Linh Ngo},
         year={2026},
         eprint={2601.16292},
         archivePrefix={arXiv},
         primaryClass={cs.MA},
         url={https://arxiv.org/abs/2601.16292},
   }

To cite the software directly, see
`CITATION.cff <https://github.com/a11to1n3/AMBER/blob/main/CITATION.cff>`_.

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
