Examples
========

.. meta::
   :description: Example agent-based models for AMBER ABM, with a picture of each: wealth exchange, forest fire, Schelling segregation, flocking, virus spread and a button network.

Each model on this page is a script or a notebook in the
`examples folder <https://github.com/a11to1n3/AMBER/tree/main/examples>`_ of
the repository. The pictures are drawn from runs of these models;
:ref:`gallery-pictures` says how.

.. container:: gallery

   .. figure:: images/wealth.png
      :alt: A line chart of the share of coins owned by the richest tenth, and a histogram of coins per agent
      :target: #example-wealth

      Wealth model

   .. figure:: images/forest_fire.gif
      :alt: A fire spreading from the left edge through a grid of trees
      :target: #example-forest-fire

      Forest fire

   .. figure:: images/segregation.gif
      :alt: Households of two groups on a grid sorting into clusters
      :target: #example-segregation

      Segregation

   .. figure:: images/flocking.gif
      :alt: Boids scattered in a square gathering into flocks
      :target: #example-flocking

      Flocking

   .. figure:: images/virus_spread.gif
      :alt: Moving people changing from susceptible to infected to recovered, with a chart of the three counts
      :target: #example-virus-spread

      Virus spread

   .. figure:: images/button_network.png
      :alt: A line chart of the share of buttons in the largest cluster, and a drawing of the network
      :target: #example-button-network

      Button network

To run a script, clone the repository and install AMBER with matplotlib:

.. code-block:: bash

   git clone https://github.com/a11to1n3/AMBER.git
   cd AMBER
   pip install "ambr[viz]"
   python examples/forest_fire_simulation.py

.. _example-wealth:

Wealth model
------------

.. image:: images/wealth.png
   :alt: A line chart of the share of coins owned by the richest tenth, and a histogram of coins per agent
   :width: 640

1,000 agents and 200 steps, as in the quickstart.

Every agent starts with 10 coins and, at each step, gives one coin to a
random agent. Everyone starts equal, yet most agents end up with few coins
and a few agents with many. :doc:`../quickstart` builds this model step by
step, first with a rule for one agent and then with column operations for
100,000 agents.

- Notebook: `examples/quickstart.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/quickstart.ipynb>`_
  (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/quickstart.ipynb>`_)
- Shows: ``am.Agent`` rules, ``agents.random_agent()``, ``record_model()``,
  and ``step_vectorized()`` with ``agents.at[ids].scatter_add()``

.. _example-forest-fire:

Forest fire
-----------

.. image:: images/forest_fire.gif
   :alt: A fire spreading from the left edge through a grid of trees
   :width: 408

A grid of 64 by 64 cells, 62% of them with a tree.

The trees on the left edge are set on fire. At each step a burning tree sets
fire to the trees in the four cells next to it and then is burned. How far
the fire gets depends on ``tree_density``.

- Script: `examples/forest_fire_simulation.py <https://github.com/a11to1n3/AMBER/blob/main/examples/forest_fire_simulation.py>`_
- Notebook: `examples/forest_fire_simulation.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/forest_fire_simulation.ipynb>`_
  (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/forest_fire_simulation.ipynb>`_)
- Shows: one agent per tree with the columns ``x``, ``y`` and ``condition``;
  the step reads them with ``agents.numpy()`` and writes the new conditions
  with ``agents.set()``

.. _example-segregation:

Segregation
-----------

.. image:: images/segregation.gif
   :alt: Households of two groups on a grid sorting into clusters
   :width: 408

820 households on a grid of 32 by 32 cells; a household moves when fewer than 50% of its neighbours are of its group.

This is Schelling's model of segregation. A household that moves goes to a
random empty cell. No household asks for more than half of its neighbours to
be like it, yet the two groups end up in separate clusters.

- Script: `examples/schelling_vectorized.py <https://github.com/a11to1n3/AMBER/blob/main/examples/schelling_vectorized.py>`_,
  the model as column operations: a step counts the neighbours of all
  households at once and moves the unhappy households at once
- Script: `examples/segregation_model.py <https://github.com/a11to1n3/AMBER/blob/main/examples/segregation_model.py>`_,
  the same model with a method that runs once per household, and the unhappy
  households moving one after another
- Both are explained in :doc:`../environments_schelling`
- Shows: one agent per household with the columns ``x``, ``y``, ``group``
  and ``happy``; ``agents.numpy()`` and ``agents.set()`` in the first script,
  ``add_agents(agent_class=...)`` and agent methods in the second

.. _example-flocking:

Flocking
--------

.. image:: images/flocking.gif
   :alt: Boids scattered in a square gathering into flocks
   :width: 344

200 boids and 105 steps in a square world; near an edge a boid steers back in.

These are Reynolds' boids. Each boid steers toward the centre of the boids
near it, turns to their average heading, and moves away from boids that are
too close. No boid leads, yet flocks form and merge.

- Script: `examples/flocking_simulation.py <https://github.com/a11to1n3/AMBER/blob/main/examples/flocking_simulation.py>`_
- Notebook: `examples/flocking_simulation.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/flocking_simulation.ipynb>`_
  (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/flocking_simulation.ipynb>`_)
- Script: `examples/flocking_tensor.py <https://github.com/a11to1n3/AMBER/blob/main/examples/flocking_tensor.py>`_,
  boids in a world that wraps around at its edges, with the forces between
  all pairs of boids computed at once with NumPy; it runs under
  ``contract="check"``
- Shows: an agent method called for every agent with ``agents.flock()``,
  reading the positions of all agents as arrays inside it

.. _example-virus-spread:

Virus spread
------------

.. image:: images/virus_spread.gif
   :alt: Moving people changing from susceptible to infected to recovered, with a chart of the three counts
   :width: 720

300 people, 5 of them infected at the start; an infected person recovers after 14 steps.

People move at random in a square. At each step an infected person can
infect every susceptible person within a fixed distance, each with a fixed
probability. The number of infected people rises, peaks and falls as fewer
susceptible people remain. A step moves all people at once and tests all
pairs of an infected and a susceptible person at once.

- Script: `examples/virus_spread_simulation.py <https://github.com/a11to1n3/AMBER/blob/main/examples/virus_spread_simulation.py>`_.
  ``python examples/virus_spread_simulation.py --headless`` runs a short
  simulation in the terminal; in a notebook the script also offers sliders
  and live charts, which need ipywidgets and plotly.
- Shows: one agent per person with the columns ``x``, ``y``, ``status`` and
  ``infection_time``; a step in column operations with ``agents.numpy()``
  and ``agents.set()``; a callback after every step

.. _example-button-network:

Button network
--------------

.. image:: images/button_network.png
   :alt: A line chart of the share of buttons in the largest cluster, and a drawing of the network
   :width: 640

300 buttons and 400 threads, each thread between two random buttons.

This is Kauffman's buttons and threads. At each step a thread ties two
random buttons together. For a long time the largest cluster of tied buttons
stays small; around one thread per two buttons it starts to grow quickly.

- Script: `examples/button_network_simulation.py <https://github.com/a11to1n3/AMBER/blob/main/examples/button_network_simulation.py>`_
- Notebook: `examples/button_network_simulation.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/button_network_simulation.ipynb>`_
  (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/button_network_simulation.ipynb>`_)
- Shows: a networkx graph kept next to the agent table, and
  ``agents.set()`` to write the degree and the cluster size of every button

GPU and calibration scripts
---------------------------

These scripts print their results and have no picture here.

**GPU quickstart**
   Native placement (``model.gpu().run()`` when NVIDIA+CuPy is available)
   on a vectorized view-API model with ``step_vectorized``, plus
   ``ArrayKernelModel``. See :doc:`../going_faster`.

   - Script: ``examples/gpu_quickstart.py``
   - Host verification: ``python scripts/run_gpu_claims.py --quick``

**Ensemble / SMAC smoke**
   GPU/CPU ensemble always; SMAC path skipped honestly without
   ``ambr[advanced]``.

   - Script: ``examples/smac_batch_sir_smoke.py``

**Simple SMAC Calibration**
   Introduction to SMAC optimization with AMBER.

   - Script: ``examples/smac_calibration_simple.py``

**Comprehensive SMAC Calibration**
   Single-objective SMACOptimizer workflows.

   - Script: ``examples/smac_calibration_basic.py``

**Multi-Objective SMAC Optimization**
   Independent per-objective ``SMACOptimizer`` searches plus a post-hoc
   non-dominated set. ``n_trials`` is per objective; pass ``fixed_params``
   for ``steps`` / ``grid_size`` (do not rely on the 100-step default).

   - Script: ``examples/smac_calibration_advanced.py``

Some of these scripts need an extra:

.. code-block:: bash

   pip install 'ambr[perf]'              # Numba CPU path
   pip install 'ambr[gpu]'               # NVIDIA + CuPy only (not Metal/MPS)
   pip install 'ambr[advanced]'          # SMAC search (no plots)
   pip install 'ambr[advanced,viz]'      # SMAC examples with matplotlib plots
   pip install 'ambr[viz,examples]'      # notebooks / interactive extras

.. _gallery-pictures:

How the pictures are made
-------------------------

``docs/make_gallery.py`` imports each example, records the state of its
model after every step, and draws the recorded states with matplotlib. It
writes the pictures of this page and the animation on the home page:

.. code-block:: bash

   pip install "ambr[viz]"
   python docs/make_gallery.py                # all pictures
   python docs/make_gallery.py forest_fire    # one of them

The parameters of each run are in ``RUNS`` at the top of the script.
