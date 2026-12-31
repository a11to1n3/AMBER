Examples
========

.. meta::
   :description: Example agent-based models for AMBER ABM, with a picture of each: wealth exchange, forest fire, Schelling segregation, flocking, virus spread, a button network, the Game of Life, wolf-sheep predation, Sugarscape and a virus on a network.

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

   .. figure:: images/game_of_life.gif
      :alt: Live cells on a grid thinning out from a random start into small patterns, some of which move
      :target: #example-game-of-life

      Game of Life

   .. figure:: images/wolf_sheep.gif
      :alt: Sheep and wolves moving over patches of grass, with a chart of the two counts rising and falling
      :target: #example-wolf-sheep

      Wolf-sheep predation

   .. figure:: images/sugarscape.gif
      :alt: Agents gathering on two hills of sugar, with a chart of the falling number of agents
      :target: #example-sugarscape

      Sugarscape

   .. figure:: images/virus_on_network.gif
      :alt: Nodes of a network changing from susceptible to infected to resistant, with a chart of the three counts
      :target: #example-virus-on-network

      Virus on a network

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
  (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/quickstart.ipynb>`__)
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
  (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/forest_fire_simulation.ipynb>`__)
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
  (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/flocking_simulation.ipynb>`__)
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
  (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/button_network_simulation.ipynb>`__)
- Shows: a networkx graph kept next to the agent table, and
  ``agents.set()`` to write the degree and the cluster size of every button

.. _example-game-of-life:

Game of Life
------------

.. image:: images/game_of_life.gif
   :alt: Live cells on a grid thinning out from a random start into small patterns, some of which move
   :width: 408

A grid of 64 by 64 cells that wraps around at its edges; at the start 30% of the cells are alive.

This is Conway's Game of Life. A live cell with two or three live neighbours
stays alive, a dead cell with exactly three live neighbours becomes alive,
and all cells change at the same time. A random grid thins out into patterns
that stay, patterns that repeat, and gliders that travel.

- Script: `examples/game_of_life.py <https://github.com/a11to1n3/AMBER/blob/main/examples/game_of_life.py>`_
- Explained in :doc:`game_of_life`, with what to change to experiment
- Shows: one agent per cell with the columns ``x``, ``y`` and ``alive``; a
  step that reads ``alive`` as one array with ``agents.numpy()``, counts the
  neighbours of all cells at once and writes the column with ``agents.set()``

.. _example-wolf-sheep:

Wolf-sheep predation
--------------------

.. image:: images/wolf_sheep.gif
   :alt: Sheep and wolves moving over patches of grass, with a chart of the two counts rising and falling
   :width: 720

120 sheep and 25 wolves at the start, on a grid of 40 by 40 cells; eaten grass is grown again after 20 steps.

Sheep eat grass and wolves eat sheep. An animal loses energy as it walks,
dies when its energy falls below zero, and gives birth with a fixed
probability. More sheep feed more wolves, more wolves leave fewer sheep, and
the two counts rise and fall one after the other.

- Script: `examples/wolf_sheep.py <https://github.com/a11to1n3/AMBER/blob/main/examples/wolf_sheep.py>`_
- Explained in :doc:`wolf_sheep`, with what to change to experiment
- Shows: two agent classes in ``self.agents``, one of them selected with
  ``agents.of_type()``; agents that are born with ``spawn_agents()`` and die
  with ``remove_agents()`` when the step ends; keyed draws with ``draw()``;
  the step as ``step_oop()`` and as ``step_vectorized()``, checked against
  each other with ``am.compare_modes()``; a run written as one HTML file
  with ``am.animate()``

.. _example-sugarscape:

Sugarscape
----------

.. image:: images/sugarscape.gif
   :alt: Agents gathering on two hills of sugar, with a chart of the falling number of agents
   :width: 720

400 agents at the start, on a grid of 50 by 50 cells with two hills of sugar.

This is the Sugarscape of Epstein and Axtell with constant growback. Each
agent moves to the free cell with the most sugar that it can see, takes the
sugar, uses up some of its stock and dies when nothing is left. The agents
gather on the hills, and most deaths come in the first steps, of agents that
find less sugar within their sight than they need.

- Script: `examples/sugarscape.py <https://github.com/a11to1n3/AMBER/blob/main/examples/sugarscape.py>`_
- Explained in :doc:`sugarscape`, with what to change to experiment
- Shows: agents that act one after another in a random order with
  ``activate_agents(mode="random")``; arrays of the model for the sugar and
  the occupied cells; agents that die with ``remove_agents()`` and, with the
  replacement rule, are born with ``spawn_agents()`` when the step ends; a
  run written as one HTML file with ``am.animate()``

.. _example-virus-on-network:

Virus on a network
------------------

.. image:: images/virus_on_network.gif
   :alt: Nodes of a network changing from susceptible to infected to resistant, with a chart of the three counts
   :width: 720

200 nodes with 4 links each on average; 3 nodes are infected at the start.

An infected node passes the virus to its susceptible neighbours with a fixed
probability. A virus check can clear an infected node, which then becomes
resistant or susceptible again. The virus spreads through the network until
enough nodes are resistant, and then dies out.

- Script: `examples/virus_on_network.py <https://github.com/a11to1n3/AMBER/blob/main/examples/virus_on_network.py>`_
- Explained in :doc:`virus_on_network`, with what to change to experiment
- Shows: ``am.NetworkEnvironment`` around a networkx graph; one agent per
  node with the columns ``node_id`` and ``state``; a step on all links and
  all nodes at once with ``agents.numpy()`` and ``agents.set()``

Model pages
-----------

Each of these pages describes one model, goes through its code and says what
happens when a parameter is changed.

.. toctree::
   :maxdepth: 1

   game_of_life
   wolf_sheep
   sugarscape
   virus_on_network
   spatial_seir

Case studies
------------

Each case study uses AMBER to answer a research question and checks the
answer against theory; :doc:`../science/index` lists them.

**Why do wealth distributions grow fat tails?**
   Agents trade in pairs and keep a fraction of their wealth; once saving
   rates differ, the richest 1% keep gaining. See
   :doc:`../science/wealth_tails`.

   - Script: `examples/wealth_tails.py <https://github.com/a11to1n3/AMBER/blob/main/examples/wealth_tails.py>`_
   - Notebook: `examples/wealth_tails.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/wealth_tails.ipynb>`_
     (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/wealth_tails.ipynb>`__)

**How big does an epidemic get?**
   Up to 100,000 towns in one model, each with one case on arrival; variation
   in activity lowers the final size and the herd immunity threshold. See
   :doc:`../science/epidemic_size`.

   - Script: `examples/epidemic_size.py <https://github.com/a11to1n3/AMBER/blob/main/examples/epidemic_size.py>`_
   - Notebook: `examples/epidemic_size.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/epidemic_size.ipynb>`_
     (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/epidemic_size.ipynb>`__)

**Where would measles spread?**
   The pupils in the school records of Washington State in their real schools,
   and one case of measles in every county. See
   :doc:`../science/measles_schools`.

   - Script: `examples/measles_schools.py <https://github.com/a11to1n3/AMBER/blob/main/examples/measles_schools.py>`_
   - Notebook: `examples/measles_schools.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/measles_schools.ipynb>`_
     (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/measles_schools.ipynb>`__)

**Can chance alone drive the lynx cycle?**
   Predators and prey that are born and die at random, compared with 114
   years of lynx trapped in Canada. See
   :doc:`../science/lynx_cycles`.

   - Script: `examples/lynx_cycles.py <https://github.com/a11to1n3/AMBER/blob/main/examples/lynx_cycles.py>`_
   - Notebook: `examples/lynx_cycles.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/lynx_cycles.ipynb>`_
     (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/lynx_cycles.ipynb>`__)

**Why do wild days on the stock market cluster?**
   Traders copy each other's mood; four numbers are fitted to 100 years of
   daily returns. See
   :doc:`../science/market_moods`.

   - Script: `examples/market_moods.py <https://github.com/a11to1n3/AMBER/blob/main/examples/market_moods.py>`_
   - Notebook: `examples/market_moods.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/market_moods.ipynb>`_
     (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/market_moods.ipynb>`__)

**Do long-distance ties help a new habit spread?**
   A habit that needs two encouragements, over short ties and over
   long-distance ties. See
   :doc:`../science/long_ties`.

   - Script: `examples/long_ties.py <https://github.com/a11to1n3/AMBER/blob/main/examples/long_ties.py>`_
   - Notebook: `examples/long_ties.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/long_ties.ipynb>`_
     (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/long_ties.ipynb>`__)

**Did a third of the boys escape the school flu of 1978?**
   A boarding school simulated boy by boy and fitted to the daily counts of
   an outbreak, with five explanations for the boys who stayed well. See
   :doc:`../science/school_flu`.

   - Script: `examples/school_flu.py <https://github.com/a11to1n3/AMBER/blob/main/examples/school_flu.py>`_
   - Notebook: `examples/school_flu.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/school_flu.ipynb>`_
     (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/school_flu.ipynb>`__)

**When do neighbours cooperate?**
   People on a grid who copy their most successful neighbour, with and
   without a common clock, and cooperators on six small networks. See
   :doc:`../science/cooperation`.

   - Script: `examples/cooperation.py <https://github.com/a11to1n3/AMBER/blob/main/examples/cooperation.py>`_
   - Notebook: `examples/cooperation.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/cooperation.ipynb>`_
     (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/cooperation.ipynb>`__)

**How do opinions split into groups?**
   People who compromise with similar others, the groups they end in, and
   the few who are left behind at the extremes. See
   :doc:`../science/opinion_groups`.

   - Script: `examples/opinion_groups.py <https://github.com/a11to1n3/AMBER/blob/main/examples/opinion_groups.py>`_
   - Notebook: `examples/opinion_groups.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/opinion_groups.ipynb>`_
     (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/opinion_groups.ipynb>`__)

**Does a flock form gradually or all at once?**
   Birds that turn to the mean heading of their neighbours, in flocks of up
   to 131,072. See
   :doc:`../science/flocking`.

   - Script: `examples/flocking.py <https://github.com/a11to1n3/AMBER/blob/main/examples/flocking.py>`_
   - Notebook: `examples/flocking.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/flocking.ipynb>`_
     (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/flocking.ipynb>`__)

Large-scale & Colab notebooks
-----------------------------

**Spatial SEIR (100,000+ agents & parameter sweep)**
   Continuous-space 2D epidemic with O(N) cell binning and a 60-run seeded
   ``am.Experiment`` vaccination × transmission sweep. See
   :doc:`spatial_seir`.

   - Script: `examples/spatial_seir.py <https://github.com/a11to1n3/AMBER/blob/main/examples/spatial_seir.py>`_
   - Notebook: `examples/spatial_seir_sweep.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/spatial_seir_sweep.ipynb>`_
     (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/spatial_seir_sweep.ipynb>`__)

**From Mesa to AMBER**
   Mesa's Game of Life with its step in columns, Mesa's Schelling example in
   the browser player, and the wealth exchange written in AMBER. See
   :doc:`../mesa_adapter` and :doc:`../from_mesa`.

   - Script: `examples/mesa_with_columns.py <https://github.com/a11to1n3/AMBER/blob/main/examples/mesa_with_columns.py>`_
   - Notebook: `examples/from_mesa.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/from_mesa.ipynb>`_
     (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/from_mesa.ipynb>`__)

GPU and calibration scripts
---------------------------

These scripts print their results and have no picture here.

**GPU quickstart**
   Native placement (``model.gpu().run()`` when NVIDIA+CuPy is available)
   on a vectorized view-API model with ``step_vectorized``, plus
   ``ArrayKernelModel``. See :doc:`../going_faster`.

   - Script: ``examples/gpu_quickstart.py``
   - Notebook: `examples/gpu_quickstart.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/gpu_quickstart.ipynb>`_
     (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/gpu_quickstart.ipynb>`__,
     where it asks for a T4 GPU). It runs a wealth model on the CPU and on
     the GPU, compares the two results and times both.
   - Host verification: ``python scripts/run_gpu_claims.py --quick``

**Simulation-Based Inference (AMBER + ``sbi``)**
   Amortized Neural Posterior Estimation (``NPE``) over ``BatchedWellMixedSIR``
   using ``GPUEnsembleRunner`` and ``sbi_batch_calibrate`` (posterior recovery,
   posterior predictive check, and instant inference on a second outbreak). See
   :doc:`../sbi_calibration`.

   - Script: ``examples/sbi_epidemic_calibration.py``
   - Notebook: `examples/sbi_epidemic_calibration.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/sbi_epidemic_calibration.ipynb>`_
     (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/sbi_epidemic_calibration.ipynb>`__,
     where it asks for a T4 GPU).

**Stochastic-extinction network calibration (AMBER + ``sbi``)**
   Low-seed ``BatchedNetworkSIR`` outbreaks with ~35% early die-outs: compares
   9 vs. 11 summaries (``+ final_outbreak_size``, ``+ is_extinct``) and
   ``CausalCNNEmbedding`` (plus 2-channel ``[I_frac, R_frac]``) across ``MAF``
   and ``NSF`` with coverage and SBC diagnostics. See :doc:`../sbi_calibration`.

   - Script: ``examples/sbi_network_extinction.py`` (pass ``--small`` for CPU)
   - Notebook: `examples/sbi_network_extinction.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/sbi_network_extinction.ipynb>`_
     (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/sbi_network_extinction.ipynb>`__,
     where it asks for a T4 GPU).

**Parquet census epidemic**
   Loads a synthetic household census directly from Parquet with
   ``add_agents_from_table``, runs a vectorized district epidemic step, joins
   simulated outcomes back onto the source table via ``source_id``, and writes
   an enriched Parquet output. See :doc:`../data_pipelines`.

   - Script: ``examples/parquet_census_epidemic.py``

**City-scale geospatial pipeline & Three.js replay**
   Offline urban mobility and cell-binned contagion pipeline connecting
   GeoPandas / DuckDB ingestion (with automatic Polars fallback),
   ``add_agents_from_table``, ``source_id`` outcome join-back, and standalone
   HTML replay export via ``am.animate(...).save(...)``. See
   :doc:`../data_pipelines` and :doc:`../viewer`.

   - Script: ``examples/city_geospatial_pipeline.py``

**Hybrid LLM policymaker**
   Simulates 100,000 households in vectorized AMBER columns steered every
   7 days by a vendor-agnostic ``policy_fn`` callback (deterministic fallback
   included; zero LLM SDK dependencies). See :doc:`../hybrid_llm`.

   - Script: ``examples/hybrid_llm_policy.py``

**Ensemble / SMAC smoke**
   GPU/CPU ensemble always; SMAC path skipped without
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

   pip install 'ambr[perf]'              # Numba + SciPy CPU path
   pip install 'ambr[gpu]'               # NVIDIA + CuPy only (not Metal/MPS)
   pip install 'ambr[advanced]'          # SMAC search (no plots)
   pip install 'ambr[sbi]'               # Simulation-Based Inference (NPE with sbi)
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
