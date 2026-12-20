Coming from Mesa
================

.. meta::
   :description: Move an agent-based model from Mesa 3 to AMBER ABM: one model in both frameworks, the AMBER call for each Mesa call, and measured run times of both.

This page is for readers who have written a model with
`Mesa <https://mesa.readthedocs.io/>`_ 3. It says when AMBER is faster than
Mesa, shows one model in both frameworks, and lists the AMBER call for each
Mesa call. The Mesa code on this page was run with Mesa 3.5.4. The code also
runs `in a notebook on Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/from_mesa.ipynb>`_.

When AMBER is faster
--------------------

AMBER is faster than Mesa when a rule is applied to all agents at once, as an
operation on whole columns or on a GPU. It is slower than Mesa when a rule
runs as one Python call per agent: an agent's field is a cell of a table, and
reading or writing it costs more than a plain Python attribute. In the
smallest cases measured, with about 100 agents, Mesa is faster than AMBER.

.. list-table:: Time for the same work, compared with Mesa 3.5.4
   :header-rows: 1
   :widths: 58 42
   :class: wrap-cells

   * - How the model is written
     - Compared with Mesa
   * - A Mesa model without changes
     - The same time: Mesa runs it
   * - A Mesa model with one step in columns (:doc:`mesa_adapter`)
     - 14 to 20 times faster for the Game of Life, 1.7 to 2.1 times for
       Schelling's model, from about 8,000 agents
   * - An AMBER model with the same agent methods, if AMBER batches the rule
     - 1.1 to 4.4 times faster from 10,000 agents
   * - An AMBER model whose rule runs as one Python call per agent
     - 2.7 to 5.3 times slower from 720 agents
   * - An AMBER model with its step written as column operations
     - 4 to 38 times faster for Schelling's model from 720 households
   * - An AMBER model with its step on an NVIDIA GPU
     - 110 to 761 times faster for four models with 100,000 agents

The GPU times are from a workstation with an RTX 3090 (:doc:`benchmarks`) and
the other times from an Apple M2 Pro. `Speed`_ has the details.

There are three ways to start:

* **Keep the Mesa model** and move its slowest step into columns. The grid,
  the data collector and the dashboard stay Mesa's. :doc:`mesa_adapter` shows
  this on two of Mesa's own examples.
* **Write the model in AMBER with the same agent methods**, as in the next
  section.
* **Write the step as column operations**, which the section
  `A step as column operations`_ shows for the same model.

Questions about moving a particular model are welcome in the
`discussions on GitHub <https://github.com/a11to1n3/AMBER/discussions>`_. The
code of the slow step is enough to start with.

The same model in both frameworks
---------------------------------

The model is the wealth exchange of Mesa's tutorial. Every agent starts with
one coin, and at each step every agent that has a coin gives one to an agent
picked at random.

In Mesa:

.. code-block:: python

   import mesa

   class MoneyAgent(mesa.Agent):
       def __init__(self, model):
           super().__init__(model)
           self.wealth = 1

       def step(self):
           if self.wealth > 0:
               other = self.model.random.choice(self.model.everyone)
               other.wealth += 1
               self.wealth -= 1

   class MoneyModel(mesa.Model):
       def __init__(self, n=100, rng=None):
           super().__init__(rng=rng)
           MoneyAgent.create_agents(self, n)
           self.everyone = list(self.agents)
           self.datacollector = mesa.DataCollector(
               model_reporters={"richest": lambda m: max(a.wealth for a in m.agents)}
           )

       def step(self):
           self.agents.do("step")
           self.datacollector.collect(self)

   model = MoneyModel(n=100, rng=42)
   model.run_for(50)
   wealth = sorted(agent.wealth for agent in model.agents)
   richest = model.datacollector.get_model_vars_dataframe()["richest"].tolist()
   print("Five richest:", wealth[-5:])
   print("Richest by step:", richest[-5:])

In AMBER:

.. code-block:: python

   import ambr as am

   class MoneyAgent(am.Agent):
       def setup(self):
           self.wealth = 1

       def step(self):
           if self.wealth > 0:
               other = self.model.random.choice(self.model.everyone)
               other.wealth += 1
               self.wealth -= 1

   class MoneyModel(am.Model):
       model_reporters = {"richest": lambda m: m.agents.wealth.max()}

       def setup(self):
           self.add_agents(self.p.n, agent_class=MoneyAgent)
           self.everyone = list(self.agents)

       def step(self):
           self.agents.step()

   results = MoneyModel({"n": 100, "steps": 50, "seed": 42}).run()
   wealth = sorted(results.agents["wealth"])
   richest = results.model["richest"].to_list()
   print("Five richest:", wealth[-5:])
   print("Richest by step:", richest[-5:])

Both programs print the same two lines:

.. code-block:: text

   Five richest: [4, 4, 5, 5, 7]
   Richest by step: [5, 5, 7, 7, 7]

The agent's ``step()`` method is the same text in both programs. The
results are equal because both frameworks seed ``model.random`` with the
model's seed and call the agents in the order in which they were created.
The other lines change as follows:

* The agent's ``__init__(self, model)`` becomes ``setup(self)``, without a
  call to ``super().__init__``.
* The model's ``__init__`` becomes ``setup(self)``. The parameters arrive in
  one dictionary and are read as ``self.p.n``; the seed and the number of
  steps are parameters too.
* ``MoneyAgent.create_agents(self, n)`` becomes
  ``self.add_agents(n, agent_class=MoneyAgent)``.
* ``self.agents.do("step")`` becomes ``self.agents.step()``.
* The ``DataCollector`` and its ``collect`` call become the class attribute
  ``model_reporters``, which AMBER evaluates after every step.
* ``model.run_for(50)`` becomes ``model.run()``, which returns the results:
  ``results.model`` holds the reporters' values at every step and
  ``results.agents`` the agents' final state.

Mesa calls and their AMBER counterparts
---------------------------------------

In the right column, ``self`` is the model unless the entry names an agent.

As Mesa's ``do`` does, ``self.agents.step()`` and ``self.activate_agents()``
call the agents that exist when they start, in their order then: an agent
added while they run acts from the next step.

.. list-table::
   :header-rows: 1
   :widths: 46 54
   :class: wrap-cells

   * - Mesa 3
     - AMBER
   * - ``class MoneyAgent(mesa.Agent)`` with ``__init__(self, model)``
     - ``class MoneyAgent(am.Agent)`` with ``setup(self)``
   * - ``MoneyAgent.create_agents(model, n)``
     - ``self.add_agents(n, agent_class=MoneyAgent)``
   * - ``agent.unique_id``
     - ``agent.id``
   * - ``agent.remove()``
     - ``agent.remove()``; see :ref:`from-mesa-differences`
   * - ``model.agents_by_type[Wolf]``
     - ``self.agents.of_type(Wolf)``; see :ref:`from-mesa-differences`
   * - ``self.agents.do("step")``
     - ``self.agents.step()``
   * - ``self.agents.shuffle_do("step")``
     - ``self.activate_agents(mode="random")``
   * - ``self.agents.select(lambda a: a.wealth > 0)``
     - ``self.agents.where(self.agents.wealth > 0)``
   * - ``self.agents.get("wealth")``
     - ``self.agents.wealth``, a Polars Series, or
       ``self.agents.numpy("wealth")``
   * - ``self.agents.set("wealth", 0)``
     - ``self.agents.set(wealth=0)``
   * - ``self.agents.agg("wealth", sum)``
     - ``self.agents.wealth.sum()``
   * - ``self.random`` in a model or an agent
     - ``self.random``, a ``random.Random`` in both frameworks
   * - ``self.rng`` in a model or an agent
     - ``self.rng``, a NumPy generator in both frameworks
   * - ``model.time``
     - ``model.t``
   * - ``model.step()``
     - ``model.run_step()``
   * - ``model.run_for(50)``
     - ``model.run(steps=50)``, or ``model.run()`` with ``"steps": 50`` among
       the parameters
   * - ``model.running = False``
     - ``self.stop()``, which ends ``model.run()`` after the current step
   * - ``mesa.DataCollector(model_reporters=..., agent_reporters=...)``
     - the class attributes ``model_reporters`` and ``agent_reporters``, or
       ``self.record_model("richest", value)`` in the model's ``update()``
   * - ``datacollector.get_model_vars_dataframe()``
     - ``results.model``
   * - ``datacollector.get_agent_vars_dataframe()``
     - ``results.agent_vars``
   * - ``mesa.batch_run(MoneyModel, parameters)``
     - ``am.Experiment(MoneyModel, am.Sample(parameters, n=4)).run()``; see
       :ref:`from-mesa-differences`
   * - ``mesa.discrete_space.OrthogonalMooreGrid``
     - ``am.GridEnvironment``, with one agent per cell, or integer columns
       ``x`` and ``y`` as in :doc:`environments_schelling`
   * - ``mesa.discrete_space.Network``
     - ``am.NetworkEnvironment``
   * - ``mesa.experimental.continuous_space.ContinuousSpace``
     - ``am.SpaceEnvironment``
   * - ``mesa.visualization.SolaraViz``
     - ``am.animate(model, steps=100)``, which records a run of an AMBER or a
       Mesa model and plays it in a browser (:doc:`viewer`), or
       ``am.plot_timeseries(results)`` and ``am.plot_grid(results.agents)``,
       which draw matplotlib figures, the second from columns ``x`` and ``y``

.. _from-mesa-differences:

What works differently
----------------------

**Agents are rows of a table.** AMBER keeps the population in one Polars
table with a column per attribute. An agent object is a view of its row:
``self.wealth`` reads and writes one cell, and ``self.agents.wealth`` is the
whole column. An attribute can also hold a list, a dictionary or another
agent.

**The step counter starts at zero.** ``self.t`` is 0 while the first
``step()`` runs and 1 when the reporters record that step. Mesa's
``model.time`` is 1.0 while the first step runs.

**One list holds every kind of agent.** ``self.agents`` contains the agents
of all classes, and ``self.agents.of_type(Wolf)`` lists those of one class.
The agents of a subclass of ``Wolf`` are among them; Mesa's
``agents_by_type`` keeps each agent under its own class only.
``self.add_agents(n, agent_class=Wolf)`` returns the agents it made. Both
results hold the agents that exist when they are made, so a step asks
``of_type`` again to reach the wolves born since; Mesa's
``agents_by_type[Wolf]`` is one set that grows.

**A removed agent leaves the table.** ``agent.remove()`` takes the agent out
of ``self.agents`` and its row out of the agent table: no later step calls
it, ``self.agents.wealth`` leaves it out, and ``results.agents`` holds the
agents alive when the run ends. A running ``self.agents.step()`` does not
call the agent if its turn had not come, and no other agent loses its turn.
The object keeps its ``id`` and the values it had, and no later agent gets
its id. A ``for`` loop that removes agents iterates a copy of the list,
``for agent in list(self.agents):``, as a loop over a Python list does.

**Random order uses the NumPy generator.**
``self.activate_agents(mode="random")`` draws the order from ``self.rng``, and
Mesa's ``shuffle_do`` from ``self.random``. A model that shuffles its agents
therefore does not repeat a Mesa run number for number.

**Results are Polars DataFrames.** ``results.model.to_pandas()`` converts one
to pandas after ``pip install 'ambr[pandas]'``.

**A parameter sweep lists its runs.** The lists in an ``am.Sample`` are
matched by position, not crossed, and two runs with the same seed are equal.
A sweep over two population sizes with two seeds each therefore names all
four runs:

.. code-block:: python

   sample = am.Sample(
       {"n": [50, 50, 100, 100], "seed": [1, 2, 1, 2], "steps": 50},
       n=4,
   )
   sweep = am.Experiment(MoneyModel, sample).run()
   last = sweep["model"].filter(sweep["model"]["t"] == 50)
   for row in last.select("n", "seed", "richest").to_dicts():
       print(row)

.. code-block:: text

   {'n': 50, 'seed': 1, 'richest': 7}
   {'n': 50, 'seed': 2, 'richest': 4}
   {'n': 100, 'seed': 1, 'richest': 7}
   {'n': 100, 'seed': 2, 'richest': 5}

``sweep["model"]`` has one row per step of every run, with the run's
parameters as columns. :func:`~ambr.grid_search` evaluates every combination
of a parameter space and returns one value per combination.

**Rules on an agent's own numbers run as column operations.** AMBER applies
a method that reads and writes only the agent's own numbers and Booleans to
all rows at once, with the results of the Python loop. A method that uses a
string, draws from ``self.random`` or ``self.rng``, or calls a helper method
runs in the Python loop; :doc:`going_faster` lists the operations that are
batched. ``results.info["auto_batch"]`` counts the calls that ran this way
and lists the methods that did not, with the reason.
``model.run(auto_batch=False)`` runs every method as one Python call per
agent.

A step as column operations
---------------------------

A model can also state its step for all agents at once. The ``mesa`` package
has no counterpart for this; mesa-frames, the Mesa project's column-based
companion, does (:doc:`comparison`), and :doc:`mesa_adapter` shows how a Mesa
model uses AMBER's columns. This version of the exchange takes a coin from
every agent that has one and adds the coins to recipients drawn in one call:

.. code-block:: python

   class ColumnMoneyModel(MoneyModel):
       def step_vectorized(self):
           donors = self.agents.where(self.agents.wealth > 0)
           donors.wealth -= 1
           recipients = self.rng.choice(self.agents.ids.to_numpy(), size=len(donors))
           self.agents.at[recipients].scatter_add(wealth=1)

``run()`` uses ``step_vectorized()`` when a model has one. All agents now
give at the same time instead of one after another, so the results differ
slightly from the agent-by-agent version. The same model runs on an NVIDIA
GPU with ``model.gpu().run()``. :doc:`quickstart` builds a model in this
style step by step.

Speed
-----

This section describes the measurements behind the table at the top of the
page. The times of Mesa models with one step in columns are on
:doc:`mesa_adapter`, and the GPU times on :doc:`benchmarks`. All times below
are from an Apple M2 Pro with Python 3.13 and Mesa 3.5.4, with AMBER
0.9.2 at commit ``9e5f99e`` for the same agent code and AMBER 0.9.0 at commit
``9242652`` for Schelling's model.

**The same agent code.** ``benchmarks/run_mesa_style.py`` runs one agent
class in both frameworks, activated in creation order, and checks that both
end in the same state. Its exchange workload uses the agent class at the top
of this page.

A numeric rule on the agent's own field runs 2.9–4.4 times faster in AMBER
than in Mesa from 10,000 agents up: 0.19 s instead of 0.71 s for 50 steps of
100,000 agents. AMBER runs that rule as column operations. With 1,000 agents
Mesa is slightly faster: 7.2 ms instead of 7.6 ms. The exchange, which writes
another agent's field, runs 1.1–1.7 times faster in AMBER than in Mesa from
10,000 agents up: 1.1 s instead of 1.4 s for 50 steps of 100,000 agents.
``run()`` applies this exchange as one sequential pass per step, with the
same draws and the same wealth as ``run(auto_batch=False)``. With 1,000
agents Mesa runs the exchange 1.2 times faster. With
``run(auto_batch=False)``, one Python call per agent, AMBER is slower than
Mesa on both rules at every size. :doc:`benchmarks` has the figure and the
protocol.

**Schelling's segregation model.** ``benchmarks/run_schelling_examples.py``
times a step of the Schelling example that ships with Mesa and of AMBER's two
Schelling examples from :doc:`environments_schelling`. One of them moves the
unhappy households with array operations, and the other calls a method per
household. The grid is 80% occupied and a household wants half of its
neighbours to be of its own group.

.. list-table:: Milliseconds per step over the 20 steps of a run (median of five runs)
   :header-rows: 1
   :widths: 16 22 30 32
   :class: wrap-cells

   * - Households
     - Mesa's example
     - AMBER, column operations
     - AMBER, method per household
   * - 80
     - 0.082
     - 0.19
     - 0.76
   * - 720
     - 0.85
     - 0.23
     - 4.5
   * - 8,000
     - 12
     - 0.66
     - 47
   * - 72,000
     - 160
     - 4.2
     - 430

With 80 households, Mesa's example is the fastest of the three. From 720
households up, the column version is 4 to 38 times faster than Mesa's
example, and more so the larger the grid. The method-per-household version is
2.7 to 5.3 times slower than Mesa's example at those sizes.

The three models differ in detail, so the table compares what a step costs
and not identical runs. Mesa's example and the method-per-household version
move households one after another, and the column version moves them at
once. Mesa's example counts a household without neighbours as unhappy, and
the AMBER examples count it as happy. AMBER's times include its reporters;
Mesa's leave out the example's ``DataCollector``.

What each framework has that the other lacks
--------------------------------------------

Mesa has, and AMBER lacks:

* a browser dashboard with controls for the parameters (``SolaraViz``);
  AMBER draws matplotlib figures;
* hexagonal and Voronoi grids and property layers on a grid
  (``HexGrid``, ``VoronoiGrid``, ``PropertyLayer``);
* events scheduled at arbitrary times (``model.schedule_event``); an AMBER
  model advances in steps of equal length.

AMBER has, and the ``mesa`` package lacks:

* steps as column operations (:doc:`going_faster`), which a Mesa model can
  also use through AMBER (:doc:`mesa_adapter`) or mesa-frames
  (:doc:`comparison`);
* runs on an NVIDIA GPU with ``model.gpu().run()``;
* automatic batching of rules on an agent's own numbers and Booleans;
* a check of whether a step depends on the order in which agents act:
  ``model.run(contract="check")`` (:doc:`api/contract`);
* calibration of a model's parameters against data with SMAC
  (:doc:`api/optimization`).
