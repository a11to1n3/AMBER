The same rule in other frameworks
=================================

Each example below implements the aging rule from the
:doc:`quickstart <quickstart>` for one of the frameworks in the
`benchmark runner <https://github.com/a11to1n3/AMBER/blob/main/benchmarks/run_all_frameworks.py>`_:
1,000 people start at age zero, half of them are active, and in each of
three steps an active person ages by one. In AMBER the rule is an ordinary
agent method:

.. code-block:: python

   import ambr as am

   class Person(am.Agent):
       def setup(self):
           self.age = 0
           self.active = self.id % 2 == 0

       def step(self):
           if self.active:
               self.age += 1

   class Population(am.Model):
       def setup(self):
           self.add_agents(self.p.n, agent_class=Person)

       def step(self):
           self.agents.step()

   Population({"n": 1_000, "steps": 3}).run()

AMBER recognises the rule and applies it to the selected rows of its Polars
table in one batch per step, on CPU or, with ``gpu().run()``, on an NVIDIA
GPU. See :doc:`going_faster` for which rules batch.

AgentPy
-------

.. code-block:: python

   import agentpy as ap

   class Person(ap.Agent):
       def setup(self):
           self.age = 0
           self.active = self.id % 2 == 0

       def step(self):
           if self.active:
               self.age += 1

   class Population(ap.Model):
       def setup(self):
           self.agents = ap.AgentList(self, self.p.n, Person)

       def step(self):
           self.agents.step()

   Population({"n": 1_000, "steps": 3}).run()

``AgentList`` broadcasts the call through ``AttrIter``, which invokes each
agent's bound method in Python. The one broadcast dispatches 1,000 Python
calls per step.
`AgentPy sequence source <https://agentpy.readthedocs.io/en/stable/_modules/agentpy/sequences.html>`_

Mesa
----

.. code-block:: python

   import mesa

   class Person(mesa.Agent):
       def __init__(self, model):
           super().__init__(model)
           self.age = 0
           self.active = self.unique_id % 2 == 0

       def step(self):
           if self.active:
               self.age += 1

   class Population(mesa.Model):
       def __init__(self, n):
           super().__init__()
           for _ in range(n):
               Person(self)

       def step(self):
           self.agents.do("step")

   model = Population(1_000)
   for _ in range(3):
       model.step()

Mesa registers the agents in the model's ``AgentSet``. ``do("step")`` invokes
one Python method per object in the current order. ``shuffle_do("step")``
selects a random activation order.
`Mesa AgentSet API <https://mesa.readthedocs.io/stable/apis/agentset.html>`_

mesa-frames
-----------

This example uses the same ``mesa-frames==0.1.0a0`` API as the benchmark
adapter.

.. code-block:: python

   import polars as pl
   from mesa_frames import AgentSetPolars, ModelDF

   class People(AgentSetPolars):
       def step(self):
           ages = self.agents["age"] + self.agents["active"].cast(pl.Int64)
           self.set("age", ages.to_numpy())

   class Population(ModelDF):
       def __init__(self, n):
           super().__init__()
           people = People(self)
           people.add(pl.DataFrame({
               "unique_id": list(range(n)),
               "age": [0] * n,
               "active": [i % 2 == 0 for i in range(n)],
           }))
           self.agents += people

       def step(self):
           self.agents.do("step")

   model = Population(1_000)
   for _ in range(3):
       model.step()

Each person is a row in a Polars table. The model calls ``step()`` once on
the set. Polars computes the updated age column and ``set()`` writes it
back. `mesa-frames 0.1.0a0 <https://pypi.org/project/mesa-frames/0.1.0a0/>`_,
`benchmark adapter <https://github.com/a11to1n3/AMBER/blob/main/benchmarks/models/mesa_frames_models.py>`_

Melodie
-------

.. code-block:: python

   import Melodie

   class Person(Melodie.Agent):
       def setup(self):
           self.age = 0
           self.active = self.id % 2 == 0

       def step(self):
           if self.active:
               self.age += 1

   class Population(Melodie.Model):
       def create(self):
           self.people = self.create_agent_list(Person)

       def setup(self):
           self.people.setup_agents(1_000)

       def run(self):
           for _ in self.iterator(3):
               for person in self.people:
                   person.step()

The Melodie simulator supplies the configuration and scenario and calls
``create()``, ``setup()``, and ``run()``. The period loop invokes each Python
agent object's method.
`Melodie model lifecycle <https://abm4all.github.io/Melodie/html/api/model.html>`_

SimPy
-----

.. code-block:: python

   import simpy

   def age_person(env, person):
       for _ in range(3):
           yield env.timeout(1)
           if person["active"]:
               person["age"] += 1

   env = simpy.Environment()
   people = [{"age": 0, "active": i % 2 == 0} for i in range(1_000)]
   for person in people:
       env.process(age_person(env, person))
   env.run()

Each person is a generator process. SimPy puts its timeout on an event queue
and resumes the process when its event is due. Events for the same time are
processed one by one.
`SimPy time and scheduling <https://simpy.readthedocs.io/en/stable/topical_guides/time_and_scheduling.html>`_

Agents.jl
---------

.. code-block:: julia

   using Agents

   @agent struct Person(NoSpaceAgent)
       age::Int
       active::Bool
   end

   function age_person!(person, model)
       if person.active
           person.age += 1
       end
   end

   model = StandardABM(Person; agent_step! = age_person!)
   for i in 0:999
       add_agent!(model, 0, iseven(i))
   end
   step!(model, 3)

The scheduler calls ``agent_step!`` once per scheduled agent. Julia
specializes the typed code and compiles it to native CPU code.
`Agents.jl API <https://juliadynamics.github.io/Agents.jl/stable/api/>`_,
`Julia compiler specialization <https://docs.julialang.org/en/v1/manual/performance-tips/>`_

FLAME GPU 2
-----------

.. code-block:: python

   import pyflamegpu as fg

   rule = """
   FLAMEGPU_AGENT_FUNCTION(age_person, flamegpu::MessageNone, flamegpu::MessageNone) {
       if (FLAMEGPU->getVariable<int>("active")) {
           int age = FLAMEGPU->getVariable<int>("age");
           FLAMEGPU->setVariable<int>("age", age + 1);
       }
       return flamegpu::ALIVE;
   }
   """

   model = fg.ModelDescription("population")
   person = model.newAgent("person")
   person.newVariableInt("age", 0)
   person.newVariableInt("active", 0)
   model.newLayer().addAgentFunction(person.newRTCFunction("age_person", rule))

   people = fg.AgentVector(person, 1_000)
   for i in range(0, 1_000, 2):
       people[i].setVariableInt("active", 1)

   sim = fg.CUDASimulation(model)
   sim.SimulationConfig().steps = 3
   sim.setPopulationData(people)
   sim.simulate()

Python declares the agent variables, initializes the population, and
registers the agent function in a layer. FLAME GPU compiles the function at
runtime and executes it in parallel on CUDA. An experimental API also
transpiles restricted, decorated Python agent functions to C++.
`FLAME GPU agent functions <https://docs.flamegpu.com/guide/agent-functions/defining-agent-functions.html>`_

Timings for these frameworks on four workloads are in :doc:`benchmarks`.
