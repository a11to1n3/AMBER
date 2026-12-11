Agent
=====

.. automodule:: ambr.agent
   :members:
   :undoc-members:
   :show-inheritance:

The Agent class represents individual entities in your simulation. Each agent has:

* A unique ID within the model
* Access to the model and its parameters
* Ability to store custom attributes
* Methods for interacting with other agents and the environment

Basic Usage
-----------

.. code-block:: python

   import ambr as am

   class MyAgent(am.Agent):
       def setup(self):
           self.wealth = 10
           self.age = 0

       def step(self):
           # Define agent behavior
           self.age += 1

   class MyModel(am.Model):
       def setup(self):
           # bulk-create tracked Python agents in one call
           self.add_agents(100, agent_class=MyAgent)

       def step(self):
           # call step() on every agent
           self.agents.step()

   results = MyModel({"steps": 5, "seed": 0, "show_progress": False}).run()
   print(results.agents.head().to_dicts())

``self.agents.step()`` calls ``step`` on every agent. AMBER batches the call
when it supports the rule, as here, and otherwise holds the agent columns
the method uses while the call runs. A ``for agent in self.agents`` loop
makes one plain Python call per agent and gets neither; see
:doc:`../going_faster`.

Custom Agent Classes
--------------------

User-facing custom agents should subclass :class:`~ambr.agent.Agent`
(not :class:`~ambr.base.BaseAgent`). AMBER always calls ``agent.setup()``
after construction; ``Agent`` provides a default no-op ``setup`` and
routes attribute writes into the columnar DataFrame. ``BaseAgent`` is a
low-level primitive without ``setup`` or DataFrame sync — inheriting from
it alone raises ``AttributeError: ... has no attribute 'setup'``.

When a ``setup()`` raises during ``add_agents(n, agent_class=...)``, or the
agent table cannot take the new rows, the call adds no agents: the agents it
created leave ``model.agents`` again, with the writes their ``setup()``
queued, and the error propagates.

.. code-block:: python

   import ambr as am

   class CustomAgent(am.Agent):
       def setup(self):
           # Called automatically when the agent is created
           self.custom_property = "value"

       def step(self):
           # Optional OOP step; vectorized models usually skip this
           pass

       def custom_method(self):
           return self.custom_property

See :doc:`base` for when ``BaseAgent`` is appropriate (library internals /
advanced embedding only).

Agent Properties
----------------

**Built-in Properties:**

* ``id`` - Unique identifier for the agent
* ``model`` - Reference to the parent model
* ``p`` - Shortcut to model parameters (``model.p``)

**Custom Properties:**

On ``am.Agent``, assignments sync to the population DataFrame (except
``model`` / ``id`` / ``p`` and private ``_`` names):

.. code-block:: python

   agent.wealth = 100
   agent.position = (5, 10)
   agent.state = "active"

Removing an agent
-----------------

``agent.remove()`` takes an agent out of its model, for example when it
dies:

.. code-block:: python

   import ambr as am

   class Sheep(am.Agent):
       def setup(self):
           self.energy = 3 + self.id

       def step(self):
           self.energy -= 1
           if self.energy <= 0:
               self.remove()

   class Meadow(am.Model):
       def setup(self):
           self.add_agents(4, agent_class=Sheep)

       def step(self):
           self.agents.step()

   model = Meadow({"steps": 4, "seed": 0, "show_progress": False})
   model.run()
   alive = [agent.id for agent in model.agents]
   print(alive)   # [2, 3]

The agent leaves ``model.agents`` and every other :class:`~ambr.AgentList`
of the model at once, and its row leaves the agent table:
``model.agents_df``, column reads such as ``model.agents.energy``, the cells
of a grid and ``results.agents`` no longer contain it. With
``agent_reporters``, ``results["agent_vars"]`` has a row for the agent for
each step at whose end it was in the model.

A method call on the agents that is running, such as
``model.agents.step()``, ``model.activate_agents()`` or a
``model.stage_agents()`` loop, does not call the agent if its turn had not
come, and no other agent loses its turn. A view made earlier by ``where``,
``of_type`` or ``add_agents`` stops listing the agent, and
``model.agents.at[ids]`` treats its id as any id without a row: a read gives
null for it and a write raises ``KeyError``.

The object keeps ``id``, ``model`` and the values of its attributes. An
assignment to it afterwards changes only the object. No later agent gets its
id. A second ``remove()`` does nothing, and so does ``remove()`` on an agent
that no list of the model holds. ``model.add_agent(agent)`` and
``model.agents.append(agent)`` give a removed agent a row again, at the end
of the agent table, and so do ``extend`` and ``insert`` on ``model.agents``.

``model.agents.remove(agent)`` does the same as ``agent.remove()``.
``remove(agent)`` on any other list, and ``pop()`` and ``clear()`` on every
list, only shorten that list. A ``for agent in model.agents:`` loop
that removes agents runs over ``list(model.agents)``, as with a Python list.

Method calls that AMBER batches stay batched after a removal. With
``run(contract="check")``, the certificate of a step that removes agents
holds a ``population_mutation`` warning.

A class whose agents set an attribute named ``remove`` keeps that attribute
as a column, and its agents are removed with ``model.agents.remove(agent)``.
