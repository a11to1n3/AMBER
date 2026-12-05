Agent memory
============

:class:`ambr.Memory` keeps the last ``window`` values pushed for each agent
in one column of the agent table, of Polars type ``Array(dtype, window)``.
Each cell holds an agent's values oldest first, and a slot not yet filled is
null. Pushes and rolling statistics work on every agent at once: on the CPU,
or during ``model.gpu().run()`` on the GPU, where the memory stays on the
device until the host reads the agent table.

.. versionadded:: 0.8.0

.. code-block:: python

   import ambr as am

   class Trader(am.Agent):
       def step(self):
           self.prices.push(self.price)     # this agent's memory

   class Market(am.Model):
       def setup(self):
           n = self.p["n"]
           self.add_agents(n, agent_class=Trader, price=self.rng.normal(100, 5, n))
           self.prices = am.Memory(self, "prices", window=5)

       def step(self):
           self.agents.step()                       # one batched push
           trend = self.agents.array("price") - self.prices.mean(empty=0.0)
           self.agents.price = self.agents.array("price") + 0.1 * trend

   model = Market({"n": 1_000, "steps": 20, "seed": 1, "show_progress": False})
   results = model.run()   # model.gpu().run() keeps the memory on the GPU
   print(results.info["auto_batch"]["batches"])   # 20
   print(model.prices.count()[:3])                # [5 5 5]

Declaring a memory
------------------

``am.Memory(model, name, window, dtype=pl.Float64)`` adds the column
``name``. ``dtype`` is ``pl.Float64`` or an integer type up to 64 bits
(``pl.UInt64`` excluded). Agents added later start with an empty memory, and
an existing column of lists of ``window`` values becomes the memory.
Declaring the same name again with the same window and type gives another
handle to the same memory.

Pushing values
--------------

* ``memory.push(values, where=None)`` appends one value per agent; a full
  memory drops its oldest value. ``values`` is a column name, a scalar for
  every agent, or an array in the order of ``model.agents``. ``where``, a
  Boolean array with one entry per agent, limits the push to the selected
  agents.
* ``memory.clear(where=None)`` empties memories.
* Inside an agent method, ``self.<name>`` is an :class:`~ambr.memory.AgentMemory`
  for that agent: ``self.prices.push(x)``, ``self.prices.clear()``,
  ``len(self.prices)``, iteration and indexing over the stored values.
  Assigning ``self.prices = ...`` raises :class:`TypeError`.

A pushed value must convert to the memory's type exactly; otherwise
:class:`TypeError` is raised and no memory changes. Missing values cannot be
pushed.

An agent method whose body only pushes own fields or constants into memories,
such as ``Trader.step`` above, runs as one vectorized push per memory for the
whole population on the CPU and on the GPU (see :doc:`../going_faster`). When
a pushed value cannot be stored, the method runs in the Python loop, which
raises the error at the agent that pushes it.

Rolling statistics
------------------

``count``, ``sum``, ``mean``, ``min``, ``max`` and ``last`` return one value
per agent, aligned with the rows of ``model.agents``: NumPy arrays on the
CPU and CuPy arrays during a GPU run. Each is defined by Python over an
agent's stored values, oldest first:

.. code-block:: python

   total = 0.0                  # 0 for an integer memory
   for v in values:
       total += v

* ``sum`` gives ``total``: float64 for a float memory, adding one value at a
  time, and int64 for an integer memory, exact; a sum that does not fit in 64
  bits raises :class:`OverflowError`. The CPU and the GPU give the same bits.
* ``mean`` divides the sum by the count, an integer sum as Python divides
  integers; empty memories get ``empty`` (NaN by default).
* ``min`` and ``max`` give what Python's ``min()`` and ``max()`` give,
  including for NaN and for ``0.0`` and ``-0.0``; ``last`` gives the newest
  value. For a float memory, empty memories get ``empty`` (NaN by default);
  an integer memory gives int64 and needs an integer ``empty`` when some
  memory is empty.

The :class:`~ambr.memory.AgentMemory` methods give the same values for one
agent, with ``None`` instead of NaN as the default ``empty`` of ``min``,
``max`` and ``last``.

API
---

.. autoclass:: ambr.Memory
   :members:

.. autoclass:: ambr.memory.AgentMemory
   :members:
   :special-members: __len__
