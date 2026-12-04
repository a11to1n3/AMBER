Sequences
=========

.. module:: ambr.sequences

The ``sequences`` module defines AMBER's vectorized view API. The full
population lives at ``model.agents``; filtered and scatter views are
produced by ``where`` / indexing / ``at[...]``. All three view types share
the same attribute/assignment protocol — column reads return Polars Series
sourced from ``model.agents_df`` on CPU, and column writes go through
``Model._set_frame`` (contract-observed when enabled).

Under ``model.gpu().run()`` (0.4.4), numeric columns are **device-resident**
for the vectorized step body; the same ``where`` / column assign /
``scatter_add`` idiom applies. Host Polars is synced at step boundaries when
the contract or reporters need a CPU snapshot. ``agents.array(...)`` is
flagged as ``uncertified_mutable_borrow`` when the contract is on.

Canonical operations on a view:

* **Read** — ``view.col``, ``view.numpy('x', 'y')``, ``view.frame`` / ``view.ids``
* **Write** — ``view.col = values``, ``view.set(x=…, y=…)`` (atomic multi-column)
* **Reduce** — ``view.scatter_add(col=delta)`` (duplicate ids sum)
* **Tensor** — ``view.borrow(col)`` / ``view.commit(**cols)``

Prefer these over ``Model.update_agent_data`` / ``batch_update_agents`` and
``Population.set_agent_value`` / ``batch_update*`` (deprecated aliases).

Column types on assignment:

* Assigning to a whole column (``agents.col = value``) gives the column the
  type Polars infers for the value: a Python ``int`` gives Int64 and a
  ``float`` gives Float64, so ``agents.x = 0`` turns a Float64 column into
  Int64.
* A write through a view (``agents.where(...).col = value``) keeps the
  column's type and converts the value to it, so 2.5 written to an Int64
  column stores 2. A value the type cannot hold, such as 300 for a UInt8
  column or a string for an Int64 column, widens the column instead of
  wrapping around or failing.
* ``None`` stores nulls and keeps the column's type on either route, and so
  does ``set(col=None)`` on a view or the whole population. Later writes keep
  the type and the remaining nulls.
* ``scatter_add`` leaves a null cell null, and adding a float to an integer
  column gives a Float64 column.

These rules are the same on CPU and under ``model.gpu().run()``. A
device-resident column that receives a value of another type, or a null, is
updated on the host; its device copy is refreshed, or released while the
column holds nulls and restored once it no longer does. Assigning one
column to another (``agents.a = agents.b``) writes the column's values.

AgentList
---------

.. autoclass:: ambr.AgentList
   :members:
   :undoc-members:
   :show-inheritance:

The full population view. Lives at ``model.agents`` and acts as both the
entry point for vectorized queries and a legacy list of ``Agent`` objects.

**Vectorized usage (preferred):**

.. code-block:: python

   # Filter by predicate and update columnar state
   rich = model.agents.where(model.agents.wealth > 100)
   rich.tag = 'rich'

   # Scatter-add deltas for random id draws (duplicates sum correctly)
   recipients = model.rng.choice(model.agents.ids.to_numpy(), size=50)
   model.agents.at[recipients].scatter_add(wealth=1)

**Legacy list usage (still supported):**

.. code-block:: python

   # Indexing, iteration, append/remove — works as before
   first = model.agents[0]
   for agent in model.agents:
       agent.step()
   model.agents.append(new_agent)

FilteredAgentList
-----------------

.. autoclass:: ambr.sequences.FilteredAgentList
   :members:
   :undoc-members:
   :show-inheritance:

Returned from ``model.agents.where(...)`` or ``model.agents[mask]``.
Operates on the subset of rows matching a predicate. Writing to a column
on this view touches only the filtered agents.

ScatterAgentList
----------------

.. autoclass:: ambr.sequences.ScatterAgentList
   :members:
   :undoc-members:
   :show-inheritance:

Returned from ``model.agents.at[ids]``. Unlike a filtered view, a scatter
view can contain duplicate ids — which is the whole point for "random
recipient" style updates. Use ``scatter_add`` to accumulate deltas when
ids repeat; plain assignment falls back to last-write-wins semantics.

Features
--------

* DataFrame-backed attribute reads and writes — no sync gotchas.
* Predicate filtering via ``where(...)`` with attribute predicates or raw
  Polars expressions.
* Scatter-add for flow-of-resources updates.
* Full back-compat with legacy list-style access (indexing, iteration,
  ``append``/``remove``, ``call``/``apply``).
