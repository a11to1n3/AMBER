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

Column types on writes:

A write never changes a value silently. When every written value converts
to the column's type exactly, the column keeps its type; otherwise the column
changes type instead of truncating, rounding or wrapping a value.

* Assigning to a whole column (``agents.col = value``) keeps the column's
  type when the value converts exactly, and otherwise gives the column the
  type Polars infers for the value. ``agents.x = 0`` keeps a Float64 column
  Float64; ``agents.f32 = 0.5`` keeps a Float32 column, but
  ``agents.f32 = 0.1`` gives Float64, since 0.1 is not exact in Float32; and
  300 written to a UInt8 column gives Int64.
* A partial write (``agents.where(...).col = value``, ``agents.at[ids].col =
  value``, ``view.set(col=value)``, an agent attribute ``agent.col = value``,
  or ``scatter_add`` / ``scatter_max``) keeps the column's type when the
  values convert exactly, and otherwise widens the column to a type that
  holds its existing values and the new ones exactly: 2.5 written to an Int64
  column gives Float64, and a Datetime in milliseconds written to a
  microsecond column keeps microseconds. When no such type exists, the write
  raises ``TypeError`` naming the column, for example for an integer written
  into a Datetime column, or a fraction written into an Int64 column that
  holds integers beyond 2**53, which Float64 cannot represent.
* Exact conversions are between Boolean, integer and float types, and
  between datetimes or durations of different units with the same time zone.
  Writes that involve other types, such as strings, lists, structs or Python
  objects, keep the type Polars chooses: a string written into an Int64
  column gives a String column, as before.
* ``None`` stores nulls and keeps the column's type on every route, including
  ``set(col=None)``. Later writes keep the type and the remaining nulls, and
  scatter reductions leave a null cell null.
* ``commit`` (the tensor lane) is the exception: it keeps the column's type
  and converts the values, so 2.5 committed to an Int64 column stores 2.

These rules are the same on CPU and under ``model.gpu().run()``. A
device-resident column that receives a value it cannot hold exactly, or a
null, is updated on the host; its device copy is refreshed, or released while
the column holds nulls and restored once it no longer does. Assigning one
column to another (``agents.a = agents.b``) writes the column's values. To
change a column's type deliberately, cast it in the agent table, for example
``model.agents_df = model.agents_df.with_columns(pl.col("x").cast(pl.Float32))``.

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
