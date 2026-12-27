Sequences
=========

.. module:: ambr.sequences

The ``sequences`` module defines AMBER's vectorized view API. The full
population lives at ``model.agents``; filtered and scatter views are
produced by ``where`` / indexing / ``at[...]``. All three view types share
the same attribute/assignment protocol — column reads return Polars Series
sourced from ``model.agents_df`` on CPU, and column writes go through
``Model._set_frame`` (contract-observed when enabled).

Under ``model.gpu().run()``, numeric columns are **device-resident**
for the vectorized step body; the same ``where`` / column assign /
``scatter_add`` idiom applies. Host Polars is synced at step boundaries when
the contract or reporters need a CPU snapshot. ``agents.array(...)`` is
flagged as ``uncertified_mutable_borrow`` when the contract is on.

The main operations on a view:

* **Read** — ``view.col``, ``view.numpy('x', 'y')``, ``view.frame`` / ``view.ids``
* **Write** — ``view.col = values``, ``view.set(x=…, y=…)`` (several columns)
* **Reduce** — ``view.scatter_add(col=delta)`` (duplicate ids sum)
* **Draw** — ``view.draw(event, index=0)`` (keyed uniform array matching :meth:`ambr.Agent.draw`)
* **Tensor** — ``view.borrow(col)`` / ``view.commit(**cols)``

``view.draw(event, index=0)`` returns a ``float64`` NumPy array on CPU (or a
CuPy array during ``model.gpu().run()``) aligned to the view's IDs, matching
``agent.draw(event, index=index)`` bit-for-bit at the same seed and step.
Because draws depend only on ``(model._keyed_seed, model.t, id, event, index)``,
filtered views, non-contiguous IDs after ``remove_agents()``, and OOP vs.
vectorized runs agree without importing internal helpers.

Prefer these over ``Model.update_agent_data`` / ``batch_update_agents`` and
``Population.set_agent_value`` / ``batch_update*``, which are older names.

``view.set(x=…, y=…)`` writes all its columns in one table update when no
value is a Polars expression. A Polars expression as a value, as in
``agents.set(w=pl.col("w") * 0.99)`` or ``agents.w = pl.col("w") * 0.99``, is
evaluated over the view's rows, so ``pl.col("w").mean()`` on a
``where(...)`` view is the mean over that view. When the view holds every
agent in table order, as ``model.agents`` does unless its list was
reordered, AMBER evaluates the expression with one ``with_columns`` over the
agent table; for other views it first selects the view's rows by id. A row
where the expression gives null keeps its value; write ``None`` to store
nulls. When any value passed to ``set()`` is an expression, ``set()``
writes the columns one at a time in argument order, so in
``agents.set(w=pl.col("w") + 1, v=pl.col("w") * 2)`` the value of ``v`` is
twice the new ``w``.

Column types on writes:

A write never changes a value silently. When every written value converts
to the column's type exactly, a write of values keeps the column's type;
otherwise the column changes type instead of truncating, rounding or
wrapping a value.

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
  Lists and Arrays of these types follow the same rules element by element:
  ``[2.5]`` written to a List(Int64) column gives List(Float64), and a
  partial write of ``[2**53 + 1]`` to a List(Float64) column raises
  ``TypeError``. When a partial write or new agents widen an Array column, it
  stays an Array if every new list has its width, and becomes a List column
  if not, for example for an empty list.
  Writes that involve other types, such as strings, structs, Python objects,
  lists of these, or lists nested to another depth, keep the type Polars
  chooses: a string written into an Int64 column gives a String column, as
  before.
* ``None`` stores nulls and keeps the column's type on every route, including
  ``set(col=None)``. Later writes keep the type and the remaining nulls, and
  scatter reductions leave a null cell null.
* ``commit`` (the tensor lane) is an exception: it keeps the column's type
  and converts the values, so 2.5 committed to an Int64 column stores 2.
* A Polars expression gives the column the type Polars finds for the
  expression's values together with the column's values when that type holds
  the values that rows keep and the new values exactly: ``pl.lit(1.0)``
  written to an Int64 column gives Float64, while ``1.0`` keeps Int64. When
  that type would change a value, for example Float64 for an Int64 column
  holding integers beyond 2**53, or Int64 for a Datetime column, the column
  takes the type that a partial write of the new values gives it, and the
  write raises ``TypeError`` when no type holds both. When the expression
  gives a value for every row, only the new values must fit.
* Values written one by one are written together without changing any of
  them: agent attributes set before the agent table is next read, and the
  items of a Python list assigned to a view or passed to ``add_agents``. They
  take the type Polars infers for them when it holds every value, and
  otherwise the first type that holds them all exactly, so ``np.int64(1)``
  and ``2.5`` give Float64 and ``2**53 + 1`` and ``4.0`` give Int64; when no
  type holds them, as for ``2**53 + 1`` and ``2.5``, reading the table (or
  the assignment) raises ``TypeError`` and the table keeps its values.
* New agents keep the type of a NumPy array or Polars Series passed to
  ``add_agents``. When their values meet an existing column of another type,
  in ``add_agents`` or ``add_agent``, the column keeps its type if the values
  convert to it exactly and otherwise widens as a partial write does; when
  no type holds the old and the new values exactly, the call raises
  ``TypeError`` and adds no agents.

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
entry point for vectorized queries and a list of ``Agent`` objects.

**Vectorized usage (preferred):**

.. code-block:: python

   # Filter by predicate and update columnar state
   rich = model.agents.where(model.agents.wealth > 100)
   rich.tag = 'rich'

   # Scatter-add deltas for random id draws (duplicates sum correctly)
   recipients = model.rng.choice(model.agents.ids.to_numpy(), size=50)
   model.agents.at[recipients].scatter_add(wealth=1)

**As a list of agents:**

.. code-block:: python

   # Indexing, iteration and append, as on a Python list
   first = model.agents[0]
   for agent in model.agents:
       agent.step()
   model.agents.append(new_agent)

   # A random agent, drawn with model.rng
   other = model.agents.random_agent()

**Agents of one class:**

.. code-block:: python

   import ambr as am

   class Sheep(am.Agent):
       def setup(self):
           self.energy = 5

   class Wolf(am.Agent):
       def setup(self):
           self.energy = 1 + self.id

       def hunt(self):
           self.energy += 2

   class Meadow(am.Model):
       def setup(self):
           self.hungry = []
           self.add_agents(3, agent_class=Sheep)
           self.add_agents(2, agent_class=Wolf)

       def step(self):
           wolves = self.agents.of_type(Wolf)
           wolves.hunt()                              # a method of the class
           hungry = wolves.where(wolves.energy < 8)   # a column of the view
           self.hungry.append(len(hungry))

   model = Meadow({"steps": 2, "seed": 0, "show_progress": False})
   model.run()
   print(model.hungry)   # [2, 0]

``of_type(AgentClass)`` returns a view of the agents that are instances of
the class, the agents of its subclasses included, in the order of the list.
It is a view like the one ``where`` returns: its columns can be read and
written, and it can be iterated, counted and narrowed with ``where``. A
method call on it calls the method on its agents, also when the first agent
of ``model.agents`` is of another class, and a call on an empty view reaches
no agent. ``view.of_type(AgentClass)`` keeps the order and the selection of
``view``. Rows made by ``add_agents(n)`` without ``agent_class`` have no
agent object and belong to no class.

The list keeps the classes of its agents between calls, so ``of_type`` reads
the agents again only after an agent was added or removed, or the class or
the id of an agent was assigned.

**Removing agents:**

``model.agents.remove(agent)`` on a model's own list does what
``agent.remove()`` does (:meth:`ambr.Agent.remove`): the agent leaves every
list of the model and the agent table. On a list that is not
``model.agents``, ``remove(agent)`` shortens that list only, and so do
``pop()`` and ``clear()`` on every list. Agent lists do not take ``del``.
A list whose agents have all left it is empty: its columns have no values and
a column write to it changes no agent.

A method call on a list's agents, such as ``agents.step()``, calls the
agents that the list holds when it starts, in their order then. An agent
taken out of the list before its turn is not called and no other agent loses
its turn; an agent put back before its turn keeps that turn. An agent new to
the list, for example one that ``model.add_agents`` makes during the call, is
called from the next call on.
``model.activate_agents(...)`` and ``model.stage_agents(...)`` call the
agents that the model has when they start, without those removed before
their turn.

FilteredAgentList
-----------------

.. autoclass:: ambr.sequences.FilteredAgentList
   :members:
   :undoc-members:
   :show-inheritance:

Returned from ``model.agents.where(...)``, ``model.agents[mask]``,
``model.agents.of_type(AgentClass)`` and ``model.add_agents(...)``.
Operates on a subset of the rows. Writing to a column on this view touches
only its agents.

The view holds the ids of its agents from the moment it is made: an agent
added later is not in it, and an agent removed with ``agent.remove()``
leaves it. A method call on a view runs one Python call per agent, except on
a view of every agent of ``model.agents`` in list order, such as the result
of a model's first ``add_agents`` call, where the call is batched as on
``model.agents``.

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
* List-style access (indexing, iteration, ``append``/``remove``,
  ``call``/``apply``).
* Views of one agent class with ``of_type(AgentClass)``.
