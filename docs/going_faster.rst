Going faster (lanes)
====================

Use the same model with ``model.run()``, ``model.vectorize().run()``, or
``model.gpu().run()`` on NVIDIA CUDA. Define ordinary ``setup()`` and
``step()`` methods and call ``self.agents.step()`` or
``self.activate_agents()`` to run the agents' rules.
The default CPU run already uses automatic batching. ``vectorize()``
selects the vectorized mode explicitly and preserves the selected device.
The default mode uses ``step_vectorized()`` when defined, then ``step()``,
then a standalone ``step_oop()``. When you set ``cpu(mode="oop")``, AMBER
uses ``step_oop()`` first. Both devices can batch supported Python agent rules.

Check this machine
------------------

.. code-block:: python

   import ambr as am
   am.print_status()
   print(am.recommend(100_000))          # single large run
   print(am.recommend(1_000, ensemble=True))  # many short runs / calibration

OOP activation (optional)
-------------------------

For tracked Python agents, use thin Mesa-inspired activation helpers
(:mod:`ambr.scheduling`) — they do **not** change vectorized semantics::

   def step_oop(self):
       self.activate_agents(mode="random")   # sequential | random | simultaneous

Vectorized models should keep order inside ``step_vectorized`` (or use
:func:`~ambr.scheduling.shuffled_ids`). Activation helpers are **not** a
schedule-proof; see :doc:`api/contract`.

CPU acceleration with Numba (great on Mac)
------------------------------------------

Modern Macs have **no CUDA** and AMBER does **not** use Apple Metal/MPS.
The GPU lane requires **NVIDIA + CuPy** (``pip install 'ambr[gpu]'`` or a
CUDA-matched wheel). On a machine with NVIDIA and CuPy, re-run the GPU
samples with::

   python scripts/run_gpu_claims.py --quick

For CPU speed on Mac / no-CUDA machines, install Numba (optional ``perf`` extra)::

   pip install 'ambr[perf]'
   # or: pip install numba

When ``HAS_NUMBA`` is true, AMBER JIT-compiles:

* ``scatter_add`` accumulations
* subset column writes (``view.col = ...`` / ``set`` on filtered views)

Your vectorized model code does **not** change — acceleration is automatic.
``am.print_status()`` reports whether Numba is active.

For custom array kernels, reuse the same optional stack::

   from ambr.performance import HAS_NUMBA, jit  # no-op decorator if missing

   @jit(nopython=True, cache=True)
   def my_kernel(x, y):
       ...

Lane 1 — OOP (AgentPy-shaped)
-----------------------------

On CPU and GPU, AMBER automatically batches agent methods that read and
write only the agent's own fields, in sequential activation and method
broadcasts over a homogeneous tracked population. The fields are Int64,
Float64 or Boolean columns, and the method can use ``if``, ``elif`` and
``else``, local variables, ``and``, ``or``, ``not``, conditional expressions,
comparisons (chained ones too), the operators ``+``, ``-``, ``*``, ``/``,
``//`` and ``%``, ``abs()``, ``min()`` and ``max()``, and integer, float and
Boolean constants:

.. code-block:: python

   class Person(am.Agent):
       def step(self):
           if self.wealth > 0.5:
               self.wealth = self.wealth * 0.99
           else:
               self.wealth = self.wealth + 0.1

One transfer between agents also batches. The method tests one of its own
integer fields with ``>``, draws one agent with ``self.model.random.choice``
from a list of every agent of the sweep in that order, adds a positive
integer constant to that agent's field and subtracts the same constant from
its own:

.. code-block:: python

   import ambr as am

   class Person(am.Agent):
       def setup(self):
           self.wealth = 1

       def step(self):
           if self.wealth > 0:
               other = self.model.random.choice(self.model.everyone)
               other.wealth += 1
               self.wealth -= 1

   class Gift(am.Model):
       def setup(self):
           self.add_agents(64, agent_class=Person)
           self.everyone = list(self.agents)

       def step(self):
           self.agents.step()

   Gift({"seed": 1, "steps": 1}).run()

The pass walks the agents in order, draws only for agents that pass the test,
and writes the column once. It leaves the same wealth and the same
``random.Random`` state as the Python loop. It does not run for fewer than
64 agents, when ``model.random`` is not a ``random.Random`` whose ``choice``
and ``randrange`` are the originals, when the list is not those agents in
that order, while a contract monitor is recording, or on a GPU run.

A batch writes each field only for the agents that assign it, and gives the
same agent table and the same values on the agent objects as the Python loop.
A batch that writes a field for every agent stores the new values on the
agent objects when code next reads or changes an agent's attributes through
the agent (``vars(agent)``, ``agent.__dict__``, assignment, deletion,
copying, pickling) and at the end of the run; until then attribute reads
return them from the agent table. A dict kept from an earlier
``vars(agent)`` call shows them after that.
Where Python would compute something other than an Int64 or Float64 column
operation, that sweep runs in the Python loop instead: when some agent
divides by zero (Python raises ``ZeroDivisionError``), when an integer result
leaves the Int64 range (Python integers grow), when an integer beyond 2**53
is compared with a float or divided with ``/``, or when a value's type differs from its column's, such as an
``int`` assigned to a Float64 field. The original Python loop also handles
other methods, including other transfers between agents, shared random draws,
and methods with custom attribute access. Monitoring and debuggers retain the
Python calls.
Inspect ``results.info["auto_batch"]`` for the number of batches and agent
calls replaced, or use ``run(auto_batch=False)`` to compare with the loop.
Its ``"fallbacks"`` list names each agent method that ran in the Python loop
and says why. A method ``give`` that ends with
``self.model.agents.by_id(0).wealth += 1`` gets this entry after three steps
over 1,000 agents:

.. code-block:: text

   {'class': 'Person', 'method': 'give', 'file': '/path/to/model.py', 'line': 15,
    'kind': 'write_outside_agent',
    'reason': "The method sets wealth on another agent or object. Batched methods
               only update the agent's own fields.",
    'reason_line': 18, 'sweeps': 3, 'agent_calls': 3000}

``line`` is the first line of the method (of the decorated function when a
decorator wraps it). ``reason_line`` is the line that
kept it out of a batch, or ``None`` when the cause lies outside the method,
such as the activation order. ``sweeps`` and ``agent_calls`` count the
sweeps that ran in the Python loop for that reason. ``kind`` is one of:

* ``write_outside_agent``: the method sets a field of another agent, of the
  model, or a global variable, or assigns an item of a container held by the
  model, such as ``self.model.counts[k] += 1``.
* ``shared_random``: the method draws from a stream shared by all agents, such
  as ``self.model.random``, and is not the one-partner gift above; use keyed
  draws instead.
* ``unsupported_operation``: the method contains a construct that no batched
  form has, such as a call to a function other than ``abs()``, ``min()`` and
  ``max()``, a loop, a ``match`` statement, the ``**`` operator, a string
  constant, a local variable that some agents have not assigned, an attribute
  of another object, or parameters besides ``self``, or a decorator wraps it.
* ``too_few_agents``: the sweep covers fewer than 64 agents.
* ``activation_order``: random or simultaneous activation.
* ``call_arguments``: the call passes arguments to the method.
* ``agent_selection``: the call runs on a selection such as ``where(...)``
  or on an agent list other than ``model.agents``.
* ``partner_list``: the exchange above draws from a model list that is not
  the agents of the sweep in sweep order.
* ``contract_check``: ``run(contract=...)`` records every call.
* ``debugger``: a debugger, tracer, profiler or coverage tool is active.
* ``custom_attribute_access``: the agent or model class changes attribute
  access, the class provides the method through ``__getattr__``, an agent
  replaces the method, or the class itself defines an updated field, for
  example as a class attribute.
* ``mixed_classes``: the sweep contains agents of more than one class.
* ``agent_table``: the agent list and the agent table rows differ, for
  example after sorting the list.
* ``column_data``: in that step a field is not a non-null Int64, Float64 or
  Boolean column, a value's type differs from its column's or between agents
  (as in ``max(0, self.x)`` with a Float64 ``x``), an integer beyond 2**53
  is compared with a float or divided with ``/``, ``//`` or ``%`` meets a float, or the ``%`` test of an
  integer update meets a negative value.
* ``integer_overflow``: an integer result would leave the Int64 range.
* ``division_by_zero``: some agent divides by zero; the Python loop raises
  ``ZeroDivisionError`` at that agent.

AMBER inspects each method once and records reasons only while
``auto_batch`` is on. The list does not change which sweeps batch, and
``results.save()`` keeps it.

Before a sweep batches, AMBER checks every agent object: its class, its
``id`` and ``model``, that no instance attribute replaces the method, and
that no updated field holds a callable. Later sweeps over the same agents
reuse these checks until the agent list or the ids in the agent table
change, or until an agent changes through attribute assignment or deletion:
a new instance attribute, a callable value, or a new ``id``, ``model``,
``__class__`` or ``__dict__``. Writes that bypass the agent's own
``__setattr__``, such as ``object.__setattr__(agent, name, value)`` or
``agent.__dict__[name] = value``, are not seen by a later sweep; assign the
attribute on the agent instead.

A condition can also compare a keyed draw with a constant, such as
``self.draw("move", index=2) < 0.45``; AMBER generates the same keyed draws
on the host for CPU and GPU runs. Bounded random walks batch as well when the
positions are Float64 columns. The two axes below use independent draw keys:

.. code-block:: python

   import ambr as am

   class Walker(am.Agent):
       def step(self):
           self.x = max(0.0, min(100.0, self.x + (self.draw("x") * 2.0 - 1.0)))
           self.y = max(0.0, min(100.0, self.y + (self.draw("y") * 2.0 - 1.0)))

   class Walk(am.Model):
       def setup(self):
           self.add_agents(1_000, agent_class=Walker, x=50.0, y=50.0)

       def step(self):
           self.agents.step()

   model = Walk({"seed": 42, "steps": 50})
   results = (model.gpu() if am.GPU_AVAILABLE else model.vectorize()).run()
   print(results.info["auto_batch"])

Use the same model with ``gpu().run()`` on NVIDIA with CuPy. AMBER keeps
batched columns on the device across steps until a host read, an agent-state
snapshot, or teardown needs the data.

A method whose body only pushes own fields or constants into an
:class:`ambr.Memory`, such as ``self.prices.push(self.price)``, batches as one
vectorized push per memory; see :doc:`api/memory`.
See :doc:`from_agentpy` for the OOP API.

Methods that run in the Python loop
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Call agent methods through ``self.agents.step()`` (with any method name),
``self.agents.call("name")`` or ``self.activate_agents(...)`` rather than
``for agent in self.agents: agent.step()``. AMBER batches only calls made
through these, and for a method it leaves to the Python loop it holds the
agent columns the method uses while the call runs. A hand-written loop gets
neither: each attribute read and write in it goes through the agent table
and its queue of pending writes.

A call holds columns when it covers at least 64 agents and at least an
eighth of the model's agent list. It holds the columns of numbers, Booleans
and strings that the method's code names, including other methods of the
class that it calls and the base-class methods that ``super()`` reaches,
in one dict per column. Reading a held column is a dict lookup, and when
the call ends each changed value is queued as the write it stands for. The
call keeps a record of the writes that left a value as the column held it
(``x = x``, or a value written and set back) until the next flush: code that
changes the agent table before then queues them first, so they put the value
back, as queued writes do.
``activate_agents()`` holds columns in each phase it calls (``step``, and
then ``advance`` in simultaneous mode). The final agent table, the values on
the agent objects and what each agent reads are the same as when every write
is queued on its own.

The hold ends before code that needs the agent table or the pending writes,
and the rest of the call reads and writes one value at a time. That code
includes:

* reads of the agent table or of a column through a view, such as
  ``self.model.agents.wealth`` or ``self.model.agents_df``;
* changes to the agent table, the agent list or an agent class;
* writes of ``id``, ``model``, ``__class__`` or ``__dict__``, and attribute
  deletions;
* reads and writes of a held column on objects the call did not load, such
  as copies of agents.

Columns are not held while a contract monitor watches the run (for example
under ``run(contract="check")``) or on a GPU run. They are also not held for
agent classes that define ``__eq__`` or ``__hash__``, for models that
override ``_queue_write``, or for a column while an agent holds a callable
under its name.

On an Apple M2 Pro, the ``if``/``else`` rule above runs 20 steps over 100,000
agents in 3.1 s as a ``for`` loop. With ``run(auto_batch=False)`` it runs in
1.0 s through ``self.agents.step()`` and in 1.1 s through
``self.activate_agents("sequential")``; with batching, both calls take
0.17 s, of which agent creation takes most. All five runs give the same final
agent table.

Lane 2 — Vectorized column operations
---------------------------------------

You can write column operations directly in ``step()`` or supply a dedicated
``step_vectorized()`` hook. The view API includes
``where``, column assignment, and ``scatter_add``. Do **not** mutate
``agents.array(...)`` in place — that returns a read-only snapshot on the CPU
Polars path, and NumPy before 1.23 shuffles it in spite of that::

   donors = self.agents.where(self.agents.wealth > 0)
   donors.wealth -= 1
   recipients = self.rng.choice(self.agents.ids.to_numpy(), size=len(donors))
   self.agents.at[recipients].scatter_add(wealth=1)

For models with both hooks, use ``model.cpu(mode="oop")`` to select
``step_oop()`` explicitly.

Use this for almost all CPU models above a few thousand agents.

Lane 3 — Tensor (dense NumPy kernels)
-------------------------------------

When a step is interaction-heavy (O(N²) distances, etc.)::

   x, _ = self.agents.borrow("x")
   y, _ = self.agents.borrow("y")
   # ... pure NumPy ...
   self.agents.commit(x=new_x, y=new_y)

See :doc:`api/tensor_lane` and ``examples/flocking_tensor.py``.

Lane 4 — GPU
------------

You can try this lane on one of Colab's GPUs, without an NVIDIA machine of
your own: the
`GPU notebook <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/gpu_quickstart.ipynb>`_
runs a wealth model with ``model.run()`` and with ``model.gpu().run()``,
compares the two results and times both.

Requires an **NVIDIA GPU + CuPy** (not Apple Metal/MPS). Install the GPU extra
(or a CUDA-matched CuPy wheel)::

   pip install 'ambr[gpu]'
   # if needed: pip install cupy-cuda12x   # match your toolkit

Then either:

**A. Single large run — vectorized view-API model (preferred)**::

   import ambr as am
   model = MyVectorizedModel(
       {"n": 1_000_000, "steps": 50, "seed": 0, "show_progress": False}
   )
   if am.GPU_AVAILABLE:
       results = model.gpu().run()
   else:
       results = model.cpu(mode="vectorized").run()
   # Optional private GPU loop. AMBER does not monitor it.
   # model.approve_fast_path("my-label").gpu().run(contract="off")
   #
   # approve_fast_path records the label you pass. A private loop also
   # needs contract="off". AMBER does not check that the private loop
   # matches a reference run.
   # On NVIDIA hardware:
   #   python scripts/run_gpu_claims.py --quick

**B. Array-kernel model —** :class:`~ambr.lanes.ArrayKernelModel`::

   import ambr as am

   class Drift(am.ArrayKernelModel):
       def init_state(self, xp, n, rng, p):
           return {"x": rng.random(n, dtype=xp.float32)}

       def step_state(self, xp, state, rng, p):
           state["x"] = state["x"] + float(p.get("dx", 0.01))
           return state

       def metrics(self, xp, state):
           return {"mean_x": float(am.to_host(state["x"].mean()))}

   res = Drift({"n": 1_000_000, "steps": 100, "seed": 0}).run()
   print(res.info)   # shows array_module / device
   print(res.model.tail(3).to_dicts())

``ArrayKernelModel`` runs on **NumPy** if no GPU is present (automatic fallback).

**C. Many short runs (calibration) —** :class:`~ambr.gpu_ensemble.GPUEnsembleRunner`::

   from ambr.gpu_ensemble import GPUEnsembleRunner, BatchedWellMixedSIR
   runner = GPUEnsembleRunner(BatchedWellMixedSIR())
   traj = runner.run(n_agents=10_000, steps=50, params={"beta": betas, ...})

Check a batched or GPU run against the Python loop
--------------------------------------------------

Automatic batching, a hand-written ``step_vectorized()`` and a GPU run must
leave the same agent table as the Python loop. :func:`ambr.compare_modes` (or
:meth:`ambr.Model.compare_modes`) builds a fresh model for each mode from the
same parameters and seed, runs the reference mode ``'oop'`` (every agent
method in Python, ``auto_batch=False``) and each candidate mode, and compares
the agent tables after setup and after every step:

.. code-block:: python

   import ambr as am

   class Person(am.Agent):
       def step(self):
           if self.draw("earn") < 0.25:
               self.wealth += 1

   class WealthModel(am.Model):
       def setup(self):
           self.add_agents(200, agent_class=Person, wealth=1)

       def step(self):
           self.agents.step()

   modes = ["vectorized", "gpu"] if am.GPU_AVAILABLE else ["vectorized"]
   report = WealthModel({"seed": 7}).compare_modes(against=modes, steps=20)
   print(report)
   assert report.agree

When a mode differs, the report names the first step after which the tables
differ, each differing column with the number of agents and an example agent,
and the largest error of float columns. For a vectorised port that drops the
``wealth > 0`` guard of the Python rule::

   Reference oop, 10 steps, seed 7
     vectorized vs oop: agree in 2 of 10 steps; first difference after step 3: column 'wealth': 12 agents; e.g. agent 9: 0 vs -1; column 'spent': 12 agents, max error 0.1; e.g. agent 9: 0.2 vs 0.30000000000000004

Integer, Boolean and string columns must match exactly; float columns accept
``atol=`` and ``rtol=``. A column stored with another dtype or present in one
mode only, and an agent present in one mode only, also count as differences.
Both implementations must take random numbers from keyed draws
(``self.draw(...)``): a shared stream such as ``self.model.random`` is consumed
in execution order, so the modes cannot agree. ``check=True`` also runs the
reference under ``contract="check"`` and notes a shared stream in
``report.notes``. The reference calls every agent method in Python and the
report keeps its agent table for every step, so compare small and medium
configurations. See :doc:`api/compare`.

Rule of thumb
-------------

* **N ≲ 2k** — OOP is fine
* **2k–500k** — vectorized (``cpu(mode="vectorized")``)
* **dense interactions** — tensor
* **N ≳ 1M view-API or array math** — ``model.gpu().run()`` / ``ArrayKernelModel``
* **B≫1 calibration** — GPU ensemble helpers above

``am.recommend(n)`` encodes that heuristic.

Many large runs in one process
------------------------------

A model and its agents refer to each other, so Python frees a finished model
when its garbage collector runs, not when the last variable is deleted. In a
loop over models with large tables, several finished models can be in memory
at the same time. Call the collector after each run::

   import gc

   for seed in range(20):
       results = Epidemic({"n": 5_000_000, "seed": seed}).run()
       sizes.append(results.info["steps"])
       gc.collect()
