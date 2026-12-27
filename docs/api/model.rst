Model
=====

.. automodule:: ambr.model
   :members:
   :undoc-members:
   :show-inheritance:

The Model class is the foundation of any AMBER simulation. It provides the framework for:

* Managing simulation time and execution
* Storing and updating agent data
* Recording model-level metrics
* Coordinating agent behaviors

Basic Usage
-----------

.. code-block:: python

   import ambr as am

   class MyModel(am.Model):
       def setup(self):
           # Initialize agents and environment
           pass

       def step_vectorized(self):
           # Columnar / array-native implementation
           pass

       def step_oop(self):
           # Optional tracked-Agent implementation
           pass

   # Run the model (fluent placement)
   model = MyModel({'steps': 100, 'seed': 42, 'show_progress': False})
   results = model.cpu(mode="vectorized").run()
   # results = model.gpu().run()   # vectorized lane; needs NVIDIA + CuPy

Key Methods
-----------

**Lifecycle Methods:**

* ``setup()`` - Called once at the beginning to initialize the model
* ``step_vectorized()`` - Called for vectorized CPU/GPU runs
* ``step_oop()`` - Called for CPU OOP runs with tracked Agent objects
* ``step()`` - Backwards-compatible fallback when a lane hook is not defined
* ``update()`` - Called after step() to update model state
* ``end()`` - Called once at the end of the simulation

**Ending a run early:**

* ``stop()`` - End the current ``run`` after this step, for example when the
  last infected agent has recovered. The step is recorded, ``end()`` is
  called, and ``results.info["steps"]`` gives the number of steps taken

**Data Management:**

* ``add_agents(n, agent_class=None, **columns)`` - Add ``n`` agents immediately
  and return a view of them; ``model.agents`` lists every agent of the model
* ``add_agent(agent)`` - Add a new agent to the model immediately
* ``spawn_agents(n, agent_class=None, **columns)`` - Create ``n`` agents with
  monotonic, never-reused IDs and ``step`` stamped to ``self.t``. Inside a step
  (``step`` / ``step_oop`` / ``step_vectorized``), births are buffered and
  applied once at the step boundary after staged removals; outside a step they
  apply immediately and return a view of the new agents. On pure numeric GPU
  runs (no tracked Python agent objects, nulls, or dtype widening), staged
  spawns concatenate directly on device without a per-step host Polars rebuild
* ``remove_agents(ids=None, *, mask=None)`` - Remove agents by ID, agent,
  view, sequence, array/Series, or 1-D boolean ``mask=`` (duplicates and
  already-removed IDs are ignored). Inside a step, removals are buffered and
  applied once at the step boundary before staged spawns so newborns are never
  removed by same-step masks. On pure numeric GPU runs, removals compact
  device arrays in place without a per-step host Polars rebuild. Attached
  environments and CSR networks are automatically cleaned up when staged
  removals commit
* ``flush_population_changes()`` - Apply pending staged removals (first) and
  spawns (second) immediately and return ``{"removed": r, "spawned": s}``
* ``get_agent_data(agent_id)`` - Retrieve data for a specific agent
* ``record_model(name, value)`` - Record a model-level metric

**Execution and placement:**

* ``cpu(mode=None)`` - Place the next ``run`` on CPU (optional
  ``mode='vectorized'|'oop'``); returns ``self`` for chaining
* ``gpu(mode=None)`` - Place the next ``run`` on GPU with device-resident
  columns; GPU runs are vectorized-only
* ``approve_fast_path(evidence)`` - Explicitly allow a private optimized GPU
  loop on this model instance and retain the caller-supplied evidence label;
  AMBER does not verify that label (requires ``contract="off"``)
* ``revoke_fast_path_approval()`` - Return the instance to the general runner
* ``run(...)`` - Execute the full simulation and return results.
  Accepts ``device=``, ``mode=`` and ``contract=``
* ``run_step()`` - Execute a single time step
* ``compare_modes(against=("vectorized",), **options)`` - Run fresh models
  built from this model's class and parameters in the Python loop and in
  other modes, and compare their agent tables after setup and after every
  step (see
  :doc:`compare`)

Mode defaults to ``vectorized``. Fluent placement and ``run(mode=...)`` /
``run(device=...)`` compose: kwargs to ``run`` override what
``cpu()`` / ``gpu()`` set when both are used.
