GPU backend
===========

AMBER's GPU support has two layers:

1. **Native placement (preferred for a single large run)** —
   ``model.gpu().run()`` on a ``Model`` with ordinary agent rules or explicit
   vectorized operations. AMBER batches eligible agent calls and keeps their
   numeric columns on the device until host code needs them.
   Switch back with ``model.cpu().vectorize().run()``. Private
   model-specific loops require ``approve_fast_path(evidence)`` and
   ``contract="off"`` (see :doc:`contract`).
2. **Array-module helpers** — ``get_array_module``, ``to_device``,
   ``to_host``, ``scatter_add`` for code that writes against ``xp``
   (CuPy when available, else NumPy).

Requires **NVIDIA GPU + CuPy** (not Apple Metal/MPS). Install CuPy matching
your CUDA toolkit (see :doc:`../installation` and :doc:`../going_faster`).
Polars Lazy ``engine="gpu"`` is **not** AMBER's agent GPU runtime.

The `GPU notebook <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/gpu_quickstart.ipynb>`_
runs a model with ``model.gpu().run()`` on one of Colab's GPUs, so you can
try native placement without an NVIDIA machine.

Native placement
----------------

.. code-block:: python

   import ambr as am

   class WealthModel(am.Model):
       def setup(self):
           n = int(self.p.get("n", 10_000))
           self.add_agents(n, wealth=self.rng.integers(1, 10, size=n))

       def step_vectorized(self):
           # View API writes (safe on CPU Polars and device-resident GPU columns).
           # Use the view API rather than mutating agents.array(...) on CPU,
           # where it returns a read-only snapshot.
           donors = self.agents.where(self.agents.wealth > 0)
           donors.wealth -= 1
           recipients = self.rng.choice(
               self.agents.ids.to_numpy(), size=len(donors)
           )
           self.agents.at[recipients].scatter_add(wealth=1)

   # GPU path needs NVIDIA + CuPy. Falls back to CPU vectorized without CUDA.
   model = WealthModel({"n": 100_000, "steps": 50, "seed": 0, "show_progress": False})
   if am.GPU_AVAILABLE:
       results = model.gpu().run()
   else:
       results = model.cpu(mode="vectorized").run()
   print(results.info)

For Python Agent objects, AMBER automatically batches supported rules on
both CPU and GPU (see :doc:`../going_faster`). Unbatched OOP runs
(``model.cpu(mode="oop")`` with ``step_oop()``) are CPU-only.

Mode defaults to ``vectorized``. You can also write
``model.gpu(mode="vectorized").run()`` or pass ``mode=`` / ``device=`` to
:meth:`~ambr.model.Model.run` (``run`` overrides fluent placement when both
are given).

For many short replicate runs (calibration), see :doc:`gpu_ensemble`.

In a GPU run ``self.rng`` draws on the device. It has the methods of CuPy's
``Generator`` and these methods of NumPy's, which CuPy lacks:

* ``choice`` (also with weights ``p``), ``permutation``, ``permuted`` and
  ``shuffle``;
* ``normal``, ``lognormal``, ``laplace``, ``logistic``, ``gumbel``,
  ``rayleigh``, ``weibull``, ``pareto``, ``triangular``, ``standard_cauchy``,
  ``standard_t`` and ``negative_binomial``.

They follow the same distributions as in NumPy and take the same arguments,
except that ``choice`` has no ``axis`` and no ``shuffle``. The draws differ from those of a CPU run with the same seed. ``multinomial``,
``multivariate_normal``, ``vonmises``, ``wald``, ``zipf`` and a few rarer
methods are missing. ``setup()`` runs on the CPU before the columns move to
the GPU, so it can use them.

``self.agents.<col>`` returns a :class:`~ambr.device_columns.DeviceColumn`
for each device-resident column. It supports ``len()``, ``to_numpy()``,
``to_list()``, ``sum()``, ``mean()``, ``min()``, ``max()``, ``std()``,
comparisons (``<``, ``<=``, ``>``, ``>=``, ``==``, ``!=``), arithmetic
(``+``, ``-``, ``*``, ``/``, ``//``, ``%``, ``**``, unary ``+``, ``-``,
``abs``), and bitwise logic (``&``, ``|``, ``~``).

``self.agents.array(name)`` returns a device array for every numeric column
and for Boolean columns without nulls. The array of a numeric column that
``setup()`` creates is the column itself, so a change in place changes the
agents. On CPU, ``agents.array(name)`` returns a read-only snapshot.
Boolean columns, columns with nulls and columns that a step adds are
kept on the host and copied at each call, so a change to such an array does
not reach the column: write it back with ``self.agents.name = array``. To
keep a column on the device, create it in ``setup()``, and store a flag as a
0/1 integer. A Boolean column with nulls has no device type and stays a NumPy
array; ``setup()`` can give every agent a value.

``add_agents`` and ``self.agents_df = table`` work during a GPU run. Both
copy the columns to the host and back, which takes time in a model that uses
them in every step.

``scatter_add`` and ``scatter_max`` accept every integer and float column.
Integer sums and all maxima are equal to those of a CPU run. Sums of floats
can differ in the last digits, because the GPU adds them in another order.
The 0.12.0 CUDA release checks passed with Python 3.13.18 and CuPy 14.0.1 on a Tesla T4.

Keyed random draws
------------------

.. versionadded:: 0.7.0

:func:`~ambr.gpu.make_keyed_device_rng` creates a counter-based generator for
custom GPU code. The four timed GPU benchmark models use it internally.
Each draw depends on the seed, logical step, event, agent identity, and
stream. Setup draws use a separate step from logical step zero.

Pass agent IDs to ``set_agent_keys`` to attach each draw to an identity.
Supply one ID per value, or one ID per candidate for
``choice(..., replace=False)``. Without a binding, draws use array positions.
Equal sampling priorities retain input order.

The example uses the NumPy reference backend and repeats the same step with
the IDs reversed. On CUDA, omit ``xp`` to get a generator that returns CuPy
arrays for bulk draws.

.. code-block:: python

   import numpy as np
   from ambr.gpu import make_keyed_device_rng

   rng = make_keyed_device_rng(seed=42, xp=np)
   ids = np.array([10, 20, 30])

   rng.begin_step(0)
   rng.set_agent_keys(ids)
   draws = rng.random(ids.size)

   rng.begin_step(0)
   rng.set_agent_keys(ids[::-1])
   np.testing.assert_array_equal(rng.random(ids.size), draws[::-1])

Array module
------------

An array-module abstraction over CuPy with a NumPy fallback, so device code is
portable: ``get_array_module``, ``to_device``, and ``to_host`` resolve to CuPy
when a GPU is present and fall back to NumPy when it is not.

.. automodule:: ambr.gpu
   :members:
   :undoc-members:
   :show-inheritance:
