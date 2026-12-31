Mode comparison
===============

:func:`ambr.compare_modes` checks automatic batching, a vectorised port or a
GPU run against the Python loop. It builds a fresh model for every mode from
one model class (or factory) and one set of parameters, runs the reference
mode and each candidate mode from the same seed, and compares the agent
tables after setup and after every step. :meth:`ambr.Model.compare_modes`
does the same for the class and parameters of a model that has not been set
up or run. See :doc:`../going_faster` for a worked example.

.. code-block:: python

   import ambr as am

   class Walker(am.Agent):
       def step(self):
           self.x = self.x + self.draw("move")

   class Walk(am.Model):
       def setup(self):
           self.add_agents(100, agent_class=Walker, x=0.0)

       def step(self):
           self.agents.step()

   loop = {"device": "cpu", "mode": "vectorized", "auto_batch": False, "name": "loop"}
   report = am.compare_modes(Walk, {"seed": 3}, ["vectorized", loop], steps=10)
   for name, comparison in report.items():
       print(name, comparison.agree, comparison.agreeing_steps)

Modes
-----

A mode is a name or a dict:

* ``'oop'`` -- CPU, ``step_oop()``, automatic batching off: every agent method
  runs in Python. The default reference.
* ``'vectorized'`` -- CPU, ``step_vectorized()``, automatic batching on.
* ``'gpu'`` -- GPU, ``step_vectorized()``, automatic batching on. Needs CuPy
  and a CUDA device.
* ``{"device": ..., "mode": ..., "auto_batch": ..., "name": ...}`` -- any
  other combination; ``name`` labels it in the report.

A model whose instance approves a private GPU loop
(:meth:`~ambr.Model.approve_fast_path`) cannot be compared on GPU, because
that loop does not expose the agent table after each step.

How tables are compared
-----------------------

Rows are paired by agent id, whatever their order in each table.

* Integer, Boolean, string and other non-float values must be equal,
  including integers above 2**53 and integers stored with a different width
  or sign. These columns report no maximum error.
* Float columns must satisfy ``|candidate - reference| <= atol + rtol *
  |reference|``; with the default ``atol=0`` and ``rtol=0`` they must be
  equal. NaN matches NaN. ``ColumnDifference.max_abs_error`` is the largest
  difference among the differing agents (``inf`` when one value is NaN or
  infinite).
* List and array columns of floats must hold lists of the same length whose
  elements meet the same tolerance; their maximum error is taken over the
  differing elements. Lists of lists and structs compare exactly.
* A null matches only a null, so a null and NaN differ.
* A column stored with a different dtype in the two modes, for example
  ``Int64`` and ``Float64``, makes the step differ even when the values are
  equal; ``StepDifference.dtypes`` lists it, and its values are compared as
  above (an integer against a float from their exact difference).
* A column present in one table only, and an agent present in one table only,
  make the step differ.
* Cells of ``Object`` columns, and columns whose types are unrelated, are
  compared by value: an agent matches the agent with the same class and id
  in the other run, arrays and Polars frames compare element by element,
  lists, tuples and dicts item by item, an object whose class does not
  define ``__eq__`` by its type and attributes, and every other value with
  ``==``.
* ``state=`` arrays must have the same shape and dtype. Float arrays use the
  tolerance; other arrays must be equal. Numbers count as 0-d arrays and
  lists of numbers as arrays; other values (dicts, ragged lists, objects)
  are compared by value as above.

The reference's tables are compared after the candidate's steps, so its
``Object`` cells and ``state=`` values that are not arrays of numbers are
deep-copied when read: a later step that changes an object in place does not
change the value kept for an earlier step. The copies keep the model, its
agents and its random streams by identity. A value that cannot be copied
(for example a lock) is kept as it is, and ``report.notes`` names it. A table
without ``Object`` columns is not copied.

``columns=`` restricts the comparison to the listed columns (and ``id``).

Reading the report
------------------

:class:`~ambr.compare.ModeComparisonReport` maps each candidate name to a
:class:`~ambr.compare.ModeComparison`. ``report.agree`` is ``True`` when every
candidate matches the reference after setup and after every step. A
comparison gives the number of agreeing steps, the list of differing steps
(``0`` when the tables already differ after setup, before the first step) and
``first_difference``, a :class:`~ambr.compare.StepDifference` with the
differing columns (:class:`~ambr.compare.ColumnDifference`, with up to
``max_examples`` ``(agent_id, reference_value, candidate_value)`` examples),
dtypes, one-sided columns and agents, and differing ``state=`` keys.
``report.results`` holds the :class:`~ambr.results.RunResults` of every run.

With ``check=True`` the reference runs under ``contract="check"``:
``report.certificates`` holds its certificates,
``first_difference.reference_violations`` the monitor's violations at the
first differing step, and ``report.notes`` says when the reference drew from
a shared random stream. The notes also say when a tracer or profiler (for
example coverage or a debugger) switched automatic batching off, so that a
mode that differs from another only in ``auto_batch`` ran the same Python
loop. Likewise, when a candidate shares the same step method as the reference
on the same device and runs zero automatic batches, ``report.notes`` records
that both runs executed the Python loop along with the fallback reason.

Limits
------

The comparison tests the runs it is given; agreement for one seed and size
does not prove that two implementations agree on every input. Both
implementations must take random numbers from keyed draws
(:meth:`~ambr.agent.Agent.draw`): a shared stream is consumed in execution
order. The reference calls every agent method in Python and the report keeps
the reference's agent table after every step, so comparisons belong to small
and medium configurations.

.. automodule:: ambr.compare
   :members:
   :show-inheritance:
