Wolf-sheep predation
====================

.. meta::
   :description: Wolf-sheep predation in AMBER ABM: two agent classes whose agents are born and die during the run, on a grid with grass that grows back.

.. image:: images/wolf_sheep.gif
   :alt: Sheep and wolves moving over patches of grass, with a chart of the two counts rising and falling
   :width: 720

120 sheep and 25 wolves at the start, on a grid of 40 by 40 cells; eaten
grass is grown again after 20 steps.

The model
---------

The model follows "Wolf Sheep Predation" of NetLogo's library, in the version
with grass. Sheep and wolves walk on a square grid that wraps around at its
edges. At every step

1. each sheep walks to one of the eight cells around it, which costs one unit
   of energy, and eats the grass of the cell it reaches if the grass is
   grown, which gives it ``sheep_gain`` units; a sheep whose energy is below
   zero dies, and any other sheep gives birth with the probability
   ``sheep_reproduce``;
2. each wolf walks in the same way and eats one living sheep of the cell it
   reaches, if there is one, for ``wolf_gain`` units; it dies and gives birth
   by the same rules, with ``wolf_reproduce``;
3. grass that was eaten ``grass_regrowth`` steps ago is grown again.

A parent gives half of its energy to its young, which starts on the parent's
cell. The dead leave the model and the young join it when the step ends, so
a young acts, and can be eaten, from the next step on.

The walk differs from NetLogo's, where an animal keeps a heading and so
reaches more grass and more prey. With NetLogo's default parameters few
wolves stay alive here, so the defaults are different. The animals of a kind
act in a fixed order, and a wolf eats the youngest sheep of its cell; in
NetLogo both are drawn at random. Of the sheep that reach a cell in one step,
the oldest finds the grass.

More sheep feed more wolves, more wolves leave fewer sheep, and fewer sheep
starve the wolves: the two counts rise and fall one after the other.

The code
--------

Full code: `examples/wolf_sheep.py <https://github.com/a11to1n3/AMBER/blob/main/examples/wolf_sheep.py>`_.

``Sheep`` and ``Wolf`` are agent classes, and what they have in common is in
their base class. An animal reads and writes its own row of the agent table
as attributes: ``self.x``, ``self.y`` and ``self.energy``.

.. literalinclude:: ../../examples/wolf_sheep.py
   :pyobject: Animal

.. literalinclude:: ../../examples/wolf_sheep.py
   :pyobject: Sheep

.. literalinclude:: ../../examples/wolf_sheep.py
   :pyobject: Wolf

The grass is not an agent. ``regrow`` is an array of the model with, for
every cell, the number of steps until its grass is grown.

Keyed draws
~~~~~~~~~~~

An animal makes its random choices with ``self.draw()``, not with the
model's ``rng``. ``self.draw("walk")`` is a number from 0 up to 1 that
depends on the seed of the model, the step, the id of the animal and the
name ``"walk"``. It does not depend on what was drawn before, so an animal
makes the same choice whenever its turn comes, and the step that uses arrays
below gets the same numbers for all animals at once.

Two kinds in one list
~~~~~~~~~~~~~~~~~~~~~

``self.agents`` holds the animals of both classes, and
``self.agents.of_type(Sheep)`` lists the sheep among them. The list holds the
sheep that are in ``self.agents`` when it is made, and the young of a step
are not in the list. The model counts the animals of each kind in the same
way:

.. literalinclude:: ../../examples/wolf_sheep.py
   :pyobject: WolfSheepModel.update

Animals that die and animals that are born
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An animal that dies calls ``model.remove_agents(self)``, and a wolf passes
the id of the sheep it eats. A parent calls ``model.spawn_agents()`` with the
class, the cell and the energy of its young. Within a step both calls only
note the change: the dead are still in ``self.agents`` and in the agent
table, and the young are not. When the step ends the model first takes out
the dead and then adds the young. The young get new ids in the order of the
calls, and no later animal gets the id of a dead one.

After that the row of a dead animal has left the agent table: no later step
calls it, column reads such as ``self.agents.energy`` leave it out, and
``results.agents`` holds the animals that are alive when the run ends.
``update()`` runs after the changes are made, so it counts the living.

A sheep that starves in a step is therefore in the list until the step ends,
with an energy below zero, and a wolf must not eat it. The model leaves it
out of ``flock``.

The step
~~~~~~~~

Between the sheep and the wolves the model builds ``flock``, the ids of the
living sheep on every cell that has some, from the columns ``x``, ``y`` and
``energy``. A wolf looks its cell up there and takes the last id, which is
the youngest sheep.

.. literalinclude:: ../../examples/wolf_sheep.py
   :pyobject: WolfSheepModel.step_oop

The same step with arrays
~~~~~~~~~~~~~~~~~~~~~~~~~

``step_oop()`` calls one animal after another. ``step_vectorized()`` does the
same step with the columns of all animals of a kind at once: ``draw()`` of a
list gives one number per animal, the same numbers that the animals draw
themselves, and ``remove_agents()`` and ``spawn_agents()`` take the ids of
all the dead and the columns of all the young.

.. literalinclude:: ../../examples/wolf_sheep.py
   :pyobject: WolfSheepModel.step_vectorized

Two rules of the step depend on who comes first: the oldest sheep of a cell
finds the grass, and the oldest wolf of a cell eats its youngest sheep.
``place_on_cell`` gives every animal its place among the animals of its
cell, so the arrays follow the same rules.

``run()`` uses ``step_vectorized()``, and ``model.cpu(mode="oop").run()``
uses ``step_oop()``.

Check one step against the other
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``am.compare_modes()`` runs the model with each of the two steps, from the
same seed, and compares the agent tables after setup and after every step.
The agent table has no column for the kind of an animal, so the example
passes the ids of the wolves and the grass as ``state``:

.. literalinclude:: ../../examples/wolf_sheep.py
   :pyobject: compare

The script prints the report:

.. code-block:: text

   Reference oop, 60 steps, seed 1
     vectorized vs oop: identical after setup and all 60 steps

Run it
------

.. code-block:: bash

   python examples/wolf_sheep.py

The script prints the report of the comparison, the counts of the last steps
and the range of each count over the run. The names and defaults of the
parameters are in ``WolfSheepModel.params``.

With ``--animate`` the script also records the run with ``am.animate()`` and
writes it as one HTML file, which opens in a browser without a server:

.. code-block:: bash

   python examples/wolf_sheep.py --animate wolf_sheep.html

.. literalinclude:: ../../examples/wolf_sheep.py
   :pyobject: animate

That recording leaves trails and cues off. The grid wraps at its edges, and
the model has no :class:`~ambr.GridEnvironment`, so the call passes
``periodic=True``. That setting matters when trails are on. See
:doc:`../viewer`.

What to change
--------------

The numbers below are from the run of the picture, which has the seed 1 and
300 steps, with one parameter changed at a time. In that run there are 127
sheep and 41 wolves at step 300, and over the run between 86 and 169 sheep
and between 24 and 84 wolves.

**Take the wolves out.** With ``"wolves": 0`` the grass alone limits the
sheep: 223 of them are there at step 300.

**Let the grass grow more slowly.** With ``"grass_regrowth": 40`` there are
too few sheep to feed the wolves: with each of the five seeds 0 to 4 the last
wolf dies before step 300.

**Give the wolves less from a sheep.** With ``"wolf_gain": 10.0`` the last
wolf dies at step 57.

**Let the sheep breed faster.** With ``"sheep_reproduce": 0.08`` the wolves
gain more than the sheep: there are up to 136 wolves, and 104 sheep at step
300.

**Shrink the world.** With ``"size": 20, "sheep": 30, "wolves": 6`` the
counts are small enough for chance to end a kind: with the seed 5 the last
wolf dies at step 43.
