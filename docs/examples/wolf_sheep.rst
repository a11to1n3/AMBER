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
2. each wolf walks in the same way and eats one sheep of the cell it reaches,
   if there is one, for ``wolf_gain`` units; it dies and gives birth by the
   same rules, with ``wolf_reproduce``;
3. grass that was eaten ``grass_regrowth`` steps ago is grown again.

A parent gives half of its energy to its young, which starts on the parent's
cell and acts from the next step on.

The walk differs from NetLogo's, where an animal keeps a heading and so
reaches more grass and more prey. With NetLogo's default parameters few
wolves stay alive here, so the defaults are different. The animals of a kind
act in a fixed order, and a wolf eats the youngest sheep of its cell; in
NetLogo both are drawn at random.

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

Two kinds in one list
~~~~~~~~~~~~~~~~~~~~~

``self.agents`` holds the animals of both classes, and
``self.agents.of_type(Sheep)`` lists the sheep among them. The list holds the
sheep that are in ``self.agents`` when it is made. Its ``step()`` calls each
of them that is still in ``self.agents`` when its turn comes: a sheep that
died earlier in the step is not called, and the young of a step are not in
the list. The model counts the animals of each kind in the same way:

.. literalinclude:: ../../examples/wolf_sheep.py
   :pyobject: WolfSheepModel.update

Animals that die
~~~~~~~~~~~~~~~~

An animal that dies calls ``self.remove()``. It leaves ``self.agents``, and
its row leaves the agent table: no later step calls it, column reads such as
``self.agents.energy`` leave it out, and ``results.agents`` holds the animals
that are alive when the run ends.

Animals that are born
~~~~~~~~~~~~~~~~~~~~~

``breed`` notes the cell and the energy of each young in ``self.young``, and
the model adds the young of a kind with one ``add_agents`` call after the
animals of that kind have acted. A value for every new agent is passed as a
list or an array.

.. literalinclude:: ../../examples/wolf_sheep.py
   :pyobject: WolfSheepModel.add_young

The step
~~~~~~~~

Between the sheep and the wolves the model builds ``flock``, the ids of the
sheep on every cell that has sheep, from the columns ``x`` and ``y``. A wolf
looks its cell up there and reaches the sheep itself with
``agents.by_id()``.

.. literalinclude:: ../../examples/wolf_sheep.py
   :pyobject: WolfSheepModel.step

Run it
------

.. code-block:: bash

   python examples/wolf_sheep.py

The script prints the counts of the last steps and the range of each count
over the run. The names and defaults of the parameters are in
``WolfSheepModel.params``.

What to change
--------------

The numbers below are from the run of the picture, which has the seed 1 and
300 steps, with one parameter changed at a time. In that run there are 159
sheep and 64 wolves at step 300, and over the run between 98 and 197 sheep
and between 21 and 64 wolves.

**Take the wolves out.** With ``"wolves": 0`` the grass alone limits the
sheep: 237 of them are there at step 300.

**Let the grass grow more slowly.** With ``"grass_regrowth": 40`` there are
too few sheep to feed the wolves: with four of the five seeds 0 to 4 the last
wolf dies before step 300.

**Give the wolves less from a sheep.** With ``"wolf_gain": 10.0`` the last
wolf dies at step 113.

**Let the sheep breed faster.** With ``"sheep_reproduce": 0.08`` the wolves
gain more than the sheep: there are up to 110 wolves, and 164 sheep at step
300.

**Shrink the world.** With ``"size": 20, "sheep": 30, "wolves": 6`` the
counts are small enough for chance to end a kind: with the seed 0 the last
wolf dies at step 26.
