Does a flock form gradually or all at once?
===========================================

.. meta::
   :description: A case study with AMBER ABM: the Vicsek model of flocking with 512 to 131,072 birds. With errors in steering, the order of small flocks changes gradually and that of large ones jumps. The jump disappears if the birds get new places in every step.

.. container:: case-facts

   **Field** Animal behaviour · **Level** Intermediate · **Data** none,
   simulated birds · **Checked against** published measurements and an exact threshold

Birds in a flock follow their neighbours, and nobody leads. In the model of Vicsek and others,
every bird flies at the same speed and turns in each step to the mean heading of all birds
within a distance of 1, with a random error [Vicsek1995]_. With large errors the birds fly in
all directions, with small ones they fly together. The *order* of the flock measures this: it
is 1 if all birds have the same heading, and about 0 if the headings are spread over all
directions. Vicsek and others found that the order grows gradually as the errors shrink.
Grégoire and Chaté simulated larger flocks and found a sudden jump [GC2004]_. This case study
repeats both findings with 512 to 131,072 birds, and then gives the birds new places in every
step, to see whether the jump remains.

**The order of small flocks changes gradually, that of large ones all at once.** If the errors
in steering grow from 0.46 to 0.48, the order of 512 birds falls from 0.42 to 0.35. The order
of 131,072 birds falls from 0.35 to 0.04. At an error of 0.47, close to the jump, a flock of
32,768 birds changes back and forth between order and disorder. While it is in order, its birds
are more crowded, and a map of the flock shows a dense band of birds across the square. If the
birds get new places in every step, no band can form, and the order changes gradually. This
holds for errors in steering. If the birds misjudge the headings of their neighbours instead,
the order jumps even without a band.

- Script: `examples/flocking.py <https://github.com/a11to1n3/AMBER/blob/main/examples/flocking.py>`_
- Notebook: `examples/flocking.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/flocking.ipynb>`_
  (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/flocking.ipynb>`__)

The model
---------

The birds fly on a square that wraps around, with two birds per unit of area and steps of
length 0.5. The error :math:`\eta` lies between 0 (none) and 1. It can enter in two ways:

- **Steering.** The bird knows the mean heading of its neighbours and misses it by a random
  angle of up to :math:`\eta` times half a turn.
- **Perception.** The bird misjudges all the headings it sees in the same direction, which
  changes at random in every step. The sum of the :math:`k` headings, as arrows of length 1,
  gets an extra arrow of length :math:`\eta k` in a random direction.

A bird counts itself among the birds it sees. All birds turn at the same time and then move
along their new headings, as in [CGGR2008]_. The order is the length of the mean of all
headings, taken as arrows of length 1. To find the neighbours, the model sorts the birds into
cells with sides of 1 and looks only into the nine cells around each bird. In the code,
``noise`` is the size of the error and ``error`` its kind:

.. literalinclude:: ../../examples/flocking.py
   :pyobject: Flock

Check: the published transitions
--------------------------------

Chaté, Ginelli, Grégoire and Raynaud measured the error at which 8,192 birds change from
disorder to order, where their order also varies most over time [CGGR2008]_. With errors in
perception they found 0.6144. In this study the order varies most at the same error, among
errors 0.0015 apart and in one run of 220,000 steps for each. At this error the order was about
0.7 for a part of the time and below 0.2 for the rest, with hardly anything in between. So with
errors in perception, 8,192 birds are enough to see the jump.

With errors in steering the change is broader at this size. The order varies most at 0.46 here,
among errors 0.01 apart, while the publication gives 0.478 ± 0.005 for the change. Its first
figure shows the errors relative to this threshold. If the threshold is taken as 0.467, the
points of that figure fall on round errors, such as 0.45, 0.46 and 0.47, and the order varies
most at 0.46 there as well. The order itself also agrees: in their longer runs of 20 million
steps, as read from their second figure, it differs by less than 0.03 from the values found
here at six errors between 0.40 and 0.50.

Larger flocks
-------------

The following figure compares flocks of five sizes, all with two birds per unit of area. With
errors in steering, the order of 512 birds falls slowly over the whole range of errors. The
larger the flock, the steeper its fall. Between 0.46 and 0.48 the order halves with 8,192
birds, and with 131,072 birds less than a fifth of it is left:

.. figure:: images/flock_order.svg
   :alt: Left, the order against the size of the steering errors for flocks of 512 to 131,072 birds. The curve of the smallest flock falls smoothly, and the curves get steeper with the size of the flock. The curve of the largest flock drops from 0.30 at an error of 0.47 to 0.07 at 0.475. Right, the same for birds that get new places in every step. With steering errors order grows gradually below 0.661. With perception errors it jumps, and between 0.585 and 0.625 it depends on the start.

   Left: the mean order after the first third of the steps, for one flock per point, which
   starts in disorder. The flocks flew for 200,000 steps (512 and 2,048 birds), 150,000,
   100,000 and 60,000 steps. Right: the mean after the first half of 6,000 steps, for both
   starts. Above the dashed lines a slight common heading fades in theory, below them it grows.

Close to the jump, a flock can be in order or in disorder at the same error. With errors of
0.47, the flock of 131,072 birds that started in disorder had an order of about 0.3 from step
20,000 to the end at step 60,000. The one that started in order had lost it by then, stayed in
disorder for another 20,000 steps and then gained an order of 0.3 as well.

Flocks of 32,768 birds change back and forth. The study followed four of them for 200,000
steps, again with errors of 0.47. Each had an order above 0.3 at some times and below 0.1 at
others. The next figure shows one of them, together with the share of its birds in the most
crowded quarter of the square. This quarter consists of the 64 boxes with the most birds, out
of 256 boxes of 8 by 8, which need not lie side by side:

.. figure:: images/flock_band.svg
   :alt: Left, the order of a flock of 32,768 birds and the share of its birds in the most crowded quarter of the square, from step 20,000 to step 200,000. Both curves change between a high and a low level at the same times. The order is about 0.3 at the high level and about 0.1 at the low one, the share about 0.55 and 0.45. Middle, a map of the birds at an order of 0.37. A dense band crosses the square from left to right, and the birds fly downwards. Right, a map at an order of 0.06, with small dense patches all over the square.

   Left: the order as a mean over 500 steps, and the crowding at the end of them. Middle and
   right: the flock at the two dashed lines, where its order was highest and lowest, with the
   order in that step. The arrow shows the mean heading, and the brightest colour stands for
   eight or more birds per unit of area.

Order and crowding rise and fall together. In the four flocks, the most crowded quarter held
55% of the birds on average while the order was above 0.3, and 45% while it was below 0.1. For
the remaining 61% of the time the order was in between, and the share was 47%. With birds at
random places it would hold 28%. So the birds are crowded in disorder as well. In the right map
they form small patches and no band. The band in the middle map covers a fifth of the square
and holds half of the birds. Solon, Chaté and Tailleur compare such bands and the thinly spread
birds around them to a liquid and its vapour, which exist side by side [SCT2015]_.

With errors in steering, bands appear only in large squares, at about the size from which the
jump is visible [CGGR2008]_. The flock of 512 birds does not have two states. At an error of
0.48, its order varies around a single most common value of about 0.4.

Birds with new places in every step
-----------------------------------

To see what a flock does without bands, the study repeats the simulation with birds that get
new random places in every step. They still follow the birds they see, but no region can stay
crowded, so no band can form. New places also dissolve the small patches and separate birds
that were neighbours a step before, so the band need not be the only cause of a difference. In
the following these birds are called mixed birds.

For mixed birds theory gives the error at which order begins. Suppose the birds have a slight
common heading. A bird sees itself and a random number of others, :math:`2 \pi \approx 6.3` on
average, so its new heading also leans slightly to the same side, by a factor that depends only
on the error. If the factor is above 1, the common heading grows. If it is below 1, it fades.
With steering errors the factor is

.. math::

   \frac{\sin \pi \eta}{\pi \eta} \; \operatorname{E}|S|,

where :math:`\operatorname{E}|S|` is the mean length of the sum of the arrows that a bird sees
if all of them point in random directions. This length is 2.38. The factor equals 1 at an error
of 0.66. With perception errors the same argument gives 0.58.

The simulation of 32,768 mixed birds agrees with both values, and the two kinds of errors
behave differently (right panel of the figure with the five sizes). With errors in steering,
the order grows gradually from zero. At errors from 0.60 to 0.65 its square falls almost along
a straight line, which reaches zero at 0.66. With errors in perception, the order jumps. Mixed
birds that start in disorder stay there at an error of 0.585 and reach an order of 0.86 at
0.575. Birds that start in order keep it up to 0.625. In between, both order and disorder last
for all 6,000 steps, and the start decides which.

With errors in steering, mixed birds become ordered at much larger errors than a flock, at 0.66
instead of about 0.47. With errors in perception there is no such difference: the order of the
flock of 8,192 birds jumps at 0.614, within the range in which the start decides the order of
mixed birds.

Aldana and colleagues found the same for networks, on which nobody has a place: the kind of
error decides whether the change is gradual or sudden [ADHKL2007]_. They concluded that flocks
with errors in steering change gradually as well. Chaté and others disagree, because the order
of large flocks jumps with both kinds of errors, even if a step is twenty times as long as the
distance at which birds see each other [CGGR2008]_. The simulations of this page fit both
results: with errors in steering, the order of mixed birds changes gradually, and that of large
flocks jumps.

What the model leaves out
-------------------------

The birds of this model see all birds within a fixed distance. Starlings do not: in flocks of a
few thousand birds, each bird interacted on average with its nearest six to seven neighbours,
whatever their distance [Ballerini2008]_. It was long believed that order appears gradually
with such neighbours. Martin and others argue that it does not, because chance alone makes the
flock separate into dense and thin regions near the transition [Martin2021]_. The model also
has no attraction between birds, so a flock on an open plane would disperse.

Run the study
-------------

.. code-block:: bash

   python examples/flocking.py --gpu --out docs/science/data/flocking.json   # needs CuPy
   python examples/flocking.py --out docs/science/data/flocking.json         # CPU
   python docs/science/make_figures.py

The record of this page was made with AMBER 0.9.2 on one NVIDIA GeForce RTX 3090, in about
twelve hours. ``--small`` runs a short version. The figures are drawn from
``docs/science/data/flocking.json``.

References
----------

.. [Vicsek1995] T. Vicsek, A. Czirók, E. Ben-Jacob, I. Cohen and O. Shochet, "Novel type of
   phase transition in a system of self-driven particles", *Physical Review Letters* 75,
   1226–1229 (1995).
   `doi:10.1103/PhysRevLett.75.1226 <https://doi.org/10.1103/PhysRevLett.75.1226>`__

.. [GC2004] G. Grégoire and H. Chaté, "Onset of collective and cohesive motion",
   *Physical Review Letters* 92, 025702 (2004).
   `doi:10.1103/PhysRevLett.92.025702 <https://doi.org/10.1103/PhysRevLett.92.025702>`__

.. [CGGR2008] H. Chaté, F. Ginelli, G. Grégoire and F. Raynaud, "Collective motion of
   self-propelled particles interacting without cohesion", *Physical Review E* 77, 046113
   (2008).
   `doi:10.1103/PhysRevE.77.046113 <https://doi.org/10.1103/PhysRevE.77.046113>`__

.. [ADHKL2007] M. Aldana, V. Dossetti, C. Huepe, V. M. Kenkre and H. Larralde, "Phase
   transitions in systems of self-propelled agents and related network models",
   *Physical Review Letters* 98, 095702 (2007).
   `doi:10.1103/PhysRevLett.98.095702 <https://doi.org/10.1103/PhysRevLett.98.095702>`__

.. [SCT2015] A. P. Solon, H. Chaté and J. Tailleur, "From phase to microphase separation in
   flocking models: the essential role of nonequilibrium fluctuations", *Physical Review
   Letters* 114, 068101 (2015).
   `doi:10.1103/PhysRevLett.114.068101 <https://doi.org/10.1103/PhysRevLett.114.068101>`__

.. [Ballerini2008] M. Ballerini and others, "Interaction ruling animal collective behavior
   depends on topological rather than metric distance: evidence from a field study",
   *Proceedings of the National Academy of Sciences* 105, 1232–1237 (2008).
   `doi:10.1073/pnas.0711437105 <https://doi.org/10.1073/pnas.0711437105>`__

.. [Martin2021] D. Martin, H. Chaté, C. Nardini, A. Solon, J. Tailleur and F. van Wijland,
   "Fluctuation-induced phase separation in metric and topological models of collective
   motion", *Physical Review Letters* 126, 148001 (2021).
   `doi:10.1103/PhysRevLett.126.148001 <https://doi.org/10.1103/PhysRevLett.126.148001>`__
