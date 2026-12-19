Can chance alone drive the lynx cycle?
======================================

.. meta::
   :description: A case study with AMBER ABM: predators and prey simulated one by one keep cycling where the classical equations settle down, as theory predicts, but the cycles are far smaller and less regular than those of the Canadian lynx.

.. container:: case-facts

   **Field** Ecology · **Level** Intermediate · **Data** Canadian lynx,
   1821–1934 · **Checked against** linear noise theory

The number of lynx trapped in the Mackenzie River district of Canada rose and
fell about every ten years from 1821 to 1934 [EN1942]_. The simplest equations
for a predator, a prey and limited room do not cycle: every swing dies out.
McKane and Newman showed that this comes from averaging [MN2005]_. If
predators and prey are individuals that are born and die at random, the same
rules give cycles that never end, and they concluded that further biological
mechanisms "may not be necessary" to explain cycles in real populations. This
case study simulates their model, checks it against theory, and puts the
conclusion to the test on the lynx.

In the simulation, chance keeps the cycle going, but it does not give the cycle
of the lynx. The lynx catch varied 179-fold. In a patch with as many predators
as lynx were trapped in the best year alone, the logarithm of the number of
predators varies 61 times less than that of the lynx. With the best of 8,257 other sets of
rates for birth, death and hunting it still varies 6.8 times less. The lynx cycle also
keeps its rhythm longer than 98% of the simulated ones.

- Script: `examples/lynx_cycles.py <https://github.com/a11to1n3/AMBER/blob/main/examples/lynx_cycles.py>`_
- Notebook: `examples/lynx_cycles.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/lynx_cycles.ipynb>`_
  (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/lynx_cycles.ipynb>`__)

The model
---------

A patch has :math:`n` places. Each is empty or holds one prey or one predator.
In every step the places of a patch meet in random pairs:

- a prey that meets an empty place fills it with offspring with probability 0.1;
- a predator eats the prey it meets with probability 0.12, and in five of six
  cases its own offspring takes the place of the prey.

Then each predator dies with probability 0.01. With ten steps to a unit of
time, these are the rates of McKane and Newman's figures.
Two places meet regardless of where they are in the patch, so the model has no
space. Every place is one agent, and the number of its patch is its position in
the table, so one model holds hundreds of separate patches:

.. literalinclude:: ../../examples/lynx_cycles.py
   :pyobject: PredatorPrey

Cycles that do not die out
--------------------------

In a patch without end, the shares of predators and prey follow the averages of
these rules. They swing with a period of about 21 time units and settle at 41%
predators and 10% prey. The mean over 500 simulated patches of 3,200 places
does the same, and stays within 0.006 of the averaged equations for the whole
run. A single patch does not settle:

.. figure:: images/lynx_patch.svg
   :alt: Left, the share of predators over 400 time units. The averaged equations and the mean of 500 patches swing a few times and settle at 0.41, while a single patch keeps swinging irregularly. Right, the power of the predators' swings against the frequency, with the simulation on the theoretical curve, which has a peak near 0.047.

Births, deaths and meetings come in whole numbers and at random, so every
step pushes the patch a little away from the balance. The balance pulls it back
in a spiral, which favours pushes that come in the rhythm of the spiral, as on
a swing. For large :math:`n` this can be calculated, as McKane and Newman did for
events that happen one by one in continuous time [MN2005]_. The same calculation
for the steps of this simulation is as follows. Let :math:`J` be
the matrix that carries a small distance from the balance through one step, and
:math:`B/n` the covariance of the random push in a step. The power at frequency
:math:`f` is then the first diagonal element of

.. math::

   \frac{\Delta t}{n}\,(e^{i\omega} - J)^{-1}\, B\, (e^{i\omega} - J)^{-\dagger},
   \qquad \omega = 2\pi f \Delta t.

``step_noise`` in the script works out :math:`B` for the random pairing of the
simulation. The right panel compares the result with 500 patches. Both have
their peak near a period of 21 time units, and the total power in the range shown is
2.7% above the theory.

Larger patches, smaller cycles
------------------------------

The random pushes of many places partly cancel, so the size of the cycle falls
with the size of the patch. In theory the standard deviation of the predators'
number, divided by its mean, is :math:`2.74/\sqrt{n}`. From 1,600 places on the
simulation is within 2.1% of this. Smaller patches swing more than the theory
for large ones says, by 5% at 800 places and 11% at 400, measured in the patches
that kept both species. Small patches can lose
their predators or their prey for good. Within 700 time units, about 33
cycles, this happened in 0.1% of the patches of 800 places, 17% of those of
400, 98% of those of 200 and all of those of 100:

.. figure:: images/lynx_sizes.svg
   :alt: Left, the relative standard deviation of the number of predators against the number of places per patch on logarithmic scales, with the simulation on a theoretical line that falls like one over the square root. Right, the share of patches that lost their predators or prey, falling from one for 100 and 200 places to zero for 1,600 and more.

The lynx
--------

One cycle of the lynx took 9.6 years on average: the record is most like itself 48
years, or five cycles, later. The simulated predators were therefore recorded every 2.2
time units, so that one cycle of the equations takes 9.6 records, and each simulated
record was cut to 114 "years". The period is set in this way and is not a result. The
size of the swings and the memory of the rhythm are results:

- **Size.** The standard deviation of :math:`\log_{10}` of the lynx record is
  0.556. In patches of 400 places the median is 0.068, and in larger patches it
  is smaller still.
- **Rhythm.** A cycle driven by chance slowly forgets when its peaks are due. To see
  how fast, each record is compared with itself one to five cycles later. For the
  lynx the correlation is 0.61 after one cycle and still 0.36 after five. For patches
  of 3,200 places the medians are 0.36 and 0.17, and after five cycles the lynx lie above
  98% of the simulated records.

.. figure:: images/lynx_record.svg
   :alt: Left, the logarithm of the lynx catch around its mean from 1821 to 1934, with swings of about one unit up and down, and a simulated record of the same length that is almost flat on the same scale. Right, the correlation of the records with themselves 0 to 57 years later. That of the lynx swings with a period of nearly ten years and still reaches 0.36 after 48 years, above the range of the simulated records, whose median is almost flat after two cycles.

The size of the patch changes little: after five cycles the lynx lie above 97% to 98% of the
simulated records for patches of 400 to 12,800 places, and above 95% to 99% if births are
five times and hunting two times slower.

Other rates can give a more regular cycle, but not a large one. The theory for large patches
gives both without a simulation, so the study applies it to 20,000 sets of rates drawn at
random between 0.01 and 1. Of these, 8,257 have a balance with a cycle, and in 994 of them the
cycle should keep its rhythm at least as long as that of the lynx. The size is a different matter. In
1904 alone, 6,991 lynx were trapped, so there were at least that many. In a patch with 6,991
predators, the standard deviation of :math:`\log_{10}` is at most 0.081 for all these sets of
rates and 0.0091 for the rates of the simulation, against 0.556 for the lynx.

Chance explains in this model why a cycle goes on. It does not explain a
179-fold swing, which points to something that drives the numbers far from the
balance, or to a catch that varied much more than the population. Pineda-Krch and
colleagues compare in the same way how long cycles keep their rhythm, and conclude from
lynx records of 1736 to 1907 that the lynx cycle is not one that chance sustains around a
balance [PineKrch2007]_. In an experiment in the Yukon, both food and predators changed the
numbers of the snowshoe hare, the main prey of the lynx [Krebs1995]_.

What the model leaves out
-------------------------

The record counts trapped animals, so it also follows the effort of the
trappers. The model has no space, no seasons and no age, every predator eats
only this prey, and the patches have no contact with each other. The comparison
shows what the randomness of births and deaths can do by itself, not which
mechanism drives the lynx.

Run the study
-------------

.. code-block:: bash

   python examples/lynx_cycles.py --gpu --out docs/science/data/lynx_cycles.json   # needs CuPy
   python examples/lynx_cycles.py --out docs/science/data/lynx_cycles.json         # CPU
   python docs/science/make_figures.py

The record of this page was made with AMBER 0.9.2 on one NVIDIA GeForce RTX
3090, in 8 minutes. ``--small`` runs a short version. The figures are drawn from
``docs/science/data/lynx_cycles.json``.

References
----------

.. [EN1942] C. Elton and M. Nicholson, "The ten-year cycle in numbers of the
   lynx in Canada", *Journal of Animal Ecology* 11, 215–244 (1942).
   `doi:10.2307/1358 <https://doi.org/10.2307/1358>`__. The script uses the
   copy of the record in R, ``datasets::lynx``.

.. [MN2005] A. J. McKane and T. J. Newman, "Predator-prey cycles from resonant
   amplification of demographic stochasticity", *Physical Review Letters* 94,
   218102 (2005).
   `doi:10.1103/PhysRevLett.94.218102 <https://doi.org/10.1103/PhysRevLett.94.218102>`__

.. [Krebs1995] C. J. Krebs et al., "Impact of food and predation on the
   snowshoe hare cycle", *Science* 269, 1112–1115 (1995).
   `doi:10.1126/science.269.5227.1112 <https://doi.org/10.1126/science.269.5227.1112>`__

.. [PineKrch2007] M. Pineda-Krch, H. J. Blok, U. Dieckmann and M. Doebeli, "A
   tale of two cycles: distinguishing quasi-cycles and limit cycles in finite
   predator-prey populations", *Oikos* 116, 53–64 (2007).
   `doi:10.1111/j.2006.0030-1299.14940.x <https://doi.org/10.1111/j.2006.0030-1299.14940.x>`__
