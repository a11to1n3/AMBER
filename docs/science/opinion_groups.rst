How do opinions split into groups?
==================================

.. meta::
   :description: A case study with AMBER ABM: people who compromise with similar others split into separate opinion groups; simulations of 10,000,000 people show the tiny groups at the extremes that theory predicts, and how often people may change their mind at random before the groups dissolve.

.. container:: case-facts

   **Field** Social science · **Level** Beginner · **Data** none, simulated
   people · **Checked against** the equations for an endless population

Two people who talk to each other often come closer in their opinions, but people with very
different opinions may not listen to each other at all. In the model of Deffuant and others,
people meet in pairs and settle in the middle, if their opinions differ by less than a
tolerance [DNAW2000]_. No meeting drives opinions apart, and yet the population can end in
separate groups that no longer talk to each other. Ben-Naim, Krapivsky and Redner solved the
equations of this model for an endless population. Besides the large groups they found tiny
ones, between the large ones and at the extremes, and noted that a large population is needed
for them to exist [BKR2003]_. This case study looks for the tiny groups among simulated people,
measures how many people that takes, and finds out how often people may change their mind at
random before all groups dissolve.

Among 10,000,000 people the tiny groups appear where the equations place them. With a tolerance
of 0.4 they hold 0.4% of the people, so a town of 300 people has such a group in about 70% of
the cases and a town of 1,000 in 98%. With a tolerance of 0.25 they are more than ten times
smaller, and it takes about 10,000 people to see them about as reliably. If the opinions form a
circle, so that there are no extremes, all groups dissolve at the latest once people change
their mind at random more often than about 0.58 times the tolerance per meeting.

- Script: `examples/opinion_groups.py <https://github.com/a11to1n3/AMBER/blob/main/examples/opinion_groups.py>`_
- Notebook: `examples/opinion_groups.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/opinion_groups.ipynb>`_
  (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/opinion_groups.ipynb>`__)

The model
---------

Every person holds an opinion between 0 and 1, spread evenly at the start. People meet at
random, once per unit of time on average. If the opinions of the two differ by less than the
tolerance, both move to the middle. Otherwise nothing happens. Two more parameters are used at
the end of this page: the rate at which people take up a new opinion at random, and a version
in which the opinions 0 and 1 are the same.

.. literalinclude:: ../../examples/opinion_groups.py
   :pyobject: Opinions

Large groups and tiny ones
--------------------------

With a tolerance of 0.25, most of the people gather in two groups within about 40 meetings per
person. The extremes move first, because people there have similar others on one side only. The
whole population then contracts in waves from both ends. A few people at the very ends miss the
start. By the time they meet someone, the others have moved out of their reach:

.. figure:: images/opinion_ladder.svg
   :alt: Left, the opinions of 10,000,000 people with a tolerance of 0.25 over 60 meetings per person. They gather in two bright bands near 0.28 and 0.72, while faint traces stay near 0 and 1. Right, the opinions of all groups for tolerances from 0.1 to 0.5 in the simulation and in the equations. One large group stands in the middle down to a tolerance of about 0.27, and the number of groups grows as the tolerance falls. Tiny groups lie between the large ones and at the extremes.

The right panel shows all groups for 41 tolerances, among 10,000,000 people and in the
equations for an endless population. Each tolerance stands for one run with one random start.
Groups with less than 5% of the people are called tiny. Every run has as many groups as the
equations. The tiny groups at the extremes are typically 4% smaller than in the equations,
because time passes in steps in the model: in each step one person in twenty has a meeting, and
nobody has two.

To see how much the random start matters, the study repeats ten of the tolerances, from 0.1 to
0.4, with ten starts each. In 99 of these 100 runs the number of groups agrees with the
equations. In the remaining run, with a tolerance of 0.12, one tiny group is missing. The
equations expect only three of the 10,000,000 people in it. From a tolerance of 0.11 upwards,
every group lies within 0.003 of its place in the equations, and the large ones hold the same
share of the people to within about half a percentage point. The tiny groups between the large
ones vary more from run to run. With a tolerance of 0.15, for example, the equations expect 23
people in each of them, and the runs have between 10 and 34.

At the smallest tolerance, 0.1, the start can change the result. In nine of the ten runs the
groups lie within 0.01 of their places. In the tenth, the group in the middle has 0.02% of the
people instead of 11%. One of its neighbours has 33% instead of 22% and lies 0.05 closer to the
middle. The opinions at the start are drawn at random and are therefore not perfectly even, and
at this tolerance even 10,000,000 people are too few to rule out such a difference.

In the equations, the number of groups grows in a repeating order as the tolerance falls. First
a pair of tiny groups appears at the extremes, below a tolerance of 0.5. Then the group in the
middle splits in two, below 0.267. Then a new group appears in the middle, below 0.222, and at
0.152 the order starts again with a pair of tiny groups, now on both sides of the middle group
[BKR2003]_. So a large population does not need to be split into two camps for a few people to
be left out: they are, as soon as the tolerance is below one half.

How many people it takes to see the tiny groups
------------------------------------------------

If each extreme keeps a share :math:`s` of the people, a town of :math:`n` people has :math:`2
n s` such people on average, and at least one of them with the probability

.. math::

   1 - e^{-2 n s}.

For a tolerance of 0.4 the equations give :math:`s = 0.0020`. A tiny group then exists in 70%
of the towns with 300 people and 98% of those with 1,000, and the simulation finds 71% and 98%.
For a tolerance of 0.25 the share is only 0.000155. Of the towns with 10,000 people 94.6% have
a tiny group, against 95.5% from the formula. Smaller towns have tiny groups more often than
the formula says, for example 21% instead of 3% of the towns with 100 people. In such towns
chance leaves more people behind, both at the extremes and at opinions where the equations have
nobody.

.. figure:: images/opinion_crowd.svg
   :alt: Left, the share of simulated populations with at least one tiny group against the number of people, for tolerances of 0.4 and 0.25, with the formula of the text as lines. Right, the strength of the groups against the rate of random changes of mind divided by the tolerance, falling from 1 to about 0 near 0.576.

When people change their mind at random
---------------------------------------

Once the groups have formed, nobody changes the group in this model. Pineda, Toral and
Hernández-García let people take up a random opinion from time to time, and found that frequent
changes dissolve the groups. They also computed where this happens if the opinions form a
circle, so that there are no extremes [PTH2009]_. In the units of this page their argument
reads as follows. Start from evenly spread opinions and add a small wave with :math:`k` peaks
around the circle. With the tolerance :math:`\varepsilon` and :math:`w = 2 \pi k \varepsilon`,
the wave grows at the rate

.. math::

   \varepsilon \left( \frac{8 \sin(w/2)}{w} - 2 - \frac{2 \sin w}{w} \right) - m,

where :math:`m` is the rate of random changes per person. The first term counts those who
arrive at an opinion from both sides, the other two those who leave it. The bracket is largest
at :math:`w = 2.79`, where it is 0.576. So no groups can grow from evenly spread opinions if
people change their mind at random more often than

.. math::

   m^* = 0.576\, \varepsilon .

The right panel of the figure above shows the mean of four populations of 500,000 people on the
circle, with a tolerance of 0.444, for which the wave with one peak grows fastest. The strength
of the groups is the length of the mean arrow if every opinion is an arrow that points to its
place on the circle: 1 if all agree and 0 if the opinions are evenly spread. It falls from 1.00
without random changes to 0.13 at a rate of 0.56 times the tolerance, and to 0.01 at 0.58.
Close to this point, at rates from 0.50 to 0.56, the square of the strength falls almost along
a straight line, which reaches zero at 0.571. For steps of 0.05 instead of continuous time the
theory gives 0.573.

With a tolerance of 0.2 this is one random change in about nine meetings. The factor 0.576 is
an upper limit: it is reached if a whole number of waves with :math:`w = 2.79` fits around the
circle, as with the tolerance of 0.444. Otherwise the groups dissolve at a somewhat lower rate,
for example at 0.42 times the tolerance for a tolerance of 0.3. Below the limit groups persist,
but their members come and go.

What the model leaves out
-------------------------

The model has one opinion per person, and everyone has the same tolerance. People never move
apart. This last choice has some support: in experiments by Takács, Flache and Mäs, people
moved towards the opinions of others, and neither large differences nor dislike turned this
around [TFM2016]_. But people moved the more the larger the difference was, and there was no
tolerance beyond which they stopped. In an online experiment by Keijzer, Mäs and Flache people
also moved towards foreign opinions, and the more so the more similar they thought the source
was. There was weak evidence that they moved away from a source, but only at very large
disagreement [KMF2024]_. Whether a sharp tolerance describes people is therefore open.

Run the study
-------------

.. code-block:: bash

   python examples/opinion_groups.py --gpu --out docs/science/data/opinion_groups.json   # needs CuPy
   python examples/opinion_groups.py --out docs/science/data/opinion_groups.json         # CPU
   python docs/science/make_figures.py

The record of this page was made with AMBER 0.9.2 on one NVIDIA GeForce RTX 3090, in about 5.3
hours. ``--small`` runs a short version. The figures are drawn from
``docs/science/data/opinion_groups.json``.

References
----------

.. [DNAW2000] G. Deffuant, D. Neau, F. Amblard and G. Weisbuch, "Mixing beliefs among
   interacting agents", *Advances in Complex Systems* 3, 87–98 (2000).
   `doi:10.1142/S0219525900000078 <https://doi.org/10.1142/S0219525900000078>`__

.. [BKR2003] E. Ben-Naim, P. L. Krapivsky and S. Redner, "Bifurcations and patterns in
   compromise processes", *Physica D* 183, 190–204 (2003).
   `doi:10.1016/S0167-2789(03)00171-4 <https://doi.org/10.1016/S0167-2789(03)00171-4>`__

.. [PTH2009] M. Pineda, R. Toral and E. Hernández-García, "Noisy continuous-opinion
   dynamics", *Journal of Statistical Mechanics* P08001 (2009).
   `doi:10.1088/1742-5468/2009/08/P08001 <https://doi.org/10.1088/1742-5468/2009/08/P08001>`__

.. [TFM2016] K. Takács, A. Flache and M. Mäs, "Discrepancy and disliking do not induce
   negative opinion shifts", *PLoS ONE* 11, e0157948 (2016).
   `doi:10.1371/journal.pone.0157948 <https://doi.org/10.1371/journal.pone.0157948>`__

.. [KMF2024] M. Keijzer, M. Mäs and A. Flache, "Polarization on social media: micro-level
   evidence and macro-level implications", *Journal of Artificial Societies and Social
   Simulation* 27(1), 7 (2024).
   `doi:10.18564/jasss.5298 <https://doi.org/10.18564/jasss.5298>`__
