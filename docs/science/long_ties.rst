Do long-distance ties help a new habit spread?
==============================================

.. meta::
   :description: A case study with AMBER ABM: a habit that needs two encouragements spreads over long-distance ties once a single contact persuades now and then; simulations of up to 10,000,000 people show how rare that may be.

.. container:: case-facts

   **Field** Social science · **Level** Intermediate · **Data** none, simulated
   towns · **Checked against** exact times and growth rates

A rumour or an infection needs one contact to pass on, and a few ties to distant
people are enough to carry it quickly through a whole population [Granovetter1973]_
[WS1998]_. A new habit, a new technology or a risky step often needs
encouragement from several people. Centola and Macy argued that long ties do
not help then, because two of them rarely lead to the same person, and that such
habits spread better through tight circles of neighbours [CM2007]_. Eckles,
Mossel, Rahimian and Sen showed that this changes if people sometimes adopt
after a single contact [EMRS2024]_. This case study simulates their model and
measures how rare such a step may be before the long ties lose.

It may be very rare. In a town of 100,000 people the two kinds of networks are equally fast if a single
contact persuades in one of about 6,400 steps, and long ties are faster as soon as it does so more
often. The time over long ties grows only like :math:`\log n` with the number of people :math:`n`, which the
simulation confirms for up to 10,000,000 people, while the time over short ties grows like :math:`n`. So the
larger the town, the rarer the single step may be. Here and below, :math:`\log` is the natural logarithm.

- Script: `examples/long_ties.py <https://github.com/a11to1n3/AMBER/blob/main/examples/long_ties.py>`_
- Notebook: `examples/long_ties.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/long_ties.ipynb>`_
  (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/long_ties.ipynb>`__)

The model
---------

The :math:`n` people of a town stand in a ring, and everyone knows both
neighbours. There are two networks:

- **Short ties.** Everyone also knows the two people two steps away.
- **Long ties.** Instead, :math:`n` ties join people drawn at random, two ties
  per person on average.

Two neighbours start the habit. In every step, a person with two or more
adopting contacts adopts, and a person with exactly one adopts with probability
:math:`q`. Nobody gives the habit up. The model keeps the number of adopting
contacts of each person, so a step only has to follow the ties of the people who
adopted in the step before:

.. literalinclude:: ../../examples/long_ties.py
   :pyobject: NoisyContagion

Short ties: a steady march
--------------------------

Over short ties the adopters form one stretch of the ring. The person next to
the stretch has two contacts in it and adopts in the next step; the one after
has one contact and adopts with probability :math:`q`. Both ends move on by
:math:`1 + q` people a step on average, and the last of :math:`n` people adopts
after about

.. math::

   \frac{n - 2}{2 (1 + q)}

steps. With :math:`q = 0` the simulation gives exactly this time. In 100 towns of 1,000 people with
:math:`q = 0.1` it takes 453.1 steps on average, against 453.6 in the formula.

Long ties: slow start, then everywhere
--------------------------------------

Over long ties no one has two adopting contacts at first. Each tie from an
adopter to someone new persuades with probability :math:`q` per step. Along the
ring an adopter opens one new tie on the ring and two long ones; along a long
tie, two on the ring and two long ones. Minus the tie that was used, the numbers
of open ties of both kinds grow by

.. math::

   q \begin{pmatrix} 0 & 2 \\ 2 & 1 \end{pmatrix}

per step, whose largest eigenvalue is :math:`q\,(1 + \sqrt{17})/2 = 2.56\,q`. So
the number of adopters grows by a factor of :math:`1 + 2.56\,q` per step, and so about
like :math:`e^{2.56\,q t}`, until they are a sizeable part of the town. In 20 towns of 1,000,000 people with :math:`q = 0.01`, the mean number of adopters grows by a factor of
:math:`e^{0.0252}` per step while there are between 50 and 500 of them, against :math:`1.0256 = e^{0.0253}` in theory.

At the end only runs of neighbours without any long tie are left. A share
:math:`e^{-2}` of all people has none, and such a run closes from both ends at
rate :math:`q` each. Added up over runs of all lengths, the number of people left
falls like :math:`e^{-2(1 - e^{-2})\,q t}`. The start and the end each take a time
in proportion to :math:`\log n`:

.. math::

   q\,T \approx \Bigl(\frac{1}{2.56} + \frac{1}{1.73}\Bigr) \log n + \text{constant}
   = 0.97 \log n + \text{constant}.

In the simulation with :math:`q = 0.001`, :math:`q\,T` rises from 5.69 for 10,000 people to 12.22 for
10,000,000, by 6.5 where the formula gives 6.7. The standard error of this rise is 0.4, because the
largest sizes are means of five towns. A fit to all sizes from 10,000 people on gives a slope of
0.95 with a standard error of 0.02, against 0.97. A thousand times as many people take only about
twice as long:

.. figure:: images/ties_curves.svg
   :alt: Left, the share of adopters in a town of 100,000 people. Over short ties it rises on a straight line and reaches everyone after 50,000 steps. Over long ties with q equal to 0.001 it rises steeply within the first 5,000 steps, and with q equal to 0.0001 around 30,000 steps, where the last people follow only after about 81,500. Right, q times the number of steps against the number of people from 300 to 10,000,000, with the simulation on a line of slope 0.97 in the logarithm.

The last person sets this time, which is a strict measure. With :math:`q = 0.0001`, long ties lose by
it in towns of 100,000 people: the mean of 20 towns is about 81,500 steps, against about 50,000 over short ties. But
90% of a town have adopted after about 32,700 steps over long ties on average, and after 45,000 over short ones.

How rare may the single step be
-------------------------------

For small :math:`q` the time over short ties is about :math:`n/2`, so the two networks are equally fast where
:math:`0.97 \log n` plus the constant equals :math:`q\,n/2`.
The constant is -3.27 in the simulations with 10,000 to 1,000,000 people, which puts the crossing at
about

.. math::

   q^* \approx \frac{1.94 \log n - 6.5}{n}.

To check this, the study measures the time over long ties for five values of :math:`q` in towns of 300 to 100,000
people and reads off where it equals the time over short ties. From 3,000 people on, the measured crossing is
within 4% of the formula: 0.0031 for 3,000 people, 0.0011 for 10,000 and 0.00016 for 100,000.

Eckles and colleagues prove that long ties win in large towns if :math:`q` is much larger than
:math:`1/\sqrt{n}` [EMRS2024]_. They do not claim that this is necessary, and the simulation
suggests that it is not: :math:`q^* \sqrt{n}` keeps falling, from 0.31 for 300 people to 0.11 for
10,000 and 0.05 for 100,000.

The reason lies in their proof. It bounds the time by that of a stricter rule, in which a single contact
persuades only if it is a neighbour on the ring. A long tie then helps only where it meets a second
adopting contact. For this rule they prove that the time is :math:`\sqrt{n}/q` up to factors that grow
more slowly than any power of :math:`n`, so there :math:`1/\sqrt{n}` is the right order. The
simulation agrees and adds the constants: the time is about :math:`0.62 \sqrt{n}/q` from 3,000 to
1,000,000 people, and the crossing lies between :math:`q^* \sqrt{n} = 1.22` and 1.25 from 1,000 to 100,000
people:

.. figure:: images/ties_crossing.svg
   :alt: Two charts of q against the number of people on logarithmic scales, with the points where long and short ties are equally fast. Left, if any single contact can persuade, the points fall almost like one over n, from 0.018 for 300 people to 0.00016 for 100,000. Right, if only a neighbour can persuade alone, they fall like one over the square root of n, from 0.074 to 0.0039.

What the model leaves out
-------------------------

Everyone in this model has the same threshold of two, knows four people on average
and never gives up the habit. In an online experiment, Centola found that a health
behaviour spread farther and faster over clustered ties than over random ones
[Centola2010]_. This model does not explain that result: Eckles and colleagues count
the experiment among the studies in which people often adopted after a single contact.

Run the study
-------------

.. code-block:: bash

   python examples/long_ties.py --gpu --out docs/science/data/long_ties.json   # needs CuPy
   python examples/long_ties.py --out docs/science/data/long_ties.json         # CPU
   python docs/science/make_figures.py

The record of this page was made with AMBER 0.9.2 on one NVIDIA GeForce RTX
3090, in about six hours. ``--small`` runs a short version. The figures are
drawn from ``docs/science/data/long_ties.json``.

References
----------

.. [Granovetter1973] M. S. Granovetter, "The strength of weak ties", *American
   Journal of Sociology* 78, 1360–1380 (1973).
   `doi:10.1086/225469 <https://doi.org/10.1086/225469>`__

.. [WS1998] D. J. Watts and S. H. Strogatz, "Collective dynamics of 'small-world'
   networks", *Nature* 393, 440–442 (1998).
   `doi:10.1038/30918 <https://doi.org/10.1038/30918>`__

.. [CM2007] D. Centola and M. Macy, "Complex contagions and the weakness of long
   ties", *American Journal of Sociology* 113, 702–734 (2007).
   `doi:10.1086/521848 <https://doi.org/10.1086/521848>`__

.. [EMRS2024] D. Eckles, E. Mossel, M. A. Rahimian and S. Sen, "Long ties
   accelerate noisy threshold-based contagions", *Nature Human Behaviour* 8,
   1057–1064 (2024).
   `doi:10.1038/s41562-024-01865-0 <https://doi.org/10.1038/s41562-024-01865-0>`__

.. [Centola2010] D. Centola, "The spread of behavior in an online social network
   experiment", *Science* 329, 1194–1197 (2010).
   `doi:10.1126/science.1185231 <https://doi.org/10.1126/science.1185231>`__
