When do neighbours cooperate?
=============================

.. meta::
   :description: A case study with AMBER ABM: cooperation among neighbours on a grid with and without a common clock, and the benefit that a cooperator needs to spread on five small networks, checked against a formula.

.. container:: case-facts

   **Field** Social science · **Level** Intermediate · **Data** two small social
   networks from the literature · **Checked against** a formula for weak influence

A cooperator pays a cost, and the neighbours get the benefit. Where everyone meets everyone,
those who do not cooperate, the defectors, do better, and if people copy the successful,
cooperation dies out. Nowak and May let people live on a grid, where each copies the most
successful neighbour, and found that cooperators and defectors live side by side in changing
patterns [NM1992]_. Huberman and Glance repeated one of these runs with people who act one
after the other instead of all at the same moment, and everyone ended up defecting [HG1993]_.
Nowak, Bonhoeffer and May answered that the essential results remain valid without a common
clock [NBM1994]_. This case study runs the grid with and without the clock for every strength
of the temptation to defect. It then turns to networks on which people have different numbers
of neighbours.

Only in one part of the range does the clock decide whether cooperation survives. On a grid of
250,000 people that starts with 10% defectors, cooperation survives whenever a defector gains
less than 1.8 times as much as a cooperator from meeting a cooperator, whether all people act
at the same moment or only one in a hundred does. Between 1.8 and 2, where the best-known
patterns appear, cooperation needs the clock: for 1.9 it dies out once 14% of the people sit
out each step. On five small networks on which people copy their neighbours with some chance,
the benefit from which cooperators spread agrees with a formula of Allen and colleagues
[Allen2017]_, as long as success has only a small influence on who is copied.

- Script: `examples/cooperation.py <https://github.com/a11to1n3/AMBER/blob/main/examples/cooperation.py>`_
- Notebook: `examples/cooperation.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/cooperation.ipynb>`_
  (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/cooperation.ipynb>`__)

The grid
--------

In the model of Nowak and May everyone meets the eight neighbours and oneself. A cooperator
gets 1 from each cooperator, a defector gets :math:`T > 1`, the temptation to defect, and
nobody gets anything from a defector. Then everyone copies the strategy with the highest score
among the neighbours and oneself, and keeps the own one in a tie. The model below adds one
parameter, the share ``at_once`` of the people who act at the same moment. The others keep
their strategy in this step.

.. literalinclude:: ../../examples/cooperation.py
   :pyobject: Grid

With ``at_once`` equal to 1 this is the model of 1992. With one in a hundred, people act almost
one after the other. One round is the time in which everyone acts once on average.

If all act at once and :math:`T` is 1.9, a single defector among cooperators grows into a
symmetric pattern. From a random start with 10% defectors, cooperators and defectors keep
taking over each other's places. If only half of the people act at once, few cooperators are
left after eight rounds:

.. figure:: images/coop_pictures.svg
   :alt: Three grids of 141 by 141 people for a temptation of 1.9. Left, a symmetric, carpet-like pattern that grew from one defector in 60 rounds. Middle, a patchwork of cooperators and defectors after 200 rounds from a random start. Right, with half of the people acting at once, only a few small islands of cooperators are left after 8 rounds.

   Light: cooperators. Dark: defectors. Orange: changed to defection in the last step. Green: changed to
   cooperation.

Where the clock matters
-----------------------

The scores are whole numbers for cooperators and whole multiples of :math:`T` for defectors. So
the outcome can change only where :math:`T` passes a ratio of two of these numbers. For a given
start, one run from each of the 15 ranges between 1 and 2.25 is therefore enough, apart from
the ratios themselves, where ties occur. In the following, "with the clock" means that all act
at once, and "without the clock" that half of them or fewer do. From a start with 10% defectors
more than half of the people cooperate after 1,000 rounds in every range below :math:`T = 1.8`,
with and without the clock. The clock changes their share, most for :math:`T` between 1.5 and
1.6, where it is 81% with the clock and between 55% and 59% without. Between 1.8 and 2 the
share is 32% if all act at once, and zero if half of them or fewer do:

.. figure:: images/coop_clock.svg
   :alt: Left, the share of cooperators against the temptation from 1 to 2.25, as steps for four shares of people who act at once. All four stay above one half up to 1.8; between 1.8 and 2 only the line for all at once stays above zero. Right, for a temptation of 1.9, the share of cooperators falls from 0.32 to zero as the share of people who act at once falls from 1 to 0.86.

Above 2 a few cooperators remain, 3.5% with the clock and less than 1% without. They live in
small blocks, three by three people or somewhat larger, that hardly change.

These results also depend on the start. This was tested at :math:`T = 1.775`, just below 1.8,
with eight grids for each start. After 1,000 rounds cooperation survives on all of them if the
grid starts with 50% or 80% defectors. With 90% it survives on all eight grids with the clock,
but it dies out on three to five of the eight without.

So both sides are right about different values of :math:`T`. Huberman and Glance chose the run
of Nowak and May in which a single defector grows into the symmetric pattern. This needs a
:math:`T` above 1.8: below it, and with all acting at once, a single defector grows into a
block of nine at most. They concluded that defection takes over whenever there is a defector at
the start. The runs above show that this does not hold for smaller temptations.

Exactly simultaneous action is not needed either. For :math:`T = 1.9` the share of cooperators
falls steadily as more people sit out each step: from 32% to 18% if a tenth does, and to 7% if
13% do. With 14% none are left after 10,000 rounds, neither on 16 grids of 250 by 250 people
nor on one of 1,000 by 1,000. The degree of synchrony has been varied before in related models;
Szabó and Fáth review this work [SF2007]_.

Networks
--------

On real networks people differ in their number of neighbours, and nobody copies without errors.
In the second model one person at a time, picked at random, gives up the own strategy and
copies a neighbour, the more successful ones slightly more often. Here cooperating costs 1 and
gives the neighbours a benefit :math:`b`. The payoff of a person is :math:`b` times the share
of cooperators among the neighbours, less the cost for those who cooperate. A neighbour is
picked in proportion to 1 plus the payoff times a small number, the influence of the payoff
(``strength`` in the code).

.. literalinclude:: ../../examples/cooperation.py
   :pyobject: Takeover

Start with one cooperator at a random place among :math:`n` people. If the payoff did not
matter, the whole network would end up cooperating with probability :math:`1/n`. Allen and
colleagues proved when a cooperator does better than this, for a very small influence of the
payoff [Allen2017]_. Choose a person in proportion to the number of neighbours, take a random
walk of :math:`k` steps along the ties from there, and put one walker at each end. In each step
one of the two, picked at random, moves to a random neighbour. Let :math:`t_k` be the mean
number of steps until they meet. If :math:`t_3 > t_1`, as on all networks of this page but the
star, a cooperator does better than chance if

.. math::

   b > b^* = \frac{t_2}{t_3 - t_1}.

The times follow from a system of linear equations:

.. literalinclude:: ../../examples/cooperation.py
   :pyobject: critical_benefit

The study takes six networks: a ring of 50 people, two stars of 20 people with joined centres,
a 7 by 7 grid on which each person has four neighbours, one star of 20 people, the marriages
among 15 Florentine families of the Renaissance [PA1993]_, and the friendships among 34 members
of a karate club [Zachary1977]_. It counts in 1,000,000 copies of each network and for several
values of :math:`b` how often one cooperator takes over:

.. figure:: images/coop_networks.svg
   :alt: Left, the number of takeovers relative to chance against the benefit for the grid, the karate club and the star, with the formula for a very small influence as lines. Right, the benefit at which a cooperator does as well as chance in the simulation against the theory for five networks. With an influence of 0.025 the points lie on the diagonal within their errors; with 0.2 they lie above it, barely for the ring and most clearly for the karate club.

   The bars show two standard errors. Left: an influence of 0.025. The lines hold for a much smaller influence, so points far from the critical benefit leave them.

The simulation uses benefits of 0, 0.5, 1, 1.5 and 2 times :math:`b^*`. A cubic curve through
the four results above zero shows at which benefit a cooperator does as well as chance. The
standard error comes from 1,000 repeats of this step with random errors added to the results.

With an influence of 0.025 the benefit at which a cooperator does as well as chance is 2.07 ±
0.02 on the ring (2.09 in theory), 2.5 ± 0.3 for the two stars (2.6), 4.2 ± 0.1 for the
families (4.1), 4.57 ± 0.05 on the grid (4.59) and 7.6 ± 0.2 in the karate club (7.8), where
the errors are standard errors. All five differ from theory by less than one standard error.
The formula is exact only for a vanishing influence. With 0.2 the benefit needed is higher than
the formula says on all five networks, from 0.01 more on the ring to 1.2 more in the karate
club, where it is 8.9.

The number of neighbours alone does not decide. Members of the karate club have 4.6 friends on
average, hardly more than the four neighbours on the grid, but need a much larger benefit. On a
star a cooperator does worse than chance for all three benefits in the simulation, 2, 5 and 10,
and in theory no benefit is large enough. Joining the centres of two stars is enough to change
this, an example from [Allen2017]_.

What the model leaves out
-------------------------

Whether people in real networks behave like this is another question, and experiments disagree.
With 1,229 people on a grid and on a network with very unequal numbers of neighbours,
cooperation was as low as without a network, and people responded to the cooperation around
them rather than to the payoffs of their neighbours [GL2012]_. In other experiments cooperation
stayed high if the benefit over the cost exceeded the number of neighbours, and decayed
otherwise, which is the condition of the theory for large networks in which all have the same
number of neighbours [Rand2014]_.

Run the study
-------------

.. code-block:: bash

   python examples/cooperation.py --gpu --out docs/science/data/cooperation.json   # needs CuPy
   python examples/cooperation.py --out docs/science/data/cooperation.json         # CPU
   python docs/science/make_figures.py

The record of this page was made with AMBER 0.9.2 on one NVIDIA GeForce RTX 3090, in about two
hours. ``--small`` runs a short version. The figures are drawn from
``docs/science/data/cooperation.json``.

References
----------

.. [NM1992] M. A. Nowak and R. M. May, "Evolutionary games and spatial chaos", *Nature*
   359, 826–829 (1992).
   `doi:10.1038/359826a0 <https://doi.org/10.1038/359826a0>`__

.. [HG1993] B. A. Huberman and N. S. Glance, "Evolutionary games and computer
   simulations", *Proceedings of the National Academy of Sciences* 90, 7716–7718 (1993).
   `doi:10.1073/pnas.90.16.7716 <https://doi.org/10.1073/pnas.90.16.7716>`__

.. [NBM1994] M. A. Nowak, S. Bonhoeffer and R. M. May, "Spatial games and the maintenance
   of cooperation", *Proceedings of the National Academy of Sciences* 91, 4877–4881 (1994).
   `doi:10.1073/pnas.91.11.4877 <https://doi.org/10.1073/pnas.91.11.4877>`__

.. [SF2007] G. Szabó and G. Fáth, "Evolutionary games on graphs", *Physics Reports* 446,
   97–216 (2007).
   `doi:10.1016/j.physrep.2007.04.004 <https://doi.org/10.1016/j.physrep.2007.04.004>`__

.. [Allen2017] B. Allen, G. Lippner, Y.-T. Chen, B. Fotouhi, N. Momeni, S.-T. Yau and
   M. A. Nowak, "Evolutionary dynamics on any population structure", *Nature* 544,
   227–230 (2017).
   `doi:10.1038/nature21723 <https://doi.org/10.1038/nature21723>`__

.. [PA1993] J. F. Padgett and C. K. Ansell, "Robust action and the rise of the Medici,
   1400–1434", *American Journal of Sociology* 98, 1259–1319 (1993).
   `doi:10.1086/230190 <https://doi.org/10.1086/230190>`__

.. [Zachary1977] W. W. Zachary, "An information flow model for conflict and fission in
   small groups", *Journal of Anthropological Research* 33, 452–473 (1977).
   `doi:10.1086/jar.33.4.3629752 <https://doi.org/10.1086/jar.33.4.3629752>`__

.. [GL2012] C. Gracia-Lázaro, A. Ferrer, G. Ruiz, A. Tarancón, J. A. Cuesta, A. Sánchez
   and Y. Moreno, "Heterogeneous networks do not promote cooperation when humans play a
   Prisoner's Dilemma", *Proceedings of the National Academy of Sciences* 109,
   12922–12926 (2012).
   `doi:10.1073/pnas.1206681109 <https://doi.org/10.1073/pnas.1206681109>`__

.. [Rand2014] D. G. Rand, M. A. Nowak, J. H. Fowler and N. A. Christakis, "Static network
   structure can stabilize human cooperation", *Proceedings of the National Academy of
   Sciences* 111, 17093–17098 (2014).
   `doi:10.1073/pnas.1400406111 <https://doi.org/10.1073/pnas.1400406111>`__
