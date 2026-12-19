How big does an epidemic get?
=============================

.. meta::
   :description: A case study with AMBER ABM: models of 10,000,000 agents in up to 100,000 towns at once check the final-size theory of stochastic epidemics, and show how variation in activity lowers the final size and the herd immunity threshold.

.. container:: case-facts

   **Field** Epidemiology · **Level** Beginner · **Data** none, simulated towns ·
   **Checked against** branching processes, final-size equations

One infected person arrives in a town. This case study asks whether an
outbreak follows, how many people it reaches, and how the answers depend on
the size of the town and on how differently people behave. It simulates up to
100,000 towns at once in one AMBER model, checks the answers of the theory of
stochastic epidemics, and then measures how variation in people's activity
changes them.

One number :math:`z` gives both the chance that a single case starts a large
outbreak and the share of the town that outbreak infects. Large outbreaks
scatter around :math:`zN` by an amount that grows like :math:`\sqrt{N}`. Small
outbreaks follow the Borel probabilities in towns of 1,000 and 10,000 people,
while in towns of 100 the larger of them are more common. When some people
are much more active than others, the final size and the herd immunity
threshold both fall well below the values for a population of equal people:
with :math:`R_0 = 2`, from 80% to 38% and from 50% to 21% when the activity
varies as much as an exponential law.

- Script: `examples/epidemic_size.py <https://github.com/a11to1n3/AMBER/blob/main/examples/epidemic_size.py>`_
- Notebook: `examples/epidemic_size.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/epidemic_size.ipynb>`_
  (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/epidemic_size.ipynb>`__)

The model
---------

Each infected person is infectious for one generation and then recovers. In
each generation a susceptible person with activity :math:`a` escapes infection
with probability :math:`\exp(-\beta a A / N)`, where :math:`A` is the summed
activity of the infectious people in the town and :math:`N` its size.
Activity raises both the chance of catching the infection and the number of
people one passes it to. With equal activities this is the Reed-Frost
chain-binomial model, and each case infects a number of others close to a
Poisson law with mean :math:`R_0 = \beta`. With activities drawn from a gamma
law of mean 1 and shape :math:`k`, :math:`R_0 = \beta\,(1 + 1/k)`.

Every agent carries the number of its town, so the infection pressure in all
towns is one ``bincount``, and one model of 10,000,000 agents holds 100,000
towns of 100 or one town of 10,000,000:

.. literalinclude:: ../../examples/epidemic_size.py
   :pyobject: EpidemicTowns

Fizzle or flare
---------------

A large outbreak infects a fraction :math:`z` of the town that solves
:math:`z = 1 - e^{-R_0 z}`. Early on, while almost everyone is susceptible, the
cases form a branching process with Poisson offspring, which dies out with
probability :math:`q` solving :math:`q = e^{R_0 (q - 1)}`: the same equation
with :math:`q = 1 - z`. So the probability that one case starts a large
outbreak equals the share that outbreak infects, :math:`z`. The probability
that the outbreak dies out after reaching :math:`n` people in all is the Borel
probability :math:`e^{-R_0 n} (R_0 n)^{n-1} / n!`; summed over all :math:`n`,
these probabilities give :math:`1 - z`.

The simulation starts one case in each of 2,000 towns of 5,000 people for each
:math:`R_0`. For :math:`R_0 = 2`, every outbreak either stopped after at most
12 people or infected between 76.5% and 83.1% of the town. Across :math:`R_0` from
1.25 to 3, the share of towns with a large outbreak is within 0.009 of
:math:`z`, and the mean size of a large outbreak within 0.004 of it:

.. figure:: images/epidemic_odds.svg
   :alt: Left, a histogram of the share of each town ever infected for R0 equal to 2, with towns either near 0 or near 0.8. Right, the share of towns with a large outbreak and the share infected in a large outbreak, both on the curve z against R0.

Bigger towns
------------

The size of a large outbreak varies from town to town. To find by how much,
give each susceptible person a threshold drawn from an exponential law of
mean 1; a person is infected once the infection pressure, :math:`R_0` times
the number infected divided by :math:`N`, passes the threshold [Sellke1983]_.
The share infected is then the share of thresholds below :math:`R_0` times the
share infected, and expanding that equation around :math:`z` gives a standard
deviation of

.. math::

   \sqrt{N}\;\frac{\sqrt{z(1 - z)}}{1 - R_0 (1 - z)},

which is 0.678 times :math:`\sqrt{N}` for :math:`R_0 = 2`. Von Bahr and
Martin-Löf proved the central limit theorem for the Reed-Frost model
[vBML1980]_. The simulation runs 10,000,000 people per model for :math:`R_0 =
2`: 100,000 towns of 100, 10,000 of 1,000, 1,000 of 10,000, and five and
twenty models for 500 towns of 100,000 and 200 towns of 1,000,000. From
towns of 1,000 on, each simulated standard deviation divided by
:math:`\sqrt{N}` is within two standard errors of 0.678, and pooled over these
sizes it is 0.681, with a standard error of 0.005. The values for towns of
100,000 and 1,000,000, 6% and 8% above 0.678, rest on 384 and 155 large
outbreaks, so their standard errors are 4% and 6%. In towns of 100, with
78,095 large outbreaks and a standard error of 0.3%, the value is 8% above
0.678. The mean size of a large outbreak is 0.790 of the town for towns of
100, 0.796 for towns of 1,000 and 10,000, and 0.797, the value of :math:`z`,
from towns of 100,000 on.

The Borel probabilities assume an endless supply of susceptible people. In
towns of 1,000 and 10,000 the shares of outbreaks that reached one to ten
people in all scatter around them. No town of 10,000 had an outbreak of 8 to
10 people, which the Borel probabilities expect in 1.5 of the 1,000 towns;
the log scale leaves these zeros out. In towns of 100 the shares lie above
the Borel probabilities, the more so the larger the outbreak: 2% above for one
case in all and 2.8 times the Borel probability for ten:

.. figure:: images/epidemic_towns.svg
   :alt: Left, the standard deviation of large outbreaks divided by the square root of the town size, for towns of 100 to 1000000 people, near the theoretical line at 0.678, with error bars of two standard errors that are widest for the largest towns. Right, the share of towns whose outbreak reached 1 to 10 people in all, on a log scale, for three town sizes, near the curve of Borel probabilities; for towns of 100 the larger small outbreaks lie above it.

People differ
-------------

Now let activity vary between people, with a gamma law of shape :math:`k`, so
that the squared coefficient of variation is :math:`\mathrm{CV}^2 = 1/k`.
Active people catch the infection first, and the people left are the less
active ones. A person of activity :math:`a` escapes the whole outbreak with
probability :math:`e^{-a\theta}`, where :math:`\theta` is the summed infection
pressure, which gives the final size

.. math::

   z = 1 - \Bigl(1 + \frac{\theta}{k}\Bigr)^{-k},
   \qquad
   \theta = \frac{R_0}{1 + 1/k}\Bigl(1 - \Bigl(1 + \frac{\theta}{k}\Bigr)^{-k-1}\Bigr).

The model records ``r_next``, the effective reproduction number: the largest
eigenvalue of the next-generation matrix :math:`\beta a_i a_j / N` over the
people still susceptible, which is :math:`\beta \sum a^2 / N` with the sum
over them. With gamma-distributed activity it falls like
:math:`R_0 S^{1 + 2/k}` with the share :math:`S` still susceptible, so it
reaches 1, and the outbreak stops growing, when a share
:math:`1 - R_0^{-k/(k+2)}` has been infected. This is the herd immunity
threshold that Montalbán, Corder and Gomes give for gamma-distributed
variation in connectivity, which raises both catching and passing on the
infection as activity does here [MCG2022]_; it is :math:`1 - 1/R_0` when
everyone is alike. Variation of this kind is one reason the herd immunity
threshold of a real population can lie below :math:`1 - 1/R_0` [BBT2020]_.

The simulation runs one town of 10,000,000 people, with 1,000 initial cases,
for each :math:`R_0` and :math:`k`. For all fifteen combinations the final
size is within 0.001 of the formula. In the twelve runs with :math:`k > 0`,
``r_next`` stays within 0.2% of :math:`R_0 S^{1 + 2/k}` in every generation,
so the herd immunity threshold, read off where ``r_next`` crosses 1 between
two generations, is within 0.0004 of the formula. With equal activity
``r_next`` is :math:`R_0 S` exactly, and the threshold read off equals
:math:`1 - 1/R_0` by construction. With :math:`R_0 = 2`, the final size falls
from 0.797 when everyone is alike to 0.382 for :math:`k = 1` and 0.247 for
:math:`k = 0.5`, and the herd immunity threshold from 0.500 to 0.206 and
0.129:

.. figure:: images/epidemic_activity.svg
   :alt: Left, the final size against the variation in activity for R0 of 1.5, 2 and 3, with simulated points on the theoretical curves, all falling as the variation grows. Right, the herd immunity threshold against the variation in activity, with simulated points on the curves one minus R0 to the minus k over k plus 2.

Run the study
-------------

.. code-block:: bash

   python examples/epidemic_size.py --gpu --out docs/science/data/epidemic_size.json   # needs CuPy
   python examples/epidemic_size.py --out docs/science/data/epidemic_size.json         # CPU
   python docs/science/make_figures.py

The record of this page was made with AMBER 0.9.2 on one NVIDIA GeForce RTX
3090, in 3 minutes for 49 models of 10,000,000 agents. On one thread of an
Intel Core i9-11900KF CPU the same study takes 7 minutes. ``--small`` runs a
version that takes 9 seconds on that CPU. The figures are drawn from
``docs/science/data/epidemic_size.json``.

References
----------

.. [Sellke1983] T. Sellke, "On the asymptotic distribution of the size of a
   stochastic epidemic", *Journal of Applied Probability* 20, 390–394 (1983).
   `doi:10.2307/3213811 <https://doi.org/10.2307/3213811>`__

.. [vBML1980] B. von Bahr and A. Martin-Löf, "Threshold limit theorems for
   some epidemic processes", *Advances in Applied Probability* 12, 319–349
   (1980).
   `doi:10.2307/1426600 <https://doi.org/10.2307/1426600>`__

.. [MCG2022] A. Montalbán, R. M. Corder and M. G. M. Gomes, "Herd immunity
   under individual variation and reinfection", *Journal of Mathematical
   Biology* 85, 2 (2022).
   `doi:10.1007/s00285-022-01771-x <https://doi.org/10.1007/s00285-022-01771-x>`__

.. [BBT2020] T. Britton, F. Ball and P. Trapman, "A mathematical model reveals
   the influence of population heterogeneity on herd immunity to SARS-CoV-2",
   *Science* 369(6505), 846–849 (2020).
   `doi:10.1126/science.abc6810 <https://doi.org/10.1126/science.abc6810>`__
