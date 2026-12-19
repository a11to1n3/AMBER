Why do wealth distributions grow fat tails?
===========================================

.. meta::
   :description: A case study with AMBER ABM: a kinetic exchange model of wealth on a GPU reproduces the exponential, gamma and Pareto laws, and economies of up to 1,000,000 agents run for 100,000 rounds show how long an economy with differing saving rates takes to settle, and that its settled inequality grows with its size.

.. container:: case-facts

   **Field** Economics · **Level** Intermediate · **Data** none, simulated
   economies · **Checked against** exponential, gamma and Pareto laws

Among the richest people, the number richer than :math:`w` falls off like a
power of :math:`w`: Pareto's law. Kinetic exchange models ask how little is
needed to produce it. Agents meet in pairs and trade, and nothing else
happens. This case study builds such a model in AMBER, checks it against
three known results, and then measures **how long an economy whose agents
save different fractions of their wealth takes to settle, and at what
inequality**.

In an economy of 1,000,000 agents with saving rates drawn uniformly, the
share of the richest 1% rises over the whole run, from 12% after 100 rounds
of trade to 59% after 100,000 rounds, as a mean-field equation predicts. An
economy of :math:`N` agents settles only after many times :math:`N` rounds,
and the level at which it settles grows with :math:`N` on average.

- Script: `examples/wealth_tails.py <https://github.com/a11to1n3/AMBER/blob/main/examples/wealth_tails.py>`_
- Notebook: `examples/wealth_tails.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/wealth_tails.ipynb>`_
  (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/wealth_tails.ipynb>`__)

The model
---------

Every agent starts with wealth 1. In each round every agent is paired with a
random partner. An agent with saving rate :math:`\lambda` keeps
:math:`\lambda w` of its wealth :math:`w` and puts the rest into a pot, and the
pot is split between the two at a uniformly random point
:math:`\varepsilon`:

.. math::

   w_i' = \lambda_i w_i + \varepsilon\,\bigl[(1 - \lambda_i) w_i + (1 - \lambda_j) w_j\bigr],
   \qquad
   w_j' = \lambda_j w_j + (1 - \varepsilon)\,\bigl[(1 - \lambda_i) w_i + (1 - \lambda_j) w_j\bigr].

Wealth is conserved. ``WealthExchange`` applies the rule to all pairs at once.
It keeps ``economies`` independent economies in one agent table, with trades
only inside each economy, so that one run gives many samples of a small
economy. ``self.xp`` is NumPy on the CPU and CuPy on the GPU, so the same
class runs on either:

.. literalinclude:: ../../examples/wealth_tails.py
   :pyobject: WealthExchange

Three known laws
----------------

With no saving, the exchange is like collisions in a gas, and wealth settles
to the exponential law :math:`P(w) = e^{-w}` of Boltzmann and Gibbs, whose Gini
coefficient is 1/2 [DY2000]_. When everyone saves the same fraction
:math:`\lambda` [CC2000]_, the law is close to a gamma distribution of shape
:math:`n = 1 + 3\lambda / (1 - \lambda)` [PCK2004]_, whose Gini
coefficient is :math:`\Gamma(n + \tfrac12) / (\Gamma(n + 1)\sqrt{\pi})`. Saving
makes the economy more equal. With 1,000,000 agents after 2,000 rounds, the
simulated Gini coefficient is within 0.001 of the gamma law at every saving
rate tried, from 0.4996 at :math:`\lambda = 0` to 0.1062 at
:math:`\lambda = 0.9`:

.. figure:: images/wealth_laws.svg
   :alt: Left, a histogram of wealth with no saving that follows the curve e to the minus w. Right, the Gini coefficient falling from 0.5 to 0.1 as the common saving rate rises from 0 to 0.9, with simulated points on the gamma-law curve.

When saving rates differ, uniformly between 0 and 1, the richest agents
follow a Pareto law with exponent 1 [CCM2004]_ [CCS2005]_. The reason lies in
the equation for the mean wealth :math:`m` of an agent. The agent keeps
:math:`\lambda m` and gets back half the pot on average, so in each round

.. math::

   m \leftarrow m + \tfrac12 \bigl(c - (1 - \lambda)\, m\bigr),

where :math:`c` is the mean of :math:`(1 - \lambda) w` over all agents. The agent
heads for :math:`m = c / (1 - \lambda)`, a relation found in simulations and
derived in mean-field form, as reviewed in [CC2007]_. Since
:math:`1 - \lambda` is uniform, the share of agents whose settled mean wealth
exceeds :math:`w` is :math:`c / w` for :math:`w \ge c`: a Pareto law with
exponent 1. An agent who saves nothing has mean wealth :math:`c`.

The approach takes time. The relaxation time of an agent is proportional to
:math:`1 / (1 - \lambda)` [PCHG2007]_; in the equation above it is
:math:`2 / (1 - \lambda)` rounds, an agent reaches its level within a few
times that, and until then its wealth grows by about :math:`c / 2` per
round. A run of 10,000,000 agents shows both: the mean wealth of agents
follows :math:`c / (1 - \lambda)` up to a point that moves out with time, and
the Pareto tail ends at a wealth that grows with it. The
richest agent holds 90 after 1,000 rounds and 620 after 10,000 rounds:

.. figure:: images/wealth_tail.svg
   :alt: Left, mean wealth against one over one minus the saving rate on log scales, after 10, 100, 1000 and 10000 rounds; the points follow dashed lines of slope 1 and then level off, later for later rounds. Right, the share of agents richer than w on log scales; the curves follow a line of slope minus 1 and end at a wealth that grows with the rounds.

Time to settle
--------------

The delay matters because :math:`1 / (1 - \lambda)` has no finite mean when
:math:`\lambda` is uniform: there are always thriftier agents still absorbing
wealth, and :math:`c` keeps falling. ``mean_field`` iterates the equation above
for every agent, or for an endless economy, with ``continuum`` giving
quadrature points for :math:`1 - \lambda`:

.. literalinclude:: ../../examples/wealth_tails.py
   :pyobject: mean_field

The simulations below run economies of 1,000 to 1,000,000 agents, 1,000,000
agents in all per run, for 100,000 rounds each. For 1,000,000 agents the
share of the richest 1% rises from 12% after 100 rounds to 34% after 1,000
rounds and 59% after 100,000 rounds. It differs from the mean field for an
endless economy by less than 0.011 throughout; the largest difference, 0.010,
comes in the first rounds, while the random shares of single trades still
decide who is richest. :math:`c` falls from 0.20 to 0.088 between 100 and
100,000 rounds. The mean field predicts that an endless economy keeps going:
the richest 1% own 67% after 1,000,000 rounds, and :math:`c` falls like
:math:`1 / \ln t` after :math:`t` rounds, with :math:`c \ln t` at 0.93 after
100 rounds and 1.00 after 1,000,000.

A finite economy settles once its thriftiest agents have caught up. Its
thriftiest agent has :math:`1 - \lambda` of about :math:`1 / N`, so its
relaxation time is of the order of :math:`N` rounds [CC2007]_, and coming close
to the settled level takes many times that. The triangles mark the level at
which the mean-field equation settles for the saving rates drawn in each run:
48.7% for economies of 1,000 agents, averaged over the 1,000 economies of the
run, 58.7% for 10,000 agents, 65.7% for 100,000 and 67.9% for the single
economy of 1,000,000. Economies of 1,000 agents come within 0.003 of their
level after 31,623 rounds, while economies of 10,000 agents are still 0.015
short of theirs after 100,000 rounds.

.. figure:: images/wealth_settling.svg
   :alt: Left, the share of the richest 1% against rounds of trade on a log scale for economies of 1000 to 1000000 agents; all follow the dashed mean-field curve and the smaller economies level off at the triangles. Right, the mean wealth of an agent who saves nothing, falling with the rounds.

The settled level also depends on the draw of saving rates, since the richest
1% are the few thriftiest agents. Over fresh draws it averages 49% for
economies of 1,000 agents, 60% for 10,000, 67% for 100,000 and 72% for
1,000,000, with standard deviations of 17, 12, 9 and 7 percentage points; the
67.9% of the single economy of 1,000,000 above is one such draw. The
inequality at which a simulation of this model settles therefore depends on
the number of agents simulated, and a small simulation that has reached a
steady state does not show the steady state of a large economy. Seeing this
takes many agents and many rounds: here :math:`5 \times 10^{10}` trades for
each of the four runs.

Run the study
-------------

.. code-block:: bash

   python examples/wealth_tails.py --gpu --out docs/science/data/wealth_tails.json   # needs CuPy
   python examples/wealth_tails.py --out docs/science/data/wealth_tails.json         # CPU
   python docs/science/make_figures.py

The record of this page was made with AMBER 0.9.2 on one NVIDIA GeForce RTX
3090; the whole study took 15 minutes, of which the run of 10,000,000 agents
for 10,000 rounds took 217 seconds. On one thread of an Intel Core
i9-11900KF CPU, timed rounds put the same study at about 6 hours, 2 of them
for the run of 10,000,000 agents. ``--small`` runs a version that takes 5
seconds on that CPU. The figures are drawn from
``docs/science/data/wealth_tails.json``.

References
----------

.. [DY2000] A. Drăgulescu and V. M. Yakovenko, "Statistical mechanics of
   money", *The European Physical Journal B* 17, 723–729 (2000).
   `doi:10.1007/s100510070114 <https://doi.org/10.1007/s100510070114>`__

.. [CC2000] A. Chakraborti and B. K. Chakrabarti, "Statistical mechanics of
   money: how saving propensity affects its distribution", *The European
   Physical Journal B* 17, 167–170 (2000).
   `doi:10.1007/s100510070173 <https://doi.org/10.1007/s100510070173>`__

.. [PCK2004] M. Patriarca, A. Chakraborti and K. Kaski, "Statistical model
   with a standard Γ distribution", *Physical Review E* 70, 016104 (2004).
   `doi:10.1103/PhysRevE.70.016104 <https://doi.org/10.1103/PhysRevE.70.016104>`__

.. [CCM2004] A. Chatterjee, B. K. Chakrabarti and S. S. Manna, "Pareto law in
   a kinetic model of market with random saving propensity", *Physica A* 335,
   155–163 (2004).
   `doi:10.1016/j.physa.2003.11.014 <https://doi.org/10.1016/j.physa.2003.11.014>`__

.. [CCS2005] A. Chatterjee, B. K. Chakrabarti and R. B. Stinchcombe, "Master
   equation for a kinetic model of a trading market and its analytic
   solution", *Physical Review E* 72, 026126 (2005).
   `doi:10.1103/PhysRevE.72.026126 <https://doi.org/10.1103/PhysRevE.72.026126>`__

.. [PCHG2007] M. Patriarca, A. Chakraborti, E. Heinsalu and G. Germano,
   "Relaxation in statistical many-agent economy models", *The European
   Physical Journal B* 57, 219–224 (2007).
   `doi:10.1140/epjb/e2007-00122-7 <https://doi.org/10.1140/epjb/e2007-00122-7>`__

.. [CC2007] A. Chatterjee and B. K. Chakrabarti, "Kinetic exchange models for
   income and wealth distributions", *The European Physical Journal B* 60,
   135–149 (2007).
   `doi:10.1140/epjb/e2007-00343-8 <https://doi.org/10.1140/epjb/e2007-00343-8>`__
