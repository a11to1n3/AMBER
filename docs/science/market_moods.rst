Why do wild days on the stock market cluster?
=============================================

.. meta::
   :description: A case study with AMBER ABM: traders who copy each other's mood are fitted to 100 years of U.S. stock returns and tested on how the wild days cluster, in markets of up to 1,000,000 traders.

.. container:: case-facts

   **Field** Finance · **Level** Intermediate · **Data** daily U.S. stock returns,
   1926–2026 · **Checked against** beta law, Kirman's birth-death chain

Large daily gains and losses are far more common on stock markets than a bell
curve allows, and they come in clusters: a wild day is followed by more wild days
for months, while the direction of the moves stays nearly unpredictable
[Cont2001]_. One explanation needs no news. Traders copy each other's mood, so
calm and nervous times arise by themselves [Kirman1993]_ [ALW2005]_. This case
study simulates such a market, fits it to 100 years of daily returns, and asks whether
the wild days then cluster as they do in the real market, and whether copying still
matters when the market is large.

With three numbers fitted to the sizes of the moves, moves of more than four standard
deviations happen on 0.54% to 0.86% of the days in the middle 90% of the simulated markets, and
on 0.74% of the real days; a bell curve gives 0.006%. How the wild days follow each other tests the
model. They cluster, but the model keeps them together too tightly for the first months and has
nearly forgotten them after 400 days, while the real record as a whole has not. The result
also depends on the size of the market. If a trader copies as many others in a market of 100,000
traders as in one of 1,000, the wild days are nearly gone.

- Script: `examples/market_moods.py <https://github.com/a11to1n3/AMBER/blob/main/examples/market_moods.py>`_
- Notebook: `examples/market_moods.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/market_moods.ipynb>`_
  (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/market_moods.ipynb>`__)

The model
---------

Each trader is calm or nervous. In every round, a trader may take over the mood of
another trader met at random, and once in a while a trader changes mood without
copying. Calm traders buy below the value of the companies and sell above it, which
keeps the price in place; nervous ones push it around. Alfarano, Lux and Wagner show
that the return of a day is then close to

.. math::

   r = \sigma \, \frac{z}{1 - z} \, \eta,

where :math:`z` is the share of nervous traders and :math:`\eta` a random number
with mean 0 and variance 1, here from a normal distribution [ALW2005]_. They call
the two kinds fundamentalists and noise traders.

.. literalinclude:: ../../examples/market_moods.py
   :pyobject: Market

Two numbers describe the swings of the mood: :math:`\varepsilon_1` and
:math:`\varepsilon_2`, how often a trader turns nervous or calm without copying,
each divided by how often a trader copies one particular other trader. In a market of many
traders :math:`z` follows a beta distribution with these two parameters
[ALW2005]_. Copying often, and changing mood alone rarely, makes both numbers small
and the swings of the mood large. The returns have a power-law tail with exponent
:math:`\varepsilon_2`: the share of days with a move above :math:`x` falls like
:math:`x^{-\varepsilon_2}`.

Fitting 100 years of returns
----------------------------

The data are the 26,360 daily returns of the U.S. stock market above the interest
rate from July 1926 to October 2026 [French]_. The script downloads them; the record
of this page holds only statistics of them. Maximum likelihood for the size of the
returns, which ignores the order of the days, gives :math:`\varepsilon_1 = 9.65`,
:math:`\varepsilon_2 = 4.52` and :math:`\sigma = 0.316\%`, the standard deviation of a day's
return when half of the traders are nervous. One more number sets the pace: the share :math:`z` forgets its past over :math:`\tau` days. The correlation between
the sizes of two moves up to 400 days apart fits best with :math:`\tau = 210`.

The study then simulates 400 markets of 1,000 traders, each as long as the real record. The
size of 1,000 is a choice and not a fitted number. The sizes of the moves agree. In both the real record and the median
simulated one, 1.71% of the days move by more than three standard deviations. More than five
happen on 0.38% of the real days and on 0.34% of the simulated ones, and the largest move is
16.2 standard deviations in the real record and 14.5 in the median simulated one. The usual
estimate of the tail exponent from the largest 1% of the moves is 3.13 for the real market and
between 2.70 and 4.22 for the middle 90% of the simulated ones. It lies below
:math:`\varepsilon_2 = 4.52`, because the pure power law starts only beyond the moves that a
record of 100 years contains. This agreement checks the fit and is not evidence for copying:
independent days drawn from the same law would have moves of the same sizes. The evidence has to
come from the order of the days.

.. figure:: images/market_century.svg
   :alt: Left, the mean size of the daily moves in each month from 1926 to 2026, with peaks around 1930, 1987, 2008 and 2020. Right, the same for one simulated market over 105 years, with similar peaks at random times.

.. figure:: images/market_facts.svg
   :alt: Left, the share of days with a move larger than a given size on logarithmic scales, with the U.S. market on the curve of the model and far above the bell curve. Right, the correlation between the sizes of moves 1 to 400 days apart, which falls from 0.3 to 0.09 in the U.S. market and from 0.37 to 0.03 in the median simulated market.

The clusters fit less well. The sizes of two moves 20 days apart have a correlation of 0.23
in the real record and 0.31 in the median simulated one, and 400 days apart 0.085 and 0.027. The
real values lie below the middle 90% of the simulated markets at 1, 10, 20 and 50 days and above
it at 400 days. A market with one pace forgets almost exponentially, while the real one forgets
fast at first and slowly later. Kirman's chain, in which one trader changes mood at a
time, can be solved without a simulation and clusters much like the simulated markets, with a
correlation of 0.33 for moves 20 days apart.

The fit is not constant over the century either. The days up to July 1974 alone give
:math:`\varepsilon_2 = 3.4` and :math:`\tau = 420`, and those after it 5.8 and 90. The correlation
400 days apart is 0.145 in the first half and 0.020 in the second, so the slow part of the decay
comes from the first half, which holds the crash of 1929 and the 1930s. Kononovicius and Gontis let
the pace depend on the state of the market, which changes how slowly such a model forgets [KG2012]_.

A large market
--------------

Real markets have far more than 1,000 traders. What happens in a larger market depends
on how many others each trader copies. In the fitted market of 1,000 traders, each copies
another one on about four of ten days.

If the chance that two given traders meet stays the same, every trader copies more others in
a larger market: 0.43 a day among 1,000 traders, 4.5 among 10,000 and 46 among 100,000. The mood
then swings as far as before. The standard deviation of :math:`z` lies between 0.118 and 0.127 for
markets of 100 to 100,000 traders, against 0.120 in theory, and between 0.69% and 0.73% of the days
move by more than four standard deviations.

If instead every trader copies 0.43 others a day in markets of all sizes, and changes mood
alone as often as before, then
:math:`\varepsilon_1` and :math:`\varepsilon_2` grow with the number of traders :math:`N`, and the
swings shrink like :math:`1/\sqrt{N}`: from 0.119 for 1,000 traders to 0.039 for 10,000 and 0.0041
for 1,000,000. The wild days go with them. Moves beyond four standard deviations happen on 0.043% of
the days with 10,000 traders and on 0.01% with 100,000, close to the 0.006% of the bell curve, and
the correlation between the sizes of moves 20 days apart falls from 0.31 to 0.045 and 0.009. In the
other direction, a market of 100 traders who copy at this pace is often nervous almost as a whole.
The theory for large markets does not apply to it, since its law for the returns has no finite
standard deviation there:

.. figure:: images/market_sizes.svg
   :alt: Left, the standard deviation of the share of nervous traders against the number of traders. It stays near 0.12 if traders copy more others in larger markets and falls like one over the square root if they copy a fixed number. Right, the share of days beyond four standard deviations, which stays at the level of the U.S. market in the first case and falls to the bell curve in the second.

If the mood is to swing as far and at the same pace, the number of others that a trader copies has
to grow in proportion to the size of the market, as Alfarano and Milaković derive for traders on
networks [AM2009]_. If traders copy one at a time, the fitted numbers require one copied trader a day
for every :math:`\tau (\varepsilon_1 + \varepsilon_2) \approx 3{,}000` traders in the market; the
simulation needs up to 1.4 times as many, because all its traders copy at the same moment.

Nobody copies hundreds or thousands of others one by one every day. Alfarano and Milaković also show
a way out. If a small core of opinion leaders copy each other, and each of them has the same number of
followers, the whole market swings like a market of the size of the core.

What the model leaves out
-------------------------

There is no news and no calendar in this model, and it has one pace, while the real
market seems to have several. Wars and crises raise the number of wild days in the data too, and
the fit puts all of them down to copying. The study shows how far copying alone can go,
and not that copying is the cause of wild days. For a survey of mechanisms see [LA2016]_.

Run the study
-------------

.. code-block:: bash

   python examples/market_moods.py --gpu --out docs/science/data/market_moods.json   # needs CuPy
   python examples/market_moods.py --out docs/science/data/market_moods.json         # CPU
   python docs/science/make_figures.py

The record of this page was made with AMBER 0.9.2 on one NVIDIA GeForce RTX 3090, in
18 minutes. ``--small`` runs a short version without the data. The figures are
drawn from ``docs/science/data/market_moods.json``.

References
----------

.. [Cont2001] R. Cont, "Empirical properties of asset returns: stylized facts and
   statistical issues", *Quantitative Finance* 1, 223–236 (2001).
   `doi:10.1080/713665670 <https://doi.org/10.1080/713665670>`__

.. [Kirman1993] A. Kirman, "Ants, rationality, and recruitment", *Quarterly Journal of
   Economics* 108, 137–156 (1993).
   `doi:10.2307/2118498 <https://doi.org/10.2307/2118498>`__

.. [ALW2005] S. Alfarano, T. Lux and F. Wagner, "Estimation of agent-based models: the
   case of an asymmetric herding model", *Computational Economics* 26, 19–49 (2005).
   `doi:10.1007/s10614-005-6415-1 <https://doi.org/10.1007/s10614-005-6415-1>`__

.. [French] K. R. French, data library, "Fama/French 3 factors (daily)", column
   ``Mkt-RF``.
   `Data library <https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html>`__

.. [AM2009] S. Alfarano and M. Milaković, "Network structure and N-dependence in
   agent-based herding models", *Journal of Economic Dynamics and Control* 33, 78–92
   (2009).
   `doi:10.1016/j.jedc.2008.05.003 <https://doi.org/10.1016/j.jedc.2008.05.003>`__

.. [KG2012] A. Kononovicius and V. Gontis, "Agent based reasoning for the non-linear stochastic
   models of long-range memory", *Physica A* 391, 1309–1314 (2012).
   `doi:10.1016/j.physa.2011.08.061 <https://doi.org/10.1016/j.physa.2011.08.061>`__

.. [LA2016] T. Lux and S. Alfarano, "Financial power laws: empirical evidence, models,
   and mechanisms", *Chaos, Solitons & Fractals* 88, 3–18 (2016).
   `doi:10.1016/j.chaos.2016.01.020 <https://doi.org/10.1016/j.chaos.2016.01.020>`__
