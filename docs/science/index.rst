Science with AMBER
==================

.. meta::
   :description: Case studies that use AMBER ABM to answer research questions in epidemiology, ecology, economics, finance and social science, each with a notebook, a script, real data where there is any, and a record of its full-scale runs.

Each case study starts from a research question, builds an agent-based model
in AMBER to answer it, checks the model against what theory already
predicts, and then uses it to go further. Each comes with a notebook that
runs on a laptop or in Colab, and a script that runs the full study on a GPU
or a CPU and writes the record from which the figures of its page are drawn.

.. toctree::
   :hidden:

   epidemic_size
   measles_schools
   lynx_cycles
   wealth_tails
   market_moods
   long_ties

.. container:: gallery

   .. figure:: images/picture_measles_schools.svg
      :alt: Counties as dots, with the mean number of cases against the infections per case
      :target: measles_schools.html

      Where would measles spread?

   .. figure:: images/picture_market_moods.svg
      :alt: The size of the daily moves of the U.S. stock market from 1926 to 2026, with clusters of wild months
      :target: market_moods.html

      Why do wild days on the stock market cluster?

   .. figure:: images/picture_lynx_cycles.svg
      :alt: The number of lynx trapped from 1821 to 1934, rising and falling about every ten years
      :target: lynx_cycles.html

      Can chance alone drive the lynx cycle?

   .. figure:: images/picture_epidemic_size.svg
      :alt: Histogram of outbreak sizes, with one peak near zero and one near 0.8
      :target: epidemic_size.html

      How big does an epidemic get?

   .. figure:: images/picture_long_ties.svg
      :alt: Three curves of the share of people who adopted a habit over time
      :target: long_ties.html

      Do long-distance ties help a new habit spread?

   .. figure:: images/picture_wealth_tails.svg
      :alt: The share of agents with more than a given wealth, with a tail that grows longer over time
      :target: wealth_tails.html

      Why do wealth distributions grow fat tails?

Epidemiology
------------

:doc:`epidemic_size`
   One case arrives in a town. Thousands of towns simulated at once check
   that one number gives both the chance of a large outbreak and its size;
   models of up to 100,000 towns show how the size of large outbreaks
   scatters with the size of the town; and towns of 10,000,000 people show
   how variation in people's activity lowers the final size and the herd
   immunity threshold.

:doc:`measles_schools`
   The 1,129,795 pupils in the school records of Washington State, and one case of
   measles in every county. The average of a county can hide the risk of a large
   outbreak, because susceptible pupils share schools. How large the outbreaks
   become depends on assumptions that the study varies.

Ecology
-------

:doc:`lynx_cycles`
   Predators and prey that are born and die at random keep cycling where the
   averaged equations settle down, with the size and the rhythm that theory
   predicts. The cycles of the Canadian lynx from 1821 to 1934 are far larger and
   more regular than chance makes them in this model.

Economics and finance
---------------------

:doc:`wealth_tails`
   Agents meet in pairs and trade, keeping a fraction of their wealth. The
   model reproduces the exponential, gamma and Pareto laws of wealth.
   Economies of up to 1,000,000 agents, run for 100,000 rounds on a GPU, show
   that once saving rates differ, the richest 1% keep gaining for many times
   as many rounds as there are agents, and that the level at which a
   simulated economy settles depends on its number of agents.

:doc:`market_moods`
   Traders copy each other's mood. Fitted to the sizes of 100 years of daily
   moves, the model clusters the wild days, though not at the pace of the U.S.
   market, and the effect is gone in large markets unless traders copy ever more
   others.

Social science
--------------

:doc:`long_ties`
   A habit that needs two encouragements spreads over long-distance ties once a
   single contact persuades now and then. In towns of up to 10,000,000 people
   the study measures how rare that may be.
