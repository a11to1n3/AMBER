Science with AMBER
==================

.. meta::
   :description: Case studies that use AMBER ABM to answer research questions in economics and epidemiology, each with a notebook, a script and a record of its full-scale runs.

Each case study starts from a research question, builds an agent-based model
in AMBER to answer it, checks the model against what theory already
predicts, and then uses it to go further. Each comes with a notebook that
runs on a laptop or in Colab, and a script that runs the full study on a GPU
or a CPU and writes the record from which the figures of its page are drawn.

:doc:`wealth_tails`
   Agents meet in pairs and trade, keeping a fraction of their wealth. The
   model reproduces the exponential, gamma and Pareto laws of wealth.
   Economies of up to 1,000,000 agents, run for 100,000 rounds on a GPU, show
   that once saving rates differ, the richest 1% keep gaining for many times
   as many rounds as there are agents, and that the level at which a
   simulated economy settles depends on its number of agents.

:doc:`epidemic_size`
   One case arrives in a town. Thousands of towns simulated at once check
   that one number gives both the chance of a large outbreak and its size;
   models of up to 100,000 towns show how the size of large outbreaks
   scatters with the size of the town; and towns of 10,000,000 people show
   how variation in people's activity lowers the final size and the herd
   immunity threshold.

.. toctree::
   :hidden:

   wealth_tails
   epidemic_size
