Where would measles spread?
===========================

.. meta::
   :description: A case study with AMBER ABM: 1,129,795 pupils in 2,472 schools of Washington State, with the recorded share of exempt pupils in each, show how the average of a county can hide the risk of a large measles outbreak.

.. container:: case-facts

   **Field** Epidemiology · **Level** Beginner · **Data** school immunization records
   of Washington State, 2016–17 · **Checked against** branching processes, final-size
   equations

In the school year 2016–17, 3.1% of the pupils in the school records of Washington State
had an exemption from the measles vaccine. A pupil is called susceptible here if the pupil can
catch measles. With the assumptions of this study, one case would infect 0.90 others on average if
the susceptible pupils were spread evenly over the state, and outbreaks would stay small. They were
not spread evenly. This case study puts all 1,129,795 pupils of the records into one agent table,
school by school, lets one case arrive in every county, and shows how much the place of the
susceptible pupils matters.

The average of a county can hide the risk. In King County, the largest of the state, a case would infect
0.84 others on average if the susceptible pupils were dealt out evenly over the schools, and the mean
outbreak has 5.8 cases. In the model with the real schools the first case infects about 1.05 others, because
susceptible pupils share schools, and the mean outbreak has 232 cases. Most outbreaks stay small even then,
and about one in ten becomes very large. Who is vaccinated also matters: in Clark County, 500 more
vaccinations cut the mean outbreak from 741 cases to 296 if they reach exempt pupils anywhere, and to 164 if
they go to the schools with the largest share of exempt pupils first. These numbers depend on
assumptions that are varied below, and they are not forecasts.

- Script: `examples/measles_schools.py <https://github.com/a11to1n3/AMBER/blob/main/examples/measles_schools.py>`_
- Notebook: `examples/measles_schools.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/measles_schools.ipynb>`_
  (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/measles_schools.ipynb>`__)

The data
--------

The Washington State Department of Health publishes the number of pupils of each school from
kindergarten to grade 12, and how many of them have an exemption from each vaccine [WADOH]_. The study
uses the 2,472 schools that reported pupils; 117 others did not report. Of the 1,129,795 pupils, 34,582
(3.06%) were exempt from the vaccine against measles, for medical, personal or religious reasons. Two
doses of it are about 97% effective [CDC]_. The study therefore counts every exempt pupil as susceptible, and
every other pupil as vaccinated and susceptible with probability 0.03.

This does not mean that 97% of the pupils were vaccinated. A further 84,023 pupils (7.4%), and 16% of the pupils
in Clark County, had neither a complete record of vaccinations nor an exemption. The data do not say which
vaccine they lacked, and the study counts them as vaccinated against measles. If one in ten of them
was not, one case would infect more than one other on average even with an even spread over the state. The
numbers of susceptible pupils are therefore more likely too low than too high, although some exempt pupils are
vaccinated.

The model
---------

One step is one generation of infections. With everyone susceptible, a case infects
:math:`R_0` others; estimates for measles are often given as 12 to 18, although they vary
more than that [Guerra2017]_, and the study uses 15. A share :math:`w` of the contacts is
in the own school and the rest anywhere in the county. The study uses :math:`w = 0.5`,
which is an assumption and not a measurement, and varies it below. The first case is a susceptible
pupil drawn at random. With ``placement="even"`` the same susceptible pupils of each county are dealt out
at random over its schools:

.. literalinclude:: ../../examples/measles_schools.py
   :pyobject: MeaslesSchools

The average and the schools
---------------------------

If susceptible pupils and contacts are spread evenly, one case infects :math:`R = R_0 s` others on average,
where :math:`s` is the share of susceptible pupils. For the whole state :math:`R = 0.90`, and one
case leads to about :math:`1/(1 - R) = 9.6` cases in all. With all contacts anywhere in the state, the mean of 5,000
simulated outbreaks is 9.2 cases, with a standard error of 0.4; with half of the contacts inside
the schools it is 7.3. With :math:`R_0 = 18` instead of 15, :math:`R` would be 1.07, and outbreaks would no
longer stay small.

The counties differ. In 26 of the 39, with 79% of all pupils, :math:`R` is below 1. The study lets one case
arrive in each county 1,000 times. With the susceptible pupils of each county dealt out evenly over
its schools, the mean outbreak in each of these 26 counties is at most 20.4 cases. With the real schools it is
232 in King County (:math:`R = 0.84`), 390 in Snohomish County (0.97) and 124 in Thurston County
(0.97). Where :math:`R` is below 1, a large outbreak needs a group of schools with many susceptible
pupils. Such groups push up the number of pupils whom the first case infects: from 0.84 to 1.05 in King County, and from
0.97 to 1.09 in Snohomish County. In other counties the place of the susceptible pupils hardly matters, as in
Yakima County, with 2.5 cases against 2.2. Masters et al. found in computational experiments that vaccination rates
averaged over larger areas hide the potential for outbreaks [Masters2020]_.

A mean of 232 cases does not describe a typical outbreak. In King County, half of the outbreaks end with at most
2 cases and 84% with fewer than 20, while the largest tenth have at least 1,729. The mean comes from these few and
has a standard error of 21. The chance of 20 cases or more is highest in a few small counties with
many exempt pupils, such as Jefferson County with 2,635 pupils, where it is 79%.

.. figure:: images/measles_counties.svg
   :alt: Left, the mean number of cases from one case in each county against the average number of infections per case if susceptible pupils are spread evenly. With even placement the counties follow the curve one over one minus R and fall below it near R equal to 1; with the real schools several large counties lie far above it, King County by a factor of 36. Right, the chance of 20 cases or more, which is higher with the real schools in most large counties.

What depends on the assumptions
-------------------------------

The study repeats all counties with other values of :math:`R_0` and :math:`w`. The mean outbreak in King County
changes as follows:

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Assumption
     - Real schools
     - Dealt out evenly
   * - :math:`R_0 = 15`, :math:`w = 0.5`
     - 232
     - 5.8
   * - :math:`R_0 = 12`, :math:`w = 0.5`
     - 46
     - 2.8
   * - :math:`R_0 = 18`, :math:`w = 0.5`
     - 1,045
     - 39
   * - :math:`R_0 = 15`, :math:`w = 0`
     - 6.6
     - 6.2
   * - :math:`R_0 = 15`, :math:`w = 0.25`
     - 202
     - 5.9
   * - :math:`R_0 = 15`, :math:`w = 0.75`
     - 89
     - 5.6

If all contacts are anywhere in the county (:math:`w = 0`), it does not matter who shares a school. With more
contacts inside schools the place matters, and the effect is largest when a case both infects the own school and
reaches others. In King, Pierce, Snohomish and Thurston County the mean outbreak with
the real schools is more than twice that with even placement in every row with :math:`w` above 0.

The order of the counties changes as well. With :math:`R_0 = 15`, Clark County has the largest mean outbreak,
700 cases in these 1,000 runs and 741 in the 5,000 runs below. With :math:`R_0 = 12`, seven other counties have larger ones, the largest in Stevens
County.

Clark County
------------

In Clark County 5.0% of the 81,818 pupils were exempt, and :math:`R = 1.18` is above 1 even with
evenly spread contacts, the highest value of all counties with more than 6,000 pupils. A case that
arrives there has two kinds of outcome. Two thirds of the 5,000 simulated outbreaks
ended by themselves with at most 200 cases, and 31% of all ended with the first case. The other third
infected between about 1,300 and 3,200 pupils:

.. figure:: images/measles_clark.svg
   :alt: Left, a histogram of the sizes of 5,000 simulated outbreaks in Clark County on logarithmic scales. Two thirds lie between 1 and 200 cases, one third between 1,300 and 3,200. Right, the mean number of cases against the number of exempt pupils vaccinated, which falls faster if the schools with the largest share of exempt pupils come first.

If schools are large, the share of each school that a large outbreak infects can be calculated: the
infected share :math:`z_j` of school :math:`j` with susceptible share :math:`s_j` solves

.. math::

   z_j = s_j \bigl(1 - e^{-R_0 (w z_j + (1 - w) z)}\bigr),

where :math:`z` is the infected share of the county. With all contacts anywhere in the county
(:math:`w = 0`) this gives 1,857 cases, and the simulated large outbreaks have 1,858 on average. The more
contacts stay in the school, the more the simulation falls below the theory: by 4% for
:math:`w = 0.25`, 8% for 0.5 and 17% for 0.75. Real schools are small, and in a small school a case soon
runs out of susceptible pupils to infect.

Whom to vaccinate
-----------------

The last part of the study vaccinates some of the 4,104 exempt pupils of Clark County before the case
arrives. 500 vaccinations, one in eight exempt pupils, cut the mean outbreak from 741 cases to 296 if
they reach exempt pupils at random. If they always go to the school with the largest share of exempt
pupils at that moment, the mean falls to 164. With 1,000 vaccinations it is 58 and 27 cases, and with
2,000 the two ways differ little (6.2 and 5.4). The same effort protects more pupils where the
susceptible ones are together. The study does not separate the pupils with a medical exemption, who
cannot be vaccinated.

This needs contacts inside schools. For 500 vaccinations at random and by school, the means are 146 and 147 cases with
:math:`w = 0`, 215 and 165 with 0.25 and 225 and 87 with 0.75.

What the model leaves out
-------------------------

Two years after these records, 71 people fell ill with measles in Clark County [Carlson2019]_. The first
patient had recently arrived from abroad, and the outbreak ended after a response by about 200 people, with contact
tracing, quarantine and vaccination. Most transmissions took place in households (51%) and churches (25%), and the
patients were 1 to 39 years old. The model has no response, no households or churches, and neither adults nor
children below school age. Its outbreaks show what the assumptions lead to; they are not an estimate of what would have
happened in 2018–19, and one real outbreak cannot test them.

The schools stand in for the families and communities that share the decision not to vaccinate. No infection
crosses a county line. With :math:`R_0 = 12` instead of 15, 3% of the outbreaks in Clark County become large and the
mean is 33 cases; with 18 it is 54% and 1,918 cases. The numbers of cases are therefore much less certain than the
main result: where susceptible pupils share schools, the average of a county can hide the risk of a large
outbreak.

Run the study
-------------

.. code-block:: bash

   python examples/measles_schools.py --gpu --out docs/science/data/measles_schools.json   # needs CuPy
   python examples/measles_schools.py --out docs/science/data/measles_schools.json         # CPU
   python docs/science/make_figures.py

The record of this page was made with AMBER 0.9.2 on one NVIDIA GeForce RTX 3090, in
about six hours. ``--small`` runs a short version. The figures are drawn from
``docs/science/data/measles_schools.json``, and the school records are in
``docs/science/data/wa_schools_2016_17.csv``.

References
----------

.. [Carlson2019] A. Carlson et al., "Notes from the field: community outbreak of measles —
   Clark County, Washington, 2018–2019", *Morbidity and Mortality Weekly Report* 68,
   446–447 (2019).
   `doi:10.15585/mmwr.mm6819a5 <https://doi.org/10.15585/mmwr.mm6819a5>`__

.. [WADOH] Washington State Department of Health, Office of Immunization and Child Profile,
   "All students, kindergarten through 12th grade, immunization data by school,
   2016–2017".
   `data.wa.gov <https://data.wa.gov/d/9zru-c2kz>`__

.. [CDC] Centers for Disease Control and Prevention, "Measles vaccination".
   `cdc.gov <https://www.cdc.gov/measles/vaccines/index.html>`__

.. [Guerra2017] F. M. Guerra et al., "The basic reproduction number (R0) of measles: a
   systematic review", *Lancet Infectious Diseases* 17, e420–e428 (2017).
   `doi:10.1016/S1473-3099(17)30307-9 <https://doi.org/10.1016/S1473-3099(17)30307-9>`__

.. [Masters2020] N. B. Masters et al., "Fine-scale spatial clustering of measles
   nonvaccination that increases outbreak potential is obscured by aggregated reporting
   data", *Proceedings of the National Academy of Sciences* 117, 28506–28514 (2020).
   `doi:10.1073/pnas.2011529117 <https://doi.org/10.1073/pnas.2011529117>`__
