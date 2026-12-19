Did a third of the boys escape the school flu of 1978?
=======================================================

.. meta::
   :description: A case study with AMBER ABM: the influenza outbreak in an English boarding school in 1978, simulated boy by boy. The daily counts cannot tell whether the boys who stayed well were immune or caught the flu without feeling ill.

.. container:: case-facts

   **Field** Epidemiology · **Level** Advanced · **Data** daily counts from a
   boarding school in 1978 · **Checked against** the exact distribution of the
   size of an outbreak

In January 1978 influenza reached an English boarding school for boys. Within two weeks 512 of
the 763 boys fell ill, and the number of boys in bed on each day was published [BMJ1978]_.
These numbers are a classic example in textbooks, because the simplest model of an epidemic
follows them well. Yet a disease that spreads as fast as this one should have reached nearly
everyone. The textbook model predicts 744 boys who fall ill instead of 512. This case study
simulates the school boy by boy and asks what kept the others out of bed.

The counts alone cannot say. The model follows them about equally well if a third of the boys
were immune beforehand, if the boys differed strongly in how easily they catch the flu, or if
about a third caught it and passed it on without feeling ill. If all boys catch the flu equally
easily and all who catch it fall ill, the model rarely comes close to the data, and then the
infections follow each other after only about 0.7 days. In another boarding school in the same
winter, where blood samples were taken, six of the 27 infected boys in a small group had no
symptoms, and only two of 29 escaped the infection [DGS1984]_.

- Script: `examples/school_flu.py <https://github.com/a11to1n3/AMBER/blob/main/examples/school_flu.py>`_
- Notebook: `examples/school_flu.ipynb <https://github.com/a11to1n3/AMBER/blob/main/examples/school_flu.ipynb>`_
  (`open in Colab <https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/school_flu.ipynb>`__)

The data
--------

The report gives two numbers for each day from 22 January to 4 February: the boys in bed and
the convalescents. At the peak, on 27 January, 298 boys were in bed. The numbers were read from
the printed figure and are distributed with the R package ``outbreaks``. The report also gives
the number of boys who fell ill. 113 younger boys lived in one house and the others in ten
houses of about 60, 65 in the model [Avilov2024]_.

The textbook model
------------------

In the textbook model every boy can catch the flu, all boys meet each other, and the boys in
bed are the infectious ones. Its best fit to the boys in bed misses them by 17 boys on average
(root mean square). One case infects :math:`R = 3.8` others at the start. In a school without
immunity the share :math:`z` of boys who catch the flu then follows from

.. math::

   1 - z = e^{-R z},

which gives 98%, or 744 boys. Avilov and colleagues review the earlier attempts to fit these
data and note that most of them ignored the number of boys who fell ill [Avilov2024]_. Their
own model fits both daily numbers and the number who fell ill if about 249 boys were immune at
the start.

The school, boy by boy
----------------------

A boy who catches the flu is infectious after a while, goes to bed, gets up as a convalescent,
and is well again. The four times are drawn from gamma distributions. A boy in bed no longer
infects anyone, because he is away from the others. This is one difference from the textbook
model: the infections happen before the boys appear in the counts.

.. literalinclude:: ../../examples/school_flu.py
   :pyobject: SchoolFlu

One model holds 10,000 copies of the school, each with its own parameters, so a step updates
7,630,000 boys. To check the model, the study compares the number of infected boys with its
exact distribution, which can be computed event by event if the infectious time is exponential.
For :math:`R = 3` 66.2% of 20,000 schools have a large outbreak, against 66.6% in theory, and
716.4 boys are infected in them on average, against 717.1. The second difference is small but
not due to chance: it comes from the steps of three hours, which make the infectious time 0.4%
too short on average.

Five explanations
-----------------

The study compares five versions of the school:

- **All alike.** Every boy can catch the flu, all equally easily, and all meet each other.
- **Separate houses.** A share of the contacts stays within the house.
- **Some immune.** A share of the boys cannot catch this flu.
- **Varied.** The boys differ in how easily they catch it.
- **Some not ill.** A share of the infected boys infects others, but never goes to bed. These are
  the silent cases.

Each version is fitted to three things at once: the boys in bed, the convalescents, and the
number who fell ill. The distance between a simulated school and the real one is the root mean
square of the three differences. The fit uses approximate Bayesian computation: it simulates
very many schools with parameters from wide ranges, keeps the closest ones, draws new
parameters near the kept ones, and repeats [Beaumont2009]_. Each version was fitted three
times, which took 14 million simulated schools in all. The fit also yields how often a school
comes close to the data if its parameters are drawn at random from the whole range. This number
does not favour versions with more parameters, as these waste more of their draws, but it
depends on the ranges.

.. figure:: images/flu_school.svg
   :alt: Two charts of the two weeks from 22 January. Left, the boys in bed, with the data as dots, the textbook model, and the school model in which some boys do not feel ill as a line with a band. Right, the convalescents with the same model and the data.

   Line and band: the median and the range of 90% of the schools that come as close to the data as those kept by the fit.

Within 39 boys of the data lie about 7 of 10,000 schools with some immune boys, 5 with varied
boys and 8 with boys who do not feel ill, but only 0.7 if all are alike and 0.6 with separate
houses:

.. figure:: images/flu_explanations.svg
   :alt: Left, the share of schools close to the data for each of the five explanations, with one dot for each of three fits. It is about seven to fourteen times as large for immune, varied and silent boys as for the other two. Right, the number of infections per case against the days from one infection to the next for the schools that fit. If all boys are alike, about nine in ten points lie below one day; if some do not feel ill, they reach into the range measured with volunteers.

   Left: one dot for each of three fits. Right: one dot for each fitted school. Grey: the estimates for infected volunteers.

The right panel shows how the version in which all are alike comes close at all. With :math:`R
= 1.7` an outbreak ends by itself after it has reached about 69% of the boys. But such an
outbreak grows as fast as the real one only if one infection follows the other after about 0.7
days on average, including the three hours that a time step adds. In more than nine out of ten
of these schools it takes less than a day. This is too fast for influenza. In experiments,
infected volunteers shed hardly any virus during the first half day and the most on the second
day, which puts the time from one infection to the next at 2.3 days on average for this type of
virus, with estimates from 1.5 to 2.7 [Carrat2008]_. In a school it may be somewhat shorter,
because boys in bed infect nobody.

The other three versions also fit with the usual time of 1.5 to 2.7 days. In 95% of these
schools one case then infects more than 3.5 to 4.3 others at the start, depending on the
version, if nobody is immune. The counts set no clear upper limit: the middle of the fitted
values, 10 to 12, and their upper end, about 26, depend on the range from which :math:`R` is
drawn, here 1 to 30. For an influenza pandemic in a whole population 1 to 4 is typical. Avilov
and colleagues find 8.1 and explain it with the many contacts in a boarding school
[Avilov2024]_.

The houses do not help. The fitted share of contacts within the house covers almost the whole
range, from 5% to 90%, and the infections still follow each other after about 0.7 days.

To test the fit, twelve made-up schools with some boys who do not feel ill took the place of
the real one. Their parameters were drawn from the fit to the real one, and two of the twelve
are the same. The range that holds 90% of the fitted values contained the true share of boys
who do not feel ill in all twelve, and 113 of the 120 true parameters. This tests how well the
fit finds the parameters of a version, not whether it can tell the versions apart.

Why the counts cannot decide
----------------------------

Take two schools. In the first, a share :math:`p` of the infected boys does not feel ill, and
one case infects :math:`R` others at the start. In the second, the same share of the boys is
immune, and one case would infect :math:`R / (1 - p)` others if nobody were. In the second
school each case has :math:`1 / (1 - p)` times as many contacts, but only a share :math:`1 - p`
of them can catch the flu. So each case infects as many others as in the first school, and
averaged over chance both schools have the same curves, apart from a shift in time. This holds
for every :math:`p` and every :math:`R`, so more counts of the same kind would not help. It
also makes no difference if silent cases infect fewer boys than the others do: this changes
only :math:`R`. The two schools differ in the boys who never go to bed. In the first nearly all
of them have had the flu, in the second none.

Blood samples can tell the difference. They were taken every year at Christ's Hospital, another
English boarding school, which had an outbreak of the same type of influenza in February 1978.
Of its 800 boys 420 fell ill, and an estimated 90% were infected. Of 29 boys with samples over
the years, 27 were infected in 1978, and six of these had no symptoms. None of them had met
this type of influenza before, which had been absent for 20 years [DGS1984]_. Among infected
volunteers, one in three had no symptoms [Carrat2008]_. This suggests that few of the boys in
the school of this page were immune, and that many who stayed out of bed had caught the flu as
well. The counts themselves neither support nor contradict this.

What the model leaves out
-------------------------

Each version contains one explanation only, while the real school may have combined them. 630
of the boys had been vaccinated in October 1977, though against other types of influenza
[Avilov2024]_. The ranges from which the parameters are drawn are wide but chosen by hand, and
other ranges would change how often each version comes close. Boys in bed infect nobody in the
model, and every day is like the others, without lessons, meals or a weekend. The model of
Avilov and colleagues, in which some boys are infectious at once, also has reasonable fits
without immunity, though its best fit has it. A simpler version of their model did not fit
without immunity [Avilov2024]_.

Run the study
-------------

.. code-block:: bash

   python examples/school_flu.py --gpu --out docs/science/data/school_flu.json   # needs CuPy
   python examples/school_flu.py --out docs/science/data/school_flu.json         # CPU
   python docs/science/make_figures.py

The record of this page was made with AMBER 0.9.2 on one NVIDIA GeForce RTX 3090, in about four
hours. ``--small`` runs a short version. The figures are drawn from
``docs/science/data/school_flu.json``.

References
----------

.. [BMJ1978] Anonymous, "Epidemiology: Influenza in a boarding school", *British
   Medical Journal* 1 (6112), 587 (1978).
   `PMC1603269 <https://www.ncbi.nlm.nih.gov/pmc/articles/PMC1603269/>`__

.. [Avilov2024] K. K. Avilov, Q. Li, L. Lin, H. Demirhan, L. Stone and D. He, "The
   1978 English boarding school influenza outbreak: where the classic SEIR model fails",
   *Journal of the Royal Society Interface* 21, 20240394 (2024).
   `doi:10.1098/rsif.2024.0394 <https://doi.org/10.1098/rsif.2024.0394>`__

.. [Beaumont2009] M. A. Beaumont, J.-M. Cornuet, J.-M. Marin and C. P. Robert, "Adaptive
   approximate Bayesian computation", *Biometrika* 96, 983–990 (2009).
   `doi:10.1093/biomet/asp052 <https://doi.org/10.1093/biomet/asp052>`__

.. [Carrat2008] F. Carrat, E. Vergu, N. M. Ferguson, M. Lemaitre, S. Cauchemez, S. Leach and
   A.-J. Valleron, "Time lines of infection and disease in human influenza: a review of
   volunteer challenge studies", *American Journal of Epidemiology* 167, 775–785 (2008).
   `doi:10.1093/aje/kwm375 <https://doi.org/10.1093/aje/kwm375>`__

.. [DGS1984] J. R. Davies, E. A. Grilli and A. J. Smith, "Influenza A: infection and
   reinfection", *Journal of Hygiene* 92, 125–127 (1984).
   `doi:10.1017/S002217240006410X <https://doi.org/10.1017/S002217240006410X>`__
