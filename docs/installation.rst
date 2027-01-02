Installation
============

Requirements
------------

AMBER needs Python 3.10 or newer. Every release is tested on Python 3.10 to
3.14.

Core dependencies:

* **polars** >= 1.18.0 - High-performance DataFrame library
* **numpy** >= 1.21.0 - Numerical computing
* **networkx** >= 2.6 - Graph and network analysis

These are the oldest versions on which the full test suite passes; CI runs
it on Polars 1.18.0, NumPy 1.21.6 and networkx 2.6 with Python 3.10.

Optional plotting (``ambr[viz]``) pulls in **matplotlib** >= 3.3.0.
A GIF written by ``Recording.save`` also needs **Pillow**. An MP4 also needs
``imageio[ffmpeg]``. The HTML player needs none of these.
CI and documentation builds should set ``MPLBACKEND=Agg`` when a
non-interactive backend is required; AMBER never forces a matplotlib backend.

Install from PyPI
------------------

Install or upgrade the published package with pip.

.. code-block:: bash

   python -m pip install --upgrade ambr

This will install AMBER and all required dependencies.

A new release can change how a model behaves. The :doc:`changelog` lists the
changes of each release, and :doc:`reproducibility` says how to keep results
that can be repeated.

Install from Source
-------------------

To install the latest development version from GitHub:

.. code-block:: bash

   git clone --branch dev https://github.com/a11to1n3/AMBER.git
   cd AMBER
   pip install -e .

Development Installation
------------------------

For development, install with additional dependencies:

.. code-block:: bash

   git clone https://github.com/a11to1n3/AMBER.git
   cd AMBER
   pip install -e ".[dev]"

This includes testing, documentation, and code quality tools.

Verify Installation
-------------------

To verify that AMBER is installed correctly, run:

.. code-block:: python

   import ambr as am
   print(am.__version__)

You should see the version number printed without any errors.

Optional Dependencies
---------------------

AMBER extras (install what you need):

.. code-block:: bash

   # CPU acceleration (Numba + SciPy) — recommended on Mac / no-CUDA machines
   pip install 'ambr[perf]'

   # NVIDIA GPU lane. This installs the generic CuPy package.
   pip install 'ambr[gpu]'

   # SMAC Bayesian / multi-objective optimization (pins scikit-learn for SMAC 2.4)
   pip install 'ambr[advanced]'

   # SMAC examples that plot results (RandomForest search + matplotlib)
   pip install 'ambr[advanced,viz]'

   # Plot helpers (matplotlib; import ambr never pulls it until plot_* is used)
   pip install 'ambr[viz]'

   # Viewer GIF (matplotlib and Pillow)
   pip install 'ambr[viz]' pillow

   # Viewer MP4 (matplotlib and imageio with ffmpeg)
   pip install 'ambr[viz]' 'imageio[ffmpeg]'

   # Results as pandas DataFrames (pandas + pyarrow)
   pip install 'ambr[pandas]'

   # Columns and the browser player for Mesa models (Python 3.11 or later)
   pip install 'ambr[mesa]'

   # Interactive example notebooks
   pip install 'ambr[examples]'

   # Documentation build tools
   pip install 'ambr[docs]'

For a prebuilt CuPy wheel, install AMBER with the distribution that matches
your CUDA environment. Use ``python -m pip install ambr cupy-cuda13x`` for
CUDA 13 or ``python -m pip install ambr cupy-cuda12x`` for CUDA 12.

Results are Polars DataFrames. ``results.model.to_pandas()`` and
``results.agents.to_pandas()`` convert them to pandas, which needs pandas
1.3.5 and pyarrow 7.0.0 or later; ``ambr[pandas]`` installs both.

Other useful packages:

* **jupyter** - interactive development
* **plotly** - interactive visualizations

.. code-block:: bash

   pip install jupyter plotly tqdm

Verify lanes after install::

   import ambr as am
   print(am.__version__)
   am.print_status()                 # GPU? Numba?
   print(am.recommend(10_000))
   # On a machine with NVIDIA and CuPy:
   #   python scripts/run_gpu_claims.py --quick

See :doc:`going_faster` for lanes, :doc:`reproducibility` for seeds and
devices, and :doc:`benchmarks` for measured run times.

Troubleshooting
---------------

Common Issues
~~~~~~~~~~~~~

**Import Error**: If you get import errors, make sure all dependencies are installed:

.. code-block:: bash

   pip install --upgrade polars numpy networkx
   # optional plotting:
   # pip install 'ambr[viz]'

**Performance Issues**: For large simulations, consider:

* Using the latest version of Polars
* ``pip install 'ambr[perf]'`` for Numba-accelerated ``scatter_add`` / subset writes
* Installing numpy with accelerated BLAS libraries
* Running on systems with sufficient RAM
* For large-N runs on NVIDIA GPUs: ``pip install 'ambr[gpu]'`` (or a
  CUDA-matched CuPy wheel), then the same view-API model via
  ``model.gpu().run()``, or ``ArrayKernelModel`` — see :doc:`going_faster`

**SMAC / advanced install**: If SMAC fails with a scikit-learn ``DTYPE`` error,
reinstall the pinned extra::

   pip install 'ambr[advanced]'

**Jupyter Setup**: For interactive development with Jupyter:

.. code-block:: bash

   pip install ipykernel
   python -m ipykernel install --user

Getting Help
~~~~~~~~~~~~

If you encounter issues:

1. Search the `GitHub issues <https://github.com/a11to1n3/AMBER/issues>`_
2. Ask in the `GitHub discussions <https://github.com/a11to1n3/AMBER/discussions>`_
3. Report an error in a new issue, with a short example that shows it
