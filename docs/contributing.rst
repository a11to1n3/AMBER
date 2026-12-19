Contributing
============

We welcome contributions to AMBER! This guide will help you get started.

Getting Started
---------------

1. **Fork the Repository**

   Fork the AMBER repository on GitHub and clone your fork:

   .. code-block:: bash

      git clone https://github.com/your-username/AMBER.git
      cd AMBER

2. **Set Up Development Environment**

   Create a virtual environment and install development dependencies:

   .. code-block:: bash

      python -m venv venv
      source venv/bin/activate  # On Windows: venv\Scripts\activate
      pip install -e ".[dev]"

3. **Run Tests**

   Make sure all tests pass before making changes:

   .. code-block:: bash

      pytest tests/

Types of Contributions
----------------------

**Bug Reports**
   Report bugs using GitHub Issues. Include:
   - Clear description of the problem
   - Steps to reproduce
   - Expected vs actual behavior
   - System information (OS, Python version, AMBER version)

**Feature Requests**
   Suggest new features using GitHub Issues. Include:
   - Clear description of the feature
   - Use case and motivation
   - Proposed API (if applicable)

**Code Contributions**
   - Bug fixes
   - New features
   - Performance improvements
   - Documentation improvements

**Documentation**
   - Fix typos and improve clarity
   - Add examples
   - Translate documentation

Development Workflow
--------------------

1. **Create a Branch**

   .. code-block:: bash

      git checkout -b feature/your-feature-name origin/dev

2. **Make Changes**

   - Write code following our style guidelines
   - Add tests for new functionality
   - Update documentation as needed

3. **Test Your Changes**

   .. code-block:: bash

      # Run all tests
      pytest tests/

      # Run specific test file
      pytest tests/test_model.py

      # Run with coverage
      pytest tests/ --cov=ambr

4. **Commit Changes**

   .. code-block:: bash

      git add .
      git commit -m "Add feature: description of changes"

5. **Push and Create Pull Request**

   .. code-block:: bash

      git push origin feature/your-feature-name

   Then create a pull request on GitHub.

Code Style Guidelines
---------------------

**Python Style**
   - Follow PEP 8
   - Use type hints where appropriate
   - Write docstrings for all public functions and classes
   - Use meaningful variable and function names

**Testing**
   - Write tests for all new functionality
   - Aim for high test coverage
   - Use descriptive test names
   - Include both unit and integration tests

**Documentation**
   - Update docstrings for API changes
   - Add examples for new features
   - Update tutorials if relevant

Pull Request Guidelines
-----------------------

**Before Submitting**
   - Ensure all tests pass
   - Update documentation
   - Add entry to changelog (if applicable)
   - Branch from ``dev`` and open the pull request against ``dev``

**Pull Request Description**
   - Clear title summarizing the change
   - Detailed description of what was changed and why
   - Link to related issues
   - Screenshots for UI changes (if applicable)

**Review Process**
   - All PRs require review from maintainers
   - Address feedback promptly
   - Keep PRs focused and reasonably sized
   - Be patient - reviews take time

Releases
--------

These steps are for maintainers.

1. Set the version in ``pyproject.toml``, ``src/ambr/__init__.py``,
   ``docs/conf.py`` and ``CITATION.cff``, and date the new section of
   ``CHANGELOG.md`` and ``docs/changelog.rst``.
2. Run the checks on a clean checkout:

   .. code-block:: bash

      pytest -q
      ruff check src/ambr
      mypy
      sphinx-build -W --keep-going -b html docs docs/_build/html
      python -m build
      twine check dist/*

3. On a machine with an NVIDIA GPU and CuPy, install the wheel and run
   ``pytest -q`` and ``python scripts/run_gpu_claims.py``. GitHub runs no GPU
   tests unless the repository variable ``GPU_RUNNER`` names a self-hosted
   runner with CUDA.
4. Merge the release into ``main`` and push an annotated tag ``vX.Y.Z``. The
   workflow ``.github/workflows/release.yml`` builds the wheel once, tests it
   on Linux, Windows and macOS, and waits until a maintainer approves the
   ``pypi`` environment. It then creates the GitHub release and uploads the
   same files to PyPI through Trusted Publishing, without a token.
5. Merge ``main`` back into ``dev``.
6. Update ``version`` and ``sha256`` in ``packaging/conda-forge/recipe.yaml``
   to the source file on PyPI, then build, test and check the recipe:

   .. code-block:: bash

      rattler-build build --recipe packaging/conda-forge/recipe.yaml \
          -c conda-forge --variant python_min=3.11
      conda-smithy recipe-lint --conda-forge packaging

Lint and type checks
--------------------

CI runs a dedicated **Ruff + mypy** job on every PR:

.. code-block:: bash

   ruff check src/ambr
   mypy   # module list configured in pyproject.toml [tool.mypy]

``make lint`` / ``make type-check`` wrap the same tools for local use.

Files in the repository
-----------------------

* Install git hooks once: ``pip install -e ".[dev]" && pre-commit install``
  (or ``make pre-commit-install``). Commits then run **nbstripout** (strip
  notebook outputs) and **ruff** on ``src/ambr``.
* Do **not** commit notebook outputs. Example ``.ipynb`` files in
  ``examples/`` should stay small.
* Do **not** commit manuscript drafts (``paper/`` is gitignored); cite the
  public arXiv paper only.
* Prefer ``pyproject.toml`` extras over hand-editing ``requirements*.txt``.
* Package surface is enforced by ``MANIFEST.in`` and the release workflow
  (sdist must not contain ``benchmarks/``, ``docs/``, ``paper/``, ``tests/``).

Community Guidelines
--------------------

**Be Respectful**
   - Use welcoming and inclusive language
   - Respect differing viewpoints
   - Focus on constructive feedback

**Be Collaborative**
   - Help others learn and contribute
   - Share knowledge and expertise
   - Acknowledge contributions

**Be Patient**
   - Maintainers are volunteers
   - Reviews and responses take time
   - Complex changes require thorough review

Getting Help
------------

If you need help:

1. Check existing documentation
2. Search GitHub Issues
3. Ask questions in discussions
4. Contact maintainers directly

Thank you for contributing to AMBER!
