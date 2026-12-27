# Contributing to AMBER

Thank you for your interest in contributing to AMBER! For the full guide
(including architecture notes, coding conventions, and maintainer release
steps), see [docs/contributing.rst](docs/contributing.rst).

## Finding Something to Work On

- Browse open [`good first issue`](https://github.com/a11to1n3/AMBER/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
  items for self-contained starter tasks.
- Browse open [`help wanted`](https://github.com/a11to1n3/AMBER/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22)
  items for larger feature and documentation efforts.

## Branch & Pull Request Workflow

1. Fork the repository and create a branch from **`dev`** (not `main`):

   ```bash
   git checkout -b feature/your-feature-name origin/dev
   ```

2. Open your pull request targeting **`dev`**.
3. The `dev` branch requires:
   - Passing CI checks: **Ruff + mypy** and **Tests (ubuntu-latest, 3.12)**
   - All review conversations resolved
   - Approval from CODEOWNER (`@a11to1n3`)

## Local Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Install optional extras only when working on those features:
`[viz]`, `[mesa]` (Python 3.11+), `[advanced]`, `[sbi]`, `[perf]`, `[gpu]`,
`[docs]`, or `[pandas]`.

## Checks to Run Before Opening a PR

```bash
pytest tests/ -q --no-cov
pytest tests/test_doc_fences.py tests/test_readme_examples.py -q --no-cov
ruff check src/ambr
mypy
sphinx-build -W --keep-going -b html docs docs/_build/html
```

If you touch GPU / device-column code, test on a CUDA GPU or using the
emulated GPU test fixtures.

Please keep pull requests focused, avoid committing notebook outputs (run
`pre-commit install` to enable `nbstripout`), and never commit files under
`paper/`.
