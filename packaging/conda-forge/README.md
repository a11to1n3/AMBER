# Submitting `ambr` to conda-forge

`recipe.yaml` uses the v1 (`rattler-build`) conda-forge recipe format matching
`pyproject.toml`.

## Checklist for `conda-forge/staged-recipes`

1. Verify the source digest against the published PyPI sdist:

   ```bash
   python -c '
   import json, urllib.request
   with urllib.request.urlopen("https://pypi.org/pypi/ambr/0.12.0/json") as r:
       for item in json.load(r)["urls"]:
           if item["packagetype"] == "sdist":
               print(item["filename"], item["digests"]["sha256"])
   '
   ```

2. Fork `https://github.com/conda-forge/staged-recipes`, clone it locally, and
   create a branch from `main` (e.g., `add-ambr`).
3. Copy `packaging/conda-forge/recipe.yaml` and `packaging/conda-forge/run_model.py`
   into `recipes/ambr/` inside `staged-recipes`.
4. Confirm `extra.recipe-maintainers` in `recipes/ambr/recipe.yaml` lists your
   GitHub handle (currently `a11to1n3`) before opening the PR.
5. Open the pull request against `conda-forge/staged-recipes` and wait for the
   linter and `rattler-build` CI checks to pass.
