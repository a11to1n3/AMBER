## Summary

<!-- Briefly describe what changed and why. -->

## Linked Issue

Closes #

## Checklist

- [ ] Targets `dev` (not `main`)
- [ ] Added or updated tests and verified `pytest` passes locally
- [ ] `ruff check src/ambr` and `mypy` pass
- [ ] Docs updated (if public API changed) and `sphinx-build -W` + `pytest tests/test_doc_fences.py` pass
- [ ] Tested on CUDA GPU or emulated GPU fixture (if touching device code)
