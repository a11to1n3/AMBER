# AMBER verification map

This directory is the maintained source for verifying user-facing AMBER behavior. Read this index, then the matching feature file.

## Baseline preconditions

- Repo root is the working directory.
- `python3 -m pip install -e .` has been run in this checkout.
- `python3 .cursor/skills/verify-ambr/scripts/control-ambr doctor` reports `"ok": true`.
- Evidence goes to `/tmp/verify-ambr/evidence/`. Scratch files go to `/tmp/verify-ambr/runs/`.
- GPU journeys run only when doctor reports `gpu_available: true`.

## Driving conventions

- Start from a fresh model instance. Do not reuse a model that already ran.
- Use the public API a notebook user would call.
- Keep seeds and sizes unchanged when a feature file names them.
- Cleanup removes scratch runs and keeps evidence.

## Proof and skip reporting

- Capture the command and the resulting JSON.
- Report a skipped GPU path with doctor output. Do not treat a CPU run as GPU proof.
- A proof that drives one feature is incomplete when the map lists others the change can affect.

## Feature entry contract

Each feature file uses exactly four H2 sections: `Sub-features`, `How to get to it (user POV)`, `Driving it with control-ambr`, and `Gotchas`.

## Features

- [Run a model](./run-model.md) covers the README wealth model and recorded results.
- [Vectorized run](./vectorized-run.md) covers column `step_vectorized` and conserved wealth.
- [Contract check](./contract-check.md) covers `run(contract="check")` on a clean rule and a racing gift rule.
- [Population changes](./population-changes.md) covers staged `spawn_agents` and `remove_agents`.
- [Animate viewer](./animate-viewer.md) covers `am.animate` and `Recording.save` HTML.
