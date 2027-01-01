# Vectorized run

A user writes `step_vectorized()` with column operations so `run()` updates every agent together, and checks that the recorded totals stay consistent.

## Sub-features

- `vec-hook` uses `step_vectorized` instead of per-agent `step`.
- `vec-conserve` keeps the wealth sum at `n * 10` after every recorded step.
- `vec-mode` runs through `.cpu(mode="vectorized").run()`.

## How to get to it (user POV)

- Add `step_vectorized()` to a model, as in the README "Run it faster" section.
- Call `.cpu(mode="vectorized").run()` or rely on `run()` picking the vectorized hook.

## Driving it with control-ambr

Preconditions:

- Doctor reports `"ok": true`.

- **Run.** Execute `python3 .cursor/skills/verify-ambr/scripts/control-ambr vectorized`. Exit code `0`. JSON shows `agents` equal to `n`, `wealth_sum` equal to `n * 10`, and every recorded `total` equal to that sum.
- **Proof.** Read `/tmp/verify-ambr/evidence/vectorized-run/results.json`.

## Gotchas

- Vectorized gifts change who holds coins relative to the Python loop. Conservation of the sum is the stable check, not the README 12% / 28% shares.
- `agents.array(col)` is read-only on CPU. Writes go through column assignment or `scatter_add`.
