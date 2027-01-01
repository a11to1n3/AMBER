# Run a model

A user writes agent and model classes, calls `run()`, and reads recorded model rows and the final agent table.

## Sub-features

- `run-setup` creates `n` agents from `setup()`.
- `run-steps` advances the model for `steps` steps.
- `run-record` stores `record_model` values on `results.model`.
- `run-conserve` keeps total wealth equal to `n * 10` in the gift model.

## How to get to it (user POV)

- Copy the README / quickstart wealth model into a script or notebook.
- Call `WealthModel({"n": 1000, "steps": 200, "seed": 42}).run()`.
- Print `results.model["richest_share"]`.

## Driving it with control-ambr

Preconditions:

- Doctor reports `"ok": true`.

- **Run.** Execute `python3 .cursor/skills/verify-ambr/scripts/control-ambr wealth`. Exit code `0`. Stdout JSON has `rows` 200, `agents` 1000, `wealth_sum` 10000, `share_first` rounding to 12%, `share_last` rounding to 28%.
- **Proof.** Read `/tmp/verify-ambr/evidence/run-model/transcript.txt` and `results.json`. Both name the wealth model and the two shares.

## Gotchas

- Omitting `seed=42` changes the printed shares. The 12% / 28% check applies only to the README parameters.
- `show_progress` defaults can clutter stdout. The helper sets `show_progress: False`.
- `results.agents` is the end-of-run table, one row per living agent.
