# Contract check

A user passes `contract="check"` to `run()` to monitor snapshot-view conflicts, including activation-order races.

## Sub-features

- `contract-clean` certifies a rule that only writes each agent's own field.
- `contract-race` reports a violation when agents gift wealth through sequential `step()` reads and writes.
- `contract-certs` exposes certificates on the run result.

## How to get to it (user POV)

- Call `model.run(contract="check")`.
- Read `results.contract` (the list of certificates) or the warnings from `contract="warn"`.

## Driving it with control-ambr

Preconditions:

- Doctor reports `"ok": true`.

- **Run.** Execute `python3 .cursor/skills/verify-ambr/scripts/control-ambr contract`. Exit code `0` when the own-field model produces three clean certificates and ends with every `energy` at 0.
- **Race observation.** The same JSON includes `race_flagged`. A racing gift model is expected to flag; if it does not, record that as a finding rather than weakening the recipe.
- **Proof.** Read `/tmp/verify-ambr/evidence/contract-check/results.json`.

## Gotchas

- `clean` means the monitor saw no violation on its seams. Raw `population.data` writes are outside those seams.
- Auto-batching can change whether a Python `step()` loop still races. The helper uses an explicit agent `step()` gift for the race case.
