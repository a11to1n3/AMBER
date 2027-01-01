# Population changes

A user calls `spawn_agents` and `remove_agents` during a step. Births and deaths stay invisible until the step boundary, then removals apply before spawns, and removed ids are not reused.

## Sub-features

- `pop-stage` keeps the live id list unchanged during the step body.
- `pop-order` applies removals before spawns at the boundary.
- `pop-ids` assigns new ids above every previously used id.

## How to get to it (user POV)

- Call `self.remove_agents(...)` and `self.spawn_agents(...)` inside `step` or `step_vectorized`.
- Read `self.agents` after the step, or in `update()`.

## Driving it with control-ambr

Preconditions:

- Doctor reports `"ok": true`.

- **Run.** Execute `python3 .cursor/skills/verify-ambr/scripts/control-ambr population`. Exit code `0`. During the step the ids are still `[0, 1, 2]`. After the step the ids are `[1, 2, 3, 4]`.
- **Proof.** Read `/tmp/verify-ambr/evidence/population-changes/results.json`.

## Gotchas

- `update()` runs after the staged flush, so it sees the new roster.
- `flush_population_changes()` applies pending changes immediately, including mid-step.
- Outside a step, spawn and remove apply at once.
