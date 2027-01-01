---
name: verify-population-staging
description: Formally check AMBER's staged spawn_agents/remove_agents rules on the real Model and with TLC. Use when changing population births, deaths, step boundaries, id allocation, or failed-step cleanup.
---

# Verify population staging

Property: during `step` / `step_vectorized`, `spawn_agents` and `remove_agents` leave the live roster unchanged; at the step boundary removals apply before spawns; newborns keep fresh ids; a failed step drops staged changes.

Harm: a mid-step birth or death changes who is present for later reads in the same step, and a reused id makes two agents share history.

This is a bounded check, not a proof of every model a user can write.

## When a change touches this

Re-run the check after edits to:

- `src/ambr/model.py`: `Model.run_step`, `spawn_agents`, `remove_agents`, `flush_population_changes`, `_flush_staged_population`, `_apply_staged_population`, failed-step cleanup that clears `_staged_removals` / `_staged_spawns`
- `src/ambr/population.py`: `_next_id`, `_id_floor`
- GPU population apply in `src/ambr/execution.py` (`can_apply_population_on_device`, `apply_population_on_device`)

Covered commit: `f5a6ed0231102aa5ea50c3ecbcfae40707fd7ead`

Move that commit forward only after you confirm this skill still describes the code at the new commit.

## Run

From the repo root:

```bash
bash .cursor/skills/verify-population-staging/scripts/check.sh
```

The script:

1. Runs `scripts/check_code.py` against the installed `ambr.Model`.
2. Downloads TLC 2.19 (`tla2tools.jar` from TLA+ v1.7.4) into `/tmp/ambr-tlc` if needed.
3. Model-checks `tla/PopulationStaging.tla` with `tla/PopulationStaging.cfg`.

Need `python3`, the repo installed (`python3 -m pip install -e .`), `java`, and network on the first TLC download.

If the check is a TLA+ model, read every TLC result with the pstack `/statechart` skill. It shows each invariant violation as its shortest path in plain words. When the check passes, `/statechart` draws how the system moves between states.

## What the code check asserts

- After `remove_agents(ids=[0])` and `spawn_agents(2)` inside one step, the live ids during the step are still `[0, 1, 2]`. After the step they are `[1, 2, 3, 4]`.
- A mask that removes every current agent, then a spawn, leaves only the newborn.
- A step that raises discards staged births and deaths.
- `flush_population_changes()` applies pending changes immediately, removals first.
- Outside a step, spawn and remove apply at once and do not reuse a removed id. After a staged step that leaves ids `[1, 2, 3, 4]`, removing `4` and spawning one agent yields `[1, 2, 3, 5]`.

A failure prints `FAIL:` and the roster the model actually showed.

## What TLC checks

Bounds: ids `0..5`, at most 2 staged spawns per step.

Invariants in `Inv`:

- `RosterStable`: while `inStep` is true, `live` equals `entryLive`.
- `NoReuse`: every live id is in `usedIds` and below `nextId`, and no id in `removedIds` is live again.
- `StagedFromLive`: staged removals name agents from the current roster snapshot.

Actions map to `BeginStep`/`Flush` (`run_step`), `Spawn` (`spawn_agents` in a step), `Remove` (`remove_agents` in a step), `FailStep` (exception path), `ImmediateSpawn` / `ImmediateRemove` (calls outside a step), `MidFlush` (`flush_population_changes`).

## If the check fails

- Code check fail, TLC pass: the Python path diverged from the documented staging rules. Treat it as a product bug unless the public contract changed on purpose.
- TLC fail, code check pass: the TLA+ model no longer matches the intended protocol, or the protocol change is intentional and the spec is stale.
- Both fail: start from the code check counterexample, then read the TLC trace with `/statechart`.

Do not weaken `Inv` or the code assertions to force a pass. Do not change product code unless the user asks.

## Out of scope

- GPU device-resident apply is not executed by `check_code.py` on this CPU-only checker. Re-read `apply_population_on_device` when that path changes.
- Environment cleanup hooks, keyed draws, and activation races are different properties.
- User code that writes `population.data` or mutates raw arrays is outside this contract.
