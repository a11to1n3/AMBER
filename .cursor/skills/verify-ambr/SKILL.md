---
name: verify-ambr
description: Drive AMBER ABM (ambr) the way a user does — Python model runs, column steps, contract checks, population changes, and the HTML viewer — and capture proof. Use when verifying ambr behavior after a code change.
---

# Verify AMBER

AMBER is a Python library. A user writes an `ambr.Model`, calls `run()`, reads `results.model` / `results.agents`, and may save `am.animate(...).save("run.html")` for the browser player. There is no long-running server and no CLI.

Helper: `.cursor/skills/verify-ambr/scripts/control-ambr`

Evidence directory (survives cleanup): `/tmp/verify-ambr/evidence/`
Scratch runs: `/tmp/verify-ambr/runs/`

Read `features/README.md` before driving. Drive one mapped feature unless the change touches more.

## Launch

From the repo root:

```bash
python3 -m pip install -e .
python3 .cursor/skills/verify-ambr/scripts/control-ambr doctor
```

Ready means doctor prints `"ok": true` and an `ambr` version. Each drive is a short Python process. There is nothing to keep alive.

Two drives can run side by side if they use different `VERIFY_AMBR_EVIDENCE` and `VERIFY_AMBR_RUNS` directories. Do not share those directories across concurrent runs.

GPU is optional. Doctor's `status.gpu_available` reports whether CuPy can run. Skip GPU journeys when it is false and record the skip.

## Doctor

```bash
python3 .cursor/skills/verify-ambr/scripts/control-ambr doctor
```

Read-only. Fail the run if import fails, the version is missing, or `ambr_file` is outside this checkout when verifying local edits.

## Drive

```bash
python3 .cursor/skills/verify-ambr/scripts/control-ambr wealth
python3 .cursor/skills/verify-ambr/scripts/control-ambr vectorized
python3 .cursor/skills/verify-ambr/scripts/control-ambr contract
python3 .cursor/skills/verify-ambr/scripts/control-ambr population
python3 .cursor/skills/verify-ambr/scripts/control-ambr animate
```

Each command instantiates a real model, calls the public API, and writes JSON under the evidence directory. Prefer these recipes over internal setters.

The wealth recipe is the README quickstart: `n=1000`, `steps=200`, `seed=42`. Expected printed shares are 12% after step 1 and 28% after step 200. Total wealth stays `n * 10`.

## Evidence

Capture the command, stdout JSON, and the files under `/tmp/verify-ambr/evidence/<feature>/`.

Proof standards:

- Exercise the public user path (`Model.run`, `cpu(mode="vectorized").run`, `run(contract="check")`, `spawn_agents` / `remove_agents`, `animate` + `Recording.save`).
- Record resulting table state, not only a success flag.
- For the viewer, keep the HTML and a Chrome screenshot when `google-chrome` is on PATH.
- `contract="check"` is a documented user mode. Certificates are on `results.contract`.
- Launch Chrome with a fresh `--user-data-dir` under the scratch run directory so the screenshot does not attach to another browser profile.

## Cleanup

```bash
python3 .cursor/skills/verify-ambr/scripts/control-ambr cleanup
```

Removes `/tmp/verify-ambr/runs/` only. Do not delete `/tmp/verify-ambr/evidence/`. Do not kill processes by name; these drives exit on their own.

## Helpers

`scripts/control-ambr` is executable. Invoke it with `python3` as shown above.
