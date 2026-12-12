# AMBER benchmarks

Performance and correctness harnesses for AMBER and optional peer frameworks.
**Core install** (`pip install ambr`) does **not** pull multi-framework or GPU
stacks — those are optional for this directory.

## Lanes (what you are timing)

* **`AMBER` / loop** — per-agent Python OOP path (fair vs AgentPy / Mesa).
* **`AMBER (vectorized)`** — columnar view API (`add_agents`, `where`, `scatter_add`).
* **`AMBER (GPU)`** — same vectorized models via `model.gpu().run()` (needs CuPy + NVIDIA).
  Private kernel models in `models/amber_gpu_scale_models.py` are **benchmark
  internals**, not the public `ambr` API. Production SIR infection draws use a
  pair-keyed SplitMix64 counter tape (`global_seed`, step, pair ids); see
  `tests/test_sir_counter_tape.py`.

## Optional dependencies

| Goal | Install |
|------|---------|
| AMBER CPU only | `pip install ambr` (+ `requirements.txt` for older `runner.py` peers) |
| AMBER GPU | `pip install 'ambr[gpu]'` or `cupy` matching your CUDA |
| Multi-framework Python peers | Mesa, mesa-frames, AgentPy, Melodie, SimPy as needed |
| FLAME GPU 2 | `pip install --extra-index-url https://whl.flamegpu.com/whl/cuda130/ pyflamegpu` (or cuda120 wheel); CUDA NVRTC libs on `LD_LIBRARY_PATH` / preload |
| Agents.jl | Julia + `Agents.jl`; runner spawns a subprocess |

Missing optional software → that framework is **skipped**, not timed as zero.

## Missing cells (not zeros)

Large-N multi-framework runs may **OOM** (e.g. mesa-frames SIR ≥100k) or hit
per-run **budgets**. Do not impute missing cells as 0 s. Prefer JSON rows that
record a status, or document skips in the campaign notes.

## Headline README numbers (single source of truth)

**Only these files** back the package README / Sphinx headline table:

| File | Role |
|------|------|
| `results/benchmark_results_snapshot_correct_10run_10m.json` | **Source of truth** (10 runs, 10M, AMBER GPU vs FLAME) |
| `results/summary_table_snapshot_correct_10run_10m.md` | Human-readable summary of that JSON |

**Do not** mix in `results/summary_table.md` or other campaign JSONs when quoting
headline speedups — those are **exploratory / historical** (different protocols,
peers, or incomplete cells). Schelling ratios in the snapshot are
setup-inclusive for the FLAME harness — exploratory, not pure kernel speedup.

### GPU claim verification (CUDA host)

Default CI has no GPU. On a machine with NVIDIA + CuPy:

```bash
pip install -e '.[perf,gpu]'   # or cupy-cuda12x / cuda13x matching the driver
python scripts/run_gpu_claims.py --quick
```

## Quick Start

```bash
# Install benchmark dependencies (peers optional)
pip install -r requirements.txt

# Quick run (small scale)
python runner.py --quick

# Full run across 100 / 500 / 1k / 5k / 10k agents
python runner.py --full

# Compare just AMBER variants vs AgentPy
python runner.py --frameworks AMBER "AMBER (vectorized)" AgentPy \
    --agents 500 1000 5000 --steps 50 --runs 10

# Large-N multi-framework (optional peers; GPU host)
python run_all_frameworks.py --agents 10000000 --steps 50 --runs 10 \
    --frameworks "AMBER (GPU)" "FLAME GPU 2" --budget 1200
```

## Metrics Measured

| Metric | Description |
|--------|-------------|
| **Execution Time** | Wall-clock time for complete simulation |
| **Memory Usage** | Peak memory consumption (MB) |
| **Time per Step** | Average time per simulation step |
| **Scaling Factor** | Performance change ratio vs. agent count |

## Models Compared

1. **Wealth Transfer** — Boltzmann wealth distribution model
2. **SIR Epidemic** — Spatial disease spread model
3. **Random Walk** — Basic 2D random walk

## Correctness audit

Runtime numbers are meaningless if two frameworks are computing different
things. Before reporting any timings, every framework in this repo is run
through [`correctness_check.py`](correctness_check.py), which executes each
model at a fixed `(n=500, steps=50, initial_infected=5)` configuration and
checks observable invariants:

* **wealth_transfer** — total wealth must equal `n × initial_wealth` (strict
  Boltzmann conservation). All seven frameworks report `total=500`, `mean=1.00`.
* **random_walk** — all agent positions must be inside `[0, world_size]`.
  All seven frameworks report `out_of_bounds = 0`.
* **sir_epidemic** — `S + I + R` must equal `n`, and initial `I` must equal
  `initial_infected`. All seven frameworks report `total=500`.

Three correctness bugs in the checked-in **SimPy** benchmarks were found and
fixed during this audit before timing was repeated:

1. **`wealth_transfer` race condition.** The original SimPy `wealth_agent`
   kept a local `wealth` counter and only ever decremented it, silently
   discarding all gifts it received from other agents. Over 50 steps, 47%
   of the population's wealth simply disappeared — total went from 500 to
   265. Fixed by reading the shared dict each iteration.
2. **`random_walk` missing boundary clamp.** The SimPy walker never clamped
   its position, so agents drifted outside `[0, 100]`. 47/500 agents were
   out of bounds after 50 steps. Fixed by adding the clamp every other
   framework uses.
3. **`sir_epidemic` 100 % initially infected.** A hardcoded
   `status = 1 # Force 100% infected for Dense Benchmark` line meant every
   SimPy agent started infected — the SIR dynamics were reduced to "wait 14
   steps for everyone to recover" with no actual infection spread. Fixed
   to match the other frameworks' `initial_infected = 5` semantics.

A fourth issue was a **step-count mismatch for Agents.jl**: the Julia
script had `steps=100` hardcoded into its `run_benchmarks` call, meaning
every Agents.jl timing reported in older runs was for twice the work the
Python frameworks were doing. The script now accepts `--steps` and
`--agents` on the command line and the master runner passes them through.

A later audit also aligned the **random-walk and SIR movement kernel**:
SimPy, Melodie, and Agents.jl now use the same independent x/y displacement
as AMBER, AgentPy, and Mesa. Agents.jl now also uses the same run count and
slowest-sample trim protocol as the Python frameworks.

After these fixes, every framework passes the structural invariants used for
timing admission. The SIR benchmark still has a documented update-ordering
caveat: AMBER (vectorized) and Melodie use a synchronous infection phase,
while the other implementations use sequential/asynchronous infection. Treat
the SIR timings as a comparison of the same spatial epidemic workload class,
not as proof of identical stochastic trajectories.

## Published results

### Mesa-style agent code

[`run_mesa_style.py`](run_mesa_style.py) times models written the way Mesa
models are written: an agent class with a `step()` method, activated once per
step in creation order (`self.agents.step()` in AMBER, `self.agents.do("step")`
in Mesa 3). Both frameworks run the same agent code.

- **Own-field rule** (`decay`): `if self.wealth > 0.5: self.wealth =
  self.wealth * 0.99`, `else: self.wealth = self.wealth + 0.1`. AMBER runs it
  as column operations.
- **Random-partner exchange** (`exchange`): the Boltzmann wealth model. An
  agent with wealth gives one unit to a partner drawn with
  `self.model.random.choice` from a list of the agents. The method writes
  another agent's field and draws from the shared random stream, so AMBER
  runs it in the Python loop with or without automatic batching.

Each case uses seed 42, 50 steps and five timed runs after two warm-ups, with
the lane order rotated between repeats and a 600-second guard. Wall time
covers model construction, agent creation, the steps and the read of every
agent's final `wealth` into a NumPy array. Both frameworks seed `model.random`
as `random.Random(42)`, and all lanes end in the same final state in all
eight cases. The runs used an Apple M2 Pro with Python 3.13.14, Polars 2.2.0,
Mesa 3.5.4 and AMBER 0.9.0 at commit `9242652`.

Median seconds:

| Agents | Own-field rule: AMBER | AMBER, `auto_batch=False` | Mesa | Exchange: AMBER | AMBER, `auto_batch=False` | Mesa |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 0.007 | 0.028 | 0.007 | 0.044 | 0.043 | 0.013 |
| 10,000 | 0.024 | 0.240 | 0.070 | 0.394 | 0.383 | 0.140 |
| 100,000 | 0.192 | 2.41 | 0.757 | 4.78 | 4.69 | 1.70 |
| 1,000,000 | 1.97 | 27.0 | 8.86 | 56.7 | 57.7 | 21.6 |

From 10,000 agents up, AMBER runs the own-field rule 2.9–4.5 times faster
than Mesa. The exchange runs about three times slower than in Mesa: in the
Python loop, each write of an agent field and each read of `model.random`
costs more in AMBER than a plain attribute access does in Mesa.

[Timing samples and environment](results/mesa_style.json) ·
[Figure](results/mesa_style.svg) · [Plot script](plot_mesa_style.py)

```bash
POLARS_MAX_THREADS=4 PYTHONPATH=src python benchmarks/run_mesa_style.py \
    --out benchmarks/results/mesa_style.json
python benchmarks/plot_mesa_style.py
```

Add `--lanes amber amber-loop mesa amber-gpu` on a CUDA host to time the
own-field rule under `model.gpu().run()` as well.

### Schelling examples

[`run_schelling_examples.py`](run_schelling_examples.py) times a step of three
Schelling segregation models: the example that ships with Mesa 3
(`mesa.examples.basic.schelling`), AMBER's
[`examples/schelling_vectorized.py`](../examples/schelling_vectorized.py),
which runs a step as column operations, and AMBER's
[`examples/segregation_model.py`](../examples/segregation_model.py), which
calls a method per household. All three place two groups on a square grid
that is 80% occupied, and a household is content when at least half of its
neighbours in the eight surrounding cells belong to its group.

The rules differ in detail, so the runner compares what a step costs and not
the states. Mesa's example and the method-per-household version move
households one after another, and the column version moves them at once.
Mesa's example counts a household without neighbours as not content, the
AMBER examples as content. After the last step of every timed run, more than
99% of the households are content.

Each case times the 20 steps of a run one by one, in five timed runs with
seeds 2 to 6 after one warm-up, with the lane order rotated between repeats.
Building the model is not timed. The AMBER times cover `model.run_step()`,
which includes the model's reporters. Mesa's example is timed twice: without
its `DataCollector`, and through its own `model.step()`, which also collects
four model values and every household's group at each step. The runs used an
Apple M2 Pro with Python 3.13.14, Polars 2.2.0, Mesa 3.5.4 and AMBER 0.9.0 at
commit `9242652`.

Median milliseconds per step:

| Grid | Households | Mesa | Mesa with its `DataCollector` | AMBER, column operations | AMBER, method per household |
|---|---:|---:|---:|---:|---:|
| 10 × 10 | 80 | 0.082 | 0.11 | 0.19 | 0.76 |
| 30 × 30 | 720 | 0.85 | 1.1 | 0.23 | 4.5 |
| 100 × 100 | 8,000 | 12 | 17 | 0.66 | 47 |
| 300 × 300 | 72,000 | 160 | 180 | 4.2 | 430 |

On the 10 × 10 grid Mesa's example is the fastest of the three. From the
30 × 30 grid up, the column version is 4 to 38 times faster than Mesa's
example without its collector, and the method-per-household version is 2.7
to 5.3 times slower.

[Timing samples and environment](results/schelling_examples.json)

```bash
POLARS_MAX_THREADS=4 PYTHONPATH=src python benchmarks/run_schelling_examples.py \
    --out benchmarks/results/schelling_examples.json
```

### AMBER 0.8.0 and commit `b6bbf5b`

These runs time the four matched-rule workloads with AMBER 0.8.0 and with
AMBER at commit `b6bbf5b` in GPU (`model.gpu().run()`), vectorized CPU and
loop CPU modes. They use the workload rules, seed, 50 steps and wall-time
scope of the framework-scaling runs below: construction, setup, the steps
and the final host export.

In every loop CPU case that completed, from 1,000 to 1 million agents, commit
`b6bbf5b` runs 2.1–3.4 times faster than 0.8.0. Vectorized CPU mode runs at
0.87–1.10 times the speed of 0.8.0 on the workstation and 0.99–1.17 times on
the VM, and GPU mode at 0.99–1.01 times. The random walk at 1 million agents,
0.87 on the workstation, measured 0.99 on the VM with the two versions
alternating. Both versions end in the same final state in every case that
completed.

Loop CPU, median seconds:

| Workload | Agents | 0.8.0 | `b6bbf5b` | Speed-up |
|---|---:|---:|---:|---:|
| Wealth transfer | 1,000 | 0.236 | 0.080 | 2.96× |
|  | 10,000 | 2.267 | 0.672 | 3.37× |
|  | 100,000 | 22.9 | 6.846 | 3.35× |
|  | 1,000,000 | 229.7 | 68.8 | 3.34× |
|  | 10,000,000 | > 600 | > 600 | — |
| Random walk | 1,000 | 0.511 | 0.189 | 2.70× |
|  | 10,000 | 4.862 | 1.721 | 2.83× |
|  | 100,000 | 51.1 | 17.3 | 2.96× |
|  | 1,000,000 | 476.6 | 175.2 | 2.72× |
|  | 10,000,000 | > 600 | > 600 | — |
| SIR | 1,000 | 1.218 | 0.472 | 2.58× |
|  | 10,000 | 12.0 | 4.272 | 2.80× |
|  | 100,000 | 130.1 | 53.8 | 2.42× |
|  | 1,000,000 | > 600 | > 600 | — |
| Schelling (VM) | 1,000 | 1.008 | 0.388 | 2.60× |
|  | 10,000 | 10.4 | 4.168 | 2.49× |
|  | 100,000 | 112.5 | 50.0 | 2.25× |
|  | 1,000,000 | 1,169 | 549.8 | 2.13× |

`> 600`: the 600-second guard stopped the first warm-up.

- **Workstation** (GPU mode for all four workloads, CPU modes for wealth
  transfer, random walk and SIR): Intel Core i9-11900KF, NVIDIA RTX 3090
  (driver 560.35.05, CUDA 12.6), Python 3.11.4, Polars 1.42.0, NumPy 2.4.6
  and CuPy 14.1.1. CPU runs are pinned to four physical cores with four
  Polars threads. Each case has two warm-ups and five timed runs in one
  process per version, with a 600-second guard per run.
- **VM** (CPU modes for Schelling, vectorized CPU for the random walk): a
  Google Colab high-memory CPU VM with an Intel Xeon at 2.20 GHz, four pinned
  physical cores and four Polars threads, Python 3.11.18, Polars 1.42.0 and
  NumPy 2.4.6. Each timed run starts a fresh process after one untimed run
  (none for the loop from 100,000 agents or for 10 million agents), and the
  version order alternates between rounds. Each case has five rounds, three
  for the loop at 1 million agents, with a 1,500-second limit per run. Other
  jobs shared the workstation during its Schelling CPU runs, so those cases
  were timed on the VM. The VM runs the random walk in vectorized mode 2.5–2.9
  times slower than the workstation, so compare speed-ups, not seconds,
  across the two machines.

[Timing samples, environments and driver hashes](results/compare_0_8_0.json)

### Matched-rule framework scaling

The Round 75 RTX 5090 campaign timed AMBER `0.5.2+fix.11` in GPU,
vectorized CPU, and loop CPU modes alongside AgentPy, Agents.jl, FLAME GPU 2,
Melodie, Mesa, mesa-frames, and SimPy. Each port passed 1,007 shared-draw
reference cases before admission to timing. The timed runs use each port's
native execution and output assembly on the same workload rules.

The host had an NVIDIA RTX 5090 (driver 595.71.05) and AMD Ryzen Threadripper
PRO 7965WX. The CPU lanes share the same four physical cores. Each case uses
seed 42, 50 steps, and five timed runs after two warm-ups. Wall time includes
construction, setup, steps, and final host export. The 600-second guard
stopped 19 of 200 cells, with five larger cells skipped after a stop. The
other 176 cells contribute a median and min–max whiskers.

[Timing samples and stop records](results/framework_scaling_fix11.json) ·
[Scaling figure](results/framework_scaling_fix11.svg) ·
[Plot script](plot_framework_scaling.py)

The timing record comes from `evaluation/fix11-5090/complete-results.json`
in the Round 75 evaluation archive. The archived workload drivers are from
`a29811d8028380aab0ecd11aac652a83673be55f`. They load the installed AMBER
`0.5.2+fix.11` wheel with SHA-256
`7f16701b8d30fdfb2b4e70862d60ba361d153c90b26854e1370127946bb5331b`.
Regenerate the figure with Matplotlib 3.11.1 and
`python benchmarks/plot_framework_scaling.py` from the repository root.

### AMBER 0.6.0 automatic batching

The release benchmark compares the same ordinary agent rules on scalar CPU,
default CPU, and an RTX 5090. The measured cases use 1,000 and 10,000 agents
for 20 steps. [Raw samples and environment](results/automatic_batching_0_6_0.json)

Regenerate the [release figure](results/automatic_batching_0_6_0.svg) with
Matplotlib 3.11.2 and `python benchmarks/plot_automatic_batching.py` from the
repository root.

### Historical explicit GPU kernels at 10 million agents

| File | Role |
|------|------|
| [`results/benchmark_results_snapshot_correct_10run_10m.json`](results/benchmark_results_snapshot_correct_10run_10m.json) | **Authoritative** 10M AMBER (GPU) vs FLAME, 10 runs, all samples |
| [`results/summary_table_snapshot_correct_10run_10m.md`](results/summary_table_snapshot_correct_10run_10m.md) | Human-readable summary of that JSON |

Wealth / walk / SIR ≈ **1.8–2.1×** FLAME/AMBER. Schelling ≈ **63×** is
**setup-inclusive / exploratory** — not the same claim class.

### Exploratory multi-framework sweep (historical)

| File | Role |
|------|------|
| [`results/summary_table.md`](results/summary_table.md) | Broader 1k→10M multi-framework table (**trimmed** means; older absolute times) |
| [`results/scaling_chart.png`](results/scaling_chart.png) | Chart for that exploratory sweep |

Do **not** mix absolute times from `summary_table.md` with the snapshot_correct
headline without an explicit “different campaign/protocol” caption. Missing
cells (OOM / budget) are not zeros.

![Exploratory multi-framework scaling](results/scaling_chart.png)

## Polars Lazy GPU probe (not product path)

`try_polars_gpu.py` is a **cautionary** experiment comparing Polars Lazy
`engine="gpu"` against AMBER's native `model.gpu()` path. It is **not**
AMBER's agent GPU runtime and is not used for published charts. Prefer
`step_vectorized` + `model.gpu().run()` for production models.

## Interpreting the numbers

* **Headline class:** wealth / walk / SIR under snapshot_correct protocol.
* **Schelling:** often setup-inclusive for FLAME; treat ratios carefully.
* **SIR:** AMBER uses **cell-list** infection (work O(N + C + P) in the scale
  kernels). Peers may use different infection ordering — structural
  correctness, not identical trajectories.
* Object OOP frameworks (Mesa, AgentPy, …) typically drop out above 100k–1M.

**Sync vs async SIR update semantics.** AMBER (vectorized) uses a
**synchronous** infection phase; several peers use sequential/async infection.
Both are valid discretizations; correctness checks population conservation
rather than identical trajectories.

## Reproducing these numbers

**Large-N master run** (produces Markdown + chart; raw JSON is local-only):

```bash
python benchmarks/run_all_frameworks.py \
    --agents 1000 10000 100000 1000000 10000000 \
    --steps 50 --runs 10
# optional replot from an existing JSON:
python benchmarks/plot_scaling_with_gpu_schelling.py \
    --input path/to/benchmark_results.json \
    --output benchmarks/results/scaling_chart.png
```

**Outputs:**

- Generated timing files are machine-local. The published snapshots are linked
  in [Published results](#published-results).
- `results/summary_table.md` — full large-N tables (**checked in**)
- `results/scaling_chart.png` — exploratory multi-framework scaling plot

**AMBER (GPU) (0.4.3+):** the main harness times the same vectorized models as
AMBER (vectorized) via `model.gpu().run()`. Do not keep or cite interim split
logs from before that change as current GPU numbers.

**Dependencies:**

```bash
# Python (use a 3.10+ interpreter so Mesa 3.x is available)
pip install polars numpy agentpy "mesa>=3.0" simpy Melodie matplotlib tabulate

# Julia (for the Agents.jl row only)
brew install julia                   # or your OS's equivalent
julia -e 'using Pkg; Pkg.add("Agents")'
```

If Julia isn't on `PATH`, `run_all_frameworks.py` will skip the Agents.jl
row and still produce a six-framework comparison.

## Semantics-aligned SIR and dynamic graph runners

The headline SIR benchmark intentionally preserves the checked-in framework
implementations, so it mixes synchronous, sequential, and event-scheduled SIR
conventions. The split runner below fixes initial positions, movement deltas,
and pair-level transmission draws, then reports sync and async rows separately:

```bash
python benchmarks/run_sir_schedule_variants.py --agents 500 1000 --steps 50 --runs 10 \
    --budget-skip-modes async_simpy_refactored \
    --budget-skip-reason "declared run-budget exclusion"
python benchmarks/run_sir_schedule_variants.py --agents 500 1000 5000 --steps 50 --runs 10 \
    --modes agentsjl_actual_source_sync agentsjl_actual_source_async --resume-existing
```

Outputs land in `results/sir_schedule_results.md` (and a local
`sir_schedule_results.json`, gitignored).

The dynamic graph runner adds a bounded-confidence opinion workload with a
deterministic sparse edge relation regenerated every step:

```bash
python benchmarks/run_dynamic_graph_variants.py --agents 500 1000 5000 \
    --seeds 42 77 123 --steps 20 --runs 5
```

Outputs land in `results/dynamic_graph_results.md` (and a local
`dynamic_graph_results.json`, gitignored).

## Three-framework registry runner

The legacy `runner.py` registers only AMBER / AgentPy / Mesa and is still
useful when you want to iterate on those three specifically:

```bash
python benchmarks/runner.py --frameworks AMBER "AMBER (vectorized)" AgentPy Mesa \
    --agents 500 1000 5000 --steps 50 --runs 10
```

Writes a local `benchmark_results.json` (gitignored). Prefer
`run_all_frameworks.py` for the published large-N artefacts
(`summary_table.md` / `scaling_chart.png`).

## Architecture

```
benchmarks/
├── models/
│   ├── amber_models.py     # AMBER implementations (per-agent + vectorized)
│   ├── agentpy_models.py   # AgentPy implementations
│   └── mesa_models.py      # Mesa implementations
├── runner.py               # Benchmark runner
├── requirements.txt        # Dependencies
└── results/                # Output folder
```
