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

## Missing cells

Large multi-framework runs may run out of memory (for example, mesa-frames SIR
at 100,000 agents or more) or hit a per-run time budget. A missing cell has
no recorded time. Prefer JSON rows that record a status, or write down which
runs were skipped.

## 10 million agent comparison

These files are the 10 million agent comparison of AMBER on GPU with FLAME GPU 2.
Each file has 10 runs, and every sample is kept.

| File | What it holds |
|------|----------------|
| `results/benchmark_results_snapshot_correct_10run_10m.json` | 10 runs at 10 million agents, AMBER on GPU and FLAME GPU 2 |
| `results/summary_table_snapshot_correct_10run_10m.md` | The same runs, as a table |

`results/summary_table.md` uses trimmed means, other peers, and cells that did
not finish. Quote those times with that file, under its own protocol. The Schelling
ratio in the 10 million agent table includes FLAME's Python setup.

### GPU samples

The default tests do not run on a GPU. On a machine with NVIDIA and CuPy:

```bash
pip install -e '.[perf,gpu]'   # or cupy-cuda12x / cuda13x matching the driver
python scripts/run_gpu_claims.py --quick
```

### Simulation-Based Inference (`sbi`) benchmark

`run_sbi_benchmark.py` measures GPU-batched simulator throughput, batch-size
scaling, density-estimator / `sbi_device` speed, 100-outbreak SBC and empirical
credible-interval coverage, amortized vs sequential 3-parameter NPE, and `sbi`
vs `smac_batch_calibrate`. Recorded Tesla T4 results live in
`results/sbi_calibration.json`.

```bash
pip install -e '.[sbi,gpu]'
python benchmarks/run_sbi_benchmark.py --out benchmarks/results/sbi_calibration.json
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

## Correctness checks

[`correctness_check.py`](correctness_check.py) runs each model at `n=500`,
`steps=50`, and `initial_infected=5` before a framework is timed. It checks:

* **wealth_transfer.** Total wealth equals `n * initial_wealth`. All seven
  frameworks report `total=500` and `mean=1.00`.
* **random_walk.** Every position stays inside `[0, world_size]`. All seven
  frameworks report `out_of_bounds = 0`.
* **sir_epidemic.** `S + I + R` equals `n`, and the initial `I` equals
  `initial_infected`. All seven frameworks report `total=500`.

Every framework passes these checks before it is timed. The master runner
passes `--steps` and `--agents` through to Agents.jl. SimPy, Melodie, and
Agents.jl use the same independent x and y displacement as AMBER, AgentPy,
and Mesa. Agents.jl uses the same run count and the same slowest-sample trim
as the Python frameworks.

AMBER's vectorized SIR and Melodie infect in one synchronous phase. The other
implementations infect one agent at a time. Read the SIR times as the same
spatial epidemic workload. Each framework keeps its own trajectory.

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
  `self.model.random.choice` from a list of the agents. The `amber` lane
  applies it as one sequential pass per step with the same draws as the
  Python loop; `amber-loop` is one Python call per agent.

Each case uses seed 42, 50 steps and five timed runs after two warm-ups, with
the lane order rotated between repeats and a 600-second guard. Wall time
covers model construction, agent creation, the steps and the read of every
agent's final `wealth` into a NumPy array. Both frameworks seed `model.random`
as `random.Random(42)`, and all lanes end in the same final state in all
eight cases. The runs used an Apple M2 Pro with Python 3.13.14, Polars 2.2.0,
Mesa 3.5.4 and AMBER 0.9.2 at commit `9e5f99e`.

Median seconds:

| Agents | Own-field rule: AMBER | AMBER, `auto_batch=False` | Mesa | Exchange: AMBER | AMBER, `auto_batch=False` | Mesa |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 0.008 | 0.028 | 0.007 | 0.015 | 0.040 | 0.012 |
| 10,000 | 0.024 | 0.227 | 0.069 | 0.118 | 0.378 | 0.133 |
| 100,000 | 0.189 | 2.32 | 0.706 | 1.13 | 4.14 | 1.40 |
| 1,000,000 | 1.99 | 26.9 | 8.74 | 11.8 | 53.1 | 19.7 |

From 10,000 agents up, AMBER runs the own-field rule 2.9–4.4 times faster
than Mesa and the exchange 1.1–1.7 times faster. With 1,000 agents Mesa is
faster on both. With `auto_batch=False` AMBER is slower than Mesa on both
workloads at every size: in the Python loop, each write of an agent field
and each read of `model.random` costs more in AMBER than a plain attribute
access does in Mesa.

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

### Mesa models with one step in columns

[`run_mesa_columns.py`](run_mesa_columns.py) times two examples that ship with
Mesa 3, the Game of Life and Schelling's model, and the same Mesa models with
one step in an `ambr.mesa.columns` block
([`examples/mesa_with_columns.py`](../examples/mesa_with_columns.py)). In the
Game of Life the block replaces the whole step. In Schelling's model it
replaces the check of the neighbours, and the households still move one after
another.

Each case times the 20 calls of `model.step()` of a run, in five timed runs
with seeds 2 to 6 after one warm-up, with the order of the two versions
alternated. Building the model is not timed. Both versions ended in the same
state in every run. The runs used an Apple M2 Pro with Python 3.13.14, Polars
2.2.0, Mesa 3.5.4 and AMBER at commit `ee96cd8`.

Median milliseconds per step:

| Model | Grid | Agents | Mesa | Mesa with `columns` |
|---|---:|---:|---:|---:|
| Game of Life | 10 × 10 | 100 | 0.11 | 0.27 |
| Game of Life | 30 × 30 | 900 | 0.92 | 0.34 |
| Game of Life | 100 × 100 | 10,000 | 11 | 0.77 |
| Game of Life | 300 × 300 | 90,000 | 110 | 5.2 |
| Schelling | 10 × 10 | 78 | 0.11 | 0.48 |
| Schelling | 30 × 30 | 717 | 1.1 | 1.1 |
| Schelling | 100 × 100 | 7,974 | 14 | 8.1 |
| Schelling | 300 × 300 | 72,012 | 200 | 98 |

[Timing samples and environment](results/mesa_columns.json)

```bash
PYTHONPATH=src python benchmarks/run_mesa_columns.py \
    --out benchmarks/results/mesa_columns.json
```

### Column and GPU modes next to Mesa

These runs time AMBER 0.9.2 (source at tag `v0.9.2`) in its column mode
(`cpu(mode="vectorized")`, each model's `step_vectorized()`) and on the GPU
(`model.gpu().run()` with each benchmark model's own CuPy step loop, enabled
by `approve_fast_path`), next to Mesa 3.5.4 on the four matched-rule
workloads. Mesa runs the Mesa port of the matched-rule framework campaign,
which passes the same 1,007 shared-draw cases; AMBER's three modes pass the
1,007 mode-agreement cases. The AMBER timing drivers are the files of the
0.8.0 and 0.9.0 runs below (same SHA-256). Seed 42, 50 steps, two warm-ups and five
timed runs per case, a 600-second guard, and every job alone, pinned to four
physical cores with four Polars threads. Wall time covers construction,
setup, the steps, the per-step statistics and the final host export. Every
repeat of a case ends in the same final state. Mesa runs up to 1,000,000
agents: in the framework campaign every Mesa workload exceeded the guard at
10,000,000.

Median seconds:

| Workload | Agents | Mesa | AMBER column | AMBER GPU | Column vs Mesa | GPU vs Mesa |
|---|---:|---:|---:|---:|---:|---:|
| Wealth transfer | 1,000 | 0.0329 | 0.0120 | 0.0243 | 2.7× | 1.4× |
|  | 10,000 | 0.304 | 0.0219 | 0.0250 | 14× | 12× |
|  | 100,000 | 3.15 | 0.154 | 0.0251 | 20× | 125× |
|  | 1,000,000 | 33.0 | 1.82 | 0.0359 | 18× | 920× |
|  | 10,000,000 | not run | 22.1 | 0.262 | — | — |
| Random walk | 1,000 | 0.0595 | 0.0125 | 0.0154 | 4.8× | 3.9× |
|  | 10,000 | 0.580 | 0.0179 | 0.0158 | 32× | 37× |
|  | 100,000 | 5.91 | 0.0695 | 0.0160 | 85× | 369× |
|  | 1,000,000 | 59.7 | 0.789 | 0.0256 | 76× | 2,338× |
|  | 10,000,000 | not run | 9.12 | 0.148 | — | — |
| SIR | 1,000 | 0.202 | 0.386 | 0.0362 | 0.5× | 5.6× |
|  | 10,000 | 1.90 | 1.31 | 0.0353 | 1.5× | 54× |
|  | 100,000 | 28.8 | 4.23 | 0.0379 | 6.8× | 761× |
|  | 1,000,000 | > 600 | 21.5 | 0.158 | > 27× | > 3,788× |
|  | 10,000,000 | not run | 329 | 6.03 | — | — |
| Schelling | 1,000 | 0.0835 | 0.0196 | 0.0900 | 4.3× | 0.9× |
|  | 10,000 | 0.906 | 0.0326 | 0.0929 | 28× | 9.8× |
|  | 100,000 | 10.4 | 0.182 | 0.0943 | 57× | 110× |
|  | 1,000,000 | 151 | 2.13 | 0.115 | 71× | 1,316× |
|  | 10,000,000 | not run | 34.9 | 0.876 | — | — |

From 10,000 agents up, both AMBER modes are faster than Mesa on all four
workloads. With 1,000 agents Mesa is faster than the column mode on SIR and
than the GPU on Schelling. At 1,000,000 agents the 600-second guard stopped
Mesa's SIR in its first warm-up, after 4 of the 50 steps.

- Intel Core i9-11900KF, NVIDIA RTX 3090 (driver 560.35.05). AMBER on
  Python 3.11.4 with Polars 1.42.0, NumPy 2.4.6 and CuPy 14.1.1; Mesa on
  Python 3.12.12 with NumPy 2.4.6, since Mesa 3.5 needs Python 3.12.

[Timing samples, gates, sources and driver hashes](results/column_gpu_mesa_0_9_2.json)

### AMBER 0.8.0 and 0.9.0

These runs time the four matched-rule workloads with AMBER 0.8.0 and with
AMBER 0.9.0 at commit `9242652` in GPU (`model.gpu().run()`), vectorized CPU
and loop CPU modes. They use the workload rules, seed 42, 50 steps and
wall-time scope of the framework-scaling runs below: construction, setup, the
steps and the final host export.

In every loop CPU case that completed, from 1,000 to 1 million agents, 0.9.0
runs 2.17 to 3.36 times faster than 0.8.0. Vectorized CPU mode runs at 0.95
to 1.09 times the speed of 0.8.0. The 0.95 is SIR at 10 million agents, 323.8 s
in 0.9.0 and 306.5 s in 0.8.0. GPU mode runs at 0.99 to 1.04 times the speed
of 0.8.0. The 1.04 is the random walk at 1 million agents, 0.0248 s in 0.9.0
and 0.0258 s in 0.8.0. The other GPU median ratios are 0.99 to 1.01. Both
versions end in the same final state in every case that completed.

Loop CPU, median seconds:

| Workload | Agents | 0.8.0 | 0.9.0 | Speed-up |
|---|---:|---:|---:|---:|
| Wealth transfer | 1,000 | 0.235 | 0.081 | 2.91× |
|  | 10,000 | 2.242 | 0.677 | 3.31× |
|  | 100,000 | 22.6 | 6.722 | 3.36× |
|  | 1,000,000 | 226.0 | 68.2 | 3.31× |
|  | 10,000,000 | > 600 | > 600 | — |
| Random walk | 1,000 | 0.488 | 0.189 | 2.58× |
|  | 10,000 | 4.752 | 1.720 | 2.76× |
|  | 100,000 | 47.8 | 17.3 | 2.76× |
|  | 1,000,000 | 480.0 | 174.7 | 2.75× |
|  | 10,000,000 | > 600 | > 600 | — |
| SIR | 1,000 | 1.219 | 0.484 | 2.52× |
|  | 10,000 | 11.7 | 4.367 | 2.69× |
|  | 100,000 | 128.7 | 54.6 | 2.36× |
|  | 1,000,000 | > 600 | > 600 | — |
| Schelling | 1,000 | 0.435 | 0.169 | 2.58× |
|  | 10,000 | 4.298 | 1.679 | 2.56× |
|  | 100,000 | 44.3 | 18.0 | 2.46× |
|  | 1,000,000 | 491.4 | 226.2 | 2.17× |
|  | 10,000,000 | > 600 | > 600 | — |

`> 600`: the 600-second guard stopped the first warm-up. The run does not
time a larger population after that stop, so the SIR loop has no 10 million
agent row.

- Intel Core i9-11900KF, NVIDIA RTX 3090 (driver 560.35.05, CUDA 12.6),
  Python 3.11.4, Polars 1.42.0, NumPy 2.4.6 and CuPy 14.1.1. CPU runs are
  pinned to four physical cores with four Polars threads. Each case has two
  warm-ups and five timed runs in one process per version, with a 600-second
  guard per run. GPU, vectorized CPU and loop CPU cover all four workloads.

[Timing samples, environments and driver hashes](results/compare_0_8_0.json)

### Matched-rule framework scaling

AMBER 0.9.2, installed from the PyPI wheel, was timed in GPU, vectorized CPU,
and loop CPU modes, next to AgentPy 0.1.5, Agents.jl 7.0.3, FLAME GPU 2
(pyflamegpu 2.0.0rc4), Melodie 1.1.1, Mesa 3.5.1, mesa-frames 0.1.0a0, and
SimPy 4.1.2. Before timing, each port passed 1,007 shared-draw reference
cases, and AMBER's three modes passed 1,007 mode-agreement cases. The timed
runs use each port's own execution and output assembly on the same workload
rules. The Agents.jl port keeps agents in a `Vector`, passes concrete types
to its inner loops, and holds Schelling occupancy in a dense array. Its rules
and the order of its random draws are those of the earlier port below.

The host had an NVIDIA RTX 5090 (driver 595.112.07, power limit 400 W) and
an AMD EPYC 7K62. The CPU lanes share the same four physical cores, with four
Polars threads and four Julia threads, and one job ran at a time. Each case
uses seed 42, 50 steps, and five timed runs after two warm-ups. Wall time
includes construction, setup, steps, and final host export. A 600-second
guard stopped 22 of 200 cells. Six larger cells were skipped after a stop.
The other 172 cells have a median, a minimum, and a maximum.

With 1,000 and 10,000 agents, Agents.jl was the fastest on all four
workloads. It was faster than AMBER's vectorized CPU mode in 16 of the 19
cases that both completed. From 100,000 agents, AMBER on the GPU was the
fastest on all four workloads. At 1 million agents it ran 1,585 times faster
than Mesa on wealth transfer, 11,551 times on the random walk, and 2,514 times
on Schelling; the guard stopped Mesa's SIR at 1 million agents. Where both
completed, AMBER's loop CPU mode took 0.92 to 2.05 times as long as Mesa.

[Timing samples, stop records and environment](results/framework_scaling_0_9_2.json) ·
[Scaling figure](results/framework_scaling_0_9_2.svg) ·
[Plot script](plot_framework_scaling.py)

The framework ports are commit `bd294dabc98faa16bd60afa0a3f52534b5b4ee0c`
and the AMBER CPU-mode drivers commit
`a2c545651f99f212d99dc09b72c3376f1071fd74`. The record lists the SHA-256 of
every driver file and of the wheel
(`731eb6db2a027ea352471eb156788bebbc3e18eefbb9164b857552f612d8c3da`).
Regenerate the figure with Matplotlib 3.11.1 from the repository root:

```bash
python benchmarks/plot_framework_scaling.py
```

#### Earlier record: a 0.5.2 development build

The same protocol timed a 0.5.2 development build on a host with an RTX 5090
(driver 595.71.05) and an AMD Ryzen Threadripper PRO 7965WX, with the
earlier Agents.jl port. A 600-second guard stopped 19 of 200 cells, and five
larger cells were skipped after a stop. AgentPy, Melodie, Mesa, and SimPy
took 1.6 to 2.7 times as long in the 0.9.2 record as in this one, so compare
times within one record.

[Timing samples and stop records](results/framework_scaling_fix11.json) ·
[Scaling figure](results/framework_scaling_fix11.svg)

The workload drivers are commit
`a29811d8028380aab0ecd11aac652a83673be55f`. They load an installed wheel
whose SHA-256 is
`7f16701b8d30fdfb2b4e70862d60ba361d153c90b26854e1370127946bb5331b`.

```bash
python benchmarks/plot_framework_scaling.py --data benchmarks/results/framework_scaling_fix11.json
```

### AMBER 0.6.0 automatic batching

The release benchmark compares the same ordinary agent rules on scalar CPU,
default CPU, and an RTX 5090. The measured cases use 1,000 and 10,000 agents
for 20 steps. [Raw samples and environment](results/automatic_batching_0_6_0.json)

Regenerate the [release figure](results/automatic_batching_0_6_0.svg) with
Matplotlib 3.11.2 and `python benchmarks/plot_automatic_batching.py` from the
repository root.

### Historical explicit GPU kernels at 10 million agents

| File | What it holds |
|------|----------------|
| [`results/benchmark_results_snapshot_correct_10run_10m.json`](results/benchmark_results_snapshot_correct_10run_10m.json) | 10 runs of AMBER on GPU and FLAME GPU 2 at 10 million agents. Every sample is kept. |
| [`results/summary_table_snapshot_correct_10run_10m.md`](results/summary_table_snapshot_correct_10run_10m.md) | The same runs, as a table |

On wealth, random walk, and SIR, AMBER is about 1.8 to 2.1 times faster than
FLAME GPU 2. The speedup is the FLAME time divided by the AMBER time. The
Schelling ratio is about 63 times. It includes FLAME's Python setup.

### Older multi-framework sweep

| File | What it holds |
|------|----------------|
| [`results/summary_table.md`](results/summary_table.md) | A wider table from 1,000 to 10 million agents. Means are trimmed, and the times are older. |
| [`results/scaling_chart.png`](results/scaling_chart.png) | The chart for that sweep |

Those times use a different protocol from the 10 million agent comparison
above. A missing cell has no recorded time. The run ran out of memory or hit
its time budget.

![Older multi-framework scaling](results/scaling_chart.png)

## Polars GPU engine probe

`try_polars_gpu.py` compares Polars Lazy `engine="gpu"` with AMBER's
`model.gpu()` path. Polars Lazy is not AMBER's agent GPU runtime, and the
published charts do not use it. For a model, use `step_vectorized` and
`model.gpu().run()`.

## How to read the times

* Wealth, random walk, and SIR in the 10 million agent table are the
  comparable cases.
* The Schelling ratio often includes FLAME's Python setup.
* AMBER's SIR kernels use a cell list. The work grows as O(N + C + P), with
  N agents, C cells, and P pairs. The vectorized SIR infects in one
  synchronous phase. Several other frameworks infect one agent at a time.
  The check is that the population is conserved. Each framework keeps its
  own trajectory.
* Mesa, AgentPy, and the other object frameworks usually stop above 100,000
  to 1 million agents.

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
- `results/summary_table.md` holds the wider large-population tables. It is checked in.
- `results/scaling_chart.png` is the chart for that older sweep.

From AMBER 0.4.3 on, the GPU row times the same vectorized models as the
vectorized CPU row, through `model.gpu().run()`. Logs from before 0.4.3 time
an earlier GPU method.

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

The main SIR benchmark keeps each framework's own infection update, so the
rows mix synchronous, sequential, and event-scheduled SIR. The split runner
below fixes initial positions, movement deltas, and pair-level transmission
draws, then reports synchronous and asynchronous rows separately:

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
