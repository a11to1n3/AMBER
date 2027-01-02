# <img src="https://raw.githubusercontent.com/a11to1n3/AMBER/main/docs/_static/logo/amber-icon.svg" height="36" align="top" alt="Logo"> AMBER ABM

**Agent-based modeling in Python on a columnar store. Write ordinary agent
methods; run them as a Python loop, as batched column operations, or on an
NVIDIA GPU.**

[![PyPI](https://img.shields.io/pypi/v/ambr.svg)](https://pypi.org/project/ambr/)
[![Python 3.10–3.14](https://img.shields.io/badge/python-3.10%20to%203.14-blue.svg)](https://pypi.org/project/ambr/)
[![CI](https://github.com/a11to1n3/AMBER/actions/workflows/ci.yml/badge.svg)](https://github.com/a11to1n3/AMBER/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/a11to1n3/AMBER/graph/badge.svg)](https://codecov.io/gh/a11to1n3/AMBER)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD_3_Clause-blue.svg)](https://github.com/a11to1n3/AMBER/blob/main/LICENSE)

[Documentation](https://ambr.readthedocs.io/) ·
[Quickstart](https://ambr.readthedocs.io/en/latest/quickstart.html) ·
[Examples](https://ambr.readthedocs.io/en/latest/examples/index.html) ·
[Browser viewer](https://ambr.readthedocs.io/en/latest/viewer.html) ·
[Case studies](https://ambr.readthedocs.io/en/latest/science/index.html) ·
[Coming from Mesa](https://ambr.readthedocs.io/en/latest/from_mesa.html) ·
[Speeding up a Mesa model](https://ambr.readthedocs.io/en/latest/mesa_adapter.html) ·
[Coming from AgentPy](https://ambr.readthedocs.io/en/latest/from_agentpy.html) ·
[SBI calibration](https://ambr.readthedocs.io/en/latest/sbi_calibration.html) ·
[AI skill & llms.txt](#using-amber-with-ai-coding-assistants) ·
[Benchmarks](https://ambr.readthedocs.io/en/latest/benchmarks.html) ·
[Paper](https://arxiv.org/abs/2601.16292) ·
[Changelog](https://github.com/a11to1n3/AMBER/blob/main/CHANGELOG.md)

> **News (Dec 2026):** The [AMBER paper](https://arxiv.org/abs/2601.16292) has been accepted to **AAMAS 2027 (Findings)**.

AMBER ABM (Agent-based Modeling with Blazingly Efficient Records) keeps the
whole population in one Polars table, and each agent object is a view of its
row. The same model can therefore run agent by agent, as whole-column
operations on CPU, or on an NVIDIA GPU through CuPy. AMBER batches supported
agent rules automatically and can check whether a step depends on the order
in which agents act. It is unrelated to the Amber molecular dynamics package.

[![A forest fire spreading, two groups of households sorting into clusters, and boids forming flocks](https://raw.githubusercontent.com/a11to1n3/AMBER/main/docs/examples/images/models.gif)](https://ambr.readthedocs.io/en/latest/examples/index.html)

Three of the [example models](https://ambr.readthedocs.io/en/latest/examples/index.html), each drawn from the states
that AMBER recorded.

## When to use AMBER

How much faster than Mesa a model runs depends on how it is written.

**Column operations and the GPU** are where AMBER is much faster. Four
workloads with the same rules in both frameworks (wealth transfer, random
walk, SIR epidemic and Schelling segregation), AMBER 0.9.2 and Mesa 3.5.4,
50 steps on an Intel Core i9-11900KF and an NVIDIA RTX 3090:

| Agents | Column operations on the CPU | Column operations on the GPU |
| --- | --- | --- |
| 1,000 | AMBER 2.7–4.8× faster; Mesa 1.9× faster on SIR | AMBER 1.4–5.6× faster; Mesa 1.1× faster on Schelling |
| 10,000 | AMBER 1.5–32× faster | AMBER 9.8–54× faster |
| 100,000 | AMBER 6.8–85× faster | AMBER 110–761× faster |
| 1,000,000 | AMBER 18–76× faster | AMBER 920–2,338× faster |

On the GPU, each model runs its own CuPy step loop. At 1,000,000 agents
Mesa's SIR did not finish within 10 minutes, so that row covers the other
three workloads ([protocol](https://ambr.readthedocs.io/en/latest/benchmarks.html#column-and-gpu-modes-next-to-mesa)).
Schelling's model written as column operations also runs 4 to 38 times
faster than Mesa's own example from 720 to 72,000 households (AMBER 0.9.0,
Apple M2 Pro; [speed comparison](https://ambr.readthedocs.io/en/latest/from_mesa.html#speed)).

**Agent objects**, written like Mesa code with a `step()` method per agent,
are faster than Mesa where AMBER batches the rule and slower where each agent
runs as one Python call. The same agent code in AMBER 0.9.2 and Mesa 3.5.4,
50 steps on an Apple M2 Pro:

| Agent rule | 1,000 agents | 10,000 to 1,000,000 agents |
| --- | --- | --- |
| Changes the agent's own numbers (batched automatically) | Mesa 1.1× faster | AMBER 2.9–4.4× faster |
| Gives one coin to a partner drawn with `self.model.random.choice` (batched automatically) | Mesa 1.2× faster | AMBER 1.1–1.7× faster |
| Either rule, one Python call per agent (`auto_batch=False`) | Mesa 3.3–3.9× faster | Mesa 2.7–3.3× faster |

A rule that AMBER does not batch, such as a household that inspects its
neighbours one at a time, runs as one Python call per agent, as in the last
row ([protocol](https://ambr.readthedocs.io/en/latest/benchmarks.html#mesa-style-agent-code)).

**A Mesa model** can stay a Mesa model and run one step in AMBER's columns.
With that step replaced, Mesa's Game of Life runs 14 to 20 times faster from
10,000 cells and Schelling's model 1.7 to 2.1 times faster from about 8,000
households, with the same results, and `am.animate(model)` records Mesa models
directly ([how to](https://ambr.readthedocs.io/en/latest/mesa_adapter.html)).

## Install

```bash
pip install ambr
```

Python 3.10 to 3.14, with Polars 1.18, NumPy 1.21 and networkx 2.6 or later
(pip installs them). Optional extras: `ambr[gpu]` (CuPy; or install the CuPy
wheel for your CUDA, such as `cupy-cuda13x`), `ambr[perf]` (Numba and SciPy),
`ambr[viz]` (matplotlib; a GIF from the viewer also needs Pillow, and an MP4 also needs `imageio[ffmpeg]`), `ambr[pandas]` (results as pandas DataFrames),
`ambr[mesa]` (columns and the player for Mesa models; Python 3.11 or later),
`ambr[sbi]` (Simulation-Based Inference with `sbi` and PyTorch over GPU ensembles), and
`ambr[advanced]` (SMAC calibration with a RandomForest surrogate).

To watch agents that have positions, `am.animate(model, steps=50)` runs the
model and plays the run in Jupyter, and `.save("run.html")` writes the player
to one file (three.js, no extra packages). `trails=` and `cues=True` are off
unless you pass them. A model that wraps its own coordinates, with no grid or
space torus, needs `periodic=True` when trails are on. `.save("run.gif")`
needs `ambr[viz]` and Pillow, and `.save("run.mp4")` also needs
`imageio[ffmpeg]`. See the
[viewer guide](https://ambr.readthedocs.io/en/latest/viewer.html).

Using Claude Code, Cursor, Codex, or Gemini CLI? Install the
[AMBER Agent Skill](#using-amber-with-ai-coding-assistants)
(`npx skills add a11to1n3/AMBER`).

## Example

Every agent starts with 10 coins. At each step, every agent that has a coin
gives one to a random agent. You can run it in the browser, without
installing anything:
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/quickstart.ipynb)
A second notebook runs the model on one of Colab's GPUs:
[![Open the GPU notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/gpu_quickstart.ipynb)

More interactive notebooks:

- [From Mesa to AMBER](https://ambr.readthedocs.io/en/latest/from_mesa.html), one step at a time: [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/from_mesa.ipynb)
- [Spatial SEIR showcase](https://ambr.readthedocs.io/en/latest/examples/spatial_seir.html) (100k agents & sweep): [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/spatial_seir_sweep.ipynb)
- [GPU calibration with `sbi`](https://ambr.readthedocs.io/en/latest/sbi_calibration.html) (batched GPU simulations & amortized posteriors): [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/a11to1n3/AMBER/blob/main/examples/sbi_epidemic_calibration.ipynb)
- [Case studies](https://ambr.readthedocs.io/en/latest/science/index.html), each with a notebook for Colab:
  [how big does an epidemic get?](https://ambr.readthedocs.io/en/latest/science/epidemic_size.html),
  [where would measles spread?](https://ambr.readthedocs.io/en/latest/science/measles_schools.html),
  [did a third of the boys escape the school flu of 1978?](https://ambr.readthedocs.io/en/latest/science/school_flu.html),
  [can chance alone drive the lynx cycle?](https://ambr.readthedocs.io/en/latest/science/lynx_cycles.html),
  [does a flock form gradually or all at once?](https://ambr.readthedocs.io/en/latest/science/flocking.html),
  [why do wealth distributions grow fat tails?](https://ambr.readthedocs.io/en/latest/science/wealth_tails.html),
  [why do wild days on the stock market cluster?](https://ambr.readthedocs.io/en/latest/science/market_moods.html),
  [do long-distance ties help a new habit spread?](https://ambr.readthedocs.io/en/latest/science/long_ties.html),
  [when do neighbours cooperate?](https://ambr.readthedocs.io/en/latest/science/cooperation.html),
  [how do opinions split into groups?](https://ambr.readthedocs.io/en/latest/science/opinion_groups.html)

```python
import ambr as am
import numpy as np

class WealthAgent(am.Agent):
    def setup(self):
        self.wealth = 10

    def step(self):
        # Give one coin to a random agent.
        if self.wealth > 0:
            recipient = self.model.agents.random_agent()
            recipient.wealth += 1
            self.wealth -= 1

class WealthModel(am.Model):
    def setup(self):
        self.add_agents(self.p.n, agent_class=WealthAgent)

    def step(self):
        self.agents.step()

    def update(self):
        wealth = np.sort(self.agents.wealth.to_numpy())
        richest = wealth[-(len(wealth) // 10):]
        self.record_model("richest_share", richest.sum() / wealth.sum())

results = WealthModel({"n": 1_000, "steps": 200, "seed": 42}).run()
share = results.model["richest_share"]
print(f"The richest 10% own {share[0]:.0%} of the coins after step 1, {share[-1]:.0%} after step {len(share)}")
```

```text
The richest 10% own 12% of the coins after step 1, 28% after step 200
```

Everyone starts equal and every recipient is picked at random, yet inequality
grows.

### Run it faster

The model above runs `step()` for one agent at a time. To run many agents,
add a `step_vectorized()` method that moves all the coins at once:

```python
class ColumnWealthModel(WealthModel):
    def step_vectorized(self):
        donors = self.agents.where(self.agents.wealth > 0)
        donors.wealth -= 1
        recipients = self.rng.choice(self.agents.ids.to_numpy(), size=len(donors))
        self.agents.at[recipients].scatter_add(wealth=1)
```

`run()` uses `step_vectorized()` when a model has one. With 100,000 agents and
200 steps, `ColumnWealthModel` takes about a second on an Apple M2 Pro, and
`WealthModel` about half a minute. All agents now give at the same time
instead of one after another, so the results differ slightly.

A rule that only changes the agent's own fields needs no second version: AMBER
[batches it automatically](https://ambr.readthedocs.io/en/latest/going_faster.html).

The run call chooses how a model executes:

| Run call | Execution |
| --- | --- |
| `model.run()` | CPU; supported rules are batched with Polars, other rules run in Python |
| `model.gpu().run()` | NVIDIA GPU through CuPy; batched columns stay on the device between steps |
| `model.run(auto_batch=False)` | One Python call per agent, as a reference run |
| `model.run(contract="check")` | Monitors reads and writes for activation-order effects |
| `am.compare_modes(Model, params)` | Checks step-by-step parity across loop, vectorized CPU, and GPU modes |

Call `self.stop()` inside `setup()`, `step()`, `update()`, or an agent method to end a run early.

## Features

- **Automatic batching** of supported agent rules on CPU and GPU, such as
  own-field updates with `if`/`elif`/`else` over integer, float and Boolean
  fields, bounded random walks, and, on CPU, a gift of a constant to one
  agent drawn with `model.random.choice`, with the Python loop's results
  ([which rules](https://ambr.readthedocs.io/en/latest/going_faster.html)).
- **Column operations** when you want them: `agents.where(...)`,
  `agents.at[ids].scatter_add(...)` and a `step_vectorized()` hook.
- **Order checks**: `contract="check"` reports activation races, replays a
  reported pair in swapped order to confirm it, and certifies order
  independence for supported CPU sweeps
  ([contract](https://ambr.readthedocs.io/en/latest/api/contract.html)).
- **Reproducible randomness**: a seeded `self.rng` and keyed
  `self.draw("event")` values that do not depend on activation order. The four
  timed GPU benchmark models use a counter-based generator internally
  ([keyed GPU draws](https://ambr.readthedocs.io/en/latest/api/gpu.html#keyed-random-draws)).
- **Many runs and calibration**: `Experiment`, `ParallelRunner`, grid,
  random and SMAC search, `GPUEnsembleRunner` for many runs in one GPU
  pass, `smac_batch_calibrate`, and Simulation-Based Inference with
  `batch_simulate` / `sbi_batch_calibrate`
  ([SBI guide](https://ambr.readthedocs.io/en/latest/sbi_calibration.html)).
- **Spaces, networks and memory**: grid, continuous and network
  environments, CSR `am.Network` for fast neighbor operations, and
  fixed-window per-agent `am.Memory`.
- **Mode parity**: `am.compare_modes(Model, params)` checks step-by-step
  agreement across Python loop, vectorized CPU, and GPU runs.
- **Browser viewer**: `am.animate(model, steps=...)` records AMBER or
  Mesa models and plays them in Jupyter or a saved HTML file (three.js).
  Trails and cues are optional. A wrapping model with no grid or space torus
  needs `periodic=True` when trails are on. GIF and MP4 export need the
  packages named in the
  [viewer guide](https://ambr.readthedocs.io/en/latest/viewer.html).

## Performance

![Log-log runtime of AMBER's three execution modes and seven other frameworks on four workloads from 1,000 to 10 million agents.](https://raw.githubusercontent.com/a11to1n3/AMBER/main/benchmarks/results/framework_scaling_0_9_2.svg)

Wealth transfer, random walk, SIR and Schelling from 1,000 to 10 million
agents, with AMBER 0.9.2 from PyPI against AgentPy, Agents.jl, FLAME GPU 2,
Melodie, Mesa, mesa-frames and SimPy. The runs used an RTX 5090 and an AMD
EPYC 7K62. Each point is the median of five runs. Agents.jl was the fastest
with 1,000 and 10,000 agents; from 100,000 agents AMBER on the GPU was the
fastest on all four workloads.
[Protocol and other benchmarks](https://ambr.readthedocs.io/en/latest/benchmarks.html) ·
[the same rule in each framework](https://ambr.readthedocs.io/en/latest/comparison.html)

## Using AMBER with AI coding assistants

AMBER ships a cross-tool
[Agent Skill](https://github.com/a11to1n3/AMBER/blob/main/skills/ambr/SKILL.md)
(Claude Code, Cursor, Codex, Gemini CLI) and machine-readable docs so coding
assistants write idiomatic, vectorized AMBER instead of slow per-agent loops
or deprecated APIs.

Install the skill with the open Agent Skills CLI:

```bash
npx skills add a11to1n3/AMBER
```

Without Node.js, copy
[`skills/ambr/`](https://github.com/a11to1n3/AMBER/tree/main/skills/ambr)
into your tool's skills folder (for example `.claude/skills/ambr/` or
`.cursor/skills/ambr/`), or point your assistant directly at
[`llms.txt`](https://ambr.readthedocs.io/en/latest/llms.txt) (compact index)
or [`llms-full.txt`](https://ambr.readthedocs.io/en/latest/llms-full.txt)
(concatenated guides).

What the skill covers:

- Choosing the right execution lane (`am.Model`, `step_vectorized()`,
  `model.gpu().run()`, `ambr.mesa.columns`, `am.sbi_batch_calibrate`) and
  avoiding common pitfalls (read-only `agents.array()`, `record_model()`,
  GPU `0`/`1` flags, and `am.to_host()`).
- Ingesting real populations from Polars, Parquet, DuckDB, PyArrow, pandas,
  or GeoPandas with `add_agents_from_table()`
  ([data pipelines guide](https://ambr.readthedocs.io/en/latest/data_pipelines.html)).
- Running hybrid LLM + large-population models where a few LLM calls steer
  100k+ columnar agents
  ([hybrid LLM guide](https://ambr.readthedocs.io/en/latest/hybrid_llm.html)).

## Citation

```bibtex
@misc{pham2026ambercolumnarframeworkagentbased,
      title={AMBER: A Columnar Framework for Agent-Based Modelling at Scale},
      author={Anh-Duy Pham and Phuc Linh Ngo},
      year={2026},
      eprint={2601.16292},
      archivePrefix={arXiv},
      primaryClass={cs.MA},
      url={https://arxiv.org/abs/2601.16292},
}
```

To cite the software, use
[`CITATION.cff`](https://github.com/a11to1n3/AMBER/blob/main/CITATION.cff).
Contributions are welcome; see the
[contributing guide](https://ambr.readthedocs.io/en/latest/contributing.html).
AMBER is released under the
[BSD 3-Clause License](https://github.com/a11to1n3/AMBER/blob/main/LICENSE).
