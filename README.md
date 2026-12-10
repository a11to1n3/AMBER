# AMBER ABM

**Agent-based modeling in Python on a columnar store. Write ordinary agent
methods; run them as a Python loop, as batched column operations, or on an
NVIDIA GPU.**

[![PyPI](https://img.shields.io/pypi/v/ambr.svg)](https://pypi.org/project/ambr/)
[![Python 3.10–3.13](https://img.shields.io/badge/python-3.10%20to%203.13-blue.svg)](https://pypi.org/project/ambr/)
[![CI](https://github.com/a11to1n3/AMBER/actions/workflows/ci.yml/badge.svg)](https://github.com/a11to1n3/AMBER/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/a11to1n3/AMBER/graph/badge.svg)](https://codecov.io/gh/a11to1n3/AMBER)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD_3_Clause-blue.svg)](https://github.com/a11to1n3/AMBER/blob/main/LICENSE)

[Documentation](https://ambr.readthedocs.io/) ·
[Quickstart](https://ambr.readthedocs.io/en/latest/quickstart.html) ·
[Examples](https://github.com/a11to1n3/AMBER/tree/main/examples) ·
[Benchmarks](https://ambr.readthedocs.io/en/latest/benchmarks.html) ·
[Paper](https://arxiv.org/abs/2601.16292) ·
[Changelog](https://github.com/a11to1n3/AMBER/blob/main/CHANGELOG.md)

AMBER ABM (Agent-based Modeling with Blazingly Efficient Records) keeps the
whole population in one Polars table, and each agent object is a view of its
row. The same model can therefore run agent by agent, as whole-column
operations on CPU, or on an NVIDIA GPU through CuPy. AMBER batches supported
agent rules automatically and can check whether a step depends on the order
in which agents act. It is unrelated to the Amber molecular dynamics package.

## Install

```bash
pip install ambr
```

Python 3.10 to 3.13. Optional extras: `ambr[gpu]` (CuPy; or install the CuPy
wheel for your CUDA, such as `cupy-cuda13x`), `ambr[perf]` (Numba),
`ambr[viz]` (matplotlib), and `ambr[advanced]` (SMAC calibration with a
RandomForest surrogate).

To watch a run, `am.view(model, steps=50, color="wealth")` plays it in
Jupyter, and `.save("run.html")` writes the player to one file (three.js, no
extra packages; see the
[viewer guide](https://ambr.readthedocs.io/en/latest/viewer.html)).

## Example

```python
import ambr as am

class Person(am.Agent):
    def setup(self):
        self.age = 0
        self.active = self.id % 2 == 0

    def step(self):
        if self.active:
            self.age += 1

class Population(am.Model):
    def setup(self):
        self.add_agents(self.p.n, agent_class=Person)

    def step(self):
        self.agents.step()

results = Population({"n": 1_000, "steps": 3}).run()
print(results.info["auto_batch"])  # {'enabled': True, 'batches': 3, 'agent_calls': 3000, 'fallbacks': []}
```

AMBER recognized the rule and replaced 3,000 Python calls with three column
updates. The model declaration stays the same; the run call chooses how it
executes:

| Run call | Execution |
| --- | --- |
| `model.run()` | CPU; supported rules are batched with Polars, other rules run in Python |
| `model.gpu().run()` | NVIDIA GPU through CuPy; batched columns stay on the device between steps |
| `model.run(auto_batch=False)` | One Python call per agent, as a reference run |
| `model.run(contract="check")` | Monitors reads and writes for activation-order effects |

## Features

- **Automatic batching** of supported agent rules on CPU and GPU, such as
  own-field updates with `if`/`elif`/`else` over integer, float and Boolean
  fields, and bounded random walks, with the Python loop's results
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
- **Many runs**: `Experiment`, `ParallelRunner`, grid, random and SMAC search,
  and `GPUEnsembleRunner` for many small runs in one GPU pass.
- **Spaces**: grid, continuous and network environments.

## Performance

![Log-log runtime of AMBER's three execution modes and seven other frameworks on four workloads from 1,000 to 10 million agents.](https://raw.githubusercontent.com/a11to1n3/AMBER/main/benchmarks/results/framework_scaling_fix11.svg)

Wealth transfer, random walk, SIR and Schelling from 1,000 to 10 million
agents against AgentPy, Agents.jl, FLAME GPU 2, Melodie, Mesa, mesa-frames and
SimPy (Threadripper PRO 7965WX and RTX 5090, AMBER `0.5.2+fix.11`, medians of
five runs). [Protocol and other benchmarks](https://ambr.readthedocs.io/en/latest/benchmarks.html) ·
[the same rule in each framework](https://ambr.readthedocs.io/en/latest/comparison.html)

## Citation

```bibtex
@article{pham2026amber,
  title={AMBER: A Columnar Architecture for High-Performance Agent-Based Modeling in Python},
  author={Pham, Anh-Duy},
  journal={arXiv preprint arXiv:2601.16292},
  year={2026}
}
```

To cite the software, use
[`CITATION.cff`](https://github.com/a11to1n3/AMBER/blob/main/CITATION.cff).
Contributions are welcome; see the
[contributing guide](https://ambr.readthedocs.io/en/latest/contributing.html).
AMBER is released under the
[BSD 3-Clause License](https://github.com/a11to1n3/AMBER/blob/main/LICENSE).
