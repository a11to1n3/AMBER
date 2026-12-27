---
name: ambr
description: Build, vectorize, accelerate on GPU, calibrate with sbi, visualize, or ingest tabular data into agent-based models using AMBER ABM (ambr). Use whenever writing or debugging ambr / AMBER simulations, speeding up Mesa 3 models with ambr.mesa.columns, loading Parquet/DuckDB/GeoPandas populations with add_agents_from_table, or calibrating ABMs with sbi_batch_calibrate.
---

# AMBER ABM (`ambr`)

AMBER ABM stores the entire population in one Polars DataFrame and runs the
same model as a Python loop, as vectorized columns on CPU, or on an NVIDIA GPU
via CuPy. Always fetch `https://ambr.readthedocs.io/en/latest/llms.txt` if you
need API details beyond this skill.

## Which Execution Lane to Pick

| Situation | Recommended API |
| --- | --- |
| Existing Mesa 3 model with one slow synchronous step | `with ambr.mesa.columns(self.agents, ...) as a:` (`pip install 'ambr[mesa]'`, Python 3.11+) |
| New model, 10k–1M agents on CPU (Mac / Linux / Windows) | `am.Model` with `step_vectorized()` (`agents.where`, `.at[ids].scatter_add`) |
| Single large run, 100k–10M agents on NVIDIA GPU | `model.gpu().run()` (`pip install 'ambr[gpu]'`) |
| Thousands of runs for Bayesian calibration | `am.batch_simulate` + `am.sbi_batch_calibrate` (`pip install 'ambr[sbi]'`) on `BatchedWellMixedSIR`, `BatchedNetworkSIR`, `BatchedSpatialSEIR`, `BatchedWealth`, `BatchedOpinion`, `BatchedSchelling`, or any `am.Model` subclass (`n_workers`, flat `(B, D)` or `(B, C, T)` summaries) |
| Real population from Parquet / DuckDB / GeoPandas | `self.add_agents_from_table(source, ...)` |
| 100k+ agents steered by 1–10 strategic LLM agents | Columnar background model + periodic `policy_fn(summary_dict)` callback |

## Critical Gotchas

1. **`agents.array(col)` is read-only on CPU.** Do not mutate it in place; write back with `self.agents.col = arr` or `self.agents.at[ids].set(...)`.
2. **Use `self.record_model("name", value)` inside `update()`** — not deprecated `self.record(...)`.
3. **GPU columns:** Create numeric columns in `setup()` so `model.gpu().run()` keeps them device-resident in CuPy. Store flags as `0`/`1` integers (not nullable Booleans), and call `am.to_host(...)` before passing device arrays to NumPy, Polars, or matplotlib.
4. **`ambr.mesa` IS Mesa 3.** Call `model.step()` and read `DataCollector` — do NOT call `model.run()` or `self.record_model()` on `ambr.mesa` models.
5. **Reserved columns in `add_agents_from_table`:** Incoming `"step"` is dropped and incoming `"id"` is renamed to `source_id_column` (default `"source_id"`).
6. **Verify parity:** Run `am.compare_modes(Model, params)` to compare loop/CPU/GPU outputs step by step, and `model.run(contract="check")` to detect activation-order races across both agent columns and environment state (`GridEnvironment`, `SpaceEnvironment`, `NetworkEnvironment`, `Network`).
7. **Dynamic populations & keyed draws:** Use `self.spawn_agents(n, **cols)` and `self.remove_agents(ids=...|mask=...)` (staged to step boundaries during `step()`/`step_vectorized()`, immediate in `setup()` or after `self.flush_population_changes()`); removals auto-clean registered environments and CSR `Network` edges. Use `view.draw(event, index=0)` for vectorized draws matching `agent.draw(event, index=index)` bit-for-bit.

## Canonical Patterns

### 1. Vectorized column step (CPU or GPU)

```python
import numpy as np
import ambr as am

class WealthModel(am.Model):
    def setup(self):
        self.add_agents(int(self.p["n"]), wealth=10)

    def step_vectorized(self):
        donors = self.agents.where(self.agents.wealth > 0)
        donors.wealth -= 1
        recipients = self.rng.choice(self.agents.ids.to_numpy(), size=len(donors))
        self.agents.at[recipients].scatter_add(wealth=1)

    def update(self):
        w = np.sort(self.agents.wealth.to_numpy())
        top = w[-(len(w) // 10):]
        self.record_model("richest_share", float(top.sum() / w.sum()))

results = WealthModel({"n": 1_000, "steps": 50, "seed": 42, "show_progress": False}).run()
assert int(results.agents["wealth"].sum()) == 10_000
```

### 2. Load agents from Polars / Parquet / DuckDB / GeoPandas

```python
import tempfile
from pathlib import Path
import polars as pl
import ambr as am

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "census.parquet"
    pl.DataFrame({"id": ["HH-1", "HH-2"], "district": [0, 1], "wealth": [10.0, 20.0]}).write_parquet(path)

    class CensusModel(am.Model):
        def setup(self):
            self.add_agents_from_table(path, status=0)

        def step_vectorized(self):
            self.agents.wealth = self.agents.wealth * 1.02

    res = CensusModel({"steps": 3, "seed": 0, "show_progress": False}).run()
    assert {"id", "source_id", "district", "wealth", "status"} <= set(res.agents.columns)
```

### 3. Speed up one synchronous Mesa 3 step in place

```python
import numpy as np
from ambr.mesa import columns
from mesa.examples.basic.conways_game_of_life.model import ConwaysGameOfLife

AROUND = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]

class ColumnLife(ConwaysGameOfLife):
    def step(self):
        with columns(self.agents, "state") as a:
            alive = a.numpy("state").reshape(self.grid.dimensions)
            near = sum(np.roll(alive, shift, axis=(0, 1)) for shift in AROUND)
            a.state = ((near == 3) | (alive & (near == 2))).astype(int).ravel()
```

### 4. Batched simulation for Simulation-Based Inference (`sbi`)

```python
import numpy as np
import ambr as am

def sir_summary(traj):
    i_frac = am.to_host(traj["I_frac"])
    steps = i_frac.shape[1]
    idx = np.linspace(0, steps - 1, 6, dtype=int)
    return np.column_stack(
        [i_frac.max(axis=1), i_frac.argmax(axis=1) / max(steps - 1, 1), i_frac[:, idx]]
    ).astype(np.float32)

theta = np.array([[0.25, 0.10], [0.35, 0.12]], dtype=np.float32)
x = am.batch_simulate(
    am.BatchedWellMixedSIR(), theta, ["beta", "gamma"], sir_summary,
    n_agents=1_000, steps=30, batch_size=64, fixed_params={"i0_frac": 0.02}, seed=0,
)
assert x.shape == (2, 8)
```

### 5. Dynamic populations and vectorized keyed draws

```python
import numpy as np
import ambr as am

class PopModel(am.Model):
    def setup(self):
        self.add_agents(20, energy=2)

    def step_vectorized(self):
        if len(self.agents) == 0:
            return
        u = self.agents.draw("die")
        self.remove_agents(mask=u < 0.2)
        if len(self.agents) > 0:
            self.spawn_agents(2, energy=2)

res = PopModel({"steps": 4, "seed": 7, "show_progress": False}).run()
assert res.agents.height >= 0
```

For full recipes (GPU lane, `compare_modes`, custom `GPUEnsembleRunner` + `sbi_batch_calibrate`, DuckDB/GeoPandas, Hybrid LLM policymakers, and `am.animate`), read `references/recipes.md`.
