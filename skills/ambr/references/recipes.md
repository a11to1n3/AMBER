# AMBER ABM Recipes

## 1. GPU-resident run, mode parity, and order check

```python
import ambr as am

class MyModel(am.Model):
    def setup(self):
        self.add_agents(1_000, wealth=10.0, active=1)

    def step_vectorized(self):
        w = self.agents.wealth.to_numpy()
        self.agents.wealth = w * 0.99

# Compare Python loop vs vectorized CPU (add "gpu" when CuPy/CUDA is installed)
report = am.compare_modes(MyModel, {"steps": 10, "seed": 42, "show_progress": False}, modes=["cpu/oop", "cpu/vectorized"])

# Detect activation-order races in OOP steps
checked = MyModel({"steps": 5, "seed": 42, "show_progress": False}).run(contract="check")
```

## 2. Custom `GPUEnsembleRunner` + `sbi_batch_calibrate`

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

model = am.BatchedWellMixedSIR()
observed = am.batch_simulate(
    model, [0.30, 0.10], ["beta", "gamma"], sir_summary,
    n_agents=10_000, steps=60, fixed_params={"i0_frac": 0.01}, seed=100,
)
# Requires `pip install 'ambr[sbi]'`. zuko_maf on CPU is fastest for small flows.
result = am.sbi_batch_calibrate(
    model, {"beta": (0.10, 0.55), "gamma": (0.04, 0.25)}, sir_summary, observed,
    n_agents=10_000, steps=60, num_simulations=2_000, rounds=1, batch_size=256,
    density_estimator="zuko_maf", sbi_device="cpu",
    fixed_params={"i0_frac": 0.01}, seed=42,
)
print(result.posterior_mean, result.credible_interval(0.05))
```

## 3. DuckDB Arrow PyCapsule & GeoPandas ingestion

```python
import duckdb
import geopandas as gpd
from shapely.geometry import Point
import ambr as am

rel = duckdb.sql("SELECT 'P-' || i AS id, (i % 4) AS region FROM range(1000) t(i)")
gdf = gpd.GeoDataFrame({"id": ["A", "B"]}, geometry=[Point(10.0, 52.0), Point(10.2, 52.1)])

class DuckModel(am.Model):
    def setup(self):
        self.add_agents_from_table(rel, status=0)

class GeoModel(am.Model):
    def setup(self):
        self.add_agents_from_table(gdf, geometry="centroid", x_column="lon", y_column="lat")
```

## 4. Hybrid LLM policymaker steering 100k columnar agents

Keep agents in Polars/CuPy columns and invoke any LLM SDK via a plain
`call_llm(prompt: str) -> str` callback every `policy_interval` steps.
See `examples/hybrid_llm_policy.py` for the full runnable script:

```python
from examples.hybrid_llm_policy import HybridPolicyModel, make_llm_policy

def my_llm_call(prompt: str) -> str:
    # Replace with OpenAI / Anthropic / Gemini / Ollama / vLLM client call.
    return '{"lockdown": 0.4, "stimulus": 15.0, "rationale": "moderate surge"}'

policy_fn = make_llm_policy(my_llm_call)
results = HybridPolicyModel(
    {"n": 100_000, "steps": 56, "policy_interval": 7, "policy_fn": policy_fn, "seed": 42, "show_progress": False}
).cpu(mode="vectorized").run()
```

## 5. Standalone Three.js browser viewer (AMBER or Mesa)

```python
import ambr as am
from mesa.examples.basic.schelling.model import Schelling, SchellingScenario

recording = am.animate(
    Schelling(SchellingScenario(width=18, height=18, homophily=0.5, rng=42)),
    steps=15, color="type", chart=["pct_happy"], title="Schelling in Mesa",
)
recording.save("schelling.html")
```

## 6. Dynamic populations & vectorized keyed draws

```python
import numpy as np
import ambr as am

class DynamicPopModel(am.Model):
    def setup(self):
        self.add_agents(50, energy=np.full(50, 3, dtype=np.int64))

    def step_vectorized(self):
        if len(self.agents) == 0:
            return
        dying = self.agents.draw("die") < 0.15
        self.agents.energy = self.agents.energy - 1
        self.remove_agents(mask=dying)
        self.spawn_agents(3, energy=np.full(3, 3, dtype=np.int64))

results = DynamicPopModel({"steps": 10, "seed": 42, "show_progress": False}).run()
```
