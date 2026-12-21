Hybrid LLM + AMBER simulations
================================

Pure-LLM agent frameworks stall past a few hundred agents because every agent
step triggers an LLM call. A hybrid architecture keeps **100,000–1,000,000
background agents** in AMBER's Polars or CuPy columns and invokes **1–10
strategic LLM decision-makers** (policymakers, central banks, firms) only once
every *K* steps over a compact macro summary.

AMBER deliberately has **no LLM SDK dependencies**. Instead, pass any
callback ``policy_fn(state: dict) -> dict`` that accepts a JSON-serializable
summary and returns bounded actions.

Runnable example (zero API keys)
--------------------------------

The snippet below runs the pattern with a deterministic mock LLM callback
returning fenced JSON, verifies clamping and fallback parsing, and requires
only ``ambr`` and ``numpy``:

.. code-block:: python

   import json
   import numpy as np
   import ambr as am

   def call_mock_llm(prompt: str) -> str:
       if '"infected_pct": 0.' in prompt:
           return '```json\n{"lockdown": 0.1, "stimulus": 0.0, "rationale": "low cases"}\n```'
       return '```json\n{"lockdown": 0.6, "stimulus": 25.0, "rationale": "contain surge"}\n```'

   class PolicySIR(am.Model):
       def setup(self):
           n = int(self.p["n"])
           status = np.zeros(n, dtype=np.int64)
           status[: max(1, n // 100)] = 1
           self.add_agents(n, status=status)
           self.lockdown = 0.0

       def step_vectorized(self):
           status = self.agents.status.to_numpy()
           if self.t % 7 == 0:
               summary = {"day": int(self.t), "infected_pct": round(100.0 * float((status == 1).mean()), 2)}
               raw = call_mock_llm(json.dumps(summary))
               payload = json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip())
               self.lockdown = float(np.clip(payload["lockdown"], 0.0, 1.0))

           beta_eff = 0.35 * (1.0 - 0.7 * self.lockdown)
           prev = float((status == 1).mean())
           new_inf = (status == 0) & (self.rng.random(len(status)) < beta_eff * prev)
           rec = (status == 1) & (self.rng.random(len(status)) < 0.10)
           nxt = status.copy()
           nxt[new_inf] = 1
           nxt[rec] = 2
           self.agents.status = nxt

       def update(self):
           status = self.agents.status.to_numpy()
           self.record_model("lockdown", self.lockdown)
           self.record_model("infected_pct", 100.0 * float((status == 1).mean()))

   results = PolicySIR({"n": 5_000, "steps": 21, "seed": 42, "show_progress": False}).run()
   peak_pct = round(float(results.model["infected_pct"].max()), 2)
   print({"peak_pct": peak_pct})

Plugging in OpenAI, Anthropic, Gemini, or Ollama
------------------------------------------------

Wrap any client returning text in :func:`examples.hybrid_llm_policy.make_llm_policy`
to get JSON extraction, range clamping, and automatic fallback if an API call
fails or returns malformed JSON:

.. code-block:: python

   from openai import OpenAI
   from examples.hybrid_llm_policy import make_llm_policy, run_demo

   client = OpenAI()

   def call_llm(prompt: str) -> str:
       resp = client.responses.create(model="gpt-4.1-mini", input=prompt)
       return resp.output_text

   results, log = run_demo(n=100_000, steps=56, policy_fn=make_llm_policy(call_llm))

Full script
-----------

See `examples/hybrid_llm_policy.py <https://github.com/a11to1n3/AMBER/blob/main/examples/hybrid_llm_policy.py>`_:

.. code-block:: bash

   python examples/hybrid_llm_policy.py --n 100000 --steps 56
