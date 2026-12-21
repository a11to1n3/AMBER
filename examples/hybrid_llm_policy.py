#!/usr/bin/env python3
"""Hybrid LLM + AMBER ABM example: one strategic policymaker steering 100k households.

Demonstrates the vendor-agnostic pattern for combining LLMs with large-scale
agent-based simulations without paying O(N) token cost:
- 100,000 households evolve in vectorized Polars/NumPy columns every day.
- Every ``policy_interval`` days, the model compresses the population into a
  compact JSON summary and calls ``policy_fn(state)`` to choose ``lockdown``
  (0..1) and ``stimulus`` (0..50).
- ``make_llm_policy(call_llm)`` wraps ANY LLM client (OpenAI, Anthropic,
  Gemini, Ollama, vLLM) returning JSON text, clamps outputs to safe bounds,
  and falls back deterministically to ``rule_policy`` on invalid output or error.

Zero LLM SDK dependencies are required. Run locally with::

    python examples/hybrid_llm_policy.py --n 100000 --steps 56
"""

from __future__ import annotations

import argparse
import json
import re
from typing import Any, Callable, Dict, Optional

import numpy as np

import ambr as am

PolicyFn = Callable[[Dict[str, Any]], Dict[str, Any]]
LLMCallable = Callable[[str], str]


def rule_policy(state: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic fallback policymaker used without an API key."""
    inf = float(state["infected_pct"])
    unemp = float(state["unemployment_pct"])
    if inf >= 8.0:
        lockdown = 0.65
        rationale = "high infection rate; tighten distancing"
    elif inf >= 3.0:
        lockdown = 0.35
        rationale = "elevated cases; moderate distancing"
    else:
        lockdown = 0.05
        rationale = "low prevalence; keep economy open"
    stimulus = 30.0 if unemp >= 15.0 else (15.0 if unemp >= 8.0 else 0.0)
    return {"lockdown": lockdown, "stimulus": stimulus, "rationale": rationale}


def _extract_json_object(raw: str) -> Dict[str, Any]:
    """Parse JSON from raw text or a markdown-fenced ```json block."""
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    else:
        brace = re.search(r"\{.*\}", text, re.S)
        if brace:
            text = brace.group(0)
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("LLM response JSON must be an object")
    return parsed


def make_llm_policy(
    call_llm: LLMCallable,
    *,
    fallback: PolicyFn = rule_policy,
) -> PolicyFn:
    """Adapt any ``call_llm(prompt: str) -> str`` function into a safe ``policy_fn``."""

    def policy(state: Dict[str, Any]) -> Dict[str, Any]:
        prompt = (
            "You are a public-health and economic policymaker steering a city simulation.\n"
            f"Current weekly macro summary (JSON): {json.dumps(state)}\n"
            "Return ONLY a JSON object with keys: "
            '"lockdown" (float in [0.0, 1.0]), '
            '"stimulus" (float in [0.0, 50.0]), and '
            '"rationale" (short string).'
        )
        try:
            raw = call_llm(prompt)
            obj = _extract_json_object(raw)
            lockdown = float(np.clip(float(obj["lockdown"]), 0.0, 1.0))
            stimulus = float(np.clip(float(obj["stimulus"]), 0.0, 50.0))
            rationale = str(obj.get("rationale", "llm decision"))[:160]
            return {
                "lockdown": lockdown,
                "stimulus": stimulus,
                "rationale": rationale,
            }
        except Exception:
            decision = dict(fallback(state))
            decision["rationale"] = f"fallback ({decision.get('rationale', 'rule')})"
            return decision

    return policy


class HybridPolicyModel(am.Model):
    """Vectorized household epidemic-economy model steered by a periodic policy callback."""

    def setup(self):
        n = int(self.p.get("n", 100_000))
        status = np.zeros(n, dtype=np.int64)  # 0=S, 1=I, 2=R
        initial_inf = min(max(int(n * 0.005), 1), n)
        status[self.rng.choice(n, size=initial_inf, replace=False)] = 1

        self.add_agents(
            n,
            district=self.rng.integers(0, 8, size=n),
            status=status,
            savings=self.rng.uniform(40.0, 180.0, size=n),
            employed=np.ones(n, dtype=np.int64),
        )
        self.lockdown = 0.0
        self.stimulus = 0.0
        self.policy_log: list[Dict[str, Any]] = []

    def _macro_summary(self) -> Dict[str, Any]:
        status = self.agents.status.to_numpy()
        employed = self.agents.employed.to_numpy()
        savings = self.agents.savings.to_numpy()
        return {
            "day": int(self.t),
            "infected_pct": round(100.0 * float((status == 1).mean()), 2),
            "recovered_pct": round(100.0 * float((status == 2).mean()), 2),
            "unemployment_pct": round(100.0 * float((employed == 0).mean()), 2),
            "mean_savings": round(float(savings.mean()), 2),
            "current_lockdown": round(float(self.lockdown), 2),
        }

    def step_vectorized(self):
        interval = max(int(self.p.get("policy_interval", 7)), 1)
        policy_fn: PolicyFn = self.p.get("policy_fn", rule_policy)

        if self.t % interval == 0:
            summary = self._macro_summary()
            decision = policy_fn(summary)
            self.lockdown = float(np.clip(float(decision["lockdown"]), 0.0, 1.0))
            self.stimulus = float(np.clip(float(decision["stimulus"]), 0.0, 50.0))
            self.policy_log.append(
                {
                    **summary,
                    "new_lockdown": round(self.lockdown, 2),
                    "new_stimulus": round(self.stimulus, 2),
                    "rationale": str(decision.get("rationale", "")),
                }
            )

        status = self.agents.status.to_numpy()
        district = self.agents.district.to_numpy()
        employed = self.agents.employed.to_numpy()
        savings = self.agents.savings.to_numpy()
        n = len(status)
        n_districts = 8

        # Transmission slows sharply under lockdown.
        beta_eff = float(self.p.get("beta", 0.34)) * (1.0 - 0.72 * self.lockdown)
        gamma = float(self.p.get("gamma", 0.10))
        inf_mask = status == 1
        inf_counts = np.bincount(district, weights=inf_mask.astype(np.float64), minlength=n_districts)
        tot_counts = np.maximum(np.bincount(district, minlength=n_districts).astype(np.float64), 1.0)
        local_prev = inf_counts / tot_counts
        global_prev = float(inf_mask.sum()) / max(n, 1)

        foi = beta_eff * (0.75 * local_prev[district] + 0.25 * global_prev)
        new_inf = (status == 0) & (self.rng.random(n) < -np.expm1(-foi))
        recovered = inf_mask & (self.rng.random(n) < gamma)

        next_status = status.copy()
        next_status[new_inf] = 1
        next_status[recovered] = 2

        # Employment and household savings respond to lockdown and stimulus.
        layoff_p = 0.015 + 0.06 * self.lockdown
        hire_p = 0.08 * (1.0 - 0.65 * self.lockdown)
        loses_job = (employed == 1) & (self.rng.random(n) < layoff_p)
        gains_job = (employed == 0) & (self.rng.random(n) < hire_p)
        next_emp = employed.copy()
        next_emp[loses_job] = 0
        next_emp[gains_job] = 1

        income = np.where(next_emp == 1, 14.0, 2.0) + self.stimulus / max(interval, 1)
        next_savings = np.maximum(0.0, savings + income - 10.0)

        self.agents.set(status=next_status, employed=next_emp, savings=next_savings)

    def update(self):
        status = self.agents.status.to_numpy()
        employed = self.agents.employed.to_numpy()
        savings = self.agents.savings.to_numpy()
        self.record_model("lockdown", float(self.lockdown))
        self.record_model("stimulus", float(self.stimulus))
        self.record_model("infected_pct", 100.0 * float((status == 1).mean()))
        self.record_model("unemployment_pct", 100.0 * float((employed == 0).mean()))
        self.record_model("mean_savings", float(savings.mean()))


def run_demo(
    n: int = 100_000,
    steps: int = 56,
    seed: int = 42,
    policy_fn: Optional[PolicyFn] = None,
) -> tuple[Any, list[Dict[str, Any]]]:
    model = HybridPolicyModel(
        {
            "n": n,
            "steps": steps,
            "seed": seed,
            "policy_interval": 7,
            "policy_fn": policy_fn or rule_policy,
            "show_progress": False,
        }
    ).cpu(mode="vectorized")
    results = model.run()
    return results, model.policy_log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=100_000, help="Number of households")
    parser.add_argument("--steps", type=int, default=56, help="Simulated days")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    results, log = run_demo(n=args.n, steps=args.steps, seed=args.seed)
    print(f"Simulated {args.n:,} households for {args.steps} days ({len(log)} policy updates)")
    for row in log:
        print(
            f"  day {row['day']:2d}: inf={row['infected_pct']:5.2f}% "
            f"unemp={row['unemployment_pct']:5.2f}% savings={row['mean_savings']:6.2f} "
            f"-> lockdown={row['new_lockdown']:.2f}, stimulus={row['new_stimulus']:.1f} "
            f"({row['rationale']})"
        )
    print("Final peak infected (%):", round(float(results.model["infected_pct"].max()), 2))


if __name__ == "__main__":
    main()
