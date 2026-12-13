"""Spatial SEIR epidemic at scale and seeded intervention parameter sweep.

Every agent moves in continuous 2D space on a torus and interacts with all
currently infected agents inside the same spatial cell. Cell binning via
``numpy.bincount`` keeps each step O(N), allowing 100,000+ agents and multi-seed
parameter sweeps to run on CPU without spatial bottlenecks.
"""

from __future__ import annotations

import time
from typing import Iterable, Tuple

import numpy as np
import polars as pl

import ambr as am

SUSCEPTIBLE = 0
EXPOSED = 1
INFECTED = 2
RECOVERED = 3


class SpatialSEIR(am.Model):
    """Cell-binned spatial SEIR epidemic with vaccination."""

    params = {
        "n": (int, 20_000),
        "world": (float, 100.0),
        "cells": (int, 50),
        "vax_rate": (float, 0.2),
        "initial_infected": (int, 50),
        "beta": (float, 0.35),
        "sigma": (float, 0.2),
        "gamma": (float, 0.1),
        "move_sigma": (float, 0.8),
        "steps": (int, 80),
        "seed": (int, 1),
        "show_progress": (bool, False),
    }

    def setup(self) -> None:
        n = int(self.p.n)
        world = float(self.p.world)
        vax_rate = float(self.p.vax_rate)
        n_vax = min(n, max(0, int(round(n * vax_rate))))
        n_inf = min(n - n_vax, max(0, int(self.p.initial_infected)))

        state = np.full(n, SUSCEPTIBLE, dtype=np.int64)
        state[:n_vax] = RECOVERED
        state[n_vax : n_vax + n_inf] = INFECTED
        self.rng.shuffle(state)

        x = self.rng.uniform(0.0, world, size=n)
        y = self.rng.uniform(0.0, world, size=n)
        self.add_agents(n, x=x, y=y, state=state)
        self._initial_susceptible = n - n_vax - n_inf

    def step(self) -> None:
        x = self.agents.numpy("x")
        y = self.agents.numpy("y")
        state = self.agents.numpy("state")
        n = len(state)
        world = float(self.p.world)
        cells = int(self.p.cells)
        move_sigma = float(self.p.move_sigma)

        x_next = (x + self.rng.normal(0.0, move_sigma, size=n)) % world
        y_next = (y + self.rng.normal(0.0, move_sigma, size=n)) % world

        cx = np.clip((x_next * (cells / world)).astype(np.int64), 0, cells - 1)
        cy = np.clip((y_next * (cells / world)).astype(np.int64), 0, cells - 1)
        cell_idx = cx * cells + cy

        infected_mask = state == INFECTED
        infected_per_cell = np.bincount(
            cell_idx[infected_mask], minlength=cells * cells
        )
        local_infected = infected_per_cell[cell_idx]

        draws = self.rng.random(n)
        susceptible_mask = state == SUSCEPTIBLE
        exposed_mask = state == EXPOSED

        infect_prob = 1.0 - np.power(1.0 - float(self.p.beta), local_infected)
        new_exposed = susceptible_mask & (draws < infect_prob)
        new_infected = exposed_mask & (draws < float(self.p.sigma))
        new_recovered = infected_mask & (draws < float(self.p.gamma))

        next_state = state.copy()
        next_state[new_exposed] = EXPOSED
        next_state[new_infected] = INFECTED
        next_state[new_recovered] = RECOVERED

        self.agents.set(x=x_next, y=y_next, state=next_state)

        s_count = int((next_state == SUSCEPTIBLE).sum())
        e_count = int((next_state == EXPOSED).sum())
        i_count = int((next_state == INFECTED).sum())
        r_count = n - s_count - e_count - i_count
        init_s = self._initial_susceptible
        attack_rate = (init_s - s_count) / init_s if init_s > 0 else 0.0

        self.record_model("susceptible", s_count)
        self.record_model("exposed", e_count)
        self.record_model("infected", i_count)
        self.record_model("recovered", r_count)
        self.record_model("attack_rate", float(attack_rate))


def run_sweep(
    n: int = 10_000,
    steps: int = 60,
    vax_rates: Iterable[float] = (0.0, 0.2, 0.4, 0.6),
    betas: Iterable[float] = (0.15, 0.30, 0.45),
    iterations: int = 5,
    seed: int = 1,
) -> Tuple[dict, pl.DataFrame]:
    """Run a seeded vaccination x transmission sweep using :class:`~ambr.Experiment`."""
    combos = [
        {"vax_rate": float(v), "beta": float(b)}
        for b in betas
        for v in vax_rates
    ]
    sample = am.Sample(
        {
            "vax_rate": [c["vax_rate"] for c in combos],
            "beta": [c["beta"] for c in combos],
            "n": n,
            "steps": steps,
            "seed": seed,
            "show_progress": False,
        },
        n=len(combos),
    )
    experiment = am.Experiment(
        model_type=SpatialSEIR, sample=sample, iterations=iterations
    )
    experiment_results = experiment.run()
    model_df = experiment_results["model"]
    group_cols = (
        ["vax_rate", "beta", "iteration"]
        if "iteration" in model_df.columns
        else ["vax_rate", "beta"]
    )
    per_run = model_df.group_by(group_cols).agg(
        pl.col("infected").max().alias("peak_infected"),
        pl.col("attack_rate").sort_by("t").last().alias("final_attack_rate"),
    )
    summary = (
        per_run.group_by(["vax_rate", "beta"])
        .agg(
            pl.col("peak_infected").mean().alias("mean_peak_infected"),
            pl.col("peak_infected").std().fill_null(0.0).alias("std_peak_infected"),
            pl.col("final_attack_rate").mean().alias("mean_attack_rate"),
            pl.col("final_attack_rate").std().fill_null(0.0).alias("std_attack_rate"),
        )
        .sort(["beta", "vax_rate"])
    )
    return experiment_results, summary


if __name__ == "__main__":
    t0 = time.perf_counter()
    results = SpatialSEIR({"n": 100_000, "steps": 80, "seed": 1}).run()
    elapsed_100k = time.perf_counter() - t0
    peak_i = int(results["model"]["infected"].max())
    final_ar = float(results["model"]["attack_rate"][-1])
    print(
        f"100,000 agents x 80 steps: {elapsed_100k:.3f} s "
        f"(peak infected={peak_i:,}, attack rate={final_ar:.1%})"
    )

    t1 = time.perf_counter()
    _exp_res, summary = run_sweep()
    elapsed_sweep = time.perf_counter() - t1
    print(f"60-run sweep (10,000 agents x 60 steps): {elapsed_sweep:.3f} s")
    print(summary)
