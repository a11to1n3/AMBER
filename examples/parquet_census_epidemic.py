#!/usr/bin/env python3
"""Load a Parquet synthetic household census straight into AMBER and simulate an outbreak.

Demonstrates the zero-loop data-native workflow:
1. Read a Parquet table of households directly with ``self.add_agents_from_table(...)``
   (preserving the original string ``id`` under ``source_id``).
2. Run a vectorized within-district + city-wide epidemic step on Polars columns.
3. Join simulated outcomes back onto the original census metadata via ``source_id``,
   summarize per-district attack rates in Polars, and write the enriched Parquet output.

Usage::

    python examples/parquet_census_epidemic.py --n 20000 --steps 40
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

import ambr as am


def build_synthetic_census(path: Path, n: int, seed: int = 7) -> pl.DataFrame:
    """Create a synthetic household census Parquet file with string IDs and districts."""
    rng = np.random.default_rng(seed)
    n_districts = 8
    districts = rng.integers(0, n_districts, size=n)
    centers = np.column_stack(
        [
            np.cos(np.linspace(0, 2 * np.pi, n_districts, endpoint=False)) * 5.0,
            np.sin(np.linspace(0, 2 * np.pi, n_districts, endpoint=False)) * 5.0,
        ]
    )
    coords = centers[districts] + rng.normal(0.0, 1.1, size=(n, 2))
    df = pl.DataFrame(
        {
            "id": [f"HH-{i:06d}" for i in range(n)],
            "district": districts.astype(np.int64),
            "x": coords[:, 0].astype(np.float64),
            "y": coords[:, 1].astype(np.float64),
            "household_size": rng.integers(1, 6, size=n).astype(np.int64),
            "age_group": rng.choice(
                ["young", "working", "senior"], size=n, p=[0.25, 0.55, 0.20]
            ),
        }
    )
    df.write_parquet(path)
    return df


class CensusEpidemicModel(am.Model):
    """Vectorized SIR model initialized directly from a Parquet household census."""

    def setup(self):
        self.add_agents_from_table(
            self.p["census_path"],
            status=0,
            infected_day=-1,
        )
        # Seed initial cases in district 0.
        first_district = self.agents.where(self.agents.district == 0).ids.to_numpy()
        n_seed = min(int(self.p.get("initial_infected", 25)), len(first_district))
        seeds = self.rng.choice(first_district, size=n_seed, replace=False)
        self.agents.at[seeds].set(status=1, infected_day=0)

    def step_vectorized(self):
        status = self.agents.status.to_numpy()
        district = self.agents.district.to_numpy()
        hh_size = self.agents.household_size.to_numpy()
        n_districts = int(district.max()) + 1

        infectious = (status == 1).astype(np.float64)
        total_by_d = np.bincount(district, minlength=n_districts).astype(np.float64)
        inf_by_d = np.bincount(district, weights=infectious, minlength=n_districts)
        local_prev = inf_by_d / np.maximum(total_by_d, 1.0)
        global_prev = float(infectious.sum()) / max(len(status), 1)

        beta = float(self.p.get("beta", 0.34))
        gamma = float(self.p.get("gamma", 0.12))
        local_share = float(self.p.get("local_share", 0.80))

        # Larger households experience slightly higher contact intensity.
        contact_weight = 0.7 + 0.15 * hh_size
        foi = beta * contact_weight * (
            local_share * local_prev[district] + (1.0 - local_share) * global_prev
        )
        susceptible = status == 0
        new_inf = susceptible & (self.rng.random(len(status)) < -np.expm1(-foi))
        recovered = (status == 1) & (self.rng.random(len(status)) < gamma)

        if np.any(new_inf):
            new_ids = self.agents.ids.to_numpy()[new_inf]
            self.agents.at[new_ids].set(status=1, infected_day=int(self.t))
        if np.any(recovered):
            rec_ids = self.agents.ids.to_numpy()[recovered]
            self.agents.at[rec_ids].set(status=2)

    def update(self):
        status = self.agents.status.to_numpy()
        self.record_model("susceptible", int((status == 0).sum()))
        self.record_model("infectious", int((status == 1).sum()))
        self.record_model("recovered", int((status == 2).sum()))


def run_demo(n: int = 20_000, steps: int = 40, seed: int = 42) -> pl.DataFrame:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        census_path = tmp_dir / "census.parquet"
        out_path = tmp_dir / "outcomes.parquet"
        census_df = build_synthetic_census(census_path, n=n, seed=seed)

        model = CensusEpidemicModel(
            {
                "census_path": census_path,
                "steps": steps,
                "seed": seed,
                "show_progress": False,
            }
        ).cpu(mode="vectorized")
        results = model.run()

        outcomes = results.agents.select(["source_id", "status", "infected_day"])
        enriched = census_df.join(outcomes, left_on="id", right_on="source_id", how="left")
        enriched.write_parquet(out_path)

        summary = (
            enriched.group_by("district")
            .agg(
                pl.len().alias("households"),
                (pl.col("status") > 0).mean().mul(100).round(1).alias("attack_rate_pct"),
                pl.col("infected_day").filter(pl.col("infected_day") >= 0).median().alias("median_day"),
            )
            .sort("district")
        )
        print(f"Loaded {n:,} households from Parquet -> wrote {out_path.name} ({out_path.stat().st_size:,} bytes)")
        print(summary)
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=20_000, help="Number of synthetic households")
    parser.add_argument("--steps", type=int, default=40, help="Simulation steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    run_demo(n=args.n, steps=args.steps, seed=args.seed)


if __name__ == "__main__":
    main()
