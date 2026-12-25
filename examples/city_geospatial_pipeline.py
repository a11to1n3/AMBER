#!/usr/bin/env python3
"""End-to-end geospatial city-scale ABM pipeline with DuckDB/GeoPandas and ``am.animate()``.

Demonstrates AMBER's zero-loop data-native workflow completely offline:
1. Build compact synthetic urban districts (with WKT polygons, coordinates, baseline
   risk, and median income) and individual residents (including string ``id`` and
   an incoming ``step`` column to illustrate column-normalization rules).
2. Enrich and load the table via optional **GeoPandas** (``GeoDataFrame`` with
   ``geometry="centroid"``) or **DuckDB** (Arrow PyCapsule relation), falling back
   automatically to **Polars** when optional packages are not installed.
3. Run a vectorized ``O(N)`` spatial mobility and cell-binned contagion step in
   ``step_vectorized()`` and export a standalone offline Three.js HTML replay with
   ``am.animate(model, steps=...).save(out_path)``.
4. Join simulated outcomes back onto the original resident table via ``source_id``
   and print a per-district attack-rate summary.

Optional geospatial/SQL extras::

    pip install duckdb geopandas shapely

Usage::

    python examples/city_geospatial_pipeline.py
    python examples/city_geospatial_pipeline.py --n 5000 --steps 30 --out /tmp/city_abm.html
    python examples/city_geospatial_pipeline.py --n 100000 --steps 30 --no-animate
"""

from __future__ import annotations

import argparse
import importlib.util
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

import ambr as am

WORLD_HALF = 12.0
GRID_CELLS = 24
DISTRICT_NAMES = (
    "Downtown Core",
    "Harbor District",
    "University Quarter",
    "East Industrial",
    "South Gardens",
    "West Hills",
)


def _square_wkt(cx: float, cy: float, half: float = 2.5) -> str:
    return (
        f"POLYGON (({cx - half:.2f} {cy - half:.2f}, {cx + half:.2f} {cy - half:.2f}, "
        f"{cx + half:.2f} {cy + half:.2f}, {cx - half:.2f} {cy + half:.2f}, "
        f"{cx - half:.2f} {cy - half:.2f}))"
    )


def build_synthetic_city_tables(n: int, seed: int = 42) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Generate synthetic urban district metadata and ``n`` resident rows offline."""
    rng = np.random.default_rng(seed)
    n_districts = len(DISTRICT_NAMES)
    angles = np.linspace(0.0, 2.0 * np.pi, n_districts - 1, endpoint=False)
    centers_x = np.concatenate([[0.0], np.cos(angles) * 6.5])
    centers_y = np.concatenate([[0.0], np.sin(angles) * 6.5])
    baseline_risk = np.array([1.35, 1.05, 1.15, 1.10, 0.85, 0.90], dtype=np.float64)
    median_income = np.array([82_000.0, 68_000.0, 54_000.0, 59_000.0, 74_000.0, 96_000.0], dtype=np.float64)

    zones_df = pl.DataFrame(
        {
            "district_id": np.arange(n_districts, dtype=np.int64),
            "district_name": list(DISTRICT_NAMES),
            "center_x": centers_x,
            "center_y": centers_y,
            "baseline_risk": baseline_risk,
            "median_income": median_income,
            "polygon_wkt": [_square_wkt(cx, cy) for cx, cy in zip(centers_x, centers_y)],
        }
    )

    home_probs = np.array([0.22, 0.16, 0.18, 0.15, 0.15, 0.14])
    home_district = rng.choice(n_districts, size=n, p=home_probs).astype(np.int64)
    # Commuters heavily target Downtown Core (district 0).
    commute_probs = np.array([0.45, 0.11, 0.12, 0.12, 0.10, 0.10])
    commute_district = rng.choice(n_districts, size=n, p=commute_probs).astype(np.int64)

    home_x = np.clip(centers_x[home_district] + rng.normal(0.0, 1.45, size=n), -WORLD_HALF, WORLD_HALF)
    home_y = np.clip(centers_y[home_district] + rng.normal(0.0, 1.45, size=n), -WORLD_HALF, WORLD_HALF)
    commute_x = centers_x[commute_district]
    commute_y = centers_y[commute_district]
    income = np.clip(median_income[home_district] * rng.lognormal(0.0, 0.25, size=n), 20_000.0, 250_000.0)
    mobility_rate = rng.uniform(0.08, 0.28, size=n)

    residents_df = pl.DataFrame(
        {
            "id": [f"RES-{i:06d}" for i in range(n)],
            # Incoming "step" is intentionally included: add_agents_from_table drops it
            # and renames "id" -> "source_id" while assigning contiguous internal IDs.
            "step": np.full(n, 99, dtype=np.int64),
            "district_id": home_district,
            "commute_district": commute_district,
            "home_x": home_x,
            "home_y": home_y,
            "commute_x": commute_x,
            "commute_y": commute_y,
            "x": home_x,
            "y": home_y,
            "income": income,
            "mobility_rate": mobility_rate,
        }
    )
    return zones_df, residents_df


def _join_polars(zones_df: pl.DataFrame, residents_df: pl.DataFrame) -> pl.DataFrame:
    return residents_df.join(
        zones_df.select(["district_id", "district_name", "baseline_risk"]),
        on="district_id",
        how="left",
    )


class _ArrowStream:
    """Expose only ``__arrow_c_stream__`` so DuckDB scans Polars without ``pyarrow``."""

    def __init__(self, frame: pl.DataFrame) -> None:
        self._frame = frame

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
        return self._frame.__arrow_c_stream__(requested_schema=requested_schema)


def _relation_to_polars(rel: Any) -> pl.DataFrame:
    out = pl.from_arrow(rel)
    if isinstance(out, pl.Series):
        return out.struct.unnest()
    return out


def _join_duckdb(zones_df: pl.DataFrame, residents_df: pl.DataFrame) -> Any:
    try:
        import duckdb
    except ImportError as exc:
        raise ImportError(
            "DuckDB backend requested but duckdb is not installed. "
            "Install with: pip install duckdb"
        ) from exc

    # Referenced by DuckDB replacement scan in the SQL string below.
    zones_stream = _ArrowStream(zones_df)  # noqa: F841
    residents_stream = _ArrowStream(residents_df)  # noqa: F841
    return duckdb.sql(
        """
        SELECT
            r.*,
            z.district_name,
            z.baseline_risk
        FROM residents_stream AS r
        LEFT JOIN zones_stream AS z
            ON r.district_id = z.district_id
        """
    )


def _build_geodataframe(joined_df: pl.DataFrame) -> Any:
    try:
        import geopandas as gpd
    except ImportError as exc:
        raise ImportError(
            "GeoPandas backend requested but geopandas/shapely are not installed. "
            "Install with: pip install geopandas shapely"
        ) from exc

    geometry = gpd.points_from_xy(
        joined_df["x"].to_numpy(),
        joined_df["y"].to_numpy(),
    )
    attrs = joined_df.drop(["x", "y"]).to_dict(as_series=False)
    return gpd.GeoDataFrame(attrs, geometry=geometry)


def prepare_agent_source(
    zones_df: pl.DataFrame,
    residents_df: pl.DataFrame,
    *,
    backend: str = "auto",
) -> tuple[Any, str]:
    """Enrich residents with district metadata using the chosen ingestion backend."""
    valid = ("auto", "polars", "duckdb", "geopandas")
    if backend not in valid:
        raise ValueError(f"Unknown backend {backend!r}; expected one of {valid}")

    has_duckdb = importlib.util.find_spec("duckdb") is not None
    has_gpd = (
        importlib.util.find_spec("geopandas") is not None
        and importlib.util.find_spec("shapely") is not None
    )

    if backend == "polars":
        return _join_polars(zones_df, residents_df), "polars"
    if backend == "duckdb":
        return _join_duckdb(zones_df, residents_df), "duckdb"
    if backend == "geopandas":
        joined = _join_polars(zones_df, residents_df)
        return _build_geodataframe(joined), "geopandas"

    # backend == "auto"
    if has_gpd:
        joined = (
            _relation_to_polars(_join_duckdb(zones_df, residents_df))
            if has_duckdb
            else _join_polars(zones_df, residents_df)
        )
        return _build_geodataframe(joined), "geopandas"
    if has_duckdb:
        return _join_duckdb(zones_df, residents_df), "duckdb"

    print(
        "Tip: install optional backends for GeoPandas / DuckDB ingestion: "
        "pip install duckdb geopandas shapely"
    )
    return _join_polars(zones_df, residents_df), "polars"


class CityMobilityEpidemicModel(am.Model):
    """Vectorized urban commuting + cell-binned contagion model loaded from a table."""

    def setup(self) -> None:
        self.add_agents_from_table(
            self.p["agent_source"],
            geometry="centroid",
            x_column="x",
            y_column="y",
            status=0,
            exposure_day=-1,
        )
        downtown = self.agents.where(self.agents.district_id == 0).ids.to_numpy()
        n_total = len(self.agents)
        default_seeds = max(5, int(round(0.005 * n_total)))
        n_seed = min(int(self.p.get("initial_infected", default_seeds)), len(downtown))
        if n_seed > 0:
            seeds = self.rng.choice(downtown, size=n_seed, replace=False)
            self.agents.at[seeds].set(status=1, exposure_day=0)

    def step_vectorized(self) -> None:
        (
            x,
            y,
            home_x,
            home_y,
            commute_x,
            commute_y,
            mobility_rate,
            baseline_risk,
            status,
            exposure_day,
        ) = self.agents.numpy(
            "x",
            "y",
            "home_x",
            "home_y",
            "commute_x",
            "commute_y",
            "mobility_rate",
            "baseline_risk",
            "status",
            "exposure_day",
        )
        x = x.copy()
        y = y.copy()
        status = status.copy()
        exposure_day = exposure_day.copy()
        n = len(status)

        # Diurnal commuting pull: toward work district on steps 0..5, home on 6..11.
        step_idx = int(self.t)
        to_work = (step_idx % 12) < 6
        target_x = commute_x if to_work else home_x
        target_y = commute_y if to_work else home_y
        jitter_x = self.rng.normal(0.0, 0.20, size=n)
        jitter_y = self.rng.normal(0.0, 0.20, size=n)
        x = np.clip(x + mobility_rate * (target_x - x) + jitter_x, -WORLD_HALF, WORLD_HALF)
        y = np.clip(y + mobility_rate * (target_y - y) + jitter_y, -WORLD_HALF, WORLD_HALF)

        # O(N) 2D grid cell-binned contagion.
        scale = GRID_CELLS / (2.0 * WORLD_HALF)
        cx = np.clip(((x + WORLD_HALF) * scale).astype(np.int64), 0, GRID_CELLS - 1)
        cy = np.clip(((y + WORLD_HALF) * scale).astype(np.int64), 0, GRID_CELLS - 1)
        cell_id = cy * GRID_CELLS + cx
        n_cells = GRID_CELLS * GRID_CELLS

        infectious = (status == 1).astype(np.float64)
        total_by_cell = np.bincount(cell_id, minlength=n_cells).astype(np.float64)
        inf_by_cell = np.bincount(cell_id, weights=infectious, minlength=n_cells)
        local_prev = inf_by_cell / np.maximum(total_by_cell, 1.0)
        global_prev = float(infectious.sum()) / max(n, 1)

        beta = float(self.p.get("beta", 0.55))
        gamma = float(self.p.get("gamma", 0.12))
        local_share = float(self.p.get("local_share", 0.85))
        foi = beta * baseline_risk * (
            local_share * local_prev[cell_id] + (1.0 - local_share) * global_prev
        )
        new_inf = (status == 0) & (self.rng.random(n) < -np.expm1(-foi))
        recovered = (status == 1) & (self.rng.random(n) < gamma)

        status[new_inf] = 1
        exposure_day[new_inf] = step_idx
        status[recovered] = 2

        self.agents.set(x=x, y=y, status=status, exposure_day=exposure_day)

    def update(self) -> None:
        status = self.agents.numpy("status")
        x = self.agents.numpy("x")
        y = self.agents.numpy("y")
        home_x = self.agents.numpy("home_x")
        home_y = self.agents.numpy("home_y")
        disp = float(np.mean(np.hypot(x - home_x, y - home_y)))
        self.record_model("susceptible", int((status == 0).sum()))
        self.record_model("infectious", int((status == 1).sum()))
        self.record_model("recovered", int((status == 2).sum()))
        self.record_model("mean_displacement", disp)


def run_demo(
    n: int = 2_000,
    steps: int = 30,
    *,
    out_path: Path | str | None = None,
    every: int = 1,
    backend: str = "auto",
    animate: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the full city-scale geospatial pipeline and optional HTML replay export."""
    zones_df, residents_df = build_synthetic_city_tables(n=n, seed=seed)
    agent_source, used_backend = prepare_agent_source(zones_df, residents_df, backend=backend)

    model = CityMobilityEpidemicModel(
        {
            "agent_source": agent_source,
            "steps": steps,
            "seed": seed,
            "show_progress": False,
        }
    )

    saved_path: Path | None = None
    html_bytes = 0
    if animate:
        recording = am.animate(
            model,
            steps=steps,
            x="x",
            y="y",
            color="status",
            palette={0: "#0072B2", 1: "#D55E00", 2: "#009E73"},
            labels={0: "Susceptible", 1: "Infectious", 2: "Recovered"},
            bounds=[(-WORLD_HALF - 0.5, WORLD_HALF + 0.5), (-WORLD_HALF - 0.5, WORLD_HALF + 0.5)],
            every=every,
            chart=["susceptible", "infectious", "recovered"],
            title="City-Scale Spatial Mobility & Contagion ABM",
            mode="vectorized",
        )
        if out_path is not None:
            target = Path(out_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            recording.save(target)
            saved_path = target
            html_bytes = target.stat().st_size
        else:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_html = Path(tmp) / "city_abm.html"
                recording.save(tmp_html)
                html_bytes = tmp_html.stat().st_size
        final_agents = recording.results.agents
    else:
        results = model.cpu(mode="vectorized").run()
        final_agents = results.agents

    assert "source_id" in final_agents.columns
    assert "step" in final_agents.columns
    outcomes = final_agents.select(["source_id", "status", "exposure_day"])
    enriched = residents_df.drop("step").join(
        outcomes, left_on="id", right_on="source_id", how="left"
    )
    summary = (
        enriched.group_by("district_id")
        .agg(
            pl.len().alias("residents"),
            (pl.col("status") > 0).mean().mul(100.0).round(1).alias("attack_rate_pct"),
            pl.col("exposure_day")
            .filter(pl.col("exposure_day") >= 0)
            .median()
            .alias("median_exposure_day"),
        )
        .join(zones_df.select(["district_id", "district_name"]), on="district_id", how="left")
        .select(["district_id", "district_name", "residents", "attack_rate_pct", "median_exposure_day"])
        .sort("district_id")
    )

    msg = f"Simulated {n:,} residents over {steps} steps (backend={used_backend})"
    if animate:
        where = str(saved_path) if saved_path is not None else "temporary replay"
        msg += f" -> {where} ({html_bytes:,} bytes)"
    print(msg)
    print(summary)
    return {
        "summary": summary,
        "backend": used_backend,
        "html_path": saved_path,
        "html_bytes": html_bytes,
        "n_agents": n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=2_000, help="Number of synthetic residents.")
    parser.add_argument("--steps", type=int, default=30, help="Simulation steps.")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output HTML replay path (defaults to a temporary file outside the repo).",
    )
    parser.add_argument("--every", type=int, default=1, help="Record every k-th step for am.animate().")
    parser.add_argument(
        "--backend",
        choices=("auto", "polars", "duckdb", "geopandas"),
        default="auto",
        help="Ingestion backend (auto prefers GeoPandas -> DuckDB -> Polars).",
    )
    parser.add_argument(
        "--no-animate",
        action="store_true",
        help="Skip HTML replay export (useful for 100k+ agent scaling checks).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    out_path = args.out
    if out_path is None and not args.no_animate:
        out_path = Path(tempfile.mkdtemp(prefix="amber_city_")) / "city_abm.html"

    run_demo(
        n=args.n,
        steps=args.steps,
        out_path=out_path,
        every=args.every,
        backend=args.backend,
        animate=not args.no_animate,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
