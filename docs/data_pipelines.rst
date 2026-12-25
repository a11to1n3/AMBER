Data-native pipelines (Polars, Parquet, DuckDB, GeoPandas)
============================================================

Because AMBER stores the entire population in a single Polars DataFrame,
:meth:`~ambr.Model.add_agents_from_table` loads real datasets straight into a
simulation without row-by-row Python loops or extra required dependencies.

Supported sources:

* **Polars** ``DataFrame`` or ``LazyFrame`` (projection pushdown on ``columns``)
* **Files**: ``.parquet`` / ``.pq``, ``.csv``, ``.ipc`` / ``.feather``, ``.ndjson`` / ``.jsonl``
* **Arrow PyCapsule** sources (``__arrow_c_stream__`` / ``__arrow_c_array__``),
  including DuckDB relations and PyArrow tables
* **pandas** ``DataFrame`` (falls back cleanly when ``pyarrow`` is not installed)
* **GeoPandas** ``GeoDataFrame`` (``geometry="centroid" | "drop" | "wkb"``)
* **Column mappings** (``dict[str, sequence]``)

AMBER always assigns contiguous internal integer agent IDs and stamps ``self.t``
into ``step``. Any incoming ``"step"`` column is dropped, and any incoming
``"id"`` column is renamed to ``source_id_column`` (default ``"source_id"``, or
dropped when ``None``).

Loading from Polars and Parquet
-------------------------------

Pass a file path, ``DataFrame``, or ``LazyFrame`` directly inside ``setup()``.
Extra keyword arguments merge onto the loaded columns (scalars broadcast;
sequences must match table height) and override same-named source columns:

.. code-block:: python

   import tempfile
   from pathlib import Path
   import polars as pl
   import ambr as am

   with tempfile.TemporaryDirectory() as tmp:
       parquet_path = Path(tmp) / "households.parquet"
       pl.DataFrame({
           "id": ["HH-001", "HH-002", "HH-003"],
           "district": [0, 0, 1],
           "wealth": [10.0, 20.0, 15.0],
       }).write_parquet(parquet_path)

       class HouseholdModel(am.Model):
           def setup(self):
               self.add_agents_from_table(parquet_path, active=True)

           def step_vectorized(self):
               self.agents.wealth = self.agents.wealth * 1.05

       results = HouseholdModel({"steps": 2, "seed": 1, "show_progress": False}).run()
       print(results.agents.select(["id", "source_id", "district", "wealth"]).to_dicts())

For large Parquet files, pass ``columns=[...]`` so Polars pushes projection down
before materializing rows in memory.

Zero-copy DuckDB queries via Arrow PyCapsule
--------------------------------------------

Any object exposing ``__arrow_c_stream__`` or ``__arrow_c_array__`` (such as a
DuckDB relation or PyArrow ``Table``) is ingested through Polars' Arrow bridge:

.. code-block:: python

   import duckdb
   import ambr as am

   rel = duckdb.sql("""
       SELECT
           'P-' || i AS id,
           (i % 5) AS region,
           (18 + (i % 60))::DOUBLE AS age
       FROM range(1000) t(i)
   """)

   class QueryModel(am.Model):
       def setup(self):
           self.add_agents_from_table(rel, status=0)

   results = QueryModel({"steps": 1, "seed": 0, "show_progress": False}).run()
   print(results.agents.height)

pandas and GeoPandas
--------------------

``GeoDataFrame`` objects are duck-typed (no ``geopandas`` dependency in
``ambr``). By default, ``geometry="centroid"`` extracts Point coordinates or
Polygon centroids into ``x_column`` (``"x"``) and ``y_column`` (``"y"``). Use
``geometry="wkb"`` to store binary WKB or ``geometry="drop"`` to omit the
geometry column:

.. code-block:: python

   import geopandas as gpd
   from shapely.geometry import Point
   import ambr as am

   gdf = gpd.GeoDataFrame(
       {"id": ["A", "B"], "population": [120, 85]},
       geometry=[Point(10.0, 52.0), Point(10.5, 52.3)],
   )

   class SpatialModel(am.Model):
       def setup(self):
           self.add_agents_from_table(gdf, geometry="centroid", x_column="lon", y_column="lat")

   results = SpatialModel({"steps": 1, "seed": 0, "show_progress": False}).run()
   print(results.agents.select(["source_id", "lon", "lat", "population"]).to_dicts())

Joining results back and round-tripping ``results.agents``
----------------------------------------------------------

Because ``source_id`` preserves the original key, simulated outcomes join back
onto external tables directly in Polars, and ``results.agents`` can be passed
back into a follow-up simulation cleanly:

.. code-block:: python

   import polars as pl
   import ambr as am

   source = pl.DataFrame({"id": ["A", "B"], "score": [1.0, 2.0]})

   class FirstStage(am.Model):
       def setup(self):
           self.add_agents_from_table(source)

       def step_vectorized(self):
           self.agents.score = self.agents.score + 1.0

   stage1 = FirstStage({"steps": 2, "seed": 0, "show_progress": False}).run()
   joined = source.join(
       stage1.agents.select(["source_id", "score"]),
       left_on="id",
       right_on="source_id",
       suffix="_after",
   )

   class SecondStage(am.Model):
       def setup(self):
           self.add_agents_from_table(stage1.agents, source_id_column="stage1_id")

       def step_vectorized(self):
           self.agents.score = self.agents.score * 2.0

   stage2 = SecondStage({"steps": 1, "seed": 0, "show_progress": False}).run()
   print({"joined": joined.to_dicts(), "stage2_height": stage2.agents.height})

Runnable examples
-----------------

* `examples/parquet_census_epidemic.py <https://github.com/a11to1n3/AMBER/blob/main/examples/parquet_census_epidemic.py>`_ —
  complete synthetic household census pipeline reading and writing Parquet:

  .. code-block:: bash

     python examples/parquet_census_epidemic.py --n 20000 --steps 40

* `examples/city_geospatial_pipeline.py <https://github.com/a11to1n3/AMBER/blob/main/examples/city_geospatial_pipeline.py>`_ —
  offline city-scale workflow connecting GeoPandas / DuckDB ingestion (with
  automatic Polars fallback), ``add_agents_from_table(...)``, a vectorized
  spatial mobility and contagion step, ``source_id`` outcome join-back, and
  standalone Three.js replay export via ``am.animate(...).save(...)``:

  .. code-block:: bash

     pip install duckdb geopandas shapely  # optional; falls back to Polars
     python examples/city_geospatial_pipeline.py --n 2000 --steps 30 --out /tmp/city_abm.html
     python examples/city_geospatial_pipeline.py --n 100000 --steps 30 --no-animate
