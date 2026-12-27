"""Tests for Model.add_agents_from_table and ambr._table_io."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

import ambr as am
from ambr._table_io import _is_arrow_source, coerce_agent_table

ROOT = Path(__file__).resolve().parents[1]


class _ArrowStreamWrapper:
    """Minimal object implementing only __arrow_c_stream__ (Arrow PyCapsule)."""

    def __init__(self, frame: pl.DataFrame) -> None:
        self._frame = frame

    def __arrow_c_stream__(self, requested_schema=None):
        return self._frame.__arrow_c_stream__(requested_schema=requested_schema)


class _FakeGeomColumn:
    """Duck-typed GeoSeries supporting Point and Polygon geometries."""

    def __init__(self, geoms, geom_type: str) -> None:
        self._geoms = geoms
        self.geom_type = [geom_type if g is not None else None for g in geoms]
        self.x = [None if g is None else g[0] for g in geoms]
        self.y = [None if g is None else g[1] for g in geoms]

    def __len__(self) -> int:
        return len(self._geoms)

    @property
    def centroid(self):
        return SimpleNamespace(
            x=[None if g is None else g[0] + 0.5 for g in self._geoms],
            y=[None if g is None else g[1] - 0.5 for g in self._geoms],
        )

    def to_wkb(self):
        return [None if g is None else f"WKB:{g[0]},{g[1]}".encode() for g in self._geoms]


class _FakePandasColumn:
    """Minimal Series-like wrapper for testing pandas conversion without pyarrow."""

    def __init__(self, values) -> None:
        self._values = list(values)

    def to_numpy(self):
        return np.asarray(self._values)

    def tolist(self):
        return list(self._values)


class _FakePandasFrame:
    """Minimal duck-typed pandas DataFrame (no pandas/pyarrow import needed)."""

    def __init__(self, data: dict[str, list]) -> None:
        self._data = {k: list(v) for k, v in data.items()}
        self.columns = list(self._data.keys())
        self.iloc = None

    def __getitem__(self, key: str):
        return _FakePandasColumn(self._data[key])

    def to_dict(self):
        return dict(self._data)


class _FakeGeoDataFrame(_FakePandasFrame):
    """Minimal duck-typed GeoPandas GeoDataFrame."""

    def __init__(self, data: dict[str, list], geom_col: str, geom: _FakeGeomColumn) -> None:
        super().__init__(data)
        self._geometry_column_name = geom_col
        self.geometry = geom
        self._geom_col = geom
        if geom_col not in self.columns:
            self.columns.append(geom_col)

    def __getitem__(self, key: str):
        if key == self._geometry_column_name:
            return self._geom_col
        return super().__getitem__(key)

    def drop(self, *, columns):
        kept = {k: v for k, v in self._data.items() if k not in columns}
        return _FakePandasFrame(kept)


def test_polars_dataframe_preserves_dtypes_and_nulls():
    source = pl.DataFrame(
        {
            "wealth": pl.Series([1.5, None, 3.0], dtype=pl.Float32),
            "count": pl.Series([10, 20, 30], dtype=pl.Int16),
            "label": ["a", None, "c"],
        }
    )

    class M(am.Model):
        def setup(self):
            self.add_agents_from_table(source)

    res = M({"steps": 0, "show_progress": False}).run()
    assert res.agents.height == 3
    assert res.agents.schema["wealth"] == pl.Float32
    assert res.agents.schema["count"] == pl.Int16
    assert res.agents["wealth"].to_list() == [1.5, None, 3.0]
    assert res.agents["label"].to_list() == ["a", None, "c"]


def test_polars_lazyframe_and_column_projection():
    lf = pl.LazyFrame({"id": ["x", "y"], "a": [1, 2], "b": [3, 4], "c": [5, 6]})
    df = coerce_agent_table(lf, columns=["id", "c"])
    assert df.columns == ["source_id", "c"]
    assert df["source_id"].to_list() == ["x", "y"]
    assert df["c"].to_list() == [5, 6]

    with pytest.raises(ValueError, match="missing_col"):
        coerce_agent_table(lf, columns=["a", "missing_col"])


@pytest.mark.parametrize(
    "filename,writer",
    [
        ("agents.parquet", lambda df, p: df.write_parquet(p)),
        ("agents.csv", lambda df, p: df.write_csv(p)),
        ("agents.ipc", lambda df, p: df.write_ipc(p)),
        ("agents.ndjson", lambda df, p: df.write_ndjson(p)),
    ],
)
def test_file_paths_supported(tmp_path: Path, filename: str, writer):
    source = pl.DataFrame({"region": [1, 2, 3], "wealth": [10.0, 20.0, 30.0]})
    path = tmp_path / filename
    writer(source, path)

    class M(am.Model):
        def setup(self):
            self.add_agents_from_table(path, columns=["wealth", "region"])

    res = M({"steps": 0, "show_progress": False}).run()
    assert res.agents.height == 3
    assert res.agents["region"].to_list() == [1, 2, 3]
    assert res.agents["wealth"].to_list() == [10.0, 20.0, 30.0]


def test_missing_file_and_bad_extension(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        coerce_agent_table(tmp_path / "does_not_exist.parquet")

    bad = tmp_path / "agents.xlsx"
    bad.write_text("nope", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file extension"):
        coerce_agent_table(bad)


def test_arrow_pycapsule_stream():
    frame = pl.DataFrame({"id": ["u1", "u2"], "age": [25, 40]})
    wrapper = _ArrowStreamWrapper(frame)

    class M(am.Model):
        def setup(self):
            self.add_agents_from_table(wrapper)

    res = M({"steps": 0, "show_progress": False}).run()
    assert res.agents["source_id"].to_list() == ["u1", "u2"]
    assert res.agents["age"].to_list() == [25, 40]


def test_real_pyarrow_and_duckdb_when_installed():
    pa = pytest.importorskip("pyarrow")
    table = pa.table({"id": ["a", "b"], "score": [1.0, 2.5]})
    df_pa = coerce_agent_table(table)
    assert df_pa["source_id"].to_list() == ["a", "b"]
    assert df_pa["score"].to_list() == [1.0, 2.5]

    batch = pa.RecordBatch.from_pydict({"id": ["r1", "r2"], "v": [3, 4]})
    df_batch = coerce_agent_table(batch)
    assert df_batch["source_id"].to_list() == ["r1", "r2"]
    assert df_batch["v"].to_list() == [3, 4]

    duckdb = pytest.importorskip("duckdb")
    rel = duckdb.sql("SELECT 'D-' || i AS id, (i * 10) AS val FROM range(4) t(i)")
    df_db = coerce_agent_table(rel)
    assert df_db["source_id"].to_list() == ["D-0", "D-1", "D-2", "D-3"]
    assert df_db["val"].to_list() == [0, 10, 20, 30]


def test_pre_pycapsule_pyarrow_and_duckdb_detection():
    LegacyTable = type("Table", (), {"__module__": "pyarrow.lib", "schema": None, "num_rows": 2})
    LegacyArray = type("Array", (), {"__module__": "pyarrow.lib"})
    LegacyRel = type("DuckDBPyRelation", (), {"__module__": "_duckdb", "pl": lambda self: None})
    DuckRel = type("DuckDBPyRelation", (), {"__module__": "duckdb", "pl": lambda self: None})
    assert _is_arrow_source(LegacyTable()) is True
    assert _is_arrow_source(LegacyArray()) is False
    assert _is_arrow_source(DuckRel()) is True
    assert _is_arrow_source(LegacyRel()) is False
    assert _is_arrow_source(object()) is False


def test_pandas_real_and_duck_typed_fallback(monkeypatch):
    fake_pd = _FakePandasFrame({"district": [0, 1], "name": ["n1", "n2"]})
    monkeypatch.setattr(pl, "from_pandas", lambda *_a, **_kw: (_ for _ in ()).throw(ImportError("no pyarrow")))
    df_fallback = coerce_agent_table(fake_pd)
    assert df_fallback["district"].to_list() == [0, 1]
    assert df_fallback["name"].to_list() == ["n1", "n2"]

    monkeypatch.undo()
    pd = pytest.importorskip("pandas")
    real_pd = pd.DataFrame({"district": [2, 3], "val": [4.5, 5.5]})
    df_real = coerce_agent_table(real_pd)
    assert df_real["district"].to_list() == [2, 3]
    assert df_real["val"].to_list() == [4.5, 5.5]


def test_geopandas_duck_typed_modes():
    pts = _FakeGeomColumn([(1.0, 2.0), (3.0, 4.0)], "Point")
    gdf_pts = _FakeGeoDataFrame({"id": ["p1", "p2"], "pop": [10, 20]}, "geometry", pts)
    df_pts = coerce_agent_table(gdf_pts, geometry="centroid")
    assert df_pts["source_id"].to_list() == ["p1", "p2"]
    assert df_pts["x"].to_list() == [1.0, 3.0]
    assert df_pts["y"].to_list() == [2.0, 4.0]
    assert "geometry" not in df_pts.columns

    polys = _FakeGeomColumn([(10.0, 20.0), (30.0, 40.0)], "Polygon")
    gdf_poly = _FakeGeoDataFrame({"pop": [5, 15]}, "geom", polys)
    df_poly = coerce_agent_table(
        gdf_poly, geometry="centroid", x_column="lon", y_column="lat", columns=["pop", "lon", "lat"]
    )
    assert df_poly.columns == ["pop", "lon", "lat"]
    assert df_poly["lon"].to_list() == [10.5, 30.5]
    assert df_poly["lat"].to_list() == [19.5, 39.5]

    gdf_keep = _FakeGeoDataFrame({"x": [99.0, 88.0], "y": [77.0, 66.0]}, "geometry", pts)
    df_keep = coerce_agent_table(gdf_keep, geometry="centroid")
    assert df_keep["x"].to_list() == [99.0, 88.0]
    assert df_keep["y"].to_list() == [77.0, 66.0]

    df_drop = coerce_agent_table(gdf_pts, geometry="drop")
    assert "geometry" not in df_drop.columns and "x" not in df_drop.columns

    df_wkb = coerce_agent_table(gdf_pts, geometry="wkb")
    assert df_wkb.schema["geometry"] == pl.Binary
    assert df_wkb["geometry"].to_list() == [b"WKB:1.0,2.0", b"WKB:3.0,4.0"]

    with pytest.raises(ValueError, match="Unsupported geometry mode"):
        coerce_agent_table(gdf_pts, geometry="invalid")


def test_mapping_and_invalid_source():
    df = coerce_agent_table({"a": [1, 2], "b": ["x", "y"]})
    assert df.height == 2 and df.columns == ["a", "b"]

    with pytest.raises(TypeError, match="Unsupported agent table source"):
        coerce_agent_table(12345)


def test_reserved_columns_and_round_trip(tmp_path: Path):
    raw = pl.DataFrame({"id": ["A", "B"], "step": [9, 9], "wealth": [1, 2]})
    dropped = coerce_agent_table(raw, source_id_column=None)
    assert dropped.columns == ["wealth"]

    custom = coerce_agent_table(raw, source_id_column="orig_id")
    assert custom.columns == ["orig_id", "wealth"]

    with pytest.raises(ValueError, match="cannot be 'id'"):
        coerce_agent_table(raw, source_id_column="id")

    collision = pl.DataFrame({"id": [1], "source_id": ["dup"]})
    with pytest.raises(ValueError, match="already exists"):
        coerce_agent_table(collision)

    class Stage(am.Model):
        def setup(self):
            self.add_agents_from_table(
                self.p["src"],
                source_id_column=self.p.get("src_col", "source_id"),
            )

    r1 = Stage({"src": raw, "steps": 0, "show_progress": False}).run()
    pq = tmp_path / "stage1.parquet"
    r1.agents.write_parquet(pq)
    r2 = Stage({"src": pq, "src_col": "stage1_id", "steps": 0, "show_progress": False}).run()
    assert r2.agents["id"].to_list() == [0, 1]
    assert r2.agents["stage1_id"].to_list() == [0, 1]
    assert r2.agents["source_id"].to_list() == ["A", "B"]
    assert r2.agents["wealth"].to_list() == [1, 2]


def test_extra_columns_oop_agents_empty_and_repeated_appends():
    class Person(am.Agent):
        def step(self):
            self.wealth += 1

    class M(am.Model):
        def setup(self):
            first = pl.DataFrame({"wealth": [10, 20], "tag": ["a", "b"]})
            second = pl.DataFrame({"wealth": [30], "tag": ["c"]})
            self.add_agents_from_table(first, agent_class=Person, role="resident")
            self.add_agents_from_table(second, agent_class=Person, wealth=[99], role="visitor")

        def step(self):
            self.agents.step()

    res = M({"steps": 2, "show_progress": False}).run()
    assert res.agents["id"].to_list() == [0, 1, 2]
    assert res.agents["wealth"].to_list() == [12, 22, 101]
    assert res.agents["role"].to_list() == ["resident", "resident", "visitor"]

    class EmptyModel(am.Model):
        def setup(self):
            self.add_agents_from_table(pl.DataFrame({"x": pl.Series([], dtype=pl.Float64)}), status=0)

    empty_res = EmptyModel({"steps": 0, "show_progress": False}).run()
    assert empty_res.agents.height == 0
    assert {"id", "step", "x", "status"} <= set(empty_res.agents.columns)

    class BadLen(am.Model):
        def setup(self):
            self.add_agents_from_table(pl.DataFrame({"a": [1, 2]}), b=[10])

    with pytest.raises(ValueError, match="length mismatch"):
        BadLen({"steps": 0, "show_progress": False}).run()


def test_parquet_census_epidemic_example_smoke():
    path = ROOT / "examples" / "parquet_census_epidemic.py"
    spec = importlib.util.spec_from_file_location("parquet_census_epidemic", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    summary = mod.run_demo(n=500, steps=10, seed=7)
    assert isinstance(summary, pl.DataFrame)
    assert int(summary["households"].sum()) == 500


def test_city_geospatial_pipeline_example_smoke(tmp_path: Path):
    path = ROOT / "examples" / "city_geospatial_pipeline.py"
    spec = importlib.util.spec_from_file_location("city_geospatial_pipeline", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out_html = tmp_path / "city_abm.html"
    res = mod.run_demo(n=400, steps=10, out_path=out_html, seed=7)
    summary = res["summary"]
    assert isinstance(summary, pl.DataFrame)
    assert summary.height == 6
    assert int(summary["residents"].sum()) == 400
    assert out_html.is_file()
    assert res["html_bytes"] > 10_000
    html_head = out_html.read_text(encoding="utf-8")[:512].lower()
    assert "<!doctype html" in html_head or "<html" in html_head

    res_no_anim = mod.run_demo(n=300, steps=8, animate=False, seed=7)
    assert res_no_anim["html_path"] is None
    assert int(res_no_anim["summary"]["residents"].sum()) == 300

    zones_df, residents_df = mod.build_synthetic_city_tables(n=20, seed=3)
    for backend, pkg in (("duckdb", "duckdb"), ("geopandas", "geopandas")):
        if importlib.util.find_spec(pkg) is None:
            with pytest.raises(ImportError, match="pip install"):
                mod.prepare_agent_source(zones_df, residents_df, backend=backend)
