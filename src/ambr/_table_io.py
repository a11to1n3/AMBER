"""Helpers for ingesting external tabular sources into AMBER agent populations.

All optional dependencies (``pyarrow``, ``pandas``, ``duckdb``, ``geopandas``)
are duck-typed so ``ambr`` stays pure Polars + NumPy + NetworkX.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Optional

import polars as pl

_VALID_GEOMETRY_MODES = ("centroid", "drop", "wkb")


def _pandas_to_polars(frame: Any) -> pl.DataFrame:
    """Convert a pandas DataFrame to Polars, falling back if pyarrow is absent."""
    try:
        result = pl.from_pandas(frame)
        if isinstance(result, pl.DataFrame):
            return result
    except (ImportError, TypeError):
        pass
    series: list[pl.Series] = []
    for col in frame.columns:
        name = str(col)
        values = frame[col]
        try:
            arr = values.to_numpy()
            if arr.dtype == object:
                series.append(pl.Series(name, values.tolist()))
            else:
                series.append(pl.Series(name, arr))
        except (TypeError, ValueError, pl.exceptions.PolarsError):
            series.append(pl.Series(name, values.tolist()))
    return pl.DataFrame(series) if series else pl.DataFrame()


def _select_columns(df: pl.DataFrame, columns: Sequence[str]) -> pl.DataFrame:
    """Select ``columns`` in order, raising ``ValueError`` if any are missing."""
    cols = list(columns)
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing requested column(s): {missing}")
    return df.select(cols)


def _collect_lazy(lf: pl.LazyFrame, columns: Optional[Sequence[str]]) -> pl.DataFrame:
    """Collect a LazyFrame with projection pushdown when ``columns`` is given."""
    if columns is not None:
        cols = list(columns)
        available = list(lf.collect_schema().names())
        missing = [col for col in cols if col not in available]
        if missing:
            raise ValueError(f"Missing requested column(s): {missing}")
        lf = lf.select(cols)
    return lf.collect()


def _read_path(path: Path, columns: Optional[Sequence[str]]) -> pl.DataFrame:
    """Read a tabular file path into a Polars DataFrame."""
    if not path.exists():
        raise FileNotFoundError(f"Agent table file not found: {path}")
    suffix = path.suffix.lower()
    if suffix in (".parquet", ".pq"):
        return _collect_lazy(pl.scan_parquet(path), columns)
    if suffix == ".csv":
        df = pl.read_csv(path)
        return _select_columns(df, columns) if columns is not None else df
    if suffix in (".ipc", ".feather"):
        df = pl.read_ipc(path)
        return _select_columns(df, columns) if columns is not None else df
    if suffix in (".ndjson", ".jsonl"):
        df = pl.read_ndjson(path)
        return _select_columns(df, columns) if columns is not None else df
    raise ValueError(
        f"Unsupported file extension {suffix!r} for {path}. "
        "Supported: .parquet, .pq, .csv, .ipc, .feather, .ndjson, .jsonl."
    )


def _is_geodataframe(obj: Any) -> bool:
    return hasattr(obj, "_geometry_column_name") and hasattr(obj, "geometry")


def _is_pandas_dataframe(obj: Any) -> bool:
    return hasattr(obj, "iloc") and hasattr(obj, "columns") and hasattr(obj, "to_dict")


def _float_series(name: str, values: Any) -> pl.Series:
    cleaned = [None if v is None else float(v) for v in values]
    return pl.Series(name, cleaned, dtype=pl.Float64)


def _geopandas_to_polars(
    source: Any,
    *,
    geometry: str,
    x_column: str,
    y_column: str,
) -> pl.DataFrame:
    if geometry not in _VALID_GEOMETRY_MODES:
        raise ValueError(
            f"Unsupported geometry mode {geometry!r}; expected one of {_VALID_GEOMETRY_MODES}."
        )
    geom_col = source._geometry_column_name
    geom = source[geom_col]
    plain = source.drop(columns=[geom_col]) if geom_col in source.columns else source
    df = _pandas_to_polars(plain)

    extra: list[pl.Series] = []
    if geometry == "centroid":
        non_null_types = [t for t in getattr(geom, "geom_type", ()) if t is not None]
        if len(geom) > 0 and non_null_types and all(t == "Point" for t in non_null_types):
            xs, ys = geom.x, geom.y
        else:
            centroids = geom.centroid
            xs, ys = centroids.x, centroids.y
        if x_column not in df.columns:
            extra.append(_float_series(x_column, xs))
        if y_column not in df.columns:
            extra.append(_float_series(y_column, ys))
    elif geometry == "wkb":
        extra.append(pl.Series(geom_col, list(geom.to_wkb()), dtype=pl.Binary))

    if extra:
        df = df.with_columns(extra) if df.width > 0 else pl.DataFrame(extra)
    return df


def _is_arrow_source(obj: Any) -> bool:
    if hasattr(obj, "__arrow_c_stream__") or hasattr(obj, "__arrow_c_array__"):
        return True
    module = getattr(type(obj), "__module__", "")
    if module.startswith("pyarrow") and hasattr(obj, "schema") and hasattr(obj, "num_rows"):
        return True
    if module.startswith("duckdb") and callable(getattr(obj, "pl", None)):
        return True
    return False


def _arrow_to_polars(source: Any) -> pl.DataFrame:
    try:
        result = pl.from_arrow(source)
        if isinstance(result, pl.Series) and isinstance(result.dtype, pl.Struct):
            result = result.struct.unnest()
    except Exception:
        try:
            result = pl.DataFrame(source)
        except Exception:
            to_polars = getattr(source, "pl", None)
            if callable(to_polars):
                result = to_polars()
            else:
                raise
    if not isinstance(result, pl.DataFrame):
        raise TypeError(
            f"Expected Arrow source to produce a polars.DataFrame, got {type(result).__name__}."
        )
    return result


def coerce_agent_table(
    source: Any,
    *,
    columns: Optional[Sequence[str]] = None,
    geometry: str = "centroid",
    x_column: str = "x",
    y_column: str = "y",
    source_id_column: Optional[str] = "source_id",
) -> pl.DataFrame:
    """Convert an external table source into a Polars DataFrame ready for ingestion.

    Supports Polars ``DataFrame`` / ``LazyFrame``, file paths (Parquet, CSV,
    Arrow IPC/Feather, NDJSON), Arrow PyCapsule objects (DuckDB relations,
    PyArrow tables, etc.), pandas DataFrames, GeoPandas GeoDataFrames, and
    column mappings.

    Reserved column handling:
    - ``"step"`` is dropped (AMBER stamps ``model.t``).
    - ``"id"`` is renamed to ``source_id_column`` (or dropped when ``None``).
    """
    if isinstance(source, pl.DataFrame):
        df = _select_columns(source, columns) if columns is not None else source
    elif isinstance(source, pl.LazyFrame):
        df = _collect_lazy(source, columns)
    elif isinstance(source, (str, os.PathLike)):
        df = _read_path(Path(source), columns)
    elif _is_geodataframe(source):
        df = _geopandas_to_polars(
            source, geometry=geometry, x_column=x_column, y_column=y_column
        )
        if columns is not None:
            df = _select_columns(df, columns)
    elif _is_arrow_source(source):
        df = _arrow_to_polars(source)
        if columns is not None:
            df = _select_columns(df, columns)
    elif _is_pandas_dataframe(source):
        df = _pandas_to_polars(source)
        if columns is not None:
            df = _select_columns(df, columns)
    elif isinstance(source, Mapping):
        df = pl.DataFrame(dict(source))
        if columns is not None:
            df = _select_columns(df, columns)
    else:
        raise TypeError(
            f"Unsupported agent table source of type {type(source).__name__!r}. "
            "Expected a polars DataFrame/LazyFrame, file path, Arrow PyCapsule source "
            "(e.g. DuckDB relation or PyArrow Table), pandas DataFrame, GeoPandas "
            "GeoDataFrame, or column mapping."
        )

    if "step" in df.columns:
        df = df.drop("step")

    if "id" in df.columns:
        if source_id_column is None:
            df = df.drop("id")
        elif source_id_column == "id":
            raise ValueError(
                "source_id_column cannot be 'id'; AMBER assigns internal integer agent IDs."
            )
        elif source_id_column in df.columns:
            raise ValueError(
                f"Column {source_id_column!r} already exists in table; "
                "pass a different source_id_column or None."
            )
        else:
            df = df.rename({"id": source_id_column})

    return df
