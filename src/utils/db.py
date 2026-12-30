"""Small helpers around DuckDB and atomic file writes."""
import os
from pathlib import Path

import duckdb
import polars as pl
import polars.selectors as cs


def query(con: duckdb.DuckDBPyConnection, sql: str, params=None) -> pl.DataFrame:
    """Run a query that returns a small result. Avoids a pyarrow dependency."""
    result = con.execute(sql, params or [])
    columns = [c[0] for c in result.description]
    frame = pl.DataFrame(result.fetchall(), schema=columns, orient="row", infer_schema_length=None)
    return frame.with_columns(cs.decimal().cast(pl.Float64))


def connect(path: Path | str = ":memory:", read_only: bool = False) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(path), read_only=read_only)
    con.execute("SET enable_progress_bar = false")
    con.execute("SET memory_limit = '4GB'")
    return con


def write_parquet(frame: pl.DataFrame, path: Path) -> None:
    """Write beside the target, then rename, so a crash never leaves a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    try:
        frame.write_parquet(temporary, compression="zstd")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
