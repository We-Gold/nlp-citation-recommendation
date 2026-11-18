import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import duckdb


def write_atomically(path: Path, write: Callable[[Path], None]) -> None:
    """Write a file under a temporary name first, so a crash never leaves a partial file."""

    temporary = path.with_name(f".tmp-{path.name}")
    write(temporary)
    temporary.rename(path)


def read_json(path: Path) -> dict[str, Any] | None:
    """Load a JSON file, or return None if it doesn't exist."""

    return json.loads(path.read_text()) if path.exists() else None


def write_json(path: Path, content: dict[str, Any]) -> None:
    """Write a JSON file atomically."""

    write_atomically(path, lambda temporary: temporary.write_text(json.dumps(content, indent=2)))


def read_parquet(path: Path) -> str:
    """Build the DuckDB expression that reads a parquet file."""

    return f"read_parquet('{path.as_posix()}')"


def copy_query(connection: duckdb.DuckDBPyConnection, query: str, path: Path) -> None:
    """Write a query's results to parquet atomically."""

    write_atomically(
        path,
        lambda temporary: connection.execute(
            f"COPY ({query}) TO '{temporary.as_posix()}' (FORMAT parquet, COMPRESSION zstd)"
        ),
    )


def scalar(connection: duckdb.DuckDBPyConnection, query: str) -> Any:
    """Run a query that returns a single value."""

    return connection.execute(query).fetchall()[0][0]
