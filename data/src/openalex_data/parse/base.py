import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from openalex_data.storage import iter_records

log = logging.getLogger(__name__)

Row = dict[str, object]


class TableParser(ABC):
    name: str
    columns: dict[str, pa.DataType]

    @property
    def schema(self) -> pa.Schema:
        return pa.schema(list(self.columns.items()))

    @abstractmethod
    def rows(self, record: dict) -> Iterable[Row]:
        ...


class ParquetSink:
    def __init__(self, path: Path, schema: pa.Schema, batch_size: int = 50_000):
        self.path = path
        self.schema = schema
        self.batch_size = batch_size
        self.rows_written = 0
        self._buffer: list[Row] = []
        self._tmp = path.with_suffix(".parquet.tmp")
        path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = pq.ParquetWriter(self._tmp, schema, compression="zstd")

    def add(self, rows: Iterable[Row]) -> None:
        self._buffer.extend(rows)
        if len(self._buffer) >= self.batch_size:
            self._flush()

    def close(self) -> None:
        self._flush()
        self._writer.close()
        self._tmp.rename(self.path)

    def _flush(self) -> None:
        if self._buffer:
            self._writer.write_table(pa.Table.from_pylist(self._buffer, schema=self.schema))
            self.rows_written += len(self._buffer)
            self._buffer = []


class EntityParser:
    def __init__(
        self,
        raw_dir: Path,
        out_dir: Path,
        tables: list[TableParser],
        keep: Callable[[dict], bool] | None = None,
    ):
        self.raw_dir = raw_dir
        self.out_dir = out_dir
        self.tables = tables
        self.keep = keep

    def run(self) -> None:
        if not self.raw_dir.exists():
            log.warning("No raw data at %s, skipping", self.raw_dir)
            return
        sinks = {
            t.name: ParquetSink(self.out_dir / f"{t.name}.parquet", t.schema)
            for t in self.tables
        }

        # Route each raw record through every table, skipping repeats from cursor paging
        seen: set[str] = set()
        duplicates = dropped = 0
        for record in iter_records(self.raw_dir):
            if record["id"] in seen:
                duplicates += 1
                continue
            seen.add(record["id"])
            if self.keep and not self.keep(record):
                dropped += 1
                continue
            for table in self.tables:
                sinks[table.name].add(table.rows(record))

        if duplicates:
            log.info("Skipped %s duplicate records in %s", f"{duplicates:,}", self.raw_dir)
        if dropped:
            log.info("Dropped %s records that failed the filter in %s", f"{dropped:,}", self.raw_dir)
        for sink in sinks.values():
            sink.close()
            log.info("Wrote %s rows to %s", f"{sink.rows_written:,}", sink.path)
