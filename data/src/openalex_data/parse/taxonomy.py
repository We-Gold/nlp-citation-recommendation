from collections.abc import Iterable

import pyarrow as pa

from openalex_data.ids import short_id
from openalex_data.parse.base import Row, TableParser


class TaxonomyTable(TableParser):
    def __init__(self, name: str, id_column: str, parent: str | None = None):
        self.name = name
        self.id_column = id_column
        self.parent = parent

    @property
    def columns(self) -> dict[str, pa.DataType]:
        columns = {
            self.id_column: pa.string(),
            "display_name": pa.string(),
            "description": pa.string(),
            "works_count": pa.int32(),
        }
        if self.parent:
            columns[f"{self.parent}_id"] = pa.string()
        return columns

    def rows(self, record: dict) -> Iterable[Row]:
        row = {
            self.id_column: short_id(record["id"]),
            "display_name": record.get("display_name"),
            "description": record.get("description"),
            "works_count": record.get("works_count"),
        }
        if self.parent:
            row[f"{self.parent}_id"] = short_id((record.get(self.parent) or {}).get("id"))
        yield row


class TopicsTable(TaxonomyTable):
    def __init__(self):
        super().__init__("topics", "topic_id", parent="subfield")

    @property
    def columns(self) -> dict[str, pa.DataType]:
        return {**super().columns, "keywords": pa.list_(pa.string())}

    def rows(self, record: dict) -> Iterable[Row]:
        # Accept keywords as plain strings or as {id, display_name, score} objects
        keywords = [
            k.get("display_name") if isinstance(k, dict) else k
            for k in record.get("keywords") or []
        ]
        for row in super().rows(record):
            yield {**row, "keywords": keywords}
