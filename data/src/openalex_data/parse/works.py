from collections.abc import Iterable

import pyarrow as pa

from openalex_data.ids import short_id
from openalex_data.parse.abstract import reconstruct_abstract
from openalex_data.parse.base import Row, TableParser

DELETED_WORK_ID = "https://openalex.org/W4285719527"


class WorksTable(TableParser):
    name = "works"
    columns = {
        "work_id": pa.string(),
        "doi": pa.string(),
        "title": pa.string(),
        "abstract": pa.string(),
        "publication_year": pa.int32(),
        "publication_date": pa.string(),
        "type": pa.string(),
        "language": pa.string(),
        "source_id": pa.string(),
        "primary_topic_id": pa.string(),
        "cited_by_count": pa.int32(),
        "referenced_works_count": pa.int32(),
        "fwci": pa.float64(),
        "is_retracted": pa.bool_(),
        "is_oa": pa.bool_(),
    }

    def __init__(self, name: str = "works"):
        self.name = name

    def rows(self, record: dict) -> Iterable[Row]:
        source = (record.get("primary_location") or {}).get("source") or {}
        yield {
            "work_id": short_id(record["id"]),
            "doi": record.get("doi"),
            "title": record.get("title"),
            "abstract": reconstruct_abstract(record.get("abstract_inverted_index")),
            "publication_year": record.get("publication_year"),
            "publication_date": record.get("publication_date"),
            "type": record.get("type"),
            "language": record.get("language"),
            "source_id": short_id(source.get("id")),
            "primary_topic_id": short_id((record.get("primary_topic") or {}).get("id")),
            "cited_by_count": record.get("cited_by_count"),
            "referenced_works_count": record.get("referenced_works_count"),
            "fwci": record.get("fwci"),
            "is_retracted": record.get("is_retracted"),
            "is_oa": (record.get("open_access") or {}).get("is_oa"),
        }


class WorkLinkTable(TableParser):
    target_column: str

    @property
    def columns(self) -> dict[str, pa.DataType]:
        return {"work_id": pa.string(), self.target_column: pa.string()}

    def targets(self, record: dict) -> Iterable[str | None]:
        raise NotImplementedError

    def rows(self, record: dict) -> Iterable[Row]:
        work_id = short_id(record["id"])
        for target in self.targets(record):
            if target:
                yield {"work_id": work_id, self.target_column: short_id(target)}


class WorkReferencesTable(WorkLinkTable):
    name = "work_references"
    target_column = "referenced_work_id"

    def targets(self, record: dict) -> Iterable[str | None]:
        return (w for w in record.get("referenced_works") or [] if w != DELETED_WORK_ID)


class WorkRelatedTable(WorkLinkTable):
    name = "work_related"
    target_column = "related_work_id"

    def targets(self, record: dict) -> Iterable[str | None]:
        return record.get("related_works") or []


class WorkFundersTable(WorkLinkTable):
    name = "work_funders"
    target_column = "funder_id"

    def targets(self, record: dict) -> Iterable[str | None]:
        return (funder.get("id") for funder in record.get("funders") or [])
