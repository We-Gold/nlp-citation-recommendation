from collections.abc import Iterable

import pyarrow as pa

from openalex_data.ids import short_id
from openalex_data.parse.base import Row, TableParser


class AuthorsTable(TableParser):
    name = "authors"
    columns = {
        "author_id": pa.string(),
        "display_name": pa.string(),
        "orcid": pa.string(),
        "works_count": pa.int32(),
        "cited_by_count": pa.int32(),
        "h_index": pa.int32(),
        "i10_index": pa.int32(),
        "last_known_institution_ids": pa.list_(pa.string()),
        "top_topic_ids": pa.list_(pa.string()),
    }

    def rows(self, record: dict) -> Iterable[Row]:
        stats = record.get("summary_stats") or {}
        institutions = record.get("last_known_institutions") or []
        yield {
            "author_id": short_id(record["id"]),
            "display_name": record.get("display_name"),
            "orcid": record.get("orcid"),
            "works_count": record.get("works_count"),
            "cited_by_count": record.get("cited_by_count"),
            "h_index": stats.get("h_index"),
            "i10_index": stats.get("i10_index"),
            "last_known_institution_ids": [short_id(i.get("id")) for i in institutions],
            "top_topic_ids": [short_id(t.get("id")) for t in record.get("topics") or []],
        }


class AuthorAffiliationsTable(TableParser):
    name = "author_affiliations"
    columns = {
        "author_id": pa.string(),
        "institution_id": pa.string(),
        "years": pa.list_(pa.int16()),
    }

    def rows(self, record: dict) -> Iterable[Row]:
        author_id = short_id(record["id"])
        for affiliation in record.get("affiliations") or []:
            yield {
                "author_id": author_id,
                "institution_id": short_id((affiliation.get("institution") or {}).get("id")),
                "years": affiliation.get("years") or [],
            }
