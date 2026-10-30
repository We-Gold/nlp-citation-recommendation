from collections.abc import Iterable

import pyarrow as pa

from openalex_data.ids import short_id
from openalex_data.parse.base import Row, TableParser


class WorkAuthorshipsTable(TableParser):
    name = "work_authorships"
    columns = {
        "work_id": pa.string(),
        "author_id": pa.string(),
        "author_order": pa.int16(),
        "author_position": pa.string(),
        "is_corresponding": pa.bool_(),
        "raw_author_name": pa.string(),
        "institution_ids": pa.list_(pa.string()),
        "countries": pa.list_(pa.string()),
    }

    def rows(self, record: dict) -> Iterable[Row]:
        work_id = short_id(record["id"])
        for order, authorship in enumerate(record.get("authorships") or []):
            institutions = authorship.get("institutions") or []
            yield {
                "work_id": work_id,
                "author_id": short_id((authorship.get("author") or {}).get("id")),
                "author_order": order,
                "author_position": authorship.get("author_position"),
                "is_corresponding": authorship.get("is_corresponding"),
                "raw_author_name": authorship.get("raw_author_name"),
                "institution_ids": [short_id(i.get("id")) for i in institutions if i.get("id")],
                "countries": authorship.get("countries") or [],
            }


class WorkTopicsTable(TableParser):
    name = "work_topics"
    columns = {
        "work_id": pa.string(),
        "topic_id": pa.string(),
        "score": pa.float32(),
        "is_primary": pa.bool_(),
    }

    def rows(self, record: dict) -> Iterable[Row]:
        work_id = short_id(record["id"])
        primary_id = (record.get("primary_topic") or {}).get("id")
        for topic in record.get("topics") or []:
            yield {
                "work_id": work_id,
                "topic_id": short_id(topic.get("id")),
                "score": topic.get("score"),
                "is_primary": topic.get("id") == primary_id,
            }


class WorkKeywordsTable(TableParser):
    name = "work_keywords"
    columns = {
        "work_id": pa.string(),
        "keyword_id": pa.string(),
        "keyword": pa.string(),
        "score": pa.float32(),
    }

    def rows(self, record: dict) -> Iterable[Row]:
        work_id = short_id(record["id"])
        for keyword in record.get("keywords") or []:
            yield {
                "work_id": work_id,
                "keyword_id": short_id(keyword.get("id")),
                "keyword": keyword.get("display_name"),
                "score": keyword.get("score"),
            }


class WorkLocationsTable(TableParser):
    name = "work_locations"
    columns = {
        "work_id": pa.string(),
        "source_id": pa.string(),
        "is_primary": pa.bool_(),
        "is_oa": pa.bool_(),
        "version": pa.string(),
        "license": pa.string(),
        "landing_page_url": pa.string(),
        "pdf_url": pa.string(),
    }

    def rows(self, record: dict) -> Iterable[Row]:
        work_id = short_id(record["id"])
        primary_id = (record.get("primary_location") or {}).get("id")
        for location in record.get("locations") or []:
            yield {
                "work_id": work_id,
                "source_id": short_id((location.get("source") or {}).get("id")),
                "is_primary": primary_id is not None and location.get("id") == primary_id,
                "is_oa": location.get("is_oa"),
                "version": location.get("version"),
                "license": location.get("license"),
                "landing_page_url": location.get("landing_page_url"),
                "pdf_url": location.get("pdf_url"),
            }
