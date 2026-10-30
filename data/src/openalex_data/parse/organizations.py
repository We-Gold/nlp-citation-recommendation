from collections.abc import Iterable

import pyarrow as pa

from openalex_data.ids import short_id
from openalex_data.parse.base import Row, TableParser


class OrganizationTable(TableParser):
    id_column: str
    extra_columns: dict[str, pa.DataType] = {}

    @property
    def columns(self) -> dict[str, pa.DataType]:
        return {
            self.id_column: pa.string(),
            "display_name": pa.string(),
            "works_count": pa.int32(),
            "cited_by_count": pa.int32(),
            **self.extra_columns,
        }

    def extra(self, record: dict) -> Row:
        return {}

    def rows(self, record: dict) -> Iterable[Row]:
        yield {
            self.id_column: short_id(record["id"]),
            "display_name": record.get("display_name"),
            "works_count": record.get("works_count"),
            "cited_by_count": record.get("cited_by_count"),
            **self.extra(record),
        }


class SourcesTable(OrganizationTable):
    name = "sources"
    id_column = "source_id"
    extra_columns = {
        "type": pa.string(),
        "issn_l": pa.string(),
        "host_organization_id": pa.string(),
        "country_code": pa.string(),
        "is_oa": pa.bool_(),
    }

    def extra(self, record: dict) -> Row:
        return {
            "type": record.get("type"),
            "issn_l": record.get("issn_l"),
            "host_organization_id": short_id(record.get("host_organization")),
            "country_code": record.get("country_code"),
            "is_oa": record.get("is_oa"),
        }


class InstitutionsTable(OrganizationTable):
    name = "institutions"
    id_column = "institution_id"
    extra_columns = {
        "ror": pa.string(),
        "type": pa.string(),
        "country_code": pa.string(),
        "city": pa.string(),
        "lineage": pa.list_(pa.string()),
    }

    def extra(self, record: dict) -> Row:
        return {
            "ror": record.get("ror"),
            "type": record.get("type"),
            "country_code": record.get("country_code"),
            "city": (record.get("geo") or {}).get("city"),
            "lineage": [short_id(i) for i in record.get("lineage") or []],
        }


class PublishersTable(OrganizationTable):
    name = "publishers"
    id_column = "publisher_id"
    extra_columns = {
        "parent_publisher_id": pa.string(),
        "hierarchy_level": pa.int16(),
        "country_codes": pa.list_(pa.string()),
    }

    def extra(self, record: dict) -> Row:
        parent = record.get("parent_publisher")
        parent_id = parent.get("id") if isinstance(parent, dict) else parent
        return {
            "parent_publisher_id": short_id(parent_id),
            "hierarchy_level": record.get("hierarchy_level"),
            "country_codes": record.get("country_codes") or [],
        }


class FundersTable(OrganizationTable):
    name = "funders"
    id_column = "funder_id"
    extra_columns = {"ror": pa.string(), "country_code": pa.string()}

    def extra(self, record: dict) -> Row:
        return {
            "ror": (record.get("ids") or {}).get("ror"),
            "country_code": record.get("country_code"),
        }
