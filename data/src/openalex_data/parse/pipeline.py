import logging
from collections.abc import Callable
from pathlib import Path

from openalex_data.config import Config
from openalex_data.parse.abstract import has_abstract
from openalex_data.parse.authors import AuthorAffiliationsTable, AuthorsTable
from openalex_data.parse.base import EntityParser, TableParser
from openalex_data.parse.organizations import (
    FundersTable,
    InstitutionsTable,
    PublishersTable,
    SourcesTable,
)
from openalex_data.parse.taxonomy import TaxonomyTable, TopicsTable
from openalex_data.parse.work_details import (
    WorkAuthorshipsTable,
    WorkKeywordsTable,
    WorkLocationsTable,
    WorkTopicsTable,
)
from openalex_data.parse.works import (
    WorkFundersTable,
    WorkReferencesTable,
    WorkRelatedTable,
    WorksTable,
)
from openalex_data.storage import Checkpoint

log = logging.getLogger(__name__)

TABLES: dict[str, Callable[[], list[TableParser]]] = {
    "works": lambda: [
        WorksTable(),
        WorkReferencesTable(),
        WorkRelatedTable(),
        WorkFundersTable(),
        WorkAuthorshipsTable(),
        WorkTopicsTable(),
        WorkKeywordsTable(),
        WorkLocationsTable(),
    ],
    "cited_works": lambda: [WorksTable("cited_works")],
    "authors": lambda: [AuthorsTable(), AuthorAffiliationsTable()],
    "sources": lambda: [SourcesTable()],
    "institutions": lambda: [InstitutionsTable()],
    "publishers": lambda: [PublishersTable()],
    "funders": lambda: [FundersTable()],
    "topics": lambda: [TopicsTable()],
    "subfields": lambda: [TaxonomyTable("subfields", "subfield_id", parent="field")],
    "fields": lambda: [TaxonomyTable("fields", "field_id", parent="domain")],
    "domains": lambda: [TaxonomyTable("domains", "domain_id")],
}

FILTERS: dict[str, Callable[[dict], bool]] = {
    "works": has_abstract,
    "cited_works": has_abstract,
}


class ParsePipeline:
    def __init__(self, config: Config):
        self.config = config

    def entity_names(self) -> list[str]:
        return ["works", *(entity.name for entity in self.config.enabled_entities)]

    def run(self, only: set[str] | None = None) -> None:
        for name in self.entity_names():
            if only is None or name in only:
                self.parser_for(name).run()

    def parser_for(self, name: str) -> EntityParser:
        raw_dir = self.config.paths.raw / name
        self._warn_if_partial(raw_dir)
        return EntityParser(
            raw_dir, self.config.paths.processed, TABLES[name](), keep=FILTERS.get(name)
        )

    @staticmethod
    def _warn_if_partial(raw_dir: Path) -> None:
        partitions = [p for p in raw_dir.glob("**/") if any(p.glob("part-*"))]
        unfinished = [p.name for p in partitions if not _is_done(p)]
        if unfinished:
            names = ", ".join(unfinished)
            log.warning("%s still downloading (%s); parsing finished shards only", raw_dir.name, names)


def _is_done(partition: Path) -> bool:
    return Checkpoint(partition / "_checkpoint.json").get("done", False)
