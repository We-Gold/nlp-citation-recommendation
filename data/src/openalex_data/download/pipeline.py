import logging
from pathlib import Path

from openalex_data.client import OpenAlexClient
from openalex_data.config import Config, EntityConfig, format_filter
from openalex_data.download.base import Downloader
from openalex_data.download.cursor import CursorDownloader
from openalex_data.download.id_batch import IdBatchDownloader
from openalex_data.download.references import ReferenceCollector
from openalex_data.storage import Checkpoint

log = logging.getLogger(__name__)

ID_FILE = "_ids.txt"


class DownloadPipeline:
    def __init__(self, config: Config, client: OpenAlexClient):
        self.config = config
        self.client = client
        self.raw = config.paths.raw

    @property
    def works_dir(self) -> Path:
        return self.raw / "works"

    def work_downloaders(self) -> list[CursorDownloader]:
        works = self.config.works
        return [
            CursorDownloader(
                self.client, "works", self.works_dir / folder, works.shard_size,
                works.select, filter_=filter_,
            )
            for folder, filter_ in works.partitions.items()
        ]

    def entity_downloader(self, entity: EntityConfig) -> Downloader:
        args = (self.client, entity.api_endpoint, self.raw / entity.name, entity.shard_size)
        if entity.mode == "all":
            filter_ = format_filter(entity.filters) if entity.filters else None
            return CursorDownloader(*args, entity.select, filter_=filter_)
        return IdBatchDownloader(
            *args, entity.select, id_file=self._id_file(entity), filters=entity.filters
        )

    def run(self, only: set[str] | None = None) -> None:
        if only is None or "works" in only:
            for downloader in self.work_downloaders():
                downloader.run()
        entities = [e for e in self.config.enabled_entities if only is None or e.name in only]
        self._collect_references(entities)
        for entity in entities:
            self.entity_downloader(entity).run()

    def _id_file(self, entity: EntityConfig) -> Path:
        return self.raw / entity.name / ID_FILE

    def _checkpoint(self, entity: EntityConfig) -> Checkpoint:
        return Checkpoint(self.raw / entity.name / "_checkpoint.json")

    def _collect_references(self, entities: list[EntityConfig]) -> None:
        # Recollect when the works corpus has changed since the ID lists were written
        work_downloaders = self.work_downloaders()
        works_records = sum(d.checkpoint.get("records", 0) for d in work_downloaders)
        stale = [
            e for e in entities
            if e.mode == "referenced"
            and (not self._id_file(e).exists()
                 or self._checkpoint(e).get("works_records") != works_records)
        ]
        if not stale:
            return

        # Require the full works corpus so the ID lists are complete
        if not all(downloader.done for downloader in work_downloaders):
            raise RuntimeError("Download all works before fetching referenced entities")
        log.info("Collecting referenced IDs for %s", ", ".join(e.name for e in stale))
        added = ReferenceCollector(self.works_dir).collect({e.name: self._id_file(e) for e in stale})

        # Reopen finished entities that gained new IDs
        for entity in stale:
            checkpoint = self._checkpoint(entity)
            done = checkpoint.get("done", False) and not added[entity.name]
            checkpoint.save(works_records=works_records, done=done)
