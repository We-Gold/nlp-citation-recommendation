from collections.abc import Iterator
from pathlib import Path

from openalex_data.config import format_filter
from openalex_data.download.base import Downloader
from openalex_data.storage import read_ids

BATCH_SIZE = 100


class IdBatchDownloader(Downloader):
    def __init__(self, *args, id_file: Path, filters: dict[str, str] | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.id_file = id_file
        self.filters = filters or {}

    def progress(self, position: int | None, records: int) -> int:
        return position or 0

    def pages(self, position: int | None) -> Iterator[tuple[list[dict], int]]:
        ids = read_ids(self.id_file)
        self.total = len(ids)
        for offset in range(position or 0, len(ids), BATCH_SIZE):
            batch = ids[offset : offset + BATCH_SIZE]
            filter_ = format_filter({"openalex": "|".join(batch), **self.filters})
            page = self.client.list(self.endpoint, self.params(filter_))
            yield page["results"], offset + BATCH_SIZE
