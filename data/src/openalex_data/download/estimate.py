import math
from dataclasses import dataclass

from openalex_data.download.base import Downloader
from openalex_data.download.cursor import CursorDownloader
from openalex_data.download.pipeline import DownloadPipeline

USD_PER_LIST_CALL = 0.0001


@dataclass(frozen=True)
class Estimate:
    label: str
    records: int
    calls: int

    @property
    def usd(self) -> float:
        return self.calls * USD_PER_LIST_CALL


def estimate(pipeline: DownloadPipeline) -> list[Estimate]:
    downloaders: list[Downloader] = list(pipeline.work_downloaders())
    downloaders += [
        pipeline.entity_downloader(e)
        for e in pipeline.config.enabled_entities
        if e.mode == "all"
    ]
    return [_estimate(d) for d in downloaders if isinstance(d, CursorDownloader)]


def _estimate(downloader: CursorDownloader) -> Estimate:
    per_page = downloader.client.config.per_page
    page = downloader.client.list(
        downloader.endpoint, {**downloader.params(downloader.filter), "per_page": "1"}
    )
    count = page["meta"]["count"]
    return Estimate(downloader.label, count, math.ceil(count / per_page))
