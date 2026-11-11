import logging
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from tqdm import tqdm

from openalex_data.client import OpenAlexClient
from openalex_data.storage import Checkpoint, ShardWriter

log = logging.getLogger(__name__)


class RestartRequired(Exception):
    pass


class Downloader(ABC):
    def __init__(
        self,
        client: OpenAlexClient,
        endpoint: str,
        out_dir: Path,
        shard_size: int,
        select: list[str] | None = None,
    ):
        self.client = client
        self.endpoint = endpoint
        self.out_dir = out_dir
        self.shard_size = shard_size
        self.select = select
        self.total: int | None = None
        self.checkpoint = Checkpoint(out_dir / "_checkpoint.json")

    @property
    def label(self) -> str:
        if self.out_dir.parent.name == "works":
            return f"works/{self.out_dir.name}"
        return self.out_dir.name

    @property
    def done(self) -> bool:
        return bool(self.checkpoint.get("done"))

    @abstractmethod
    def pages(self, position: Any) -> Iterator[tuple[list[dict], Any]]:
        ...

    def progress(self, position: Any, records: int) -> int:
        return records

    def run(self) -> None:
        if self.done:
            log.info("%s: already complete, skipping", self.label)
            return
        try:
            self._download()
        except RestartRequired as reason:
            log.warning("%s: restarting from scratch (%s)", self.label, reason)
            ShardWriter(self.out_dir, self.shard_size).clear()
            self.checkpoint.reset()
            self._download()

    def _download(self) -> None:
        writer = ShardWriter(self.out_dir, self.shard_size, self.checkpoint.get("shards", 0))
        records = self.checkpoint.get("records", 0)
        position = self.checkpoint.get("position")
        bar = tqdm(
            desc=self.label, initial=self.progress(position, records), unit=" rec",
            unit_scale=True, dynamic_ncols=True, mininterval=1,
        )
        try:
            # Save the resume position each time a shard is safely on disk
            for batch, position in self.pages(position):
                records += len(batch)
                if writer.write(batch):
                    self.checkpoint.save(shards=writer.index, records=records, position=position)
                self._update_bar(bar, position, records)
            writer.commit()
        finally:
            writer.discard()
            bar.close()
        self.checkpoint.save(shards=writer.index, records=records, position=position, done=True)
        log.info("%s: complete with %s records", self.label, f"{records:,}")

    def params(self, filter_: str | None) -> dict[str, str]:
        params = {"filter": filter_} if filter_ else {}
        if self.select:
            params["select"] = ",".join(self.select)
        return params

    def _update_bar(self, bar: tqdm, position: Any, records: int) -> None:
        bar.total = self.total
        bar.n = min(self.progress(position, records), self.total or records)
        bar.set_postfix_str(f"${self.client.spent_usd:.2f} spent", refresh=False)
        bar.refresh()
