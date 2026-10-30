import gzip
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import IO, Any

SHARD_GLOB = "part-*.jsonl.gz"


class ShardWriter:
    def __init__(self, directory: Path, shard_size: int, start_index: int = 0):
        self.directory = directory
        self.shard_size = shard_size
        self.index = start_index
        self._file: IO[str] | None = None
        self._count = 0
        directory.mkdir(parents=True, exist_ok=True)

        # Remove partial shards left behind by an interrupted run
        for stale in directory.glob("*.tmp"):
            stale.unlink()

    @property
    def _tmp_path(self) -> Path:
        return self.directory / f"part-{self.index:05d}.jsonl.gz.tmp"

    def write(self, records: list[dict]) -> bool:
        if self._file is None:
            self._file = gzip.open(self._tmp_path, "wt", encoding="utf-8")
        for record in records:
            self._file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._count += len(records)
        if self._count >= self.shard_size:
            self.commit()
            return True
        return False

    def commit(self) -> None:
        if self._file is None:
            return
        self._file.close()
        self._tmp_path.rename(self._tmp_path.with_suffix(""))
        self._file = None
        self._count = 0
        self.index += 1

    def discard(self) -> None:
        if self._file is not None:
            self._file.close()
            self._tmp_path.unlink()
            self._file = None
            self._count = 0

    def clear(self) -> None:
        self.discard()
        for shard in self.directory.glob(SHARD_GLOB):
            shard.unlink()
        self.index = 0


class Checkpoint:
    def __init__(self, path: Path):
        self.path = path
        self.state: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}

    def get(self, key: str, default: Any = None) -> Any:
        return self.state.get(key, default)

    def save(self, **updates: Any) -> None:
        self.state.update(updates)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2))
        tmp.rename(self.path)

    def reset(self) -> None:
        self.state = {}
        self.path.unlink(missing_ok=True)


def iter_records(directory: Path) -> Iterator[dict]:
    for shard in sorted(directory.rglob(SHARD_GLOB)):
        with gzip.open(shard, "rt", encoding="utf-8") as file:
            for line in file:
                yield json.loads(line)


def write_ids(path: Path, ids: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(sorted(ids)) + "\n")
    tmp.rename(path)


def read_ids(path: Path) -> list[str]:
    return [line for line in path.read_text().splitlines() if line]
