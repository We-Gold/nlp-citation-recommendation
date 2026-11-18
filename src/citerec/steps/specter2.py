from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from citerec.pipeline import RetrieverStep
from citerec.retrieval.specter2 import Specter2Retriever, build_embeddings, missing_shards, shard_count


class Specter2Step(RetrieverStep):
    """Embed every work's title and abstract with SPECTER2, stored as resumable int8 shards."""

    name = "specter2"
    depends_on = ("preprocess",)

    @property
    def works_path(self) -> Path:
        return self.steps["preprocess"].works_path

    def params(self) -> dict[str, Any]:
        settings = self.config.specter2
        return {
            "model": settings.model,
            "adapter": settings.adapter,
            "max_length": settings.max_length,
            "shard_size": settings.shard_size,
            "calibration_size": settings.calibration_size,
            "calibration_percentiles": settings.calibration_percentiles,
        }

    def outputs_valid(self) -> bool:
        manifest = self.manifest()
        return manifest is not None and not missing_shards(self.directory, manifest["counts"]["shards"])

    def progress(self) -> str | None:
        if not self.works_path.exists():
            return None

        shards = shard_count(pq.ParquetFile(self.works_path).metadata.num_rows, self.config.specter2.shard_size)
        finished = shards - len(missing_shards(self.directory, shards))
        return f"{finished}/{shards} shards" if finished else None

    def run(self) -> dict[str, Any]:
        shards = build_embeddings(self.works_path, self.directory, self.config.specter2)
        return {"works": pq.ParquetFile(self.works_path).metadata.num_rows, "shards": shards}

    def retriever(self) -> Specter2Retriever:
        return Specter2Retriever(self.directory, self.works_path)
