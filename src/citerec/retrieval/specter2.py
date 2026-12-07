import math
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tqdm import tqdm

from citerec.config import Specter2Config
from citerec.retrieval.base import Query, Retriever, days_since_epoch, publication_days
from citerec.utils import write_atomically

LEVELS = 255


class Specter2Encoder:
    """Turns paper titles and abstracts into normalized SPECTER2 embeddings."""

    def __init__(self, settings: Specter2Config):
        # Import torch lazily so status checks stay fast
        import torch
        from adapters import AutoAdapterModel
        from transformers import AutoTokenizer

        self.torch = torch
        self.device = torch.device(pick_device(torch) if settings.device == "auto" else settings.device)
        self.max_length = settings.max_length
        self.tokenizer = AutoTokenizer.from_pretrained(settings.model)

        # Load the base model with the proximity adapter
        self.model = AutoAdapterModel.from_pretrained(settings.model)
        self.model.load_adapter(settings.adapter, source="hf", load_as="proximity", set_active=True)
        self.model.eval().to(self.device)

    @property
    def dimensions(self) -> int:
        return self.model.config.hidden_size

    def text(self, title: str | None, abstract: str | None) -> str:
        """Join a title and abstract the way SPECTER2 was trained on them."""

        return f"{title or ''}{self.tokenizer.sep_token}{abstract or ''}"

    def encode(self, texts: list[str], batch_size: int, show_progress: bool = False) -> np.ndarray:
        """Embed texts into unit-length float32 vectors, returned in input order."""

        torch = self.torch
        embeddings = np.empty((len(texts), self.dimensions), dtype=np.float32)
        autocast = torch.autocast("cuda", dtype=torch.float16) if self.device.type == "cuda" else nullcontext()

        # Sort texts by length to reduce padding
        order = np.argsort([-len(text) for text in texts], kind="stable")
        batch_starts = range(0, len(texts), batch_size)

        for batch_start in tqdm(batch_starts, desc="batches", unit="batch", leave=False, disable=not show_progress):
            rows = order[batch_start : batch_start + batch_size]
            inputs = self.tokenizer(
                [texts[row] for row in rows],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_token_type_ids=False,
                return_tensors="pt",
            ).to(self.device)

            # Use the [CLS] token as the paper embedding
            with torch.inference_mode(), autocast:
                embeddings[rows] = self.model(**inputs).last_hidden_state[:, 0].float().cpu().numpy()

        # Normalize to unit length for cosine similarity
        return embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)


def build_embeddings(works_path: Path, directory: Path, settings: Specter2Config) -> int:
    """Embed every work into int8 shards, skipping shards already on disk, and return the shard count."""

    works = pq.ParquetFile(works_path)
    total_rows = works.metadata.num_rows
    shards = shard_count(total_rows, settings.shard_size)
    encoder = Specter2Encoder(settings)

    # Save the work_id of each row, since shards refer to works by position
    ids_path = directory / "work_ids.parquet"
    if not ids_path.exists():
        work_ids = works.read(columns=["work_id"])
        write_atomically(ids_path, lambda temporary: pq.write_table(work_ids, temporary))

    calibration = load_calibration(works, directory / "calibration.npz", encoder, settings)

    # Embed and quantize each missing shard
    for shard in tqdm(missing_shards(directory, shards), desc="shards", unit="shard"):
        start = shard * settings.shard_size
        rows = np.arange(start, min(start + settings.shard_size, total_rows))

        embeddings = encoder.encode(read_texts(works, rows, encoder.text), settings.batch_size, show_progress=True)
        codes = quantize(embeddings, calibration)
        write_atomically(shard_path(directory, shard), lambda temporary: np.save(temporary, codes))

    return shards


def load_calibration(works: pq.ParquetFile, path: Path, encoder: Specter2Encoder, settings: Specter2Config) -> dict[str, np.ndarray]:
    """Load the int8 quantization ranges, measuring them on a random sample the first time."""

    if not path.exists():
        # Sample calibration rows with a fixed seed
        total_rows = works.metadata.num_rows
        sample_size = min(settings.calibration_size, total_rows)
        sample_rows = np.sort(np.random.default_rng(0).choice(total_rows, size=sample_size, replace=False))

        sample = encoder.encode(read_texts(works, sample_rows, encoder.text), settings.batch_size, show_progress=True)
        calibration = calibrate(sample, settings.calibration_percentiles)
        write_atomically(path, lambda temporary: np.savez(temporary, **calibration))

    with np.load(path) as stored:
        return {key: stored[key] for key in stored.files}


def shard_count(total_rows: int, shard_size: int) -> int:
    """Number of shards needed to cover every work."""

    return math.ceil(total_rows / shard_size)


def shard_path(directory: Path, shard: int) -> Path:
    """File holding one shard's int8 embeddings."""

    return directory / f"shard-{shard:05d}.npy"


def missing_shards(directory: Path, shards: int) -> list[int]:
    """List the shards that haven't been written yet."""

    return [shard for shard in range(shards) if not shard_path(directory, shard).exists()]


def read_texts(
    works: pq.ParquetFile,
    rows: np.ndarray,
    format_text: Callable[[str | None, str | None], str],
) -> list[str]:
    """Read the title and abstract of the given (sorted) rows as model input text."""

    texts: list[str] = []
    group_start = 0

    # Read only the row groups containing the requested rows
    for group_index in range(works.metadata.num_row_groups):
        group_end = group_start + works.metadata.row_group(group_index).num_rows
        wanted = rows[(rows >= group_start) & (rows < group_end)] - group_start

        if len(wanted):
            group = works.read_row_group(group_index, columns=["title", "abstract"]).take(pa.array(wanted))
            titles = group["title"].to_pylist()
            abstracts = group["abstract"].to_pylist()
            texts.extend(format_text(title, abstract) for title, abstract in zip(titles, abstracts))

        group_start = group_end

    return texts


def calibrate(embeddings: np.ndarray, percentiles: tuple[float, float]) -> dict[str, np.ndarray]:
    """Measure the range of each dimension that int8 values should cover."""

    # Clip each range to percentiles to ignore outliers
    lower, upper = np.percentile(embeddings, percentiles, axis=0).astype(np.float32)
    return {"lower": lower, "scale": np.maximum(upper - lower, 1e-12) / LEVELS}


def quantize(embeddings: np.ndarray, calibration: dict[str, np.ndarray]) -> np.ndarray:
    """Compress float embeddings to int8 using the calibrated ranges."""

    levels = np.rint((embeddings - calibration["lower"]) / calibration["scale"])
    return (np.clip(levels, 0, LEVELS) - 128).astype(np.int8)


def dequantize(codes: np.ndarray, calibration: dict[str, np.ndarray]) -> np.ndarray:
    """Turn int8 codes back into approximate float embeddings."""

    return (codes.astype(np.float32) + 128) * calibration["scale"] + calibration["lower"]


class Specter2Retriever(Retriever):
    """Nearest-neighbor search over the int8 SPECTER2 embeddings.

    Queries must be works in the corpus, since their stored embeddings are used as the query vectors.
    """

    name = "specter2"

    def __init__(self, directory: Path, works_path: Path, chunk_rows: int = 200_000):
        self.work_ids = pq.read_table(directory / "work_ids.parquet").column("work_id").combine_chunks()
        self.codes = np.concatenate([np.load(shard) for shard in sorted(directory.glob("shard-*.npy"))])
        self.published = publication_days(pq.read_table(works_path, columns=["publication_date"]).column(0))
        self.chunk_rows = chunk_rows

        with np.load(directory / "calibration.npz") as stored:
            self.calibration = {key: stored[key] for key in stored.files}

    def search(self, queries: list[Query], depth: int) -> list[list[str]]:
        weights = self._query_weights(queries)
        cutoffs = np.array([days_since_epoch(query.published) for query in queries])
        best_scores = np.empty((len(queries), 0), dtype=np.float32)
        best_rows = np.empty((len(queries), 0), dtype=np.int64)

        # Score the corpus in chunks, keeping the best rows
        for chunk_start in range(0, len(self.codes), self.chunk_rows):
            chunk_end = min(chunk_start + self.chunk_rows, len(self.codes))
            scores = (self.codes[chunk_start:chunk_end].astype(np.float32) @ weights).T

            # Hide works published on or after each query's date
            visible = self.published[chunk_start:chunk_end][None, :] < cutoffs[:, None]
            scores[~visible] = -np.inf

            chunk_rows = np.broadcast_to(np.arange(chunk_start, chunk_end), scores.shape)
            best_scores, best_rows = keep_top(
                np.concatenate([best_scores, scores], axis=1),
                np.concatenate([best_rows, chunk_rows], axis=1),
                depth,
            )

        # Convert the best rows to ranked work_ids
        rankings = []
        for query_scores, query_rows in zip(best_scores, best_rows):
            order = np.argsort(-query_scores, kind="stable")
            found = query_rows[order][np.isfinite(query_scores[order])]
            rankings.append(self.work_ids.take(pa.array(found)).to_pylist())
        return rankings

    def rows(self, work_ids: list[str]) -> np.ndarray:
        """Find each work's row in the corpus, which every work must be in."""

        ids = pa.array(work_ids, type=pa.string())
        rows = pc.index_in(ids, value_set=self.work_ids)
        if rows.null_count:
            missing = pc.filter(ids, pc.is_null(rows)).to_pylist()
            raise ValueError(f"Works missing from the embeddings: {missing[:5]}")
        return rows.to_numpy().astype(np.int64)

    def embeddings(self, rows: np.ndarray) -> np.ndarray:
        """Load stored embeddings as unit-length float vectors."""

        vectors = dequantize(self.codes[rows], self.calibration)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def _query_weights(self, queries: list[Query]) -> np.ndarray:
        """Build one scoring column per query from its stored embedding."""

        vectors = self.embeddings(self.rows([query.work_id for query in queries]))

        # Fold the int8 scale into the query vectors
        return (vectors * self.calibration["scale"]).T.astype(np.float32)


def keep_top(scores: np.ndarray, rows: np.ndarray, depth: int) -> tuple[np.ndarray, np.ndarray]:
    """Keep the `depth` highest-scoring rows for each query, in no particular order."""

    if scores.shape[1] <= depth:
        return scores, rows

    top = np.argpartition(-scores, depth - 1, axis=1)[:, :depth]
    return np.take_along_axis(scores, top, axis=1), np.take_along_axis(rows, top, axis=1)


def pick_device(torch) -> str:
    """Use the fastest available device: CUDA, then Apple's MPS, then CPU."""

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
