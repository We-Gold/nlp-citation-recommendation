import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PathsConfig:
    tables: Path = Path("data/processed")
    output: Path = Path("data/processed/pipeline")


@dataclass(frozen=True)
class PreprocessConfig:
    filter_citing_side: bool = True
    threads: int = 8


@dataclass(frozen=True)
class Bm25Config:
    tokenizer: str = "en_stem"
    index_option: str = "freq"
    heap_mb: int = 2048
    threads: int = 4
    batch_size: int = 10_000


@dataclass(frozen=True)
class Specter2Config:
    model: str = "allenai/specter2_base"
    adapter: str = "allenai/specter2"
    max_length: int = 512
    batch_size: int = 64
    shard_size: int = 100_000
    calibration_size: int = 50_000
    calibration_percentiles: tuple[float, float] = (0.1, 99.9)
    device: str = "auto"


@dataclass(frozen=True)
class EvaluationConfig:
    year_start: int = 2000
    year_end: int = 2025
    per_year: int = 20
    min_relevant: int = 5
    seed: int = 0
    methods: tuple[str, ...] = ("bm25", "specter2")
    metrics: tuple[str, ...] = ("recall@30", "precision@15", "map@30", "ndcg@30")
    batch_size: int = 64


@dataclass(frozen=True)
class GraphCoverageConfig:
    seed_methods: tuple[str, ...] = ("bm25", "specter2")
    seed_depth: int = 20
    max_hops: int = 3
    # Relations to step through, combined with "+": references, cited_by, authors, venue
    relations: tuple[str, ...] = (
        "references",
        "cited_by",
        "references+cited_by",
        "authors",
        "references+authors",
        "references+cited_by+authors",
        "venue",
    )
    # Stop growing a subgraph once it holds this many works
    max_nodes: int = 500_000


@dataclass(frozen=True)
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    bm25: Bm25Config = field(default_factory=Bm25Config)
    specter2: Specter2Config = field(default_factory=Specter2Config)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    graph_coverage: GraphCoverageConfig = field(default_factory=GraphCoverageConfig)
    sample: int | None = None

    @classmethod
    def load(cls, path: Path, sample: int | None = None) -> "Config":
        """Read settings from a TOML file, using defaults for anything it leaves out."""

        raw = tomllib.loads(path.read_text()) if path.exists() else {}

        return cls(
            paths=PathsConfig(**{key: Path(value) for key, value in raw.get("paths", {}).items()}),
            preprocess=PreprocessConfig(**section(raw, "preprocess")),
            bm25=Bm25Config(**section(raw, "bm25")),
            specter2=Specter2Config(**section(raw, "specter2")),
            evaluation=EvaluationConfig(**section(raw, "evaluation")),
            graph_coverage=GraphCoverageConfig(**section(raw, "graph_coverage")),
            sample=sample,
        )

    @property
    def output_dir(self) -> Path:
        """Folder for step outputs, kept separate for sample runs."""

        if self.sample is None:
            return self.paths.output
        return self.paths.output.with_name(f"{self.paths.output.name}-sample-{self.sample}")


def section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    """Read one TOML table, turning lists into tuples to match the frozen dataclasses."""

    return {key: tuple(value) if isinstance(value, list) else value for key, value in raw.get(name, {}).items()}
