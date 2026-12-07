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
class RrfConfig:
    k: int = 60
    sources: tuple[str, ...] = ("bm25", "specter2")
    candidate_depth: int = 1000


@dataclass(frozen=True)
class GraphConfig:
    threads: int = 8


# Chance of following each relation when a walk leaves a work, before renormalizing over the ones it has
DEFAULT_RELATIONS = {
    "cites": 0.30,
    "cited_by": 0.15,
    "related": 0.15,
    "author": 0.15,
    "keyword": 0.10,
    "venue": 0.05,
    "topic": 0.05,
    "institution": 0.03,
    "funder": 0.02,
}


@dataclass(frozen=True)
class WalkConfig:
    seeds: int = 50
    walks: int = 4000
    restart: float = 0.15
    max_steps: int = 40
    temperature: float = 0.1
    max_tries: int = 16
    seed: int = 0
    # Ranks works by visits × exp(relevance × cosine to the query); 0 ranks by visits alone
    relevance: float = 0.0
    relations: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_RELATIONS))


@dataclass(frozen=True)
class SeedRefsConfig:
    seeds: int = 50
    # Weight of a seed's vote for itself, relative to its votes for the works it cites
    self_vote: float = 1.0
    # Divide a work's vote among its references by (reference count) ** normalize: 0 = no split, 1 = even split
    normalize: float = 0.0
    # Weights of second-hop votes: works the seeds' references cite, and works cited alongside a seed
    references_of_references: float = 0.0
    cocitation: float = 0.0


@dataclass(frozen=True)
class PprConfig:
    seeds: int = 50
    # Chance a walk stops at each work it reaches
    alpha: float = 0.2
    # Push a node's leftover mass while it's above r_max times its link count; smaller pushes further
    r_max: float = 1e-6
    # Random walks that estimate where the leftover mass ends up; 0 ranks by pushed mass alone
    walks: int = 10_000
    max_steps: int = 40
    # Weight each seed's starting mass by RRF score × (reference count) ** seed_degree; 0 = RRF score alone
    seed_degree: float = 0.0
    # Each seed's own score is seed_mass × alpha × its RRF share, in place of the mass it keeps by stopping
    # where it starts; 1 with seed_degree = 0 is plain PageRank, 0 scores seeds only by what reaches them
    seed_mass: float = 1.0
    seed: int = 0
    # "auto" uses CUDA when there is a GPU, else the CPU
    device: str = "auto"
    # Relation weights, or "learned" for the weights and settings relation_weights fits on the train split
    relations: dict[str, float] | str = field(default_factory=lambda: dict(DEFAULT_RELATIONS))


@dataclass(frozen=True)
class RelationWeightsConfig:
    # Train papers per year to fit on
    queries_per_year: int = 20
    # Each trial is scored by this metric, and a change is kept only if it gains at least min_gain
    metric: str = "recall@30"
    min_gain: float = 0.001
    # Passes over the relations, each trying every factor on one weight at a time
    rounds: int = 1
    factors: tuple[float, ...] = (0.0, 0.5, 2.0)
    # Values to try for each of these [ppr] settings, one setting at a time after the relations
    settings: dict[str, Any] = field(default_factory=lambda: {
        "seed_mass": (0.0, 0.05, 0.1, 0.25, 0.5),
        "seed_degree": (0.0, 0.5, 0.75, 1.0),
        "alpha": (0.1, 0.2, 0.3),
    })
    # PageRank settings while fitting, over the rest of [ppr]
    fixed: dict[str, Any] = field(default_factory=lambda: {"walks": 0, "r_max": 1e-5})


@dataclass(frozen=True)
class RerankConfig:
    # Train papers per year to learn from
    queries_per_year: int = 40
    # Candidates: the top pool_depth works from ppr and from seed_refs, plus the top rrf_depth from RRF
    pool_depth: int = 500
    rrf_depth: int = 100
    # Every holdout_every-th train paper is held out to stop training once its nDCG@30 stops improving
    holdout_every: int = 5
    # LightGBM LambdaMART settings
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_data_in_leaf: int = 50
    rounds: int = 1000
    early_stopping: int = 50
    seed: int = 0


@dataclass(frozen=True)
class VerifyConfig:
    reference: str = "rrf"
    # Recommendations per paper that the popularity and long-tail checks look at
    depth: int = 30
    resamples: int = 10_000
    seed: int = 0
    # Share of true citations, by citation count, that count as long-tail
    long_tail: float = 0.5
    # Extra walk seeds to rerun, measuring how much the scores move between random runs
    walk_seeds: tuple[int, ...] = (1, 2)


@dataclass(frozen=True)
class SweepConfig:
    # Each variant names itself and overrides the method's settings; table settings such as relations are merged
    variants: tuple[dict[str, Any], ...] = ()
    # Settings applied to the base and every variant, such as cheaper settings while tuning
    fixed: dict[str, Any] = field(default_factory=dict)


# Query sets drawn from one shuffled order per year, test first, so they never overlap
DEFAULT_SPLITS = {"test": 20, "tune": 20, "train": 100}


@dataclass(frozen=True)
class EvaluationConfig:
    year_start: int = 2000
    year_end: int = 2025
    splits: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_SPLITS))
    min_relevant: int = 5
    seed: int = 0
    methods: tuple[str, ...] = ("bm25", "specter2", "rrf")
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
    rrf: RrfConfig = field(default_factory=RrfConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    walk: WalkConfig = field(default_factory=WalkConfig)
    seed_refs: SeedRefsConfig = field(default_factory=SeedRefsConfig)
    ppr: PprConfig = field(default_factory=PprConfig)
    relation_weights: RelationWeightsConfig = field(default_factory=RelationWeightsConfig)
    rerank: RerankConfig = field(default_factory=RerankConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    graph_coverage: GraphCoverageConfig = field(default_factory=GraphCoverageConfig)
    verify: VerifyConfig = field(default_factory=VerifyConfig)
    walk_sweep: SweepConfig = field(default_factory=SweepConfig)
    seed_refs_sweep: SweepConfig = field(default_factory=SweepConfig)
    ppr_sweep: SweepConfig = field(default_factory=SweepConfig)
    sample: int | None = None
    split: str = "test"

    @classmethod
    def load(cls, path: Path, sample: int | None = None, split: str = "test") -> "Config":
        """Read settings from a TOML file, using defaults for anything it leaves out."""

        raw = tomllib.loads(path.read_text()) if path.exists() else {}

        return cls(
            paths=PathsConfig(**{key: Path(value) for key, value in raw.get("paths", {}).items()}),
            preprocess=PreprocessConfig(**section(raw, "preprocess")),
            bm25=Bm25Config(**section(raw, "bm25")),
            specter2=Specter2Config(**section(raw, "specter2")),
            rrf=RrfConfig(**section(raw, "rrf")),
            graph=GraphConfig(**section(raw, "graph")),
            walk=WalkConfig(**section(raw, "walk")),
            seed_refs=SeedRefsConfig(**section(raw, "seed_refs")),
            ppr=PprConfig(**section(raw, "ppr")),
            relation_weights=RelationWeightsConfig(**section(raw, "relation_weights")),
            rerank=RerankConfig(**section(raw, "rerank")),
            evaluation=EvaluationConfig(**section(raw, "evaluation")),
            graph_coverage=GraphCoverageConfig(**section(raw, "graph_coverage")),
            verify=VerifyConfig(**section(raw, "verify")),
            walk_sweep=SweepConfig(**section(raw, "walk_sweep")),
            seed_refs_sweep=SweepConfig(**section(raw, "seed_refs_sweep")),
            ppr_sweep=SweepConfig(**section(raw, "ppr_sweep")),
            sample=sample,
            split=split,
        )

    def split_range(self) -> tuple[int, int]:
        """Ranks (offset, count) per year that this run's query set takes, test first."""

        splits = self.evaluation.splits
        if self.split not in splits:
            raise ValueError(f"Unknown split {self.split!r}; choose from {', '.join(splits)}")

        # Sample runs only have room for `sample` papers per year
        sizes = {name: size if self.sample is None else min(size, self.sample) for name, size in splits.items()}
        order = ["test", *(name for name in splits if name != "test")] if "test" in splits else list(splits)

        offset = 0
        for name in order:
            if name == self.split:
                return offset, sizes[name]
            offset += sizes[name]
        raise AssertionError("unreachable")

    @property
    def output_dir(self) -> Path:
        """Folder for step outputs, kept separate for sample runs."""

        if self.sample is None:
            return self.paths.output
        return self.paths.output.with_name(f"{self.paths.output.name}-sample-{self.sample}")


def section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    """Read one TOML table, turning lists into tuples to match the frozen dataclasses."""

    return {key: tuple(value) if isinstance(value, list) else value for key, value in raw.get(name, {}).items()}
