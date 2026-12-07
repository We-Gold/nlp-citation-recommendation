from abc import abstractmethod
from dataclasses import asdict, replace
from typing import Any

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from citerec.config import Config, SweepConfig
from citerec.evaluation.cases import load_cases
from citerec.evaluation.metrics import parse_metric
from citerec.evaluation.runner import evaluate, summarize
from citerec.pipeline import Step
from citerec.retrieval.base import Query, Retriever
from citerec.retrieval.graph import Graph, LoadedRelation
from citerec.retrieval.rrf import RrfRetriever
from citerec.retrieval.seed_refs import SeedRefsRetriever
from citerec.retrieval.specter2 import Specter2Retriever
from citerec.retrieval.walk import WalkRetriever
from citerec.steps.baseline_eval import log_summary
from citerec.steps.rrf import load_rrf_with_specter2


class SweepStep(Step):
    """Score several settings of one RRF-seeded method on one query set, meant for the tune split."""

    per_split = True
    method: str

    @abstractmethod
    def base(self) -> Any:
        """The method's configured settings, which every variant starts from."""

    @abstractmethod
    def sweep(self) -> SweepConfig:
        """The variants to compare."""

    @abstractmethod
    def build(self, seeds: RrfRetriever, specter2: Specter2Retriever, variants: dict[str, Any]) -> dict[str, Retriever]:
        """Create one retriever per variant, sharing whatever they can load once."""

    def params(self) -> dict[str, Any]:
        return {
            "base": asdict(self.base()),
            "variants": [asdict(settings) for settings in self.variants().values()],
            "metrics": self.config.evaluation.metrics,
        }

    def outputs_valid(self) -> bool:
        return all((self.directory / name).exists() for name in ("results.parquet", "summary.csv"))

    def variants(self) -> dict[str, Any]:
        """The base settings plus each configured variant, all with the sweep's fixed settings."""

        base = merged(self.base(), self.sweep().fixed)
        variants = {"base": base}
        for variant in self.sweep().variants:
            overrides = dict(variant)
            name = overrides.pop("name")
            variants[name] = merged(base, overrides)
        return variants

    def run(self) -> dict[str, Any]:
        settings = self.config.evaluation
        cases = load_cases(self.steps["eval_queries"].queries_path)
        metrics = [parse_metric(name) for name in settings.metrics]
        variants = self.variants()

        # Fetch RRF seeds once per query at the most any variant asks for
        rrf, specter2 = load_rrf_with_specter2(self.steps)
        seeds = CachedSeeds(rrf, max(variant.seeds for variant in variants.values()))

        results = []
        for name, retriever in self.build(seeds, specter2, variants).items():
            retriever.name = f"{self.method}:{name}"
            results.extend(evaluate(retriever, cases, metrics, settings.batch_size))

        pq.write_table(pa.Table.from_pylist(results), self.directory / "results.parquet")
        summary = summarize(results, metrics)
        pacsv.write_csv(pa.Table.from_pylist(summary), self.directory / "summary.csv")

        log_summary(summary, [metric.name for metric in metrics])
        return {"queries": len(cases), "variants": len(variants)}


class WalkSweepStep(SweepStep):
    """Compare walk settings, to choose the final walk."""

    name = "walk_sweep"
    depends_on = ("eval_queries", "graph", "rrf", "specter2", "walk")
    method = "walk"

    def base(self) -> Any:
        return self.config.walk

    def sweep(self) -> SweepConfig:
        return self.config.walk_sweep

    def build(self, seeds: RrfRetriever, specter2: Specter2Retriever, variants: dict[str, Any]) -> dict[str, Retriever]:
        # Load every relation any variant uses, once
        graph_step = self.steps["graph"]
        names = sorted({name for variant in variants.values() for name in graph_step.relation_names(variant.relations)})
        graph = Graph(graph_step.directory, names)
        return {name: WalkRetriever(seeds, specter2, graph, variant) for name, variant in variants.items()}


class SeedRefsSweepStep(SweepStep):
    """Compare seed-vote settings: how many seeds, how votes are split, and whether they take a second hop."""

    name = "seed_refs_sweep"
    depends_on = ("eval_queries", "graph", "rrf", "specter2", "seed_refs")
    method = "seed_refs"

    def base(self) -> Any:
        return self.config.seed_refs

    def sweep(self) -> SweepConfig:
        return self.config.seed_refs_sweep

    def build(self, seeds: RrfRetriever, specter2: Specter2Retriever, variants: dict[str, Any]) -> dict[str, Retriever]:
        directory = self.steps["graph"].directory
        cites, cited_by = LoadedRelation(directory, "cites"), LoadedRelation(directory, "cited_by")
        return {name: SeedRefsRetriever(seeds, specter2, cites, cited_by, variant) for name, variant in variants.items()}


class PprSweepStep(SweepStep):
    """Compare PageRank settings: push alone or with walks, the stop chance, the push depth and the relations."""

    name = "ppr_sweep"
    depends_on = ("eval_queries", "graph", "rrf", "specter2", "ppr")
    method = "ppr"

    def __init__(self, config: Config, steps: dict[str, Step]):
        super().__init__(config, steps)
        # Learn the relation weights first if any variant uses them
        if any(settings.get("relations") == "learned" for settings in (asdict(config.ppr), *config.ppr_sweep.variants)):
            self.depends_on = (*self.depends_on, "relation_weights")

    def base(self) -> Any:
        return self.steps["ppr"].settings()

    def variants(self) -> dict[str, Any]:
        return {name: self.steps["ppr"].settings(settings) for name, settings in super().variants().items()}

    def sweep(self) -> SweepConfig:
        return self.config.ppr_sweep

    def build(self, seeds: RrfRetriever, specter2: Specter2Retriever, variants: dict[str, Any]) -> dict[str, Retriever]:
        # Import torch lazily so status checks stay fast
        from citerec.retrieval.ppr import PprGraph, PprRetriever

        # Put every relation any variant uses on the device once
        graph_step = self.steps["graph"]
        names = sorted({name for variant in variants.values() for name in graph_step.relation_names(variant.relations)})
        graph = PprGraph(Graph(graph_step.directory, names), specter2.published, self.base().device)
        return {name: PprRetriever(seeds, specter2, graph, variant) for name, variant in variants.items()}


def merged(settings: Any, overrides: dict[str, Any]) -> Any:
    """Override settings, merging tables such as relations into the existing ones."""

    overrides = {key: {**getattr(settings, key), **value} if isinstance(value, dict) else value for key, value in overrides.items()}
    return replace(settings, **overrides)


class CachedSeeds(RrfRetriever):
    """RRF results fetched once per query at the deepest depth any variant needs, then reused."""

    def __init__(self, rrf: RrfRetriever, depth: int):
        super().__init__(rrf.sources, rrf.k, rrf.candidate_depth)
        self.depth = depth
        self.cache: dict[str, list[tuple[str, float]]] = {}

    def search_scored(self, queries: list[Query], depth: int) -> list[list[tuple[str, float]]]:
        missing = [query for query in queries if query.work_id not in self.cache]
        if missing:
            for query, ranking in zip(missing, super().search_scored(missing, self.depth)):
                self.cache[query.work_id] = ranking
        return [self.cache[query.work_id][:depth] for query in queries]
