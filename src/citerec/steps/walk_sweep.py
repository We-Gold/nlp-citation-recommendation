from dataclasses import asdict, replace
from typing import Any

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from citerec.config import WalkConfig
from citerec.evaluation.cases import load_cases
from citerec.evaluation.metrics import parse_metric
from citerec.evaluation.runner import evaluate, summarize
from citerec.pipeline import Step
from citerec.retrieval.base import Query
from citerec.retrieval.graph import Graph
from citerec.retrieval.rrf import RrfRetriever
from citerec.retrieval.walk import WalkRetriever
from citerec.steps.baseline_eval import log_summary
from citerec.steps.rrf import load_rrf_with_specter2


class WalkSweepStep(Step):
    """Score several walk settings on one query set, meant for the tune split, to choose the final walk."""

    name = "walk_sweep"
    depends_on = ("eval_queries", "graph", "rrf", "specter2", "walk")
    per_split = True

    def params(self) -> dict[str, Any]:
        return {
            "base": asdict(self.config.walk),
            "variants": [asdict(settings) for settings in self.variants().values()],
            "metrics": self.config.evaluation.metrics,
        }

    def outputs_valid(self) -> bool:
        return all((self.directory / name).exists() for name in ("results.parquet", "summary.csv"))

    def variants(self) -> dict[str, WalkConfig]:
        """The base walk plus each configured variant, with relation weights merged into the base."""

        base = self.config.walk
        variants = {"base": base}
        for variant in self.config.walk_sweep.variants:
            overrides = dict(variant)
            name = overrides.pop("name")
            relations = {**base.relations, **overrides.pop("relations", {})}
            variants[name] = replace(base, relations=relations, **overrides)
        return variants

    def run(self) -> dict[str, Any]:
        settings = self.config.evaluation
        cases = load_cases(self.steps["eval_queries"].queries_path)
        metrics = [parse_metric(name) for name in settings.metrics]
        variants = self.variants()

        # Load everything once, with every relation any variant uses
        rrf, specter2 = load_rrf_with_specter2(self.steps)
        seeds = CachedSeeds(rrf, max(variant.seeds for variant in variants.values()))
        walk_step = self.steps["walk"]
        names = sorted({name for variant in variants.values() for name in walk_step.relation_names(variant.relations)})
        graph = Graph(self.steps["graph"].directory, names)

        results = []
        for name, variant in variants.items():
            retriever = WalkRetriever(seeds, specter2, graph, variant)
            retriever.name = f"walk:{name}"
            results.extend(evaluate(retriever, cases, metrics, settings.batch_size))

        pq.write_table(pa.Table.from_pylist(results), self.directory / "results.parquet")
        summary = summarize(results, metrics)
        pacsv.write_csv(pa.Table.from_pylist(summary), self.directory / "summary.csv")

        log_summary(summary, [metric.name for metric in metrics])
        return {"queries": len(cases), "variants": len(variants)}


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
