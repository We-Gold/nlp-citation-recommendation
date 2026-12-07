import logging
from collections import defaultdict
from statistics import fmean, median
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
from tqdm import tqdm

from citerec.evaluation.graph import RELATIONS, WorkGraph
from citerec.pipeline import Step
from citerec.retrieval.base import days_since_epoch

log = logging.getLogger(__name__)


class GraphCoverageStep(Step):
    """Measure how many real citations lie within a few hops of each method's top results, by citations, authors or venues."""

    name = "graph_coverage"
    depends_on = ("preprocess", "eval_queries", "baseline_eval")
    per_split = True

    def params(self) -> dict[str, Any]:
        settings = self.config.graph_coverage
        return {
            "seed_methods": settings.seed_methods,
            "seed_depth": settings.seed_depth,
            "max_hops": settings.max_hops,
            "relations": settings.relations,
            "max_nodes": settings.max_nodes,
        }

    def outputs_valid(self) -> bool:
        return all((self.directory / name).exists() for name in ("results.parquet", "summary.csv"))

    def run(self) -> dict[str, Any]:
        settings = self.config.graph_coverage
        self._check_settings()

        queries = pq.read_table(self.steps["eval_queries"].queries_path).to_pylist()
        rankings = self._load_rankings()

        preprocess = self.steps["preprocess"]
        graph = WorkGraph(
            preprocess.works_path,
            preprocess.directory / "work_references.parquet",
            self.config.paths.tables / "work_authorships.parquet",
            {name for combination in settings.relations for name in combination.split("+")},
        )
        sizes = ", ".join(f"{key}={value:,}" for key, value in graph.sizes.items())
        log.info("graph: works=%s, %s", f"{len(graph.work_ids):,}", sizes)

        # Look up every work the experiment touches in one pass
        needed = {work_id for query in queries for work_id in query["relevant"]}
        needed.update(work_id for ranking in rankings.values() for work_id in ranking)
        nodes = graph.lookup(sorted(needed))

        # Seed each paper's subgraph with each method's top results, and with all of them together
        seed_sets = {method: method for method in settings.seed_methods}
        if len(settings.seed_methods) > 1:
            seed_sets["+".join(settings.seed_methods)] = None

        results = []
        for query in tqdm(queries, desc="graph_coverage", unit="paper"):
            relevant = np.array(sorted(nodes[work_id] for work_id in query["relevant"]), dtype=np.int64)
            cutoff = days_since_epoch(query["published"])

            for seed_name, method in seed_sets.items():
                methods = [method] if method else settings.seed_methods
                seed_ids = {work_id for name in methods for work_id in rankings[(name, query["work_id"])][: settings.seed_depth]}
                seeds = np.array(sorted(nodes[work_id] for work_id in seed_ids), dtype=np.int64)

                for combination in settings.relations:
                    relations = tuple(combination.split("+"))
                    layers = graph.expand(seeds, relations, settings.max_hops, cutoff, settings.max_nodes)
                    for hops, (reached, capped) in enumerate(layers):
                        hits = int(np.isin(relevant, reached, assume_unique=True).sum())
                        results.append({
                            "seeds": seed_name,
                            "relations": combination,
                            "hops": hops,
                            "capped": capped,
                            "work_id": query["work_id"],
                            "year": query["year"],
                            "relevant": len(relevant),
                            "size": len(reached),
                            "hits": hits,
                            "coverage": hits / len(relevant),
                        })

        pq.write_table(pa.Table.from_pylist(results), self.directory / "results.parquet")
        summary = summarize(results)
        pacsv.write_csv(pa.Table.from_pylist(summary), self.directory / "summary.csv")
        log_summary(summary)

        return {"queries": len(queries), "seed_sets": len(seed_sets), "rows": len(results)}

    def _check_settings(self) -> None:
        """Make sure the baseline rankings are deep enough and the requested methods and relations exist."""

        settings = self.config.graph_coverage
        evaluation = self.config.evaluation

        unknown = [method for method in settings.seed_methods if method not in evaluation.methods]
        if unknown:
            raise ValueError(f"Seed methods {unknown} weren't run by baseline_eval ({', '.join(evaluation.methods)})")

        bad = [combination for combination in settings.relations if not set(combination.split("+")) <= set(RELATIONS)]
        if bad:
            raise ValueError(f"Unknown relations {bad}; combine {', '.join(RELATIONS)} with '+'")

        stored = max(int(name.partition("@")[2]) for name in evaluation.metrics)
        if settings.seed_depth > stored:
            raise ValueError(f"seed_depth {settings.seed_depth} exceeds the {stored} results baseline_eval keeps")

    def _load_rankings(self) -> dict[tuple[str, str], list[str]]:
        """Read each method's ranking for each paper from the baseline evaluation."""

        table = pq.read_table(self.steps["baseline_eval"].directory / "results.parquet", columns=["method", "work_id", "ranking"])
        return {(row["method"], row["work_id"]): row["ranking"] for row in table.to_pylist()}


def summarize(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Average coverage and subgraph size for each seed set, relation combination and hop count."""

    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        groups[(result["seeds"], result["relations"], result["hops"])].append(result)

    summary = []
    for (seeds, relations, hops), members in groups.items():
        sizes = [member["size"] for member in members]
        summary.append({
            "seeds": seeds,
            "relations": relations,
            "hops": hops,
            "papers": len(members),
            "capped": fmean(member["capped"] for member in members),
            "coverage": fmean(member["coverage"] for member in members),
            "any_hit": fmean(member["hits"] > 0 for member in members),
            "hits": fmean(member["hits"] for member in members),
            "size_mean": fmean(sizes),
            "size_median": median(sizes),
            "size_p90": float(np.percentile(sizes, 90)),
            "hit_rate": fmean(member["hits"] / member["size"] if member["size"] else 0.0 for member in members),
        })

    return sorted(summary, key=lambda row: (row["seeds"], row["relations"], row["hops"]))


def log_summary(summary: list[dict[str, Any]]) -> None:
    """Log coverage against subgraph size as a small table."""

    log.info(
        "%-16s %-30s %4s  %8s  %7s  %10s  %10s  %10s  %6s",
        "seeds", "relations", "hops", "coverage", "any_hit", "size_med", "size_p90", "hit_rate", "capped",
    )
    for row in summary:
        log.info(
            "%-16s %-30s %4d  %8.4f  %7.3f  %10.0f  %10.0f  %10.5f  %6.3f",
            row["seeds"], row["relations"], row["hops"], row["coverage"], row["any_hit"],
            row["size_median"], row["size_p90"], row["hit_rate"], row["capped"],
        )
