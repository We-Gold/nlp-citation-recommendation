import logging
from collections import defaultdict
from dataclasses import asdict, replace
from statistics import fmean
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from citerec.evaluation.cases import load_cases
from citerec.evaluation.metrics import parse_metric
from citerec.evaluation.runner import evaluate
from citerec.pipeline import Step
from citerec.retrieval.graph import Graph
from citerec.retrieval.walk import WalkRetriever
from citerec.steps.rrf import load_rrf_with_specter2
from citerec.utils import read_parquet

log = logging.getLogger(__name__)


class VerifyStep(Step):
    """Check whether each method's gain over a reference method is real, leak-free and not just popularity."""

    name = "verify"
    depends_on = ("baseline_eval",)
    per_split = True

    def params(self) -> dict[str, Any]:
        return {**asdict(self.config.verify), "methods": self.config.evaluation.methods, "metrics": self.config.evaluation.metrics}

    def outputs_valid(self) -> bool:
        return all((self.directory / name).exists() for name in ("comparisons.csv", "profile.csv"))

    def run(self) -> dict[str, Any]:
        settings = self.config.verify
        methods = self.config.evaluation.methods
        if settings.reference not in methods:
            raise ValueError(f"verify.reference {settings.reference!r} must be one of the evaluated methods: {', '.join(methods)}")

        results = pq.read_table(self.steps["baseline_eval"].directory / "results.parquet").to_pylist()
        metrics = [metric.name for metric in map(parse_metric, self.config.evaluation.metrics)]

        comparisons = compare(results, metrics, settings.reference, settings.resamples, settings.seed)
        write_csv(self.directory / "comparisons.csv", comparisons)
        log_comparisons(comparisons, settings.reference)

        profile = self._profile(results)
        write_csv(self.directory / "profile.csv", profile)
        log_profile(profile)

        leaks = sum(row["leaks"] for row in profile)
        if leaks:
            log.warning("verify: %d recommendations are the query itself or not published before it", leaks)

        counts = {"comparisons": len(comparisons), "leaks": leaks}
        if "walk" in methods and settings.walk_seeds:
            seeds = self._walk_seeds(results)
            write_csv(self.directory / "walk_seeds.csv", seeds)
            log_walk_seeds(seeds, metrics)
            counts["walk_seeds"] = len(seeds)
        return counts

    def _profile(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Per method: how popular its recommendations are, long-tail recall, and any leaked results."""

        settings = self.config.verify
        depth = settings.depth
        works = read_parquet(self.steps["preprocess"].works_path)
        queries = read_parquet(self.steps["eval_queries"].queries_path)

        connection = duckdb.connect()
        connection.register("results", pa.Table.from_pylist(
            [{"method": row["method"], "query": row["work_id"], "ranking": row["ranking"][:depth]} for row in results]
        ))
        connection.execute(f"""
            CREATE TEMP TABLE works AS
            SELECT work_id, cited_by_count AS citations, TRY_CAST(publication_date AS DATE) AS published FROM {works}
        """)

        # Split true citations at the long-tail citation count, measured over every query's citations
        connection.execute(f"""
            CREATE TEMP TABLE relevant AS
            SELECT queries.work_id AS query, cited.work_id, works.citations
            FROM {queries} queries, unnest(queries.relevant) AS cited(work_id)
            JOIN works USING (work_id)
        """)
        threshold = connection.execute(f"SELECT quantile_disc(citations, {settings.long_tail}) FROM relevant").fetchall()[0][0]

        rows = connection.execute(f"""
            WITH recommended AS (
                SELECT results.method, results.query, hit.work_id
                FROM results, unnest(results.ranking) AS hit(work_id)
            ),
            per_query AS (
                SELECT method, query, median(works.citations) AS median_citations
                FROM recommended JOIN works USING (work_id)
                GROUP BY ALL
            ),
            tail AS (
                SELECT method, results.query,
                       count(*) FILTER (WHERE list_contains(results.ranking, relevant.work_id)) / count(*) AS recall
                FROM results JOIN relevant ON relevant.query = results.query
                WHERE relevant.citations <= {threshold}
                GROUP BY ALL
            ),
            leaks AS (
                SELECT recommended.method,
                       count(*) FILTER (WHERE recommended.work_id = recommended.query
                                           OR hit.published IS NULL OR hit.published >= query_work.published) AS leaks
                FROM recommended
                JOIN works hit ON hit.work_id = recommended.work_id
                JOIN works query_work ON query_work.work_id = recommended.query
                GROUP BY ALL
            )
            SELECT per_query.method, avg(per_query.median_citations), any_value(tail_mean.recall), any_value(leaks.leaks)
            FROM per_query
            JOIN (SELECT method, avg(recall) AS recall FROM tail GROUP BY ALL) tail_mean USING (method)
            JOIN leaks USING (method)
            GROUP BY ALL ORDER BY 1
        """).fetchall()
        truth = connection.execute("""
            SELECT avg(median_citations) FROM (SELECT query, median(citations) AS median_citations FROM relevant GROUP BY ALL)
        """).fetchall()[0][0]
        connection.close()

        profile = [
            {"method": "true citations", "median_citations": truth, f"tail_recall@{depth}": None, "leaks": 0, "tail_max_citations": threshold}
        ]
        for method, median_citations, tail_recall, leaks in rows:
            profile.append({
                "method": method,
                "median_citations": median_citations,
                f"tail_recall@{depth}": tail_recall,
                "leaks": leaks,
                "tail_max_citations": threshold,
            })
        return profile

    def _walk_seeds(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Rerun the walk with other random seeds to see how much its scores move."""

        evaluation = self.config.evaluation
        metrics = [parse_metric(name) for name in evaluation.metrics]
        cases = load_cases(self.steps["eval_queries"].queries_path)

        walk_step = self.steps["walk"]
        rrf, specter2 = load_rrf_with_specter2(self.steps)
        graph = Graph(self.steps["graph"].directory, walk_step.relation_names(self.config.walk.relations))

        # Start from the scores baseline_eval already has for the configured seed
        runs = [{"seed": self.config.walk.seed, **mean_scores([row for row in results if row["method"] == "walk"], metrics)}]
        for seed in self.config.verify.walk_seeds:
            retriever = WalkRetriever(rrf, specter2, graph, replace(self.config.walk, seed=seed))
            runs.append({"seed": seed, **mean_scores(evaluate(retriever, cases, metrics, evaluation.batch_size), metrics)})
        return runs


def compare(results: list[dict[str, Any]], metrics: list[str], reference: str, resamples: int, seed: int) -> list[dict[str, Any]]:
    """Compare each method with the reference on the same queries, with a bootstrap interval and a sign-flip test."""

    by_method: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in results:
        by_method[row["method"]][row["work_id"]] = row

    baseline = by_method[reference]
    queries = sorted(baseline)
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(queries), size=(resamples, len(queries)))
    signs = rng.choice([-1.0, 1.0], size=(resamples, len(queries)))

    comparisons = []
    for method, rows in sorted(by_method.items()):
        if method == reference:
            continue

        for metric in metrics:
            ours = np.array([rows[query][metric] for query in queries])
            theirs = np.array([baseline[query][metric] for query in queries])
            differences = ours - theirs
            observed = differences.mean()

            # Bootstrap the mean difference, and test it against random sign flips
            low, high = np.percentile(differences[samples].mean(axis=1), [2.5, 97.5])
            flipped = np.abs((signs * differences).mean(axis=1))
            p_value = (np.sum(flipped >= abs(observed)) + 1) / (resamples + 1)

            years = defaultdict(list)
            for query, difference in zip(queries, differences):
                years[rows[query]["year"]].append(difference)

            comparisons.append({
                "method": method,
                "metric": metric,
                "reference": reference,
                "method_mean": ours.mean(),
                "reference_mean": theirs.mean(),
                "difference": observed,
                "ci_low": low,
                "ci_high": high,
                "p_value": p_value,
                "wins": int((differences > 0).sum()),
                "ties": int((differences == 0).sum()),
                "losses": int((differences < 0).sum()),
                "years_better": sum(fmean(values) > 0 for values in years.values()),
                "years": len(years),
            })
    return comparisons


def mean_scores(results: list[dict[str, Any]], metrics) -> dict[str, float]:
    """Average each metric over a method's results."""

    return {metric.name: fmean(row[metric.name] for row in results) for metric in metrics}


def write_csv(path, rows: list[dict[str, Any]]) -> None:
    pacsv.write_csv(pa.Table.from_pylist(rows), path)


def log_comparisons(comparisons: list[dict[str, Any]], reference: str) -> None:
    """Log each method's difference from the reference with its interval and p-value."""

    log.info("vs %s: %-12s %-13s %9s  %21s  %7s  %13s  %7s", reference, "method", "metric", "diff", "95% CI", "p", "win/tie/loss", "years")
    for row in comparisons:
        log.info(
            "vs %s: %-12s %-13s %+9.4f  [%+9.4f, %+9.4f]  %7.4f  %4d/%3d/%4d  %3d/%d",
            reference, row["method"], row["metric"], row["difference"], row["ci_low"], row["ci_high"], row["p_value"],
            row["wins"], row["ties"], row["losses"], row["years_better"], row["years"],
        )


def log_profile(profile: list[dict[str, Any]]) -> None:
    """Log how popular each method's recommendations are and its long-tail recall."""

    tail_key = next(key for key in profile[0] if key.startswith("tail_recall"))
    log.info("%-14s %17s  %15s  %5s   (long tail = cited at most %s times)", "method", "median citations", tail_key, "leaks", profile[0]["tail_max_citations"])
    for row in profile:
        tail = "" if row[tail_key] is None else f"{row[tail_key]:.4f}"
        log.info("%-14s %17.1f  %15s  %5d", row["method"], row["median_citations"], tail, row["leaks"])


def log_walk_seeds(runs: list[dict[str, Any]], metrics: list[str]) -> None:
    """Log the walk's scores under each random seed and how far they spread."""

    for run in runs:
        log.info("walk seed %-4d %s", run["seed"], "  ".join(f"{name}={run[name]:.4f}" for name in metrics))
    log.info("walk seed spread %s", "  ".join(f"{name}={max(r[name] for r in runs) - min(r[name] for r in runs):.4f}" for name in metrics))
