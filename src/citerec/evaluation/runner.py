from collections import defaultdict
from statistics import fmean
from typing import Any

from tqdm import tqdm

from citerec.evaluation.cases import EvalCase
from citerec.evaluation.metrics import Metric
from citerec.retrieval.base import Retriever


def evaluate(retriever: Retriever, cases: list[EvalCase], metrics: list[Metric], batch_size: int) -> list[dict[str, Any]]:
    """Run a retriever on every case and score its rankings with each metric."""

    depth = max(metric.depth for metric in metrics)
    results = []

    for batch_start in tqdm(range(0, len(cases), batch_size), desc=retriever.name, unit="batch"):
        batch = cases[batch_start : batch_start + batch_size]
        rankings = retriever.search([case.query for case in batch], depth)

        # Record each paper's ranking alongside its scores
        for case, ranking in zip(batch, rankings):
            result = {
                "method": retriever.name,
                "work_id": case.query.work_id,
                "year": case.year,
                "relevant": len(case.relevant),
                "ranking": ranking,
            }
            result.update({metric.name: metric.score(ranking, case.relevant) for metric in metrics})
            results.append(result)

    return results


def summarize(results: list[dict[str, Any]], metrics: list[Metric]) -> list[dict[str, Any]]:
    """Average each metric per method, across all years and within each year."""

    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        groups[(result["method"], "all")].append(result)
        groups[(result["method"], str(result["year"]))].append(result)

    summary = []
    for (method, scope), members in groups.items():
        row = {"method": method, "scope": scope, "papers": len(members)}
        row.update({metric.name: fmean(member[metric.name] for member in members) for metric in metrics})
        summary.append(row)

    return sorted(summary, key=lambda row: (row["method"], row["scope"] != "all", row["scope"]))
