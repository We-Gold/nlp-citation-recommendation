import gc
import logging
from typing import Any

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from citerec.config import Config
from citerec.evaluation.cases import load_cases
from citerec.evaluation.metrics import parse_metric
from citerec.evaluation.runner import evaluate, summarize
from citerec.pipeline import RetrieverStep, Step

log = logging.getLogger(__name__)


class BaselineEvalStep(Step):
    """Measure how well each configured method recovers each sampled paper's real citations."""

    name = "baseline_eval"
    per_split = True

    def __init__(self, config: Config, steps: dict[str, Step]):
        super().__init__(config, steps)

        # Depend on exactly the methods being evaluated, so adding one builds it first
        unknown = [method for method in config.evaluation.methods if method not in steps]
        if unknown:
            raise ValueError(f"Unknown evaluation methods {unknown}; choose from {', '.join(steps)}")
        self.depends_on = ("eval_queries", *config.evaluation.methods)

    def params(self) -> dict[str, Any]:
        return {"methods": self.config.evaluation.methods, "metrics": self.config.evaluation.metrics}

    def outputs_valid(self) -> bool:
        return all((self.directory / name).exists() for name in ("results.parquet", "summary.csv"))

    def run(self) -> dict[str, Any]:
        settings = self.config.evaluation
        cases = load_cases(self.steps["eval_queries"].queries_path)
        metrics = [parse_metric(name) for name in settings.metrics]

        # Evaluate each method in turn
        results = []
        for method in settings.methods:
            step = self.steps.get(method)
            if not isinstance(step, RetrieverStep):
                raise ValueError(f"Unknown method {method!r}; it must name a retriever step like bm25, specter2 or rrf")

            retriever = step.retriever()
            results.extend(evaluate(retriever, cases, metrics, settings.batch_size))
            del retriever
            gc.collect()

        # Save per-paper results and the averaged summary
        pq.write_table(pa.Table.from_pylist(results), self.directory / "results.parquet")
        summary = summarize(results, metrics)
        pacsv.write_csv(pa.Table.from_pylist(summary), self.directory / "summary.csv")

        log_summary(summary, [metric.name for metric in metrics])
        return {"queries": len(cases), "methods": len(settings.methods)}


def log_summary(summary: list[dict[str, Any]], metric_names: list[str]) -> None:
    """Log each method's overall scores as a small table."""

    width = max(len("method"), *(len(row["method"]) for row in summary))
    log.info("%-*s %7s  %s", width, "method", "papers", "  ".join(f"{name:>12s}" for name in metric_names))
    for row in summary:
        if row["scope"] == "all":
            scores = "  ".join(f"{row[name]:12.4f}" for name in metric_names)
            log.info("%-*s %7d  %s", width, row["method"], row["papers"], scores)
