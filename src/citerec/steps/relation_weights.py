import logging
from dataclasses import asdict, replace
from itertools import groupby
from statistics import fmean
from typing import Any

import pyarrow as pa
import pyarrow.csv as pacsv

from citerec.config import Config
from citerec.evaluation.cases import EvalCase, load_cases
from citerec.evaluation.metrics import parse_metric
from citerec.evaluation.runner import evaluate
from citerec.pipeline import Step
from citerec.retrieval.graph import Graph
from citerec.steps.eval_queries import EvalQueriesStep
from citerec.steps.rrf import load_rrf_with_specter2
from citerec.steps.sweep import CachedSeeds, merged
from citerec.utils import read_json, write_json

log = logging.getLogger(__name__)


class TrainQueriesStep(EvalQueriesStep):
    """The train split's papers, which settings are learned on whichever split is being evaluated."""

    name = "train_queries"

    def __init__(self, config: Config, steps: dict[str, Step]):
        super().__init__(replace(config, split="train"), steps)
        # Share the folder `make eval_queries SPLIT=train` builds
        self.directory = self.config.output_dir / "eval_queries-train"


class RelationWeightsStep(Step):
    """Learn PageRank's relation weights and its seed settings on train papers.

    Each weight starts at how often one step from a seed through that relation lands on a true
    citation. Then, one relation at a time, each factor in `factors` is tried on its weight, and
    then, one setting at a time, each value in `settings` is tried on it (coordinate ascent). The
    best change is kept if it raises the metric by at least `min_gain`.
    """

    name = "relation_weights"
    depends_on = ("train_queries", "graph", "rrf", "specter2")

    @property
    def weights_path(self):
        return self.directory / "weights.json"

    def params(self) -> dict[str, Any]:
        ppr = {key: value for key, value in asdict(self.config.ppr).items() if key != "relations"}
        return {**asdict(self.config.relation_weights), "ppr": ppr}

    def outputs_valid(self) -> bool:
        return all((self.directory / name).exists() for name in ("weights.json", "history.csv"))

    def weights(self) -> dict[str, float]:
        """The learned weights, or none before this step has run."""

        stored = read_json(self.weights_path)
        return stored["learned"] if stored else {}

    def learned_settings(self) -> dict[str, float]:
        """The learned [ppr] settings, or none before this step has run."""

        stored = read_json(self.weights_path)
        return stored["learned_settings"] if stored else {}

    def run(self) -> dict[str, Any]:
        # Import torch lazily so status checks stay fast
        from citerec.retrieval.ppr import PprGraph, PprRetriever, hit_rates

        settings = self.config.relation_weights
        metric = parse_metric(settings.metric)
        cases = first_per_year(load_cases(self.steps["train_queries"].queries_path), settings.queries_per_year)

        rrf, specter2 = load_rrf_with_specter2(self.steps)
        ppr = merged(replace(self.config.ppr, relations={}), settings.fixed)
        seeds = CachedSeeds(rrf, ppr.seeds)
        graph_step = self.steps["graph"]
        names = [relation.name for relation in graph_step.relations()]
        graph = PprGraph(Graph(graph_step.directory, names), specter2.published, ppr.device)

        def score(weights: dict[str, float], tuned: dict[str, float]) -> float:
            retriever = PprRetriever(seeds, specter2, graph, replace(ppr, relations=weights, **tuned))
            retriever.name = "ppr:trial"
            return fmean(result[metric.name] for result in evaluate(retriever, cases, [metric], self.config.evaluation.batch_size))

        rates = hit_rates(graph, seeds, specter2, cases, ppr.seeds)
        log.info("relation_weights: one-step hit rates %s", format_weights(rates))
        weights = normalize(rates)
        tuned = {name: getattr(ppr, name) for name in settings.settings}
        best = initial = score(weights, tuned)
        history = [{"round": 0, "change": "start", metric.name: best, "kept": True, **weights, **tuned}]
        log.info("relation_weights: start %s = %.4f with %s", metric.name, best, format_weights({**weights, **tuned}))

        def keep_best(round_number: int, trials: list[tuple[str, dict[str, float], dict[str, float]]]) -> None:
            # Score every trial and keep the best if it helps enough
            nonlocal best, weights, tuned
            scored = []
            for change, trial_weights, trial_tuned in trials:
                scored.append((score(trial_weights, trial_tuned), change, trial_weights, trial_tuned))
                log.info("relation_weights: %s -> %s = %.4f", change, metric.name, scored[-1][0])
            if not scored:
                return
            result, chosen, chosen_weights, chosen_tuned = max(scored, key=lambda trial: trial[0])
            kept = result >= best + settings.min_gain
            history.extend(
                {"round": round_number, "change": change, metric.name: value, "kept": kept and change == chosen, **trial_weights, **trial_tuned}
                for value, change, trial_weights, trial_tuned in scored
            )
            if kept:
                best, weights, tuned = result, chosen_weights, chosen_tuned

        for round_number in range(1, settings.rounds + 1):
            for name in names:
                # Try every factor on this relation's current weight
                trials = []
                for factor in settings.factors:
                    trial = {**weights, name: weights[name] * factor}
                    if trial != weights and any(trial.values()):
                        trials.append((f"{name} × {factor:g}", normalize(trial), tuned))
                keep_best(round_number, trials)

            for name, values in settings.settings.items():
                # Try every other value of this setting
                trials = [(f"{name} = {value:g}", weights, {**tuned, name: value}) for value in values if value != tuned[name]]
                keep_best(round_number, trials)

        write_json(self.weights_path, {
            "metric": metric.name,
            "queries": len(cases),
            "rates": rates,
            "initial": normalize(rates),
            "initial_score": initial,
            "learned": weights,
            "learned_settings": tuned,
            "learned_score": best,
        })
        pacsv.write_csv(pa.Table.from_pylist(history), self.directory / "history.csv")
        log.info("relation_weights: learned %s = %.4f (from %.4f) with %s", metric.name, best, initial, format_weights({**weights, **tuned}))
        return {"queries": len(cases), "trials": len(history)}


def first_per_year(cases: list[EvalCase], per_year: int) -> list[EvalCase]:
    """Keep the first papers of each year, in their stored order."""

    by_year = groupby(sorted(cases, key=lambda case: case.year), key=lambda case: case.year)
    return [case for _year, group in by_year for case in list(group)[:per_year]]


def normalize(weights: dict[str, float]) -> dict[str, float]:
    """Scale weights to sum to 1, which doesn't change PageRank since they're renormalized at every work."""

    total = sum(weights.values())
    return {name: weight / total for name, weight in weights.items()}


def format_weights(weights: dict[str, float]) -> str:
    return ", ".join(f"{name} {weight:.3g}" for name, weight in weights.items())
