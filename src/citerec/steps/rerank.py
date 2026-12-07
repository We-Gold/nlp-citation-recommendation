import logging
from dataclasses import asdict
from statistics import fmean
from typing import Any

import numpy as np
import pyarrow as pa
from tqdm import tqdm

from citerec.evaluation.cases import load_cases
from citerec.evaluation.metrics import parse_metric
from citerec.pipeline import RetrieverStep
from citerec.retrieval.graph import Graph, LoadedRelation
from citerec.retrieval.seed_refs import SeedRefsRetriever
from citerec.steps.relation_weights import first_per_year
from citerec.steps.rrf import load_rrf_with_specter2
from citerec.steps.sweep import CachedSeeds
from citerec.utils import write_json

log = logging.getLogger(__name__)


class RerankStep(RetrieverStep):
    """Train a LambdaMART reranker on train papers over the pooled PPR, seed_refs and RRF candidates.

    Each candidate is described by its rank in each method, its SPECTER2 similarity to the query,
    how often it was cited before the query, and its age. Every `holdout_every`-th train paper is
    held out to stop training, and the log compares the reranker with each method on those papers.
    """

    name = "rerank"
    depends_on = ("train_queries", "graph", "rrf", "specter2", "seed_refs", "ppr")

    @property
    def model_path(self):
        return self.directory / "model.txt"

    def params(self) -> dict[str, Any]:
        return asdict(self.config.rerank)

    def outputs_valid(self) -> bool:
        return self.model_path.exists()

    def run(self) -> dict[str, Any]:
        # Import LightGBM and torch lazily so status checks stay fast
        import lightgbm as lgb

        from citerec.retrieval.rerank import FEATURES

        settings = self.config.rerank
        cases = first_per_year(load_cases(self.steps["train_queries"].queries_path), settings.queries_per_year)
        builder = self.builder()

        # Describe every candidate of every train paper, marking the real citations
        pools: dict[bool, list] = {False: [], True: []}
        batch_size = self.config.evaluation.batch_size
        for start in tqdm(range(0, len(cases), batch_size), desc="rerank features", unit="batch"):
            batch = cases[start : start + batch_size]
            for index, (case, candidates) in enumerate(zip(batch, builder.build([case.query for case in batch])), start=start):
                ids = builder.specter2.work_ids.take(pa.array(candidates.rows)).to_pylist()
                labels = np.array([work_id in case.relevant for work_id in ids], dtype=np.float32)
                if len(ids):
                    pools[index % settings.holdout_every == 0].append((case, ids, candidates.features, labels))

        def dataset(pool: list, reference: lgb.Dataset | None = None) -> lgb.Dataset:
            return lgb.Dataset(
                np.concatenate([features for _case, _ids, features, _labels in pool]),
                np.concatenate([labels for _case, _ids, _features, labels in pool]),
                group=[len(ids) for _case, ids, _features, _labels in pool],
                feature_name=list(FEATURES),
                reference=reference,
            )

        train = dataset(pools[False])
        holdout = dataset(pools[True], reference=train)
        params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "eval_at": [30],
            "learning_rate": settings.learning_rate,
            "num_leaves": settings.num_leaves,
            "min_data_in_leaf": settings.min_data_in_leaf,
            "seed": settings.seed,
            "deterministic": True,
            "verbosity": -1,
        }
        model = lgb.train(
            params,
            train,
            settings.rounds,
            valid_sets=[holdout],
            callbacks=[lgb.early_stopping(settings.early_stopping, verbose=False), lgb.log_evaluation(50)],
        )
        model.save_model(self.model_path, num_iteration=model.best_iteration)

        importance = dict(zip(FEATURES, model.feature_importance("gain", iteration=model.best_iteration).tolist()))
        write_json(self.directory / "importance.json", importance)
        log.info("rerank: stopped at round %d; feature gain %s", model.best_iteration, ", ".join(f"{name} {gain:.0f}" for name, gain in importance.items()))

        # Compare with each method's own ranking on the held-out papers
        recall = parse_metric("recall@30")
        scores = {name: [] for name in ("rerank", "ppr", "seed_refs", "rrf")}
        for case, ids, features, _labels in pools[True]:
            orders = {"rerank": np.argsort(-model.predict(features, num_iteration=model.best_iteration), kind="stable")}
            for column, name in enumerate(("ppr", "seed_refs", "rrf")):
                orders[name] = np.argsort(np.nan_to_num(features[:, column], nan=np.inf), kind="stable")
            for name, order in orders.items():
                scores[name].append(recall.score([ids[position] for position in order], case.relevant))
        log.info("rerank: held-out recall@30 %s", ", ".join(f"{name} {fmean(values):.4f}" for name, values in scores.items()))

        return {"queries": len(cases), "held_out": len(pools[True]), "rounds": model.best_iteration}

    def builder(self):
        """Pool the candidates from PPR, seed_refs and RRF, sharing one set of RRF seeds per query."""

        from citerec.retrieval.ppr import PprGraph, PprRetriever
        from citerec.retrieval.rerank import CandidateBuilder

        settings = self.config.rerank
        ppr = self.steps["ppr"].settings()
        rrf, specter2 = load_rrf_with_specter2(self.steps)
        seeds = CachedSeeds(rrf, max(settings.rrf_depth, ppr.seeds, self.config.seed_refs.seeds))

        graph_step = self.steps["graph"]
        cites, cited_by = LoadedRelation(graph_step.directory, "cites"), LoadedRelation(graph_step.directory, "cited_by")
        graph = PprGraph(Graph(graph_step.directory, graph_step.relation_names(ppr.relations)), specter2.published, ppr.device)
        sources = {
            "ppr": PprRetriever(seeds, specter2, graph, ppr),
            "seed_refs": SeedRefsRetriever(seeds, specter2, cites, cited_by, self.config.seed_refs),
            "rrf": seeds,
        }
        return CandidateBuilder(sources, specter2, cited_by, settings)

    def retriever(self):
        import lightgbm as lgb

        from citerec.retrieval.rerank import RerankRetriever

        return RerankRetriever(self.builder(), lgb.Booster(model_file=str(self.model_path)))
