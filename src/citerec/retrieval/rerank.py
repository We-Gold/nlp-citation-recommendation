from typing import NamedTuple

import lightgbm as lgb
import numpy as np
import pyarrow as pa

from citerec.config import RerankConfig
from citerec.retrieval.base import Query, Retriever, days_since_epoch
from citerec.retrieval.graph import LoadedRelation
from citerec.retrieval.specter2 import Specter2Retriever

# Rank features name the retriever they come from; works a retriever didn't return have no rank
FEATURES = ("ppr_rank", "seed_refs_rank", "rrf_rank", "similarity", "log_citations", "age_years")


class Candidates(NamedTuple):
    """The works the first-stage methods return for one query, with a feature row for each."""

    rows: np.ndarray
    features: np.ndarray


class CandidateBuilder:
    """Pool what PPR, seed_refs and RRF return for each query and describe each candidate with features.

    Citation counts only include citing works published before the query, since a work's total
    count today includes citations made after the query was written.
    """

    def __init__(
        self,
        sources: dict[str, Retriever],
        specter2: Specter2Retriever,
        cited_by: LoadedRelation,
        settings: RerankConfig,
    ):
        self.sources = sources
        self.specter2 = specter2
        self.cited_by = cited_by
        self.depths = {"ppr": settings.pool_depth, "seed_refs": settings.pool_depth, "rrf": settings.rrf_depth}

    def build(self, queries: list[Query]) -> list[Candidates]:
        rankings = {name: source.search(queries, self.depths[name]) for name, source in self.sources.items()}

        # Look up every work's row in one call, since each lookup scans the whole corpus index
        lists = [[query.work_id for query in queries]] + [ranking for ranked in rankings.values() for ranking in ranked]
        ids = [work_id for ids in lists for work_id in ids]
        rows = iter(np.split(self.specter2.rows(ids), np.cumsum([len(ids) for ids in lists])[:-1]))
        vectors = self.specter2.embeddings(next(rows))
        ranked_rows = {name: [next(rows) for _ in ranked] for name, ranked in rankings.items()}

        return [
            self._candidates(query, {name: per_query[index] for name, per_query in ranked_rows.items()}, vectors[index])
            for index, query in enumerate(queries)
        ]

    def _candidates(self, query: Query, rankings: dict[str, np.ndarray], vector: np.ndarray) -> Candidates:
        rows = np.unique(np.concatenate(list(rankings.values())))
        cutoff = days_since_epoch(query.published)

        features = np.full((len(rows), len(FEATURES)), np.nan, dtype=np.float32)
        for column, name in enumerate(("ppr", "seed_refs", "rrf")):
            ranked = rankings[name]
            features[np.searchsorted(rows, ranked), column] = np.arange(1, len(ranked) + 1)

        features[:, 3] = self.specter2.embeddings(rows) @ vector
        citers, sources = self.cited_by.neighbors(rows)
        earlier = self.specter2.published[citers] < cutoff
        features[:, 4] = np.log1p(np.bincount(sources[earlier], minlength=len(rows)))
        features[:, 5] = (cutoff - self.specter2.published[rows]) / 365.25
        return Candidates(rows, features)


class RerankRetriever(Retriever):
    """Rerank the pooled PPR, seed_refs and RRF candidates with a LambdaMART model trained on train papers."""

    name = "rerank"

    def __init__(self, builder: CandidateBuilder, model: lgb.Booster):
        self.builder = builder
        self.model = model

    def search(self, queries: list[Query], depth: int) -> list[list[str]]:
        rankings = []
        for candidates in self.builder.build(queries):
            if not len(candidates.rows):
                rankings.append([])
                continue
            scores = self.model.predict(candidates.features)
            order = np.lexsort((candidates.rows, -scores))[:depth]
            rankings.append(self.builder.specter2.work_ids.take(pa.array(candidates.rows[order])).to_pylist())
        return rankings
