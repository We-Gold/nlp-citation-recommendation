import numpy as np
import pyarrow as pa

from citerec.retrieval.base import Query, Retriever, days_since_epoch
from citerec.retrieval.graph import LoadedRelation
from citerec.retrieval.rrf import RrfRetriever
from citerec.retrieval.specter2 import Specter2Retriever


class SeedRefsRetriever(Retriever):
    """Rank the RRF seeds and the works they cite by summed seed votes.

    Each seed votes its RRF score for itself and for every work it cites, so a work cited by
    several strong seeds rises to the top. Ties go to the work most similar to the query.
    """

    name = "seed_refs"

    def __init__(self, rrf: RrfRetriever, specter2: Specter2Retriever, cites: LoadedRelation, seeds: int):
        self.rrf = rrf
        self.specter2 = specter2
        self.cites = cites
        self.seeds = seeds

    def search(self, queries: list[Query], depth: int) -> list[list[str]]:
        seeds = self.rrf.search_scored(queries, self.seeds)
        vectors = self.specter2.embeddings(self.specter2.rows([query.work_id for query in queries]))
        return [self._rank(query, query_seeds, vector, depth) for query, query_seeds, vector in zip(queries, seeds, vectors)]

    def _rank(self, query: Query, seeds: list[tuple[str, float]], vector: np.ndarray, depth: int) -> list[str]:
        """Sum each candidate's votes and rank them for one query."""

        if not seeds:
            return []

        seed_rows = self.specter2.rows([work_id for work_id, _score in seeds])
        seed_scores = np.array([score for _work_id, score in seeds])

        # Each seed votes for itself and for each work it cites
        starts, ends = self.cites.offsets[seed_rows], self.cites.offsets[seed_rows + 1]
        cited = np.concatenate([self.cites.targets[start:end] for start, end in zip(starts, ends)]).astype(np.int64)
        voters = np.concatenate([np.repeat(seed_scores, ends - starts), seed_scores])
        candidates = np.concatenate([cited, seed_rows])

        rows, inverse = np.unique(candidates, return_inverse=True)
        votes = np.bincount(inverse, weights=voters)

        # Keep only works the query could have cited
        visible = self.specter2.published[rows] < days_since_epoch(query.published)
        rows, votes = rows[visible], votes[visible]

        similarity = self.specter2.embeddings(rows) @ vector
        order = np.lexsort((rows, -similarity, -votes))[:depth]
        return self.specter2.work_ids.take(pa.array(rows[order])).to_pylist()
