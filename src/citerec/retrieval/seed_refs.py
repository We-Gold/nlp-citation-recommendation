import numpy as np
import pyarrow as pa

from citerec.config import SeedRefsConfig
from citerec.retrieval.base import Query, Retriever, days_since_epoch
from citerec.retrieval.graph import LoadedRelation
from citerec.retrieval.rrf import RrfRetriever
from citerec.retrieval.specter2 import Specter2Retriever


class SeedRefsRetriever(Retriever):
    """Rank the RRF seeds and the works they point to by summed seed votes.

    Each seed votes its RRF score for itself and for every work it cites, so a work cited by
    several strong seeds rises to the top. Optionally a seed's vote is split across its
    references, and votes also travel a second hop: to the works its references cite, and to
    the works cited alongside it by earlier papers that cite it. Ties go to the work most
    similar to the query.
    """

    name = "seed_refs"

    def __init__(
        self,
        rrf: RrfRetriever,
        specter2: Specter2Retriever,
        cites: LoadedRelation,
        cited_by: LoadedRelation,
        settings: SeedRefsConfig,
    ):
        self.rrf = rrf
        self.specter2 = specter2
        self.cites = cites
        self.cited_by = cited_by
        self.settings = settings

    def search(self, queries: list[Query], depth: int) -> list[list[str]]:
        seeds = self.rrf.search_scored(queries, self.settings.seeds)
        vectors = self.specter2.embeddings(self.specter2.rows([query.work_id for query in queries]))
        return [self._rank(query, query_seeds, vector, depth) for query, query_seeds, vector in zip(queries, seeds, vectors)]

    def _rank(self, query: Query, seeds: list[tuple[str, float]], vector: np.ndarray, depth: int) -> list[str]:
        """Collect every candidate's votes and rank them for one query."""

        if not seeds:
            return []

        settings = self.settings
        cutoff = days_since_epoch(query.published)
        seed_rows = self.specter2.rows([work_id for work_id, _score in seeds])
        seed_scores = np.array([score for _work_id, score in seeds])

        # Each seed votes for itself and for the works it cites
        cited, cited_votes = self._spread(self.cites, seed_rows, seed_scores, cutoff)
        candidates = [seed_rows, cited]
        votes = [seed_scores * settings.self_vote, cited_votes]

        # Second hop: the works the seeds' references cite
        if settings.references_of_references:
            rows, weights = merge(cited, cited_votes)
            far, far_votes = self._spread(self.cites, rows, weights, cutoff)
            candidates.append(far)
            votes.append(far_votes * settings.references_of_references)

        # Second hop: works cited alongside each seed by earlier papers that cite it, split evenly across those papers
        if settings.cocitation:
            citers, citer_votes = self._spread(self.cited_by, seed_rows, seed_scores, cutoff, power=1.0)
            rows, weights = merge(citers, citer_votes)
            alongside, alongside_votes = self._spread(self.cites, rows, weights, cutoff)
            candidates.append(alongside)
            votes.append(alongside_votes * settings.cocitation)

        rows, totals = merge(np.concatenate(candidates), np.concatenate(votes))
        visible = self.specter2.published[rows] < cutoff
        rows, totals = rows[visible], totals[visible]

        similarity = self.specter2.embeddings(rows) @ vector
        order = np.lexsort((rows, -similarity, -totals))[:depth]
        return self.specter2.work_ids.take(pa.array(rows[order])).to_pylist()

    def _spread(
        self, relation: LoadedRelation, rows: np.ndarray, weights: np.ndarray, cutoff: int, power: float | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pass each row's weight to its earlier neighbors, divided by its neighbor count to the given power."""

        power = self.settings.normalize if power is None else power
        neighbors, sources = relation.neighbors(rows)
        neighbors_visible = self.specter2.published[neighbors] < cutoff
        neighbors, sources = neighbors[neighbors_visible], sources[neighbors_visible]

        counts = np.bincount(sources, minlength=len(rows))
        shares = weights / np.maximum(counts, 1) ** power
        return neighbors, shares[sources]


def merge(rows: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sum the weights of repeated rows."""

    unique, inverse = np.unique(rows, return_inverse=True)
    return unique, np.bincount(inverse, weights=weights)
