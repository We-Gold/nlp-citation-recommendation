import numpy as np
import pyarrow as pa

from citerec.config import WalkConfig
from citerec.retrieval.base import Query, Retriever, days_since_epoch
from citerec.retrieval.graph import Graph
from citerec.retrieval.rrf import RrfRetriever
from citerec.retrieval.specter2 import Specter2Retriever


class WalkRetriever(Retriever):
    """Random walks with restart from the RRF seeds, steered toward works similar to the query.

    Each walk starts at a seed picked by its RRF score. At every step it ends with the restart
    probability; otherwise it picks a relation (by its configured weight, among the ones the
    current work has) and proposes a neighbor through it. The proposal is accepted with
    probability exp((cosine - 1) / temperature), where cosine is its SPECTER2 similarity to
    the query, so walks drift toward on-topic works. Works are ranked by how often walks visit them.

    Works published on or after the query are never visited, which also keeps out the query
    itself and every edge from later works.
    """

    name = "walk"

    def __init__(self, rrf: RrfRetriever, specter2: Specter2Retriever, graph: Graph, settings: WalkConfig):
        self.rrf = rrf
        self.specter2 = specter2
        self.graph = graph
        self.settings = settings
        self.weights = np.array([settings.relations.get(relation.name, 0.0) for relation in graph.relations])

        works = len(specter2.work_ids)
        mismatched = [relation.name for relation in graph.relations if relation.works != works]
        if mismatched:
            raise ValueError(f"Graph relations {mismatched} don't cover the {works:,} embedded works; rebuild the graph")

    def search(self, queries: list[Query], depth: int) -> list[list[str]]:
        seeds = self.rrf.search_scored(queries, self.settings.seeds)
        vectors = self.specter2.embeddings(self.specter2.rows([query.work_id for query in queries]))

        rankings = []
        for index, (query, query_seeds, vector) in enumerate(zip(queries, seeds, vectors)):
            if not query_seeds:
                rankings.append([])
                continue

            # Seed each query's generator from its ID, so results don't depend on batching
            rng = np.random.default_rng([self.settings.seed, int(query.work_id.lstrip("W") or 0)])
            seed_rows = self.specter2.rows([work_id for work_id, _score in query_seeds])
            seed_scores = np.array([score for _work_id, score in query_seeds])

            similarity = self._similarity(vector)
            visits = self._walk(seed_rows, seed_scores / seed_scores.sum(), similarity, days_since_epoch(query.published), rng)
            rankings.append(self._top(visits, similarity, depth))
        return rankings

    def _walk(self, seed_rows: np.ndarray, seed_probabilities: np.ndarray, similarity, cutoff: int, rng: np.random.Generator) -> np.ndarray:
        """Run every walk for one query at once and return each visited row, once per visit."""

        settings = self.settings
        positions = seed_rows[rng.choice(len(seed_rows), size=settings.walks, p=seed_probabilities)]
        visited = [positions]

        for _ in range(settings.max_steps):
            # End walks that restart, then move the rest
            positions = positions[rng.random(len(positions)) >= settings.restart]
            if not len(positions):
                break
            positions = self._step(positions, similarity, cutoff, rng)
            visited.append(positions)

        return np.concatenate(visited)

    def _similarity(self, vector: np.ndarray):
        """Build a function giving the query's cosine similarity to many works straight from the int8 codes."""

        calibration = self.specter2.calibration
        weights = (vector * calibration["scale"]).astype(np.float32)
        offset = float(((calibration["scale"] * 128 + calibration["lower"]) * vector).sum())
        codes = self.specter2.codes

        return lambda rows: codes[rows].astype(np.float32) @ weights + offset

    def _step(self, positions: np.ndarray, similarity, cutoff: int, rng: np.random.Generator) -> np.ndarray:
        """Move each walk to an accepted neighbor, dropping walks that find none within the try limit."""

        settings = self.settings
        moved = np.full(len(positions), -1, dtype=np.int64)
        pending = np.arange(len(positions))

        for _ in range(settings.max_tries):
            if not len(pending):
                break
            current = positions[pending]
            proposals = self._propose(current, rng)

            # Reject dead ends, self-loops and works the query couldn't have cited
            allowed = proposals >= 0
            allowed[allowed] = (proposals[allowed] != current[allowed]) & (self.specter2.published[proposals[allowed]] < cutoff)

            # Accept similar works more often
            accepted = allowed.copy()
            chance = np.exp((similarity(proposals[allowed]) - 1) / settings.temperature)
            accepted[allowed] = rng.random(len(chance)) < chance

            # Retry rejected proposals, but drop walks at works with no links at all
            moved[pending[accepted]] = proposals[accepted]
            pending = pending[~accepted & (proposals >= 0)]

        return moved[moved >= 0]

    def _propose(self, rows: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Pick a relation for each row by weight among those it has, then a neighbor through it; -1 if it has none."""

        available = np.stack([relation.degrees(rows) > 0 for relation in self.graph.relations], axis=1) * self.weights
        totals = available.sum(axis=1)
        thresholds = rng.random(len(rows)) * totals
        choices = (np.cumsum(available, axis=1) <= thresholds[:, None]).sum(axis=1)

        proposals = np.full(len(rows), -1, dtype=np.int64)
        for index, relation in enumerate(self.graph.relations):
            chosen = (choices == index) & (totals > 0)
            if chosen.any():
                proposals[chosen] = relation.sample(rows[chosen], rng)
        return proposals

    def _top(self, visits: np.ndarray, similarity, depth: int) -> list[str]:
        """Rank visited works by visit count, boosted by similarity to the query if configured, breaking ties by row."""

        rows, counts = np.unique(visits, return_counts=True)
        scores = counts.astype(np.float64)
        if self.settings.relevance:
            scores *= np.exp(self.settings.relevance * similarity(rows))
        order = np.lexsort((rows, -scores))[:depth]
        return self.specter2.work_ids.take(pa.array(rows[order])).to_pylist()
