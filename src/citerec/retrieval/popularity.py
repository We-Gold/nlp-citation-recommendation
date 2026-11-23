import numpy as np
import pyarrow as pa

from citerec.retrieval.base import Query, Retriever, days_since_epoch
from citerec.retrieval.graph import LoadedRelation


class MostCitedRetriever(Retriever):
    """Rank every earlier work by how often it had been cited before the query, ignoring its text.

    Only citations from works published before the query count, so popularity is measured as it
    stood when the paper was written.
    """

    name = "most_cited"

    def __init__(self, cited_by: LoadedRelation, work_ids: pa.Array, published: np.ndarray):
        self.work_ids = work_ids
        self.published = published

        # List every citation as (cited work, citing work), ordered by when the citing work appeared
        cited = np.repeat(np.arange(cited_by.works), np.diff(cited_by.offsets))
        citing_days = published[cited_by.targets]
        order = np.argsort(citing_days, kind="stable")
        self.cited = cited[order]
        self.citing_days = citing_days[order]

    def search(self, queries: list[Query], depth: int) -> list[list[str]]:
        return [self._search_one(query, depth) for query in queries]

    def _search_one(self, query: Query, depth: int) -> list[str]:
        """Count citations made before the query and return the most-cited earlier works."""

        cutoff = days_since_epoch(query.published)
        before = np.searchsorted(self.citing_days, cutoff, side="left")
        counts = np.bincount(self.cited[:before], minlength=len(self.work_ids)).astype(np.int64)

        # Hide works the query couldn't have cited, then sort by count and break ties by row
        counts[self.published >= cutoff] = -1
        top = np.argpartition(-counts, min(depth, len(counts) - 1))[:depth]
        top = top[counts[top] > 0]
        top = top[np.lexsort((top, -counts[top]))]
        return self.work_ids.take(pa.array(top)).to_pylist()
