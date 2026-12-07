from dataclasses import asdict
from typing import Any

import pyarrow.parquet as pq

from citerec.pipeline import RetrieverStep
from citerec.retrieval.base import publication_days
from citerec.retrieval.graph import LoadedRelation
from citerec.retrieval.popularity import MostCitedRetriever
from citerec.retrieval.seed_refs import SeedRefsRetriever
from citerec.steps.rrf import load_rrf_with_specter2


class MostCitedStep(RetrieverStep):
    """Rank works by how often they had been cited before each query, as a popularity baseline."""

    name = "most_cited"
    depends_on = ("graph",)

    def params(self) -> dict[str, Any]:
        return {"citations_before_query": True}

    def run(self) -> dict[str, Any]:
        # Nothing to build since counts depend on each query's date
        return {}

    def retriever(self) -> MostCitedRetriever:
        works = pq.read_table(self.steps["preprocess"].works_path, columns=["work_id", "publication_date"])
        cited_by = LoadedRelation(self.steps["graph"].directory, "cited_by")
        return MostCitedRetriever(cited_by, works.column("work_id").combine_chunks(), publication_days(works.column("publication_date")))


class SeedRefsStep(RetrieverStep):
    """Rank the RRF seeds and their references by seed votes, the simplest one-hop graph baseline."""

    name = "seed_refs"
    depends_on = ("graph", "rrf", "specter2")

    def params(self) -> dict[str, Any]:
        return asdict(self.config.seed_refs)

    def run(self) -> dict[str, Any]:
        # Nothing to build since votes are counted at search time
        return {"seeds": self.config.seed_refs.seeds}

    def retriever(self) -> SeedRefsRetriever:
        rrf, specter2 = load_rrf_with_specter2(self.steps)
        directory = self.steps["graph"].directory
        cites, cited_by = LoadedRelation(directory, "cites"), LoadedRelation(directory, "cited_by")
        return SeedRefsRetriever(rrf, specter2, cites, cited_by, self.config.seed_refs)
