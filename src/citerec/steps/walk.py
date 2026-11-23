from dataclasses import asdict
from typing import Any

from citerec.pipeline import RetrieverStep
from citerec.retrieval.graph import Graph
from citerec.retrieval.specter2 import Specter2Retriever
from citerec.retrieval.walk import WalkRetriever


class WalkStep(RetrieverStep):
    """Expand the RRF seeds with cosine-similarity-weighted random walks over the graph."""

    name = "walk"
    depends_on = ("graph", "rrf", "specter2")

    def params(self) -> dict[str, Any]:
        return asdict(self.config.walk)

    def run(self) -> dict[str, Any]:
        # Nothing to build since walks happen at search time, but catch unknown relations early
        return {"relations": len(self._relation_names())}

    def retriever(self) -> WalkRetriever:
        rrf = self.steps["rrf"].retriever()

        # Share the embeddings RRF already loaded instead of loading them twice
        specter2 = next((source for source in rrf.sources if isinstance(source, Specter2Retriever)), None)
        if specter2 is None:
            specter2 = self.steps["specter2"].retriever()

        graph = Graph(self.steps["graph"].directory, self._relation_names())
        return WalkRetriever(rrf, specter2, graph, self.config.walk)

    def _relation_names(self) -> list[str]:
        """Relations with a positive weight, checked against the ones the graph builds."""

        built = self.steps["graph"].params()["relations"]
        weights = self.config.walk.relations
        unknown = [name for name in weights if name not in built]
        if unknown:
            raise ValueError(f"Unknown walk relations {unknown}; choose from {', '.join(built)}")
        if any(weight < 0 for weight in weights.values()) or not any(weight > 0 for weight in weights.values()):
            raise ValueError("Walk relation weights must be non-negative, with at least one positive")
        return [name for name in built if weights.get(name, 0) > 0]
