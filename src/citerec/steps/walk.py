from dataclasses import asdict
from typing import Any

from citerec.pipeline import RetrieverStep
from citerec.retrieval.graph import Graph
from citerec.retrieval.walk import WalkRetriever
from citerec.steps.rrf import load_rrf_with_specter2


class WalkStep(RetrieverStep):
    """Expand the RRF seeds with cosine-similarity-weighted random walks over the graph."""

    name = "walk"
    depends_on = ("graph", "rrf", "specter2")

    def params(self) -> dict[str, Any]:
        return asdict(self.config.walk)

    def run(self) -> dict[str, Any]:
        # Nothing to build since walks happen at search time, but catch unknown relations early
        return {"relations": len(self.relation_names(self.config.walk.relations))}

    def retriever(self) -> WalkRetriever:
        rrf, specter2 = load_rrf_with_specter2(self.steps)
        graph = Graph(self.steps["graph"].directory, self.relation_names(self.config.walk.relations))
        return WalkRetriever(rrf, specter2, graph, self.config.walk)

    def relation_names(self, weights: dict[str, float]) -> list[str]:
        """Relations with a positive weight, checked against the ones the graph builds."""

        built = self.steps["graph"].params()["relations"]
        unknown = [name for name in weights if name not in built]
        if unknown:
            raise ValueError(f"Unknown walk relations {unknown}; choose from {', '.join(built)}")
        if any(weight < 0 for weight in weights.values()) or not any(weight > 0 for weight in weights.values()):
            raise ValueError("Walk relation weights must be non-negative, with at least one positive")
        return [name for name in built if weights.get(name, 0) > 0]
