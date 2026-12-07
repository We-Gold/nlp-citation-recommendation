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
        return {"relations": len(self.steps["graph"].relation_names(self.config.walk.relations))}

    def retriever(self) -> WalkRetriever:
        rrf, specter2 = load_rrf_with_specter2(self.steps)
        graph_step = self.steps["graph"]
        graph = Graph(graph_step.directory, graph_step.relation_names(self.config.walk.relations))
        return WalkRetriever(rrf, specter2, graph, self.config.walk)

