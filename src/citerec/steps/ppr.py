from dataclasses import asdict
from typing import Any

from citerec.pipeline import RetrieverStep
from citerec.retrieval.graph import Graph
from citerec.steps.rrf import load_rrf_with_specter2


class PprStep(RetrieverStep):
    """Rank works by approximate personalized PageRank from the RRF seeds over the heterogeneous graph."""

    name = "ppr"
    depends_on = ("graph", "rrf", "specter2")

    def params(self) -> dict[str, Any]:
        return asdict(self.config.ppr)

    def run(self) -> dict[str, Any]:
        # Nothing to build since PageRank is computed at search time, but catch unknown relations early
        return {"relations": len(self.steps["graph"].relation_names(self.config.ppr.relations))}

    def retriever(self):
        # Import torch lazily so status checks stay fast
        from citerec.retrieval.ppr import PprGraph, PprRetriever

        rrf, specter2 = load_rrf_with_specter2(self.steps)
        graph_step = self.steps["graph"]
        graph = Graph(graph_step.directory, graph_step.relation_names(self.config.ppr.relations))
        return PprRetriever(rrf, specter2, PprGraph(graph, specter2.published, self.config.ppr.device), self.config.ppr)
