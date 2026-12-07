from dataclasses import asdict, replace
from typing import Any

from citerec.config import Config, PprConfig
from citerec.pipeline import RetrieverStep, Step
from citerec.retrieval.graph import Graph
from citerec.steps.rrf import load_rrf_with_specter2

LEARNED = "learned"


class PprStep(RetrieverStep):
    """Rank works by approximate personalized PageRank from the RRF seeds over the heterogeneous graph."""

    name = "ppr"
    depends_on = ("graph", "rrf", "specter2")

    def __init__(self, config: Config, steps: dict[str, Step]):
        super().__init__(config, steps)
        if config.ppr.relations == LEARNED:
            self.depends_on = (*self.depends_on, "relation_weights")

    def params(self) -> dict[str, Any]:
        return asdict(self.config.ppr)

    def settings(self, settings: PprConfig | None = None) -> PprConfig:
        """PageRank settings (by default [ppr]) with the learned relation weights and settings filled in."""

        settings = settings or self.config.ppr
        if isinstance(settings.relations, dict):
            return settings
        if settings.relations != LEARNED:
            raise ValueError(f"ppr.relations must be a table of weights or {LEARNED!r}, not {settings.relations!r}")
        learned = self.steps["relation_weights"]
        return replace(settings, relations=learned.weights(), **learned.learned_settings())

    def run(self) -> dict[str, Any]:
        # Nothing to build since PageRank is computed at search time, but catch unknown relations early
        return {"relations": len(self.steps["graph"].relation_names(self.settings().relations))}

    def retriever(self):
        # Import torch lazily so status checks stay fast
        from citerec.retrieval.ppr import PprGraph, PprRetriever

        settings = self.settings()
        rrf, specter2 = load_rrf_with_specter2(self.steps)
        graph_step = self.steps["graph"]
        graph = Graph(graph_step.directory, graph_step.relation_names(settings.relations))
        return PprRetriever(rrf, specter2, PprGraph(graph, specter2.published, settings.device), settings)
