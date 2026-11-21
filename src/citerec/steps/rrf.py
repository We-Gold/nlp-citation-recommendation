from typing import Any

from citerec.pipeline import RetrieverStep
from citerec.retrieval.base import Retriever
from citerec.retrieval.rrf import RrfRetriever


class RrfStep(RetrieverStep):
    """Fuse the BM25 and SPECTER2 rankings with Reciprocal Rank Fusion."""

    name = "rrf"
    depends_on = ("bm25", "specter2")

    def params(self) -> dict[str, Any]:
        settings = self.config.rrf
        return {
            "k": settings.k,
            "sources": settings.sources,
            "candidate_depth": settings.candidate_depth,
        }

    def run(self) -> dict[str, Any]:
        # Nothing to build since fusion happens at search time
        return {"sources": len(self.config.rrf.sources)}

    def retriever(self) -> RrfRetriever:
        settings = self.config.rrf

        # Load each source's retriever
        sources: list[Retriever] = []
        for source in settings.sources:
            if source not in self.depends_on:
                raise ValueError(f"Unknown rrf source {source!r}. It must be one of {', '.join(self.depends_on)}")
            step = self.steps[source]
            if not isinstance(step, RetrieverStep):
                raise ValueError(f"rrf source {source!r} is not a retriever step")
            sources.append(step.retriever())

        return RrfRetriever(sources, settings.k, settings.candidate_depth)
