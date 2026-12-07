from typing import Any

from citerec.pipeline import Step
from citerec.retrieval.graph import Relation, build_graph, csr_path, relations


class GraphStep(Step):
    """Build the heterogeneous graph of works and the authors, venues, topics and so on that link them."""

    name = "graph"
    depends_on = ("preprocess",)

    def relations(self) -> tuple[Relation, ...]:
        return relations(self.config.paths.tables, self.steps["preprocess"].directory)

    def params(self) -> dict[str, Any]:
        return {"relations": [relation.name for relation in self.relations()], "links_by_date": True}

    def outputs_valid(self) -> bool:
        return all(
            csr_path(self.directory, relation.name, "forward", part).exists()
            for relation in self.relations()
            for part in ("offsets", "targets")
        )

    def run(self) -> dict[str, Any]:
        return build_graph(self.steps["preprocess"].works_path, self.relations(), self.directory, self.config.graph.threads)

    def relation_names(self, weights: dict[str, float]) -> list[str]:
        """Relations with a positive weight, checked against the ones the graph builds."""

        built = [relation.name for relation in self.relations()]
        unknown = [name for name in weights if name not in built]
        if unknown:
            raise ValueError(f"Unknown relations {unknown}; choose from {', '.join(built)}")
        if any(weight < 0 for weight in weights.values()) or not any(weight > 0 for weight in weights.values()):
            raise ValueError("Relation weights must be non-negative, with at least one positive")
        return [name for name in built if weights.get(name, 0) > 0]
