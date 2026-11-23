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
        return {"relations": [relation.name for relation in self.relations()]}

    def outputs_valid(self) -> bool:
        return all(
            csr_path(self.directory, relation.name, "forward", part).exists()
            for relation in self.relations()
            for part in ("offsets", "targets")
        )

    def run(self) -> dict[str, Any]:
        return build_graph(self.steps["preprocess"].works_path, self.relations(), self.directory, self.config.graph.threads)
