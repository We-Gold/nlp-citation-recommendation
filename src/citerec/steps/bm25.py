from pathlib import Path
from typing import Any

from citerec.pipeline import RetrieverStep
from citerec.retrieval.bm25 import Bm25Retriever, build_index, count_documents


class Bm25Step(RetrieverStep):
    """Build the BM25 keyword index over each work's title and abstract."""

    name = "bm25"
    depends_on = ("preprocess",)

    @property
    def index_dir(self) -> Path:
        return self.directory / "index"

    def params(self) -> dict[str, Any]:
        return {
            "tokenizer": self.config.bm25.tokenizer,
            "index_option": self.config.bm25.index_option,
            "date_field": "published",
        }

    def outputs_valid(self) -> bool:
        manifest = self.manifest()
        if manifest is None or not self.index_dir.exists():
            return False
        return count_documents(self.index_dir) == manifest["counts"]["documents"]

    def run(self) -> dict[str, Any]:
        documents = build_index(self.steps["preprocess"].works_path, self.index_dir, self.config.bm25)
        return {"documents": documents}

    def retriever(self) -> Bm25Retriever:
        return Bm25Retriever(self.index_dir)
