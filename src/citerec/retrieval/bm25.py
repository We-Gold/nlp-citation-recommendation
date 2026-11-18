import shutil
from pathlib import Path

import pyarrow.parquet as pq
import tantivy
from tqdm import tqdm

from citerec.config import Bm25Config
from citerec.retrieval.base import UNKNOWN_DATE, Query, Retriever, days_since_epoch, publication_days

MAX_TOKEN_BYTES = 40


def build_index(works_path: Path, index_dir: Path, settings: Bm25Config) -> int:
    """Index every work's title and abstract for keyword search, returning the number indexed."""

    works = pq.ParquetFile(works_path)

    # Initialize the index in a temporary folder
    temporary = index_dir.with_name(f"{index_dir.name}.tmp")
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir(parents=True)
    index = tantivy.Index(build_schema(settings), path=str(temporary))
    writer = index.writer(heap_size=settings.heap_mb * 1024 * 1024, num_threads=settings.threads)

    # Add each work to the index
    columns = ["work_id", "title", "abstract", "publication_date"]
    with tqdm(total=works.metadata.num_rows, desc="bm25", unit="work") as progress_bar:
        for batch in works.iter_batches(batch_size=settings.batch_size, columns=columns):
            values = batch.to_pydict()
            published = publication_days(batch.column("publication_date"))
            rows = zip(values["work_id"], values["title"], values["abstract"], published)

            for work_id, title, abstract, day in rows:
                document = tantivy.Document(work_id=work_id, title=title or "", abstract=abstract or "")
                if day != UNKNOWN_DATE:
                    document.add_integer("published", int(day))
                writer.add_document(document)
            progress_bar.update(batch.num_rows)

    writer.commit()
    writer.wait_merging_threads()

    # Move the finished index into place
    shutil.rmtree(index_dir, ignore_errors=True)
    temporary.rename(index_dir)
    return works.metadata.num_rows


def build_schema(settings: Bm25Config) -> tantivy.Schema:
    """Index title and abstract for search, storing only work_id so the text isn't duplicated."""

    schema_builder = tantivy.SchemaBuilder()
    schema_builder.add_text_field("work_id", stored=True, tokenizer_name="raw", index_option="basic")
    schema_builder.add_integer_field("published", indexed=True, fast=True)

    for field_name in ("title", "abstract"):
        schema_builder.add_text_field(field_name, tokenizer_name=settings.tokenizer, index_option=settings.index_option)

    return schema_builder.build()


def query_words(query: Query) -> str:
    """Reduce a query's title and abstract to plain words that Tantivy's parser reads as single terms."""

    # Lowercase before filtering characters
    text = f"{query.title or ''} {query.abstract or ''}".lower()

    # Replace anything but letters and digits with spaces
    text = "".join(char if char.isalnum() else " " for char in text)

    # Drop words the tokenizer would discard as too long, such as unspaced Japanese sentences
    return " ".join(word for word in text.split() if len(word.encode()) < MAX_TOKEN_BYTES)


def count_documents(index_dir: Path) -> int:
    """Count the works in a built index."""

    return tantivy.Index.open(str(index_dir)).searcher().num_docs


class Bm25Retriever(Retriever):
    """Keyword search over titles and abstracts."""

    name = "bm25"

    def __init__(self, index_dir: Path):
        self.index = tantivy.Index.open(str(index_dir))
        self.searcher = self.index.searcher()

    def search(self, queries: list[Query], depth: int) -> list[list[str]]:
        return [self._search_one(query, depth) for query in queries]

    def _search_one(self, query: Query, depth: int) -> list[str]:
        """Rank works for one query by BM25 score."""

        text = query_words(query)
        if not text:
            return []

        # Restrict matches to works published before the query
        earlier = tantivy.Query.range_query(
            self.index.schema,
            "published",
            tantivy.FieldType.Integer,
            upper_bound=days_since_epoch(query.published),
            include_upper=False,
        )
        combined = tantivy.Query.boolean_query([
            (tantivy.Occur.Must, self.index.parse_query(text, ["title", "abstract"])),
            (tantivy.Occur.Must, tantivy.Query.const_score_query(earlier, 0.0)),
        ])

        hits = self.searcher.search(combined, depth).hits
        return [self.searcher.doc(address)["work_id"][0] for _score, address in hits]
