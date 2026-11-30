from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pyarrow.parquet as pq

from citerec.retrieval.base import publication_days
from citerec.utils import read_parquet, write_atomically


@dataclass(frozen=True)
class Relation:
    """One kind of link a walk can follow out of a work.

    `pairs` selects (work_id, target) rows. A work relation's targets are other works; an
    entity relation's targets are authors, venues and so on, which a walk passes through
    to reach another work that shares them.
    """

    name: str
    pairs: str
    entity: bool


def relations(tables: Path, cleaned: Path) -> tuple[Relation, ...]:
    """Every relation the graph is built from, reading cleaned links and the raw entity tables."""

    references = read_parquet(cleaned / "work_references.parquet")
    authorships = read_parquet(tables / "work_authorships.parquet")

    return (
        Relation("cites", f"SELECT work_id, referenced_work_id AS target FROM {references}", entity=False),
        Relation("cited_by", f"SELECT referenced_work_id AS work_id, work_id AS target FROM {references}", entity=False),
        Relation(
            "related",
            f"SELECT work_id, related_work_id AS target FROM {read_parquet(cleaned / 'work_related.parquet')}",
            entity=False,
        ),
        Relation("author", f"SELECT work_id, author_id AS target FROM {authorships}", entity=True),
        Relation(
            "institution",
            f"SELECT work_id, unnest(institution_ids) AS target FROM {authorships}",
            entity=True,
        ),
        # The primary venue, since other locations are mostly repositories mirroring the same paper
        Relation("venue", f"SELECT work_id, source_id AS target FROM {read_parquet(cleaned / 'works.parquet')}", entity=True),
        Relation("topic", f"SELECT work_id, topic_id AS target FROM {read_parquet(tables / 'work_topics.parquet')}", entity=True),
        Relation(
            "keyword",
            f"SELECT work_id, keyword_id AS target FROM {read_parquet(tables / 'work_keywords.parquet')}",
            entity=True,
        ),
        Relation("funder", f"SELECT work_id, funder_id AS target FROM {read_parquet(tables / 'work_funders.parquet')}", entity=True),
    )


def build_graph(works_path: Path, relation_list: tuple[Relation, ...], directory: Path, threads: int) -> dict[str, int]:
    """Write each relation as CSR arrays over work rows, returning edge and entity counts.

    Every list of linked works is ordered oldest first, so the works a query may see (those
    published before it) are a prefix of each list.
    """

    connection = duckdb.connect()
    connection.execute(f"SET threads = {threads}")

    # Number works by their row in the cleaned works file, the same order the SPECTER2 shards use
    connection.execute(f"""
        CREATE TEMP TABLE work_rows AS
        SELECT work_id, CAST(file_row_number AS INTEGER) AS row
        FROM read_parquet('{works_path.as_posix()}', file_row_number = true)
    """)
    works = connection.execute("SELECT count(*) FROM work_rows").fetchall()[0][0]
    published = publication_days(pq.read_table(works_path, columns=["publication_date"]).column(0))

    counts = {"works": works}
    for relation in relation_list:
        counts.update(_build_relation(connection, relation, published, directory))

    connection.close()
    return counts


def _build_relation(connection: duckdb.DuckDBPyConnection, relation: Relation, published: np.ndarray, directory: Path) -> dict[str, int]:
    """Write one relation's arrays, dropping missing targets, duplicates and links to unknown works."""

    works = len(published)

    # Keep each link once, only from works in the graph, and never to a null ID
    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE links AS
        SELECT DISTINCT source.row AS source, pairs.target
        FROM ({relation.pairs}) pairs
        JOIN work_rows source USING (work_id)
        WHERE pairs.target IS NOT NULL
    """)

    if not relation.entity:
        # Keep only links whose target work is in the graph
        edges = connection.execute("""
            SELECT links.source, target_rows.row AS target
            FROM links JOIN work_rows target_rows ON target_rows.work_id = links.target
            ORDER BY 1, 2
        """).fetchnumpy()
        sources, targets = by_date(edges["source"], edges["target"], published)
        save_csr(directory, relation.name, "forward", sources, targets, works)
        return {f"{relation.name}_edges": len(edges["source"])}

    # Number the entities densely so they can index arrays
    connection.execute("""
        CREATE OR REPLACE TEMP TABLE entity_links AS
        SELECT source, CAST(dense_rank() OVER (ORDER BY target) - 1 AS INTEGER) AS entity
        FROM links
    """)
    entities = connection.execute("SELECT coalesce(max(entity) + 1, 0) FROM entity_links").fetchall()[0][0]

    # Store both directions, so a walk can go from a work to an entity and on to another work
    forward = connection.execute("SELECT source, entity FROM entity_links ORDER BY 1, 2").fetchnumpy()
    save_csr(directory, relation.name, "forward", forward["source"], forward["entity"], works)
    backward = connection.execute("SELECT entity, source FROM entity_links ORDER BY 1, 2").fetchnumpy()
    entity_rows, sources = by_date(backward["entity"], backward["source"], published)
    save_csr(directory, relation.name, "backward", entity_rows, sources, entities)

    return {f"{relation.name}_edges": len(forward["source"]), f"{relation.name}_entities": entities}


def by_date(sources: np.ndarray, targets: np.ndarray, published: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reorder links sorted by source so each source's target works run oldest first."""

    order = np.lexsort((published[targets], sources))
    return sources[order], targets[order]


def save_csr(directory: Path, name: str, direction: str, sources: np.ndarray, targets: np.ndarray, rows: int) -> None:
    """Save links sorted by source as an offsets array and a targets array."""

    offsets = np.zeros(rows + 1, dtype=np.int64)
    np.cumsum(np.bincount(sources, minlength=rows), out=offsets[1:])
    for part, values in (("offsets", offsets), ("targets", targets.astype(np.int32))):
        write_atomically(csr_path(directory, name, direction, part), lambda temporary: np.save(temporary, values))


def csr_path(directory: Path, name: str, direction: str, part: str) -> Path:
    """File holding one array of one relation."""

    return directory / f"{name}.{direction}.{part}.npy"


class Graph:
    """The relations a walk follows, loaded from the arrays `build_graph` writes."""

    def __init__(self, directory: Path, names: list[str]):
        self.relations = [LoadedRelation(directory, name) for name in names]


class LoadedRelation:
    """One relation's CSR arrays, with a method to pick a random neighbor for many works at once."""

    def __init__(self, directory: Path, name: str):
        self.name = name
        self.offsets = np.load(csr_path(directory, name, "forward", "offsets"))
        self.targets = np.load(csr_path(directory, name, "forward", "targets"))

        # Entity relations also need the way back from each entity to its works
        backward = csr_path(directory, name, "backward", "offsets")
        self.entity = backward.exists()
        if self.entity:
            self.entity_offsets = np.load(backward)
            self.entity_targets = np.load(csr_path(directory, name, "backward", "targets"))

    @property
    def works(self) -> int:
        return len(self.offsets) - 1

    def degrees(self, rows: np.ndarray) -> np.ndarray:
        """Count each work's links of this relation."""

        return self.offsets[rows + 1] - self.offsets[rows]

    def neighbors(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """List every target of the given rows, with the position in `rows` each one came from."""

        starts = self.offsets[rows]
        counts = self.offsets[rows + 1] - starts

        # Offset each row's slice so one arange covers all of them
        positions = np.repeat(starts - (np.cumsum(counts) - counts), counts) + np.arange(counts.sum())
        return self.targets[positions].astype(np.int64), np.repeat(np.arange(len(rows)), counts)

    def sample(self, rows: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Pick one neighboring work for each row, uniformly, going through an entity if needed.

        Every row must have at least one link of this relation.
        """

        targets = pick_uniform(self.offsets, self.targets, rows, rng)
        if self.entity:
            # An entity always links back to at least the work we came from
            targets = pick_uniform(self.entity_offsets, self.entity_targets, targets, rng)
        return targets


def pick_uniform(offsets: np.ndarray, targets: np.ndarray, rows: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Pick one target of each row at random."""

    starts = offsets[rows]
    counts = offsets[rows + 1] - starts
    return targets[starts + (rng.random(len(rows)) * counts).astype(np.int64)].astype(np.int64)
