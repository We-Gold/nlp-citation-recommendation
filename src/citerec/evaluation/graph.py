from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from citerec.retrieval.base import publication_days
from citerec.utils import read_parquet

# Ways to step from one work to another: along a citation, or through a shared author or venue
RELATIONS = ("references", "cited_by", "authors", "venue")


class Relation(Protocol):
    def neighbors(self, frontier: np.ndarray) -> np.ndarray:
        """Return the works one step from the frontier works, with repeats."""


@dataclass(frozen=True)
class Adjacency:
    """Links from one set of nodes to another in compressed sparse row form."""

    indptr: np.ndarray
    indices: np.ndarray

    @classmethod
    def build(cls, sources: np.ndarray, targets: np.ndarray, nodes: int) -> "Adjacency":
        """Group link targets by source node."""

        order = np.argsort(sources, kind="stable")
        indptr = np.zeros(nodes + 1, dtype=np.int64)
        np.cumsum(np.bincount(sources, minlength=nodes), out=indptr[1:])
        return cls(indptr, targets[order])

    def neighbors(self, frontier: np.ndarray) -> np.ndarray:
        starts = self.indptr[frontier]
        lengths = self.indptr[frontier + 1] - starts

        # Offset each node's slice so one arange covers all of them
        group_starts = np.cumsum(lengths) - lengths
        offsets = np.repeat(starts - group_starts, lengths) + np.arange(lengths.sum())
        return self.indices[offsets]


@dataclass(frozen=True)
class SharedEntity:
    """Links works that share an entity such as an author, as one work-to-work step."""

    to_entity: Adjacency
    to_work: Adjacency

    def neighbors(self, frontier: np.ndarray) -> np.ndarray:
        return self.to_work.neighbors(np.unique(self.to_entity.neighbors(frontier)))


class WorkGraph:
    """Work-to-work relations over every work, with each work's publication date for time filtering."""

    def __init__(self, works_path: Path, references_path: Path, authorships_path: Path, relations: set[str]):
        works = pq.read_table(works_path, columns=["work_id", "publication_date"])
        self.work_ids = works.column("work_id").combine_chunks()
        self.published = publication_days(works.column("publication_date"))
        self.sizes: dict[str, int] = {}
        nodes = len(self.work_ids)

        connection = duckdb.connect()
        connection.register("nodes", pa.table({"work_id": self.work_ids, "node": np.arange(nodes, dtype=np.int32)}))
        self.relations: dict[str, Relation] = {}

        # Load only the relations asked for, translating links into node numbers
        if relations & {"references", "cited_by"}:
            citing, cited = fetch_pairs(connection, f"""
                SELECT citing.node, cited.node
                FROM {read_parquet(references_path)} link
                JOIN nodes citing ON citing.work_id = link.work_id
                JOIN nodes cited ON cited.work_id = link.referenced_work_id
            """)
            self.sizes["citations"] = len(citing)
            self.relations["references"] = Adjacency.build(citing, cited, nodes)
            self.relations["cited_by"] = Adjacency.build(cited, citing, nodes)

        if "authors" in relations:
            self.relations["authors"] = self._shared_entity(connection, "authors", f"""
                SELECT DISTINCT work_id, author_id AS entity
                FROM {read_parquet(authorships_path)} WHERE author_id IS NOT NULL
            """)

        if "venue" in relations:
            self.relations["venue"] = self._shared_entity(connection, "venues", f"""
                SELECT work_id, source_id AS entity FROM {read_parquet(works_path)} WHERE source_id IS NOT NULL
            """)

        connection.close()

    def _shared_entity(self, connection: duckdb.DuckDBPyConnection, label: str, memberships: str) -> SharedEntity:
        """Build a relation from (work_id, entity) rows, numbering the entities densely."""

        works, entities = fetch_pairs(connection, f"""
            SELECT nodes.node, (dense_rank() OVER (ORDER BY membership.entity) - 1)::INTEGER
            FROM ({memberships}) membership JOIN nodes USING (work_id)
        """)
        count = int(entities.max()) + 1 if len(entities) else 0
        self.sizes[label] = count
        self.sizes[f"{label}_links"] = len(works)
        return SharedEntity(Adjacency.build(works, entities, len(self.work_ids)), Adjacency.build(entities, works, count))

    def lookup(self, work_ids: list[str]) -> dict[str, int]:
        """Map work_ids to node numbers, leaving out any not in the graph."""

        rows = pc.index_in(pa.array(work_ids, type=pa.string()), value_set=self.work_ids).to_pylist()
        return {work_id: row for work_id, row in zip(work_ids, rows) if row is not None}

    def expand(
        self, seeds: np.ndarray, relations: tuple[str, ...], hops: int, cutoff: int, max_nodes: int
    ) -> list[tuple[np.ndarray, bool]]:
        """Return the works within 0..hops steps of the seeds, one (sorted works, capped) pair per hop count.

        Only works published strictly before `cutoff` are visited, so the query paper, its own
        links and anything published after it never enter the subgraph. Once the subgraph passes
        `max_nodes` it stops growing, and later hop counts repeat it marked as capped.
        """

        reached = np.unique(seeds[self.published[seeds] < cutoff])
        layers = [(reached, False)]
        frontier = reached
        capped = False

        # Grow the subgraph one step at a time through visible works only
        for _ in range(hops):
            if capped or len(reached) > max_nodes:
                capped = True
                layers.append((reached, True))
                continue

            found = np.concatenate([self.relations[name].neighbors(frontier) for name in relations])
            found = np.unique(found[self.published[found] < cutoff])
            frontier = np.setdiff1d(found, reached, assume_unique=True)
            reached = np.union1d(reached, frontier)
            layers.append((reached, False))

        return layers


def fetch_pairs(connection: duckdb.DuckDBPyConnection, query: str) -> tuple[np.ndarray, np.ndarray]:
    """Run a two-column query and return both columns as int32 arrays."""

    first, second = connection.execute(query).fetchnumpy().values()
    return np.asarray(first, dtype=np.int32), np.asarray(second, dtype=np.int32)
