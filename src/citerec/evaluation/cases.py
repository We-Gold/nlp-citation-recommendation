from dataclasses import dataclass
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

from citerec.config import EvaluationConfig
from citerec.retrieval.base import Query


@dataclass(frozen=True)
class EvalCase:
    """A sampled paper together with the citations a recommender should find for it."""

    query: Query
    year: int
    relevant: frozenset[str]


def create_eligible(
    connection: duckdb.DuckDBPyConnection,
    works: str,
    references: str,
    settings: EvaluationConfig,
) -> None:
    """Create an `eligible` table of papers in the year range with enough citations to earlier works."""

    connection.execute(f"""
        CREATE TEMP TABLE eligible AS
        WITH dated AS (
            SELECT work_id, publication_year, TRY_CAST(publication_date AS DATE) AS published
            FROM {works}
        )
        SELECT
            citing.work_id,
            citing.publication_year AS year,
            citing.published,
            list(DISTINCT link.referenced_work_id ORDER BY link.referenced_work_id) AS relevant
        FROM {references} link
        JOIN dated citing ON citing.work_id = link.work_id
        JOIN dated cited ON cited.work_id = link.referenced_work_id
        WHERE citing.publication_year BETWEEN {settings.year_start} AND {settings.year_end}
          AND cited.published < citing.published
        GROUP BY ALL
        HAVING count(DISTINCT link.referenced_work_id) >= {settings.min_relevant}
    """)


def sample_by_year(per_year: int, seed: int, offset: int = 0) -> str:
    """Build a query picking the same number of random eligible papers from each year.

    Papers are taken in one fixed random order per year, skipping the first `offset`, so
    samples with different offsets never overlap.
    """

    return f"""
        SELECT * FROM eligible
        QUALIFY row_number() OVER (PARTITION BY year ORDER BY hash(work_id || ':{seed}'))
            BETWEEN {offset + 1} AND {offset + per_year}
    """


def load_cases(path: Path) -> list[EvalCase]:
    """Read sampled papers written by the eval_queries step."""

    rows = pq.read_table(path).to_pylist()
    return [
        EvalCase(
            query=Query(row["work_id"], row["title"], row["abstract"], row["published"]),
            year=row["year"],
            relevant=frozenset(row["relevant"]),
        )
        for row in rows
    ]
