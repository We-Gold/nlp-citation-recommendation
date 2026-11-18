from pathlib import Path
from typing import Any

import duckdb

from citerec.evaluation.cases import create_eligible, sample_by_year
from citerec.pipeline import Step
from citerec.utils import copy_query, read_parquet, scalar

LINK_TABLES = {"work_references": "referenced_work_id", "work_related": "related_work_id"}


class PreprocessStep(Step):
    """Remove links to works outside the dataset and recount citations to match."""

    name = "preprocess"

    @property
    def works_path(self) -> Path:
        return self.directory / "works.parquet"

    def params(self) -> dict[str, Any]:
        params: dict[str, Any] = {"filter_citing_side": self.config.preprocess.filter_citing_side}

        # Record the evaluation settings that decide which seeds a sample picks
        if self.config.sample is not None:
            settings = self.config.evaluation
            params["sample"] = {
                "seeds_per_year": self.config.sample,
                "years": [settings.year_start, settings.year_end],
                "min_relevant": settings.min_relevant,
                "seed": settings.seed,
            }

        return params

    def outputs_valid(self) -> bool:
        return all((self.directory / f"{table}.parquet").exists() for table in ("works", *LINK_TABLES))

    def run(self) -> dict[str, Any]:
        connection = duckdb.connect()
        connection.execute(f"SET threads = {self.config.preprocess.threads}")

        self._load_source_works(connection)
        counts = self._clean_links(connection)
        self._recount_works(connection)
        counts.update(self._summarize_changes(connection))

        connection.close()
        return counts

    def _load_source_works(self, connection: duckdb.DuckDBPyConnection) -> None:
        """Expose the works to clean as `source_works`, either all of them or a year-stratified sample."""

        works = read_parquet(self.config.paths.tables / "works.parquet")

        if self.config.sample is None:
            connection.execute(f"CREATE VIEW source_works AS SELECT * FROM {works}")
            return

        # Pick seeds evenly across the evaluation years, from papers the evaluation could use
        references = read_parquet(self.config.paths.tables / "work_references.parquet")
        create_eligible(connection, works, references, self.config.evaluation)
        connection.execute(f"""
            CREATE TEMP TABLE seed_ids AS
            SELECT work_id FROM ({sample_by_year(self.config.sample, self.config.evaluation.seed)})
        """)

        # Add every work the seeds cite
        connection.execute(f"""
            CREATE TEMP TABLE source_works AS
            SELECT * FROM {works}
            WHERE work_id IN (SELECT work_id FROM seed_ids)
               OR work_id IN (
                   SELECT referenced_work_id FROM {references}
                   WHERE work_id IN (SELECT work_id FROM seed_ids)
               )
        """)

    def _clean_links(self, connection: duckdb.DuckDBPyConnection) -> dict[str, int]:
        """Keep only links between works in the dataset and count rows before and after."""

        counts: dict[str, int] = {}

        # Filter citing works too, if enabled
        citing_filter = ""
        if self.config.preprocess.filter_citing_side:
            citing_filter = "AND link.work_id IN (SELECT work_id FROM source_works)"

        for table, target_column in LINK_TABLES.items():
            source = read_parquet(self.config.paths.tables / f"{table}.parquet")
            output = self.directory / f"{table}.parquet"

            copy_query(connection, f"""
                SELECT link.*
                FROM {source} link
                WHERE link.{target_column} IN (SELECT work_id FROM source_works)
                {citing_filter}
            """, output)

            counts[f"{table}_before"] = scalar(connection, f"SELECT count(*) FROM {source}")
            counts[f"{table}_after"] = scalar(connection, f"SELECT count(*) FROM {read_parquet(output)}")

        return counts

    def _recount_works(self, connection: duckdb.DuckDBPyConnection) -> None:
        """Write works with reference counts (and citation counts) recomputed from the cleaned links."""

        references = read_parquet(self.directory / "work_references.parquet")
        column_types = dict(connection.execute("SELECT column_name, column_type FROM (DESCRIBE source_works)").fetchall())

        # Count outgoing references per work
        replacements = [
            f"CAST(coalesce(outgoing.total, 0) AS {column_types['referenced_works_count']}) AS referenced_works_count"
        ]
        joins = f"""
            LEFT JOIN (
                SELECT work_id, count(DISTINCT referenced_work_id) AS total
                FROM {references}
                GROUP BY 1
            ) outgoing ON works.work_id = outgoing.work_id
        """

        # Recount citations when citing works were filtered
        if self.config.preprocess.filter_citing_side:
            replacements.append(
                f"CAST(coalesce(incoming.total, 0) AS {column_types['cited_by_count']}) AS cited_by_count"
            )
            joins += f"""
                LEFT JOIN (
                    SELECT referenced_work_id AS work_id, count(DISTINCT work_id) AS total
                    FROM {references}
                    GROUP BY 1
                ) incoming ON works.work_id = incoming.work_id
            """

        # Write works sorted by work_id
        copy_query(connection, f"""
            SELECT works.* REPLACE ({", ".join(replacements)})
            FROM source_works works
            {joins}
            ORDER BY works.work_id
        """, self.works_path)

    def _summarize_changes(self, connection: duckdb.DuckDBPyConnection) -> dict[str, int]:
        """Count how many works had their counts changed by the cleaning."""

        cleaned = read_parquet(self.works_path)
        row = connection.execute(f"""
            SELECT
                count(*),
                count(*) FILTER (WHERE cleaned.referenced_works_count IS DISTINCT FROM original.referenced_works_count),
                count(*) FILTER (WHERE cleaned.cited_by_count IS DISTINCT FROM original.cited_by_count),
                count(*) FILTER (WHERE cleaned.referenced_works_count = 0)
            FROM {cleaned} cleaned
            JOIN source_works original USING (work_id)
        """).fetchall()[0]

        names = ("works", "referenced_works_count_changed", "cited_by_count_changed", "works_with_zero_references")
        return dict(zip(names, row))

