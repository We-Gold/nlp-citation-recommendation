from pathlib import Path
from typing import Any

import duckdb

from citerec.evaluation.cases import create_eligible, sample_by_year
from citerec.pipeline import Step
from citerec.utils import copy_query, read_parquet, scalar


class EvalQueriesStep(Step):
    """Pick a fixed set of papers to evaluate citation recommendation on, shared by every method."""

    name = "eval_queries"
    depends_on = ("preprocess",)

    @property
    def queries_path(self) -> Path:
        return self.directory / "queries.parquet"

    @property
    def per_year(self) -> int:
        """Papers to take from each year, which a sample run caps at its seeds per year."""

        if self.config.sample is None:
            return self.config.evaluation.per_year
        return min(self.config.evaluation.per_year, self.config.sample)

    def params(self) -> dict[str, Any]:
        settings = self.config.evaluation
        return {
            "year_start": settings.year_start,
            "year_end": settings.year_end,
            "per_year": self.per_year,
            "min_relevant": settings.min_relevant,
            "seed": settings.seed,
        }

    def outputs_valid(self) -> bool:
        return self.queries_path.exists()

    def run(self) -> dict[str, Any]:
        settings = self.config.evaluation
        preprocess = self.steps["preprocess"]
        works = read_parquet(preprocess.works_path)
        connection = duckdb.connect()

        # Sample the same number of eligible papers from each year
        create_eligible(connection, works, read_parquet(preprocess.directory / "work_references.parquet"), settings)
        copy_query(connection, f"""
            SELECT sampled.*, works.title, works.abstract
            FROM ({sample_by_year(self.per_year, settings.seed)}) sampled
            JOIN {works} works USING (work_id)
            ORDER BY sampled.year, sampled.work_id
        """, self.queries_path)

        # Count the sampled papers and the years that came up short
        sampled = read_parquet(self.queries_path)
        full_years = scalar(connection, f"""
            SELECT count(*) FROM (SELECT year FROM {sampled} GROUP BY year HAVING count(*) >= {self.per_year})
        """)
        counts = {
            "queries": scalar(connection, f"SELECT count(*) FROM {sampled}"),
            "years": scalar(connection, f"SELECT count(DISTINCT year) FROM {sampled}"),
            "short_years": settings.year_end - settings.year_start + 1 - full_years,
            "eligible": scalar(connection, "SELECT count(*) FROM eligible"),
        }

        connection.close()
        return counts
