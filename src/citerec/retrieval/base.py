from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

EPOCH = date(1970, 1, 1)
UNKNOWN_DATE = np.iinfo(np.int32).max


@dataclass(frozen=True)
class Query:
    """A paper to recommend citations for, which may only see works published before it."""

    work_id: str
    title: str | None
    abstract: str | None
    published: date


class Retriever(ABC):
    """A method that ranks candidate citations for papers.

    Every result must be published strictly before its query, which also keeps the query
    itself out. Methods that use the citation graph must also ignore the query's own edges
    and any edges from works published on or after its date.
    """

    name: str

    @abstractmethod
    def search(self, queries: list[Query], depth: int) -> list[list[str]]:
        """Return the top `depth` work_ids for each query, best first."""


def days_since_epoch(day: date) -> int:
    """Convert a date to the integer form used for date filtering."""

    return (day - EPOCH).days


def publication_days(dates: pa.Array | pa.ChunkedArray) -> np.ndarray:
    """Convert YYYY-MM-DD strings to days since 1970, marking missing dates as never published."""

    parsed = pc.strptime(dates, format="%Y-%m-%d", unit="s", error_is_null=True)
    days = pc.cast(pc.cast(parsed, pa.date32()), pa.int32())
    return pc.fill_null(days, UNKNOWN_DATE).to_numpy()
