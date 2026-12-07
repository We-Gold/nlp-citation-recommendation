import math
from abc import ABC, abstractmethod
from typing import ClassVar

METRICS: dict[str, type["Metric"]] = {}


class Metric(ABC):
    """A score for one ranked list of recommendations against a paper's real citations."""

    label: ClassVar[str]

    def __init__(self, depth: int):
        self.depth = depth

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        METRICS[cls.label] = cls

    @property
    def name(self) -> str:
        return f"{self.label}@{self.depth}"

    @abstractmethod
    def score(self, ranking: list[str], relevant: frozenset[str]) -> float:
        """Score the first `depth` entries of a ranking."""


class Recall(Metric):
    """Share of the real citations found in the top results."""

    label = "recall"

    def score(self, ranking: list[str], relevant: frozenset[str]) -> float:
        return count_hits(ranking[: self.depth], relevant) / len(relevant)


class Precision(Metric):
    """Share of the top results that are real citations."""

    label = "precision"

    def score(self, ranking: list[str], relevant: frozenset[str]) -> float:
        return count_hits(ranking[: self.depth], relevant) / self.depth


class AveragePrecision(Metric):
    """Precision averaged over the position of each real citation found; its mean across papers is MAP."""

    label = "map"

    def score(self, ranking: list[str], relevant: frozenset[str]) -> float:
        hits = 0
        total = 0.0

        # Add the precision at each rank where a real citation appears
        for rank, work_id in enumerate(ranking[: self.depth], start=1):
            if work_id in relevant:
                hits += 1
                total += hits / rank

        return total / min(len(relevant), self.depth)


class TrecAveragePrecision(AveragePrecision):
    """Average precision divided by every real citation, as trec_eval does, so it can only grow with depth."""

    label = "trec_map"

    def score(self, ranking: list[str], relevant: frozenset[str]) -> float:
        return super().score(ranking, relevant) * min(len(relevant), self.depth) / len(relevant)


class Ndcg(Metric):
    """Discounted gain of the ranking, relative to a ranking with every real citation first."""

    label = "ndcg"

    def score(self, ranking: list[str], relevant: frozenset[str]) -> float:
        gain = sum(
            1 / math.log2(rank + 1)
            for rank, work_id in enumerate(ranking[: self.depth], start=1)
            if work_id in relevant
        )
        ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(relevant), self.depth) + 1))
        return gain / ideal


def parse_metric(name: str) -> Metric:
    """Create a metric from a name like "recall@30"."""

    label, separator, depth = name.partition("@")
    if label not in METRICS or not separator or not depth.isdigit():
        raise ValueError(f"Unknown metric {name!r}; use <name>@<depth> with name in {', '.join(METRICS)}")
    return METRICS[label](int(depth))


def count_hits(ranking: list[str], relevant: frozenset[str]) -> int:
    """Count how many ranked works are real citations."""

    return sum(work_id in relevant for work_id in ranking)
