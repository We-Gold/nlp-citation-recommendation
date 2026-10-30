import logging
from collections.abc import Callable, Iterable
from pathlib import Path

from openalex_data.ids import short_id
from openalex_data.storage import iter_records, write_ids

log = logging.getLogger(__name__)

Extractor = Callable[[dict], Iterable[str | None]]


def author_ids(work: dict) -> Iterable[str | None]:
    return (a["author"].get("id") for a in work.get("authorships") or [] if a.get("author"))


def institution_ids(work: dict) -> Iterable[str | None]:
    for authorship in work.get("authorships") or []:
        yield from (i.get("id") for i in authorship.get("institutions") or [])


def source_ids(work: dict) -> Iterable[str | None]:
    locations = work.get("locations") or []
    return (loc["source"].get("id") for loc in locations if loc.get("source"))


def funder_ids(work: dict) -> Iterable[str | None]:
    return (funder.get("id") for funder in work.get("funders") or [])


def cited_work_ids(work: dict) -> Iterable[str | None]:
    return work.get("referenced_works") or []


EXTRACTORS: dict[str, Extractor] = {
    "authors": author_ids,
    "institutions": institution_ids,
    "sources": source_ids,
    "funders": funder_ids,
    "cited_works": cited_work_ids,
}


class ReferenceCollector:
    def __init__(self, works_dir: Path):
        self.works_dir = works_dir

    def collect(self, targets: dict[str, Path]) -> None:
        unknown = set(targets) - set(EXTRACTORS)
        if unknown:
            raise ValueError(f"No reference extractor for: {sorted(unknown)}")
        found: dict[str, set[str]] = {name: set() for name in targets}
        corpus: set[str] = set()

        # Gather every referenced ID in a single pass over the raw works
        for work in iter_records(self.works_dir):
            corpus.add(short_id(work["id"]))
            for name in targets:
                found[name].update(short_id(ref) for ref in EXTRACTORS[name](work) if ref)

        # Drop cited works that are already part of the corpus
        if "cited_works" in found:
            found["cited_works"] -= corpus

        for name, path in targets.items():
            write_ids(path, found[name])
            log.info("Collected %s %s IDs", f"{len(found[name]):,}", name)
