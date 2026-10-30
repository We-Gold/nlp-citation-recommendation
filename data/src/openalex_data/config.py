import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class ApiConfig:
    base_url: str = "https://api.openalex.org"
    per_page: int = 100
    max_retries: int = 8
    timeout_seconds: float = 60.0
    wait_for_budget: bool = True


@dataclass(frozen=True)
class PathsConfig:
    raw: Path = Path("data/raw")
    processed: Path = Path("data/processed")


@dataclass(frozen=True)
class WorksConfig:
    filters: dict[str, str]
    year_start: int
    year_end: int
    shard_size: int = 10_000
    select: list[str] | None = None

    @property
    def years(self) -> range:
        return range(self.year_start, self.year_end + 1)

    def filter_for_year(self, year: int) -> str:
        return format_filter({**self.filters, "publication_year": str(year)})


@dataclass(frozen=True)
class EntityConfig:
    name: str
    mode: Literal["all", "referenced"]
    endpoint: str | None = None
    enabled: bool = True
    shard_size: int = 10_000
    select: list[str] | None = None
    filters: dict[str, str] = field(default_factory=dict)

    @property
    def api_endpoint(self) -> str:
        return self.endpoint or self.name


@dataclass(frozen=True)
class Config:
    api: ApiConfig
    paths: PathsConfig
    works: WorksConfig
    entities: list[EntityConfig]

    @classmethod
    def load(cls, path: Path) -> "Config":
        raw = tomllib.loads(Path(path).read_text())
        paths = {key: Path(value) for key, value in raw.get("paths", {}).items()}
        return cls(
            api=ApiConfig(**raw.get("api", {})),
            paths=PathsConfig(**paths),
            works=WorksConfig(**raw["works"]),
            entities=[EntityConfig(**entity) for entity in raw.get("entities", [])],
        )

    @property
    def enabled_entities(self) -> list[EntityConfig]:
        return [entity for entity in self.entities if entity.enabled]


def format_filter(filters: dict[str, str]) -> str:
    return ",".join(f"{key}:{value}" for key, value in filters.items())
