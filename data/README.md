# Data
OpenAlex data for Sociology and Political Science: download, parsing and processed tables.
Run all commands from the repository root.

## Layout

```
data/configs/            What to download (one TOML file per dataset)
data/src/openalex_data/  Download and parsing code (the uv package)
data/raw/                Raw API records as gzipped JSONL shards, one folder per entity
data/processed/          Parquet tables parsed from the raw shards
```

## Setup

```bash
uv sync
echo "OPENALEX_API_KEY=..." > .env   # free key from https://openalex.org/settings/api
```

## Usage

```bash
uv run openalex-data estimate   # count records and estimate API cost
uv run openalex-data download   # resumable; rerun the same command to continue
uv run openalex-data parse      # raw JSONL -> data/processed/*.parquet
```

Use `--config` to pick another config and `--only works authors ...` to limit which entities run.

The default config gets every work whose primary topic is in subfield 3312 (Sociology and
Political Science) that has an abstract, from every publication year: one partition per year
from 1950 to 2026, plus catch-alls for earlier, later and undated works. It then gets the
entities those works point to: authors, sources, institutions and funders. It also gets the full
topic taxonomy and all publishers. When more works are added, rerunning `download` appends any
newly referenced IDs and fetches only those.

## Cost and resuming

OpenAlex charges $0.0001 per list call (100 records). A free key includes $1/day. Works are split
by publication year, and progress is checkpointed after every shard. When the daily budget runs out,
the downloader sleeps until midnight UTC (`wait_for_budget = true`) or exits; rerunning picks up
where it stopped.

## Processed tables

| Table | Grain |
|-------|-------|
| `works` | One row per work, with the abstract rebuilt from OpenAlex's inverted index |
| `work_references` | Citation edges (work → referenced work) |
| `work_related` | OpenAlex related-work edges |
| `work_authorships` | Work × author, with author order and institution IDs |
| `work_topics`, `work_keywords`, `work_locations`, `work_funders` | Other work-level relations |
| `authors`, `author_affiliations` | Author profiles and affiliation history |
| `sources`, `institutions`, `publishers`, `funders` | Organisations |
| `topics`, `subfields`, `fields`, `domains` | OpenAlex topic taxonomy |
