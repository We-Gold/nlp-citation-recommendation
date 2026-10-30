import argparse
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from tqdm.contrib.logging import logging_redirect_tqdm

from openalex_data.client import BudgetExhausted, OpenAlexClient
from openalex_data.config import Config
from openalex_data.download.estimate import estimate
from openalex_data.download.pipeline import DownloadPipeline
from openalex_data.parse.pipeline import ParsePipeline

DEFAULT_CONFIG = Path("configs/soc_polisci_2010_2019.toml")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="openalex-data")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("estimate", help="Count records and estimate API cost")
    for name, help_text in [
        ("download", "Download raw JSONL shards into the raw folder"),
        ("parse", "Parse raw shards into Parquet tables in the processed folder"),
    ]:
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--only", nargs="+", help="Entity names to process")
    return parser


def run_estimate(pipeline: DownloadPipeline) -> None:
    estimates = estimate(pipeline)
    for item in estimates:
        print(f"{item.label:40s} {item.records:>12,} records {item.calls:>8,} calls ${item.usd:.2f}")
    total = sum(item.usd for item in estimates)
    print(f"{'total (excluding referenced entities)':40s} ${total:.2f}")


def main() -> None:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args = build_parser().parse_args()
    config = Config.load(args.config)
    only = set(args.only) if getattr(args, "only", None) else None

    if args.command == "parse":
        ParsePipeline(config).run(only)
        return

    client = OpenAlexClient(config.api, os.environ.get("OPENALEX_API_KEY"))
    pipeline = DownloadPipeline(config, client)
    try:
        if args.command == "estimate":
            run_estimate(pipeline)
        else:
            with logging_redirect_tqdm():
                pipeline.run(only)
    except BudgetExhausted as error:
        sys.exit(f"{error}. Progress is saved; rerun the same command to resume.")
    finally:
        client.close()
