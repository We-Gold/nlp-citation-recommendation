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
from openalex_data.lock import AlreadyRunning, exclusive_lock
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
    graph = commands.add_parser("graph", help="Write the citation graph to a standalone HTML file")
    graph.add_argument("--out", type=Path, default=Path("data/processed/citation_graph.html"))
    graph.add_argument("--min-external-citations", type=int, default=10)
    graph.add_argument("--hub-citations", type=int, default=10)
    graph.add_argument("--min-degree", type=int, default=3)
    graph.add_argument("--sample-fraction", type=float, default=0.5)
    return parser


def run_estimate(pipeline: DownloadPipeline) -> None:
    estimates = estimate(pipeline)
    for item in estimates:
        print(f"{item.label:40s} {item.records:>12,} records {item.calls:>8,} calls ${item.usd:.2f}")
    total = sum(item.usd for item in estimates)
    print(f"{'total (excluding referenced entities)':40s} ${total:.2f}")


def run_graph(config: Config, args: argparse.Namespace) -> None:
    # Import lazily since the visualization dependencies live in the optional viz group
    from openalex_data.viz.citation_graph import (
        add_communities,
        load_citation_graph,
        sample_points,
    )
    from openalex_data.viz.widget import build_widget, write_html

    processed = config.paths.processed
    graph = load_citation_graph(processed, min_external_citations=args.min_external_citations)
    graph = add_communities(graph, processed)
    graph = sample_points(graph, args.hub_citations, args.min_degree, args.sample_fraction)
    write_html(build_widget(graph), args.out)
    print(f"Wrote {len(graph.nodes):,} papers and {len(graph.links):,} citations to {args.out}")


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
    if args.command == "graph":
        run_graph(config, args)
        return

    client = OpenAlexClient(config.api, os.environ.get("OPENALEX_API_KEY"))
    pipeline = DownloadPipeline(config, client)
    try:
        if args.command == "estimate":
            run_estimate(pipeline)
        else:
            with exclusive_lock(config.paths.raw / ".download.lock"), logging_redirect_tqdm():
                pipeline.run(only)
    except AlreadyRunning as error:
        sys.exit(f"{error}; is a download already running?")
    except BudgetExhausted as error:
        sys.exit(f"{error}. Progress is saved; rerun the same command to resume.")
    finally:
        client.close()
