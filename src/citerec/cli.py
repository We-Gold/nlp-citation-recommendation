import argparse
import logging
from pathlib import Path

import pyarrow.parquet as pq
from tqdm.contrib.logging import logging_redirect_tqdm

from citerec.config import Config
from citerec.environment import log_environment
from citerec.evaluation.cases import load_cases
from citerec.evaluation.metrics import parse_metric
from citerec.evaluation.runner import summarize
from citerec.pipeline import Step, run_pipeline
from citerec.steps import build_steps
from citerec.steps.baseline_eval import log_summary

DEFAULT_CONFIG = Path("configs/pipeline.toml")


def build_parser() -> argparse.ArgumentParser:
    """Define the `run` and `status` commands."""

    parser = argparse.ArgumentParser(prog="citerec")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--sample", type=int, help="Run on this many seed papers per evaluation year, plus the works they cite")
    parser.add_argument("--split", default="test", help="Query set to evaluate on, from evaluation.splits (default: test)")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="Run steps that aren't done yet, with their dependencies")
    run.add_argument("steps", nargs="*", help="Steps to run (default: all)")
    run.add_argument("--force", nargs="+", default=[], help="Steps to rebuild from scratch")

    commands.add_parser("status", help="Show each step's progress")
    commands.add_parser("info", help="Show the machine, Slurm job and GPU a run would use")

    score = commands.add_parser("score", help="Score baseline_eval's saved rankings with other metrics, without rerunning")
    score.add_argument("metrics", nargs="+", help="Metrics such as map@10 or ndcg@50, at most as deep as evaluation.metrics")
    return parser


def print_status(config: Config, steps: dict[str, Step]) -> None:
    """Print one line per step showing whether it's done."""

    print(f"output: {config.output_dir}")
    for name, step in steps.items():
        status = step.status()
        print(f"{name:12s} {status.state:8s} {status.detail}")


def score_rankings(steps: dict[str, Step], names: list[str]) -> None:
    """Rescore the rankings baseline_eval saved, which go as deep as its deepest metric."""

    metrics = [parse_metric(name) for name in names]
    results = pq.read_table(steps["baseline_eval"].directory / "results.parquet").to_pylist()
    relevant = {case.query.work_id: case.relevant for case in load_cases(steps["eval_queries"].queries_path)}
    for result in results:
        result.update({metric.name: metric.score(result["ranking"], relevant[result["work_id"]]) for metric in metrics})
    log_summary(summarize(results, metrics), names)


def main() -> None:
    """Run the citerec command line."""

    # Configure logging and silence HTTP request logs
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy_logger in ("httpx", "httpx2"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    args = build_parser().parse_args()
    config = Config.load(args.config, sample=args.sample, split=args.split)
    config.split_range()
    steps = build_steps(config)

    if args.command == "status":
        print_status(config, steps)
        return
    if args.command == "score":
        score_rankings(steps, args.metrics)
        return

    log_environment(config)
    if args.command == "info":
        return

    with logging_redirect_tqdm():
        run_pipeline(steps, args.steps, args.force)
