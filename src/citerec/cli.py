import argparse
import logging
from pathlib import Path

from tqdm.contrib.logging import logging_redirect_tqdm

from citerec.config import Config
from citerec.environment import log_environment
from citerec.pipeline import Step, run_pipeline
from citerec.steps import build_steps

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
    return parser


def print_status(config: Config, steps: dict[str, Step]) -> None:
    """Print one line per step showing whether it's done."""

    print(f"output: {config.output_dir}")
    for name, step in steps.items():
        status = step.status()
        print(f"{name:12s} {status.state:8s} {status.detail}")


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

    log_environment(config)
    if args.command == "info":
        return

    with logging_redirect_tqdm():
        run_pipeline(steps, args.steps, args.force)
