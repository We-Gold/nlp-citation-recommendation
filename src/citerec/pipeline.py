import json
import logging
import shutil
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from citerec.config import Config
from citerec.utils import read_json, write_json

if TYPE_CHECKING:
    from citerec.retrieval.base import Retriever

log = logging.getLogger(__name__)

MANIFEST = "_manifest.json"
PROGRESS = "_progress.json"


@dataclass(frozen=True)
class Status:
    """Where a step stands, with a short human-readable detail."""

    state: Literal["done", "partial", "stale", "todo"]
    detail: str = ""


class Step(ABC):
    """One stage of the pipeline, which tracks its own progress so finished work is never redone."""

    name: ClassVar[str]
    depends_on: ClassVar[tuple[str, ...]] = ()
    # Steps that work on a query set keep one output folder per split; test keeps the plain name
    per_split: ClassVar[bool] = False

    def __init__(self, config: Config, steps: dict[str, "Step"]):
        self.config = config
        self.steps = steps
        folder = self.name if not self.per_split or config.split == "test" else f"{self.name}-{config.split}"
        self.directory = config.output_dir / folder

    @abstractmethod
    def params(self) -> dict[str, Any]:
        """Settings that change this step's output, so changing one forces a rebuild."""

    @abstractmethod
    def run(self) -> dict[str, Any]:
        """Build the step's outputs and return counts worth recording."""

    def outputs_valid(self) -> bool:
        """Check that a finished step's files are still on disk."""

        return True

    def progress(self) -> str | None:
        """Describe partial work kept from an interrupted run, if any."""

        return None

    def manifest(self) -> dict[str, Any] | None:
        """Load the record written when this step last finished."""

        return read_json(self.directory / MANIFEST)

    def run_id(self) -> str | None:
        """Identify the finished run, so downstream steps notice when it changes."""

        manifest = self.manifest()
        return manifest["run_id"] if manifest else None

    def fingerprint(self) -> dict[str, Any]:
        """Combine this step's params with the runs it builds on."""

        upstream = {name: self.steps[name].run_id() for name in self.depends_on}

        # Normalize through JSON to match the stored fingerprint
        return json.loads(json.dumps({"params": self.params(), "upstream": upstream}))

    def status(self) -> Status:
        """Decide whether this step is done, partway through, out of date or not started."""

        manifest = self.manifest()

        # Identify unfinished upstream steps and report which ones this step is waiting on
        unfinished = [name for name in self.depends_on if self.steps[name].status().state != "done"]
        if manifest is not None and unfinished:
            return Status("stale", f"waiting on {', '.join(unfinished)}")

        # Report progress from an interrupted run
        if manifest is None:
            detail = self.progress() if self._progress_matches() else None
            return Status("partial", detail) if detail else Status("todo")

        # Check the settings and outputs of the finished run
        if manifest["fingerprint"] != self.fingerprint():
            return Status("stale", "params or upstream changed")
        if not self.outputs_valid():
            return Status("stale", "outputs missing or incomplete")

        counts = ", ".join(f"{key}={value:,}" for key, value in manifest["counts"].items())
        return Status("done", counts)

    def execute(self) -> None:
        """Run the step, keeping partial work only if it was made with the same settings."""

        fingerprint = self.fingerprint()

        # Discard partial work from outdated settings
        if not self._progress_matches():
            shutil.rmtree(self.directory, ignore_errors=True)
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / MANIFEST).unlink(missing_ok=True)
        write_json(self.directory / PROGRESS, {"fingerprint": fingerprint})

        counts = self.run()

        # Record the finished run
        write_json(
            self.directory / MANIFEST,
            {
                "run_id": uuid.uuid4().hex,
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "fingerprint": fingerprint,
                "counts": counts,
            },
        )

    def reset(self) -> None:
        """Delete everything this step has produced."""

        shutil.rmtree(self.directory, ignore_errors=True)

    def _progress_matches(self) -> bool:
        """Check whether partial work on disk was made with the current settings."""

        progress = read_json(self.directory / PROGRESS)
        return progress is not None and progress["fingerprint"] == self.fingerprint()


class RetrieverStep(Step):
    """A step whose output can be searched, so evaluation can use it by name."""

    @abstractmethod
    def retriever(self) -> "Retriever":
        """Load the step's output as a retriever."""


def run_pipeline(steps: dict[str, Step], targets: list[str], force: list[str]) -> None:
    """Run the requested steps and their dependencies in order, skipping any that are done."""

    selected = with_dependencies(steps, targets or list(steps))

    for name, step in steps.items():
        if name not in selected:
            continue
        if name in force:
            step.reset()

        # Skip finished steps
        status = step.status()
        if status.state == "done":
            log.info("%s: done, skipping (%s)", name, status.detail)
            continue

        # Stop if a dependency is unfinished
        unfinished = [dependency for dependency in step.depends_on if steps[dependency].status().state != "done"]
        if unfinished:
            raise RuntimeError(f"{name} needs {', '.join(unfinished)} to finish first")

        detail = f" ({status.detail})" if status.detail else ""
        log.info("%s: %s%s, running", name, status.state, detail)
        step.execute()
        log.info("%s: finished", name)


def with_dependencies(steps: dict[str, Step], targets: list[str]) -> set[str]:
    """Expand the requested step names to include everything they depend on."""

    unknown = [target for target in targets if target not in steps]
    if unknown:
        raise ValueError(f"Unknown steps: {', '.join(unknown)}; choose from {', '.join(steps)}")

    selected: set[str] = set()
    pending = list(targets)
    while pending:
        name = pending.pop()
        if name not in selected:
            selected.add(name)
            pending.extend(steps[name].depends_on)
    return selected
