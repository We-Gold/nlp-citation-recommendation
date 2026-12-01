import logging
from dataclasses import replace

from citerec.config import Config
from citerec.pipeline import Step
from citerec.steps.baseline_eval import BaselineEvalStep
from citerec.steps.baselines import MostCitedStep, SeedRefsStep
from citerec.steps.bm25 import Bm25Step
from citerec.steps.eval_queries import EvalQueriesStep
from citerec.steps.graph import GraphStep
from citerec.steps.graph_coverage import GraphCoverageStep
from citerec.steps.ppr import PprStep
from citerec.steps.relation_weights import RelationWeightsStep, TrainQueriesStep
from citerec.steps.rerank import RerankStep
from citerec.steps.preprocess import PreprocessStep
from citerec.steps.rrf import RrfStep
from citerec.steps.specter2 import Specter2Step
from citerec.steps.sweep import PprSweepStep, SeedRefsSweepStep, WalkSweepStep
from citerec.steps.verify import VerifyStep
from citerec.steps.walk import WalkStep

log = logging.getLogger(__name__)

STEP_CLASSES: tuple[type[Step], ...] = (
    PreprocessStep,
    Bm25Step,
    Specter2Step,
    RrfStep,
    GraphStep,
    WalkStep,
    MostCitedStep,
    SeedRefsStep,
    TrainQueriesStep,
    RelationWeightsStep,
    PprStep,
    RerankStep,
    EvalQueriesStep,
    BaselineEvalStep,
    GraphCoverageStep,
    VerifyStep,
    WalkSweepStep,
    SeedRefsSweepStep,
    PprSweepStep,
)

# Steps that build the searchable corpus, which a sample run can borrow from the full run
CORPUS_STEPS = ("preprocess", "bm25", "specter2", "graph")


def build_steps(config: Config) -> dict[str, Step]:
    """Create every step in run order, sharing one lookup so steps can find their dependencies."""

    steps: dict[str, Step] = {}
    for step_class in STEP_CLASSES:
        steps[step_class.name] = step_class(config, steps)

    if config.sample is not None:
        reuse_full_corpus(config, steps)
    return steps


def reuse_full_corpus(config: Config, steps: dict[str, Step]) -> None:
    """Point a sample run at the full run's corpus steps when they're all finished, so it only samples queries."""

    full = build_steps(replace(config, sample=None))
    unfinished = [name for name in CORPUS_STEPS if full[name].status().state != "done"]

    if unfinished:
        log.info("sample: full run unfinished (%s), building a sample corpus", ", ".join(unfinished))
        return

    log.info("sample: searching the full corpus in %s", config.paths.output)
    for name in CORPUS_STEPS:
        steps[name] = full[name]
