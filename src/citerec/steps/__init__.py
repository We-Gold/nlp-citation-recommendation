from citerec.config import Config
from citerec.pipeline import Step
from citerec.steps.baseline_eval import BaselineEvalStep
from citerec.steps.bm25 import Bm25Step
from citerec.steps.eval_queries import EvalQueriesStep
from citerec.steps.graph import GraphStep
from citerec.steps.preprocess import PreprocessStep
from citerec.steps.rrf import RrfStep
from citerec.steps.specter2 import Specter2Step
from citerec.steps.walk import WalkStep

STEP_CLASSES: tuple[type[Step], ...] = (
    PreprocessStep,
    Bm25Step,
    Specter2Step,
    RrfStep,
    GraphStep,
    WalkStep,
    EvalQueriesStep,
    BaselineEvalStep,
)


def build_steps(config: Config) -> dict[str, Step]:
    """Create every step in run order, sharing one lookup so steps can find their dependencies."""

    steps: dict[str, Step] = {}
    for step_class in STEP_CLASSES:
        steps[step_class.name] = step_class(config, steps)
    return steps
