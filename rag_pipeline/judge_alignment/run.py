"""Score the judge alignment dataset with one LLM judge, keeping its reasoning.

uv run python -m rag_pipeline.judge_alignment.run --label baseline
uv run python -m rag_pipeline.judge_alignment.run --label reasoning-on --reasoning true

Writes results/judge_alignment/<judge>_<label>.json. For each sample it saves the
judge's faithfulness score, the statements the judge broke the answer into, and
its verdict and reason for each statement, so disagreements with the human
ratings can be read (step 4 in docs/llm_judge_alignment.md). Samples the judge
couldn't score are saved too, with a status saying why, so failure rates can be
compared between judges (step 5).

The judge sees the contexts exactly as stored in the dataset
(`data/judge_alignment_dataset.yaml`); nothing is re-retrieved, so every judge scores
the same input.

RAGAS's evaluate() only returns the score, so this module runs the two steps of
Faithfulness._ascore itself (_create_statements, then _create_verdicts) and
scores them with Faithfulness._compute_score. These are private RAGAS methods;
tests/test_judge_alignment_run.py checks they still exist.
"""

import argparse
import asyncio
import logging
import math
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator
from ragas.metrics import Faithfulness

from rag_pipeline.config import RAGASConfig, ReasoningSetting
from rag_pipeline.judge_alignment.dataset import (
    DEFAULT_ALIGNMENT_SET_PATH,
    AlignmentSample,
    load_alignment_set,
)
from rag_pipeline.ragas_evaluation import make_ragas_llm, require_ollama_model
from rag_pipeline.run_evaluation import RESULTS_DIR, judge_file_name

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

ALIGNMENT_RESULTS_DIR = RESULTS_DIR / "judge_alignment"

# Status indicates whether the judge produced a score for a sample:
#   ok             the judge produced statements and verdicts, so there is a score
#   no_statements  the judge found no statements in the answer, so the score is NaN
#   no_verdicts    the judge produced statements but returned no verdicts, so the
#                  score is NaN
#   error          a judge call failed (timeout, or output that couldn't be parsed)
Status = Literal["ok", "no_statements", "no_verdicts", "error"]
STATUSES: tuple[Status, ...] = ("ok", "no_statements", "no_verdicts", "error")


class _SavedModel(BaseModel):
    """Verdict, JudgeRecord and JudgeRun inherit from this class. Unknown (e.g
    misspelt) keys are an error, so a mistake in a run file fails loudly.
    """

    model_config = ConfigDict(extra="forbid")


class Verdict(_SavedModel):
    """The judge's decision on one statement."""

    statement: str
    # 1 if the judge found the statement supported by the contexts, 0 if not.
    verdict: int
    # The judge's explanation of the verdict.
    reason: str


class JudgeRecord(_SavedModel):
    """Everything the judge produced for one sample, even if it failed.

    `judge_faithfulness_score`is the fraction of statements that were supported by
    the contexts, or None if the judge failed to produce a score.
    """

    id: str
    status: Status
    judge_faithfulness_score: float | None = None
    statements: list[str] | None = None
    verdicts: list[Verdict] | None = None
    error_type: str | None = None
    error: str | None = None
    seconds: float

    @property
    def n_statements(self) -> int | None:
        return None if self.statements is None else len(self.statements)

    @model_validator(mode="after")
    def _score_only_when_ok(self) -> "JudgeRecord":
        if (self.status == "ok") != (self.judge_faithfulness_score is not None):
            raise ValueError(
                f"{self.id}: judge_faithfulness_score must be set if and only if "
                f"status is ok (status={self.status!r})"
            )
        return self


class JudgeRun(_SavedModel):
    """One judge's scores for the whole alignment dataset."""

    label: str
    created: datetime
    judge: dict[str, Any]
    ragas_version: str
    dataset_path: Path
    total_seconds: float
    records: list[JudgeRecord]

    @property
    def status_counts(self) -> dict[str, int]:
        return {s: sum(r.status == s for r in self.records) for s in STATUSES}


@dataclass
class _JudgeOutputs:
    """What the judge has produced so far for one sample.

    Filled in step by step, so a failure or timeout in the verdict step still
    leaves the statements from the first step.
    """

    statements: list[str] | None = None
    verdicts: list[Verdict] | None = None
    score: float | None = None


def _to_row(sample: AlignmentSample) -> dict:
    """The input that RAGAS's faithfulness steps expect, with the frozen contexts in order."""
    return {
        "user_input": sample.question,
        "response": sample.answer,
        "retrieved_contexts": [c.text for c in sample.contexts],
    }


async def _run_judge_steps(
    metric: Faithfulness, row: dict, outputs: _JudgeOutputs
) -> Status:
    """Run the two faithfulness steps, saving each result in `outputs` as it arrives:

    1. Break the answer into statements: metric._create_statements()
    2. Judge each statement against the contexts: metric._create_verdicts()
    """
    statements = (await metric._create_statements(row, callbacks=None)).statements
    outputs.statements = statements
    if not statements:
        return "no_statements"

    verdicts = await metric._create_verdicts(row, statements, callbacks=None)
    outputs.verdicts = [Verdict(**v.model_dump()) for v in verdicts.statements]
    score = metric._compute_score(verdicts)
    if math.isnan(score):
        return "no_verdicts"
    outputs.score = score
    return "ok"


async def judge_sample(
    metric: Faithfulness, sample: AlignmentSample, timeout: float
) -> JudgeRecord:
    """Judge one sample, recording whatever the judge produced even if it fails.

    The timeout covers both judge calls together.
    """
    outputs = _JudgeOutputs()
    error_type = error = None
    start = time.perf_counter()
    try:
        status = await asyncio.wait_for(
            _run_judge_steps(metric, _to_row(sample), outputs), timeout=timeout
        )
    except Exception as e:  # includes TimeoutError
        status = "error"
        error_type = type(e).__name__
        error = str(e) or f"{error_type} after {timeout}s"
        log.warning("%s: %s: %s", sample.id, error_type, error)

    return JudgeRecord(
        id=sample.id,
        status=status,
        judge_faithfulness_score=outputs.score if status == "ok" else None,
        statements=outputs.statements,
        verdicts=outputs.verdicts,
        error_type=error_type,
        error=error,
        seconds=round(time.perf_counter() - start, 2),
    )


async def judge_dataset(
    metric: Faithfulness, samples: list[AlignmentSample], timeout: float
) -> list[JudgeRecord]:
    """Judge every sample, one after another, in a single event loop.

    One at a time so a failure can't affect other samples; one event loop
    because the judge's HTTP client can't be shared across loops.
    """
    records = []
    for i, sample in enumerate(samples, start=1):
        log.info("[%d/%d] %s", i, len(samples), sample.id)
        records.append(await judge_sample(metric, sample, timeout))
    return records


def output_path(label: str, judge_model: str) -> Path:
    return ALIGNMENT_RESULTS_DIR / f"{judge_file_name(judge_model)}_{label}.json"


def write_run(run: JudgeRun, path: Path) -> None:
    """Write the run, refusing to overwrite an earlier one."""
    if path.exists():
        raise FileExistsError(
            f"{path} already exists. Use a different --label to keep both runs."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(run.model_dump_json(indent=2))


def load_run(path: Path) -> JudgeRun:
    """Load and validate a saved run (for step 4)."""
    return JudgeRun.model_validate_json(path.read_text())


def _summary(run: JudgeRun) -> str:
    scores = [r.judge_faithfulness_score for r in run.records if r.status == "ok"]
    mean = f"{sum(scores) / len(scores):.2f}" if scores else "n/a"
    counts = ", ".join(f"{s} {n}" for s, n in run.status_counts.items())
    return (
        f"Judge {run.judge['model_name']}: {len(run.records)} samples "
        f"({counts}), mean score {mean}, {run.total_seconds:.0f}s"
    )


def run_faithfulness_judge(
    label: str,
    ragas_config: RAGASConfig,
    dataset_path: Path = DEFAULT_ALIGNMENT_SET_PATH,
) -> JudgeRun:
    """Score every sample in the alignment dataset with one faithfulness judge.

    The judge is the Ollama model described by ragas_config. Every sample gets a
    record, including ones the judge couldn't score. The run is saved to
    results/judge_alignment/<judge>_<label>.json and also returned.

    This only collects the judge's scores and reasoning. Comparing them with
    the human ratings is step 4 in docs/llm_judge_alignment.md.

    Raises FileExistsError before any scoring if that file already exists, and
    ValueError if the dataset is invalid or has unrated samples.
    """
    path = output_path(label, ragas_config.model_name)
    # Checked before scoring so a clash doesn't waste a long run.
    if path.exists():
        raise FileExistsError(
            f"{path} already exists. Use a different --label to keep both runs."
        )
    samples = load_alignment_set(dataset_path, require_ratings=True)
    require_ollama_model(ragas_config.model_name)

    metric = Faithfulness(llm=make_ragas_llm(ragas_config))
    start = time.perf_counter()
    records = asyncio.run(judge_dataset(metric, samples, ragas_config.timeout_seconds))
    run = JudgeRun(
        label=label,
        created=datetime.now().replace(microsecond=0),
        judge=asdict(ragas_config),
        ragas_version=version("ragas"),
        dataset_path=dataset_path,
        total_seconds=round(time.perf_counter() - start, 2),
        records=records,
    )
    write_run(run, path)
    print(_summary(run))
    print(f"Saved to {path}")
    return run


def parse_reasoning(value: str) -> ReasoningSetting:
    """CLI value for RAGASConfig.reasoning_level: true, false, none, low, medium, high."""
    lowered = value.lower()
    mapping = {"true": True, "false": False, "none": None}
    if lowered in mapping:
        return mapping[lowered]
    if lowered in ("low", "medium", "high"):
        return lowered
    raise argparse.ArgumentTypeError(
        f"invalid reasoning setting {value!r}; "
        "use true, false, none, low, medium or high"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--label",
        default=datetime.now().strftime("%Y%m%d_%H%M"),
        help="Name for this run, used in the results file name.",
    )
    parser.add_argument(
        "--model", help="Override RAGASConfig.model_name (an Ollama model)."
    )
    parser.add_argument(
        "--reasoning",
        type=parse_reasoning,
        # Leaves args.reasoning unset when the flag isn't given, since "none"
        # is itself a valid setting.
        default=argparse.SUPPRESS,
        help="Override RAGASConfig.reasoning_level: true, false, none, low, "
        "medium or high.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_ALIGNMENT_SET_PATH,
        help="The alignment dataset to score.",
    )
    args = parser.parse_args()

    overrides = {}
    if args.model is not None:
        overrides["model_name"] = args.model
    if hasattr(args, "reasoning"):
        overrides["reasoning_level"] = args.reasoning
    run_faithfulness_judge(
        args.label, replace(RAGASConfig(), **overrides), args.dataset
    )
