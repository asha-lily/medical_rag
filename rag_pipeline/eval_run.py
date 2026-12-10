"""The saved output of one evaluation run: results/run_<label>.json.

run_evaluation.py writes a run with `refusal: null` on every record; the labels
are then set to true/false by hand before the run is scored. Loading checks the
file against these models, so a misspelt key or a label like "false" (a string)
fails at load time instead of being scored wrongly.
"""

from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, StrictBool

from rag_pipeline.config import RESULTS_DIR


class _SavedModel(BaseModel):
    """Unknown (e.g. misspelt) keys are an error, so a mistake in a hand-edited
    run file fails loudly.
    """

    model_config = ConfigDict(extra="forbid")


class RetrievedDoc(_SavedModel):
    """A retrieved chunk, as the generator saw it."""

    page_content: str
    metadata: dict[str, Any]

    @classmethod
    def from_document(cls, doc: Document) -> "RetrievedDoc":
        return cls(page_content=doc.page_content, metadata=doc.metadata)

    def to_document(self) -> Document:
        return Document(page_content=self.page_content, metadata=self.metadata)


class EvalRecord(_SavedModel):
    """One ground truth question, with what was retrieved and generated for it."""

    id: str
    question: str
    category: str | None
    answerable: bool
    reference_answer: str
    answer: str
    # Labelled by hand: null until labelled, then strictly true or false.
    refusal: StrictBool | None = None
    docs: list[RetrievedDoc]


class EvalRun(_SavedModel):
    """Retrieval and generation for every ground truth question."""

    label: str
    created: datetime
    # asdict() of each config dataclass the run used, keyed by name.
    config: dict[str, dict[str, Any]]
    # Answerable questions whose evidence quotes aren't in this run's index.
    unfindable_evidence: list[str]
    records: list[EvalRecord]

    def require_refusal_labels(self) -> None:
        """Raise if any record hasn't been labelled as a refusal or not."""
        missing = [rec.id for rec in self.records if rec.refusal is None]
        if missing:
            raise ValueError(
                f"`refusal` must be true or false; missing for: {', '.join(missing)}"
            )

    def answered_records(self) -> list[EvalRecord]:
        """Records that faithfulness can be scored on: answerable and answered."""
        self.require_refusal_labels()
        return [rec for rec in self.records if rec.answerable and not rec.refusal]


def eval_run_path(label: str) -> Path:
    return RESULTS_DIR / f"run_{label}.json"


def save_eval_run(run: EvalRun) -> Path:
    path = eval_run_path(run.label)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(run.model_dump_json(indent=2))
    return path


def load_eval_run(label: str) -> EvalRun:
    return EvalRun.model_validate_json(eval_run_path(label).read_text())
