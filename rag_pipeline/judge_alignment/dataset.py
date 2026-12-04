"""Load and validate the judge alignment dataset (data/judge_alignment_dataset.yaml)."""

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ALIGNMENT_SET_PATH = _PROJECT_ROOT / "data" / "judge_alignment_dataset.yaml"

Rating = Literal["fully_supported", "minor_unsupported", "major_unsupported"]
NonEmptyStr = Annotated[str, Field(min_length=1)]


class Context(BaseModel):
    """One retrieved chunk, with its text exactly as the judge receives it."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: NonEmptyStr
    text: NonEmptyStr


class AlignmentSample(BaseModel):
    """One answer to rate, frozen with the contexts it was generated from."""

    model_config = ConfigDict(extra="forbid")  # catches misspelt keys

    id: NonEmptyStr
    question_id: NonEmptyStr
    question: NonEmptyStr
    contexts: list[Context] = Field(min_length=1)
    answer: NonEmptyStr
    perturbation: str | None = None
    rating: Rating | None = None
    notes: str | None = None


def _format_validation_error(label: str, error: ValidationError) -> list[str]:
    return [
        f"{label}: {'.'.join(str(part) for part in e['loc'])}: {e['msg']}"
        for e in error.errors()
    ]


def load_alignment_set(
    path: Path = DEFAULT_ALIGNMENT_SET_PATH, require_ratings: bool = False
) -> list[AlignmentSample]:
    """Load the samples, raising one error that lists every problem found.

    Pydantic checks each entry on its own; the checks that need the whole
    dataset (duplicate ids, unrated samples) are done here. Set
    require_ratings=True when measuring alignment (step 4), so unrated samples
    are caught rather than silently dropped.
    """
    with open(path) as f:
        entries = yaml.safe_load(f) or []

    samples: list[AlignmentSample] = []
    errors: list[str] = []
    for i, entry in enumerate(entries):
        label = f"entry {i} ({entry.get('id') or 'no id'})"
        try:
            samples.append(AlignmentSample.model_validate(entry))
        except ValidationError as e:
            errors += _format_validation_error(label, e)

    ids = [entry.get("id") for entry in entries if entry.get("id")]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    errors += [f"{sample_id}: duplicate id" for sample_id in duplicates]

    if require_ratings:
        errors += [f"{s.id}: not rated yet" for s in samples if s.rating is None]

    if errors:
        raise ValueError(f"Invalid alignment set {path}:\n  " + "\n  ".join(errors))
    return samples
