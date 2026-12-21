"""Load and validate the judge alignment dataset (data/judge_alignment_dataset.yaml)."""

from pathlib import Path
from typing import Annotated, Literal, get_args

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from rag_pipeline.retrieval_metrics import normalise

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ALIGNMENT_SET_PATH = _PROJECT_ROOT / "data" / "judge_alignment_dataset.yaml"

Rating = Literal["fully_supported", "minor_unsupported", "major_unsupported"]
RATINGS: tuple[Rating, ...] = get_args(Rating)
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
    # The unsupported text in the answer, copied word for word, however it got
    # there (added by a perturbation, or written by the generator). Used to
    # check that the judge marked the right statement unsupported. Leave it
    # null for fully_supported answers.
    unsupported_claims: list[NonEmptyStr] | None = Field(default=None, min_length=1)
    notes: str | None = None

    @model_validator(mode="after")
    def _check_unsupported_claims(self) -> "AlignmentSample":
        if not self.unsupported_claims:
            return self
        if self.rating == "fully_supported":
            raise ValueError("a fully_supported answer can't have unsupported_claims")
        # Compared after normalise(), so differences in case, whitespace and
        # punctuation variants (e.g. curly quotes) don't matter.
        answer = normalise(self.answer)
        missing = [c for c in self.unsupported_claims if normalise(c) not in answer]
        if missing:
            raise ValueError(
                "unsupported_claims must be copied from the answer; not found: "
                + "; ".join(repr(c) for c in missing)
            )
        return self


# The order fields are written to the YAML file in.
FIELD_ORDER = (
    "id",
    "question_id",
    "perturbation",
    "question",
    "contexts",
    "answer",
    "rating",
    "unsupported_claims",
    "notes",
)


class _BlockStyleDumper(yaml.SafeDumper):
    """Writes multi-line strings as `|` blocks so answers and chunks stay readable."""


def _represent_str(dumper: yaml.SafeDumper, s: str) -> yaml.ScalarNode:
    style = "|" if "\n" in s else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", s, style=style)


_BlockStyleDumper.add_representer(str, _represent_str)


def dump_samples(samples: list[dict]) -> str:
    """YAML for the samples, with fields in FIELD_ORDER and a blank line between."""
    ordered = [{k: s.get(k) for k in FIELD_ORDER} for s in samples]
    return "\n".join(
        yaml.dump(
            [s],
            Dumper=_BlockStyleDumper,
            sort_keys=False,
            allow_unicode=True,
            width=float("inf"),  # don't wrap long lines
        )
        for s in ordered
    )


def validate_entries(entries: list[dict]) -> list[str]:
    """Every problem with the raw entries: per-sample schema errors and duplicate ids."""
    errors: list[str] = []
    for i, entry in enumerate(entries):
        label = f"entry {i} ({entry.get('id') or 'no id'})"
        try:
            AlignmentSample.model_validate(entry)
        except ValidationError as e:
            errors += _format_validation_error(label, e)
    ids = [entry.get("id") for entry in entries if entry.get("id")]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    errors += [f"{sample_id}: duplicate id" for sample_id in duplicates]
    return errors


def _format_validation_error(label: str, error: ValidationError) -> list[str]:
    return [
        f"{label}: {'.'.join(str(part) for part in e['loc'])}: {e['msg']}"
        for e in error.errors()
    ]


def load_alignment_set(
    path: Path = DEFAULT_ALIGNMENT_SET_PATH,
    require_ratings: bool = False,
    require_claims: bool = False,
) -> list[AlignmentSample]:
    """Load the samples, raising one error that lists every problem found.

    Pydantic checks each entry on its own; the checks that need the whole
    dataset (duplicate ids, unrated samples) are done here. Set
    require_ratings=True when measuring alignment (step 4), so unrated samples
    are caught rather than silently dropped. Set require_claims=True when
    checking which statements the judge flagged, so every minor or major
    sample must have unsupported_claims.
    """
    with open(path) as f:
        entries = yaml.safe_load(f) or []

    errors = validate_entries(entries)
    samples = [] if errors else [AlignmentSample.model_validate(e) for e in entries]

    if require_ratings:
        errors += [f"{s.id}: not rated yet" for s in samples if s.rating is None]
    if require_claims:
        errors += [
            f"{s.id}: rated {s.rating} but has no unsupported_claims"
            for s in samples
            if s.rating in ("minor_unsupported", "major_unsupported")
            and not s.unsupported_claims
        ]

    if errors:
        raise ValueError(f"Invalid alignment set {path}:\n  " + "\n  ".join(errors))
    return samples
