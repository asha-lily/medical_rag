"""Build the dataset used to evaluate judge alignment. Uses the results from a saved pipeline run.

uv run python -m rag_pipeline.judge_alignment.build_dataset --from-run baseline

Writes one sample for each question that is answerable and was answered, with the answer and the retrieved contexts copied exactly as the run saved them. Perturbed copies and all ratings are then added by hand. The script refuses to write to a file that already holds samples, so it can't wipe out labels.
"""

import argparse
import logging
from datetime import date
from pathlib import Path

import yaml

from rag_pipeline.generation import strip_citations
from rag_pipeline.judge_alignment.dataset import (
    DEFAULT_ALIGNMENT_SET_PATH,
    dump_samples,
)
from rag_pipeline.refusal_metrics import validate_refusal_labels
from rag_pipeline.run_evaluation import load_run

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

HEADER = """\
# Judge alignment dataset (see docs/llm_judge_alignment.md and ADR 006)
#
# Original samples built from results/run_{label}.json.
#
# Fields:
#   id               Unique, stable ID (a001, a002, ...).
#   question_id      The question's id in data/ground_truth_dataset.yaml.
#   perturbation     null for an original answer; otherwise, a description of
#                    what I intentionally changed in the answer in order to test 
#                    specific behaviour in the judge.
#   question         The question, as asked.
#   contexts         The retrieved chunks the answer was generated from, in
#                    rank order, with text exactly as the judge receives it.
#   answer           The answer to rate.
#   rating           My rubric label: fully_supported | minor_unsupported |
#                    major_unsupported.
#   notes            Optional free text.
"""


def select_answered(run: dict) -> list[dict]:
    """Records that faithfulness can be computed on: answerable and answered."""
    validate_refusal_labels(run)
    return [r for r in run["records"] if r["answerable"] and not r["refusal"]]


def record_to_sample(record: dict, sample_id: str) -> dict:
    return {
        "id": sample_id,
        "question_id": record["id"],
        "perturbation": None,
        "question": record["question"],
        "contexts": [
            {"chunk_id": d["metadata"]["chunk_id"], "text": d["page_content"]}
            for d in record["docs"]
        ],
        # Stored as the judge receives it: score_ragas strips [i] markers.
        "answer": strip_citations(record["answer"]),
        "rating": None,
        "notes": None,
    }


def write_alignment_set(samples: list[dict], path: Path, label: str) -> None:
    if path.exists():
        with open(path) as f:
            if yaml.safe_load(f):
                raise FileExistsError(
                    f"{path} already contains samples; refusing to overwrite. "
                    "Delete it or empty it first if you really want to rebuild it."
                )
    header = HEADER.format(label=label, created=date.today().isoformat())
    path.write_text(header + "\n" + dump_samples(samples))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--from-run", required=True, help="Label of the saved run, e.g. baseline"
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_ALIGNMENT_SET_PATH)
    args = parser.parse_args()

    run = load_run(args.from_run)
    records = select_answered(run)
    samples = [record_to_sample(r, f"a{i:03d}") for i, r in enumerate(records, 1)]
    write_alignment_set(samples, args.output, args.from_run)
    log.info(
        "Wrote %d original samples (%s) to %s",
        len(samples),
        ", ".join(r["id"] for r in records),
        args.output,
    )


if __name__ == "__main__":
    main()
