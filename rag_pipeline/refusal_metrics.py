import pandas as pd

from rag_pipeline.eval_run import EvalRun


def _outcome(answerable: bool, refusal: bool) -> str:
    if answerable:
        return "false_refusal" if refusal else "answered"
    return "correct_refusal" if refusal else "missed_refusal"


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def score_refusals(run: EvalRun) -> tuple[pd.DataFrame, dict]:
    """Per-question refusal outcomes, plus refusal / missed / false refusal rates.

    Raises ValueError if any record's refusal label is missing.
    """
    run.require_refusal_labels()
    rows = [
        {
            "id": rec.id,
            "category": rec.category,
            "answerable": rec.answerable,
            "refusal": rec.refusal,
            "outcome": _outcome(rec.answerable, rec.refusal),
        }
        for rec in run.records
    ]
    df = pd.DataFrame(
        rows, columns=["id", "category", "answerable", "refusal", "outcome"]
    )

    unanswerable = df[~df["answerable"].astype(bool)]
    answerable = df[df["answerable"].astype(bool)]
    n_refused = int(unanswerable["refusal"].sum())
    n_false = int(answerable["refusal"].sum())
    refusal_rate = _rate(n_refused, len(unanswerable))
    summary = {
        "n_unanswerable": len(unanswerable),
        "n_refused_unanswerable": n_refused,
        "refusal_rate": refusal_rate,
        "missed_refusal_rate": None if refusal_rate is None else 1 - refusal_rate,
        "n_answerable": len(answerable),
        "n_refused_answerable": n_false,
        "false_refusal_rate": _rate(n_false, len(answerable)),
    }
    return df, summary
