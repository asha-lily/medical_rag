"""Measure how well one judge run agrees with the human ratings (step 4).

uv run python -m rag_pipeline.judge_alignment.measure_alignment --run qwen3-8b_citations

--run is a judge run results file in results/judge_alignment/ (with or without .json), or a
path. Prints the metrics and writes, next to the run file:
  <run>_samples.csv           one row per sample, with its outcome
  <run>_metrics.csv           the metrics with 95% bootstrap intervals
  <run>_disagreements.md      each disagreement with the judge's reasoning
  <run>_scores_by_rating.png  the judge's score for each sample, by rating

Alignment is treated as binary (ADR 008): unsupported (minor or major) is the
positive class, and the judge flags a sample when its score is below 1.
Samples the judge couldn't score (status other than "ok") are left out of every
metric and counted separately.

Matches marked needs_review by claim_matching.py are printed for checking by
hand; their results are used as the matcher gave them.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from rag_pipeline.config import ALIGNMENT_RESULTS_DIR
from rag_pipeline.judge_alignment.charts import plot_scores_by_rating
from rag_pipeline.judge_alignment.claim_matching import ClaimCheck, check_run
from rag_pipeline.judge_alignment.dataset import (
    DEFAULT_ALIGNMENT_SET_PATH,
    AlignmentSample,
    load_alignment_set,
)
from rag_pipeline.judge_alignment.run import JudgeRecord, JudgeRun, load_run

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

UNSUPPORTED = ("minor_unsupported", "major_unsupported")

# What happened to each sample:
#   caught           unsupported, flagged, and every claim matched to a 0 verdict
#   wrong_statement  unsupported and flagged, but a claim wasn't matched to a 0
#   missed           unsupported, but scored 1
#   false_positive   fully supported, but scored below 1
#   correct_pass     fully supported, and scored 1
#   unscored         the judge produced no score (left out of the metrics)
DISAGREEMENTS = ("missed", "wrong_statement", "false_positive", "unscored")

N_BOOTSTRAP = 1000
SEED = 0


def _outcome(rating: str, flagged: bool | None, right: bool | None) -> str:
    if flagged is None:
        return "unscored"
    if rating in UNSUPPORTED:
        if not flagged:
            return "missed"
        return "caught" if right else "wrong_statement"
    return "false_positive" if flagged else "correct_pass"


def _checks_by_sample(checks: list[ClaimCheck]) -> dict[str, list[ClaimCheck]]:
    by_id: dict[str, list[ClaimCheck]] = {}
    for c in checks:
        by_id.setdefault(c.sample_id, []).append(c)
    return by_id


def build_sample_table(
    samples: list[AlignmentSample], run: JudgeRun, checks: list[ClaimCheck]
) -> pd.DataFrame:
    """One row per sample: the rating, the judge's score and what happened."""
    records = {r.id: r for r in run.records}
    missing = [s.id for s in samples if s.id not in records]
    if missing:
        raise ValueError(f"The run has no record for: {', '.join(missing)}")
    extra = sorted(set(records) - {s.id for s in samples})
    if extra:
        log.warning("Ignoring run records not in the dataset: %s", ", ".join(extra))

    checks_by_id = _checks_by_sample(checks)

    rows = []
    for s in samples:
        r = records[s.id]
        scored = r.status == "ok"
        flagged = r.judge_faithfulness_score < 1 if scored else None
        sample_checks = checks_by_id.get(s.id, [])
        # A sample is caught for the right reason only if every claim is.
        right = (
            all(c.caught for c in sample_checks)
            if scored and s.rating in UNSUPPORTED
            else None
        )
        outcome = _outcome(s.rating, flagged, right)
        rows.append(
            {
                "id": s.id,
                "question_id": s.question_id,
                "rating": s.rating,
                "status": r.status,
                "judge_faithfulness_score": r.judge_faithfulness_score,
                "flagged": flagged,
                "right_statement": right,
                "outcome": outcome,
                "disagreement": outcome in DISAGREEMENTS,
                "n_claims": len(sample_checks),
                "matched_statements": " | ".join(
                    c.matched_statement or "" for c in sample_checks
                )
                or None,
                "min_similarity": min(
                    (c.similarity for c in sample_checks if c.similarity is not None),
                    default=None,
                ),
                "needs_review": any(c.needs_review for c in sample_checks),
            }
        )
    return pd.DataFrame(rows)


def _counts(table: pd.DataFrame) -> dict[tuple[str, str], tuple[int, int]]:
    """(metric, group) -> (count, n) for every metric, from scored samples only."""
    scored = table[table["outcome"] != "unscored"]
    groups = {
        "minor": scored[scored["rating"] == "minor_unsupported"],
        "major": scored[scored["rating"] == "major_unsupported"],
        "all unsupported": scored[scored["rating"].isin(UNSUPPORTED)],
    }
    counts = {}
    for name, g in groups.items():
        counts[("recall (flagged)", name)] = (int(g["flagged"].sum()), len(g))
        counts[("recall (right statement)", name)] = (
            # right_statement is True, False or None, so count only True.
            int(g["right_statement"].map(lambda v: v is True).sum()),
            len(g),
        )
    supported = scored[scored["rating"] == "fully_supported"]
    counts[("false positive rate", "fully supported")] = (
        int(supported["flagged"].sum()),
        len(supported),
    )
    return counts


def _bootstrap_rates(
    table: pd.DataFrame, n_resamples: int, seed: int
) -> dict[tuple[str, str], np.ndarray]:
    """Each metric's rate across bootstrap resamples of questions.

    Whole questions are resampled, keeping each question's original and
    perturbed answers together, because they aren't independent.
    """
    rng = np.random.default_rng(seed)
    by_question = {q: g for q, g in table.groupby("question_id")}
    questions = list(by_question)
    rates: dict[tuple[str, str], list[float]] = {}
    for _ in range(n_resamples):
        chosen = rng.choice(questions, size=len(questions), replace=True)
        resample = pd.concat([by_question[q] for q in chosen])
        for key, (k, n) in _counts(resample).items():
            rates.setdefault(key, []).append(k / n if n else np.nan)
    return {key: np.asarray(v) for key, v in rates.items()}


def compute_metrics(
    table: pd.DataFrame, n_resamples: int = N_BOOTSTRAP, seed: int = SEED
) -> pd.DataFrame:
    """Recall (flagged), recall (right statement) and false positive rate, with
    counts and 95% bootstrap intervals."""
    boot = _bootstrap_rates(table, n_resamples, seed)
    rows = []
    for (metric, group), (k, n) in _counts(table).items():
        samples = boot[(metric, group)]
        valid = samples[~np.isnan(samples)]
        low, high = np.percentile(valid, [2.5, 97.5]) if len(valid) else (None, None)
        rows.append(
            {
                "metric": metric,
                "group": group,
                "count": k,
                "n": n,
                "rate": k / n if n else None,
                "ci_low": low,
                "ci_high": high,
            }
        )
    return pd.DataFrame(rows)


def _format_metrics(metrics: pd.DataFrame) -> str:
    lines = []
    for m in metrics.itertuples():
        # pandas stores missing rates and intervals as NaN, not None.
        rate = "n/a" if pd.isna(m.rate) else f"{m.rate:.0%}"
        ci = "" if pd.isna(m.ci_low) else f"  95% CI {m.ci_low:.0%}–{m.ci_high:.0%}"
        lines.append(f"{m.metric:<26} {m.group:<16} {m.count}/{m.n} ({rate}){ci}")
    return "\n".join(lines)


def _claim_lines(c: ClaimCheck) -> list[str]:
    """A claim and the judge statement it matched."""
    review = " **(needs review)**" if c.needs_review else ""
    if c.matched_statement is None:
        match = f"  - no judge verdicts to match{review}"
    else:
        match = (
            f'  - matched "{c.matched_statement}" '
            f"(similarity {c.similarity:.2f}, verdict {c.verdict}){review}"
        )
    return [f'- "{c.claim}"', match]


def _disagreement_section(
    row, s: AlignmentSample, r: JudgeRecord, checks: list[ClaimCheck]
) -> list[str]:
    """The markdown lines for one disagreement."""
    score = (
        "no score"
        if pd.isna(row.judge_faithfulness_score)
        else f"{row.judge_faithfulness_score:.2f}"
    )
    out = [
        f"## {row.id}: {row.outcome.replace('_', ' ')}",
        "",
        f"- **Rating:** {s.rating}",
        f"- **Judge score:** {score} (status: {r.status})",
        f"- **Question:** {s.question}",
        "",
        "**Answer**",
        "",
        *[f"> {line}" for line in s.answer.splitlines()],
        "",
    ]
    if s.unsupported_claims:
        out += ["**My unsupported claims, and the judge statement each matched**", ""]
        for c in checks:
            out += _claim_lines(c)
        out.append("")
    if r.verdicts:
        out += ["**Judge's verdicts**", ""]
        out += [f"- [{v.verdict}] {v.statement} — *{v.reason}*" for v in r.verdicts]
        out.append("")
    if r.error:
        out += [f"**Error:** {r.error_type}: {r.error}", ""]
    return out + ["**Cause:** ", ""]


def disagreements_markdown(
    table: pd.DataFrame,
    samples: list[AlignmentSample],
    run: JudgeRun,
    checks: list[ClaimCheck],
) -> str:
    """Every disagreement, with the judge's statements, verdicts and reasons."""
    samples_by_id = {s.id: s for s in samples}
    records = {r.id: r for r in run.records}
    checks_by_id = _checks_by_sample(checks)
    rows = table[table["disagreement"]]
    out = [
        f"# Disagreements: {run.label} ({run.judge['model_name']})",
        "",
        (
            f"{len(rows)} of {len(table)} samples. Fill in each **Cause** after "
            "reading the judge's reasoning."
        ),
        "",
    ]
    for row in rows.itertuples():
        out += _disagreement_section(
            row, samples_by_id[row.id], records[row.id], checks_by_id.get(row.id, [])
        )
    return "\n".join(out)


def _print_summary(
    run: JudgeRun,
    table: pd.DataFrame,
    metrics: pd.DataFrame,
    checks: list[ClaimCheck],
) -> None:
    """Print the metrics, the outcome counts and the claim matches to check."""
    print(f"\n=== Alignment: {run.label}, judge {run.judge['model_name']} ===")
    print(_format_metrics(metrics))
    n_unscored = int((table["outcome"] == "unscored").sum())
    if n_unscored:
        print(f"Left out (unscored by the judge): {n_unscored}")
    outcomes = ", ".join(f"{k} {v}" for k, v in table["outcome"].value_counts().items())
    print(f"\nOutcomes: {outcomes}")

    review = [c for c in checks if c.needs_review]
    if review:
        print(f"\nCheck these {len(review)} claim matches by hand:")
        for c in review:
            matched = c.matched_statement or "(no verdicts)"
            sim = "" if c.similarity is None else f" sim {c.similarity:.2f}"
            runner = (
                ""
                if c.runner_up_similarity is None
                else f", runner-up {c.runner_up_similarity:.2f}"
            )
            print(f'  {c.sample_id}: "{c.claim}"\n    -> "{matched}"{sim}{runner}')


def _resolve_run_path(run: str) -> Path:
    path = Path(run)
    if path.exists():
        return path
    path = ALIGNMENT_RESULTS_DIR / (run if run.endswith(".json") else f"{run}.json")
    if not path.exists():
        raise FileNotFoundError(f"No run file at {path}")
    return path


def measure(
    run_path: Path,
    dataset_path: Path = DEFAULT_ALIGNMENT_SET_PATH,
    out_dir: Path | None = None,
    embed=None,
) -> pd.DataFrame:
    """Measure one run against the ratings, print the results and write the files.

    Returns the metrics table.
    """
    samples = load_alignment_set(
        dataset_path, require_ratings=True, require_claims=True
    )
    run = load_run(run_path)
    checks = check_run(samples, run, embed)
    table = build_sample_table(samples, run, checks)
    metrics = compute_metrics(table)

    out_dir = out_dir or run_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = run_path.stem
    paths = {
        "samples": out_dir / f"{stem}_samples.csv",
        "metrics": out_dir / f"{stem}_metrics.csv",
        "disagreements": out_dir / f"{stem}_disagreements.md",
        "chart": out_dir / f"{stem}_scores_by_rating.png",
    }
    table.to_csv(paths["samples"], index=False)
    metrics.to_csv(paths["metrics"], index=False)
    paths["disagreements"].write_text(
        disagreements_markdown(table, samples, run, checks)
    )
    plot_scores_by_rating(
        table,
        f"Judge score by human rating: {run.label} ({run.judge['model_name']})",
        paths["chart"],
    )

    _print_summary(run, table, metrics, checks)
    print("\nSaved:")
    for p in paths.values():
        print(f"  {p}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--run",
        required=True,
        help="A run file in results/judge_alignment/ (e.g. qwen3-8b_citations), "
        "or a path to one.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_ALIGNMENT_SET_PATH,
        help="The alignment dataset the run was scored on.",
    )
    args = parser.parse_args()
    measure(_resolve_run_path(args.run), args.dataset)
