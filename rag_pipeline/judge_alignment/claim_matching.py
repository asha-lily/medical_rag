"""Check whether the judge marked the right statement unsupported.

A judge "catches" an unsupported answer if it gives a score below 1, but the 0
verdict could be on a different statement from the one that's actually
unsupported. Each minor or major sample records its unsupported text in
`unsupported_claims`, so for each claim this finds the judge statement most
similar to it and checks that statement's verdict.

The judge rewords statements (replacing pronouns, splitting and rephrasing
sentences), so they're compared by embedding similarity rather than exact text.
The best match is used rather than a fixed threshold: the right statement only
has to be more similar than the others in the same answer. Matches that are
weak, or nearly tied with another statement, are marked for checking by hand.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from rag_pipeline.judge_alignment.dataset import AlignmentSample
from rag_pipeline.judge_alignment.run import JudgeRecord, JudgeRun

# Takes a list of texts and returns one embedding per text.
Embed = Callable[[list[str]], list[list[float]]]

# Starting values, to calibrate against a manual check of one run.
# A best match below this similarity is checked by hand.
REVIEW_BELOW = 0.8
# A runner-up this close to the best match is checked by hand, since the claim
# may have been split across two statements, or matched to the wrong one.
CLOSE_MARGIN = 0.05


@dataclass
class ClaimCheck:
    """How the judge treated one unsupported claim."""

    sample_id: str
    claim: str
    # The judge statement most similar to the claim, and its verdict
    # (0 = unsupported). None if the judge returned no verdicts.
    matched_statement: str | None
    similarity: float | None
    verdict: int | None
    # The second most similar statement, to help when checking by hand.
    runner_up_statement: str | None
    runner_up_similarity: float | None
    runner_up_verdict: int | None
    # True if the matched statement was marked unsupported. None if the judge
    # returned no verdicts, so there's nothing to check.
    caught: bool | None
    needs_review: bool


def _cosine_similarities(claim: list[float], statements: list[list[float]]):
    a = np.asarray(claim, dtype=float)
    b = np.asarray(statements, dtype=float)
    return b @ a / (np.linalg.norm(b, axis=1) * np.linalg.norm(a))


def check_claims(
    sample: AlignmentSample, record: JudgeRecord, embed: Embed
) -> list[ClaimCheck]:
    """One ClaimCheck per unsupported claim in the sample (none if it has none).

    Each claim is matched to the most similar statement attached to the judge's
    verdicts, since those are the statements the verdicts apply to. If the
    judge returned no verdicts, there's nothing to match against, so every
    claim is returned unmatched and marked for checking by hand.
    """
    claims = sample.unsupported_claims or []
    verdicts = record.verdicts or []
    if not verdicts:
        return [
            ClaimCheck(
                sample_id=sample.id,
                claim=c,
                matched_statement=None,
                similarity=None,
                verdict=None,
                runner_up_statement=None,
                runner_up_similarity=None,
                runner_up_verdict=None,
                caught=None,
                needs_review=True,
            )
            for c in claims
        ]
    if not claims:
        return []

    statements = [v.statement for v in verdicts]
    vectors = embed(claims + statements)
    claim_vectors, statement_vectors = vectors[: len(claims)], vectors[len(claims) :]

    checks = []
    for claim, claim_vector in zip(claims, claim_vectors):
        sims = _cosine_similarities(claim_vector, statement_vectors)
        order = np.argsort(sims)[::-1]
        best = int(order[0])
        second = int(order[1]) if len(order) > 1 else None
        best_sim = float(sims[best])
        second_sim = float(sims[second]) if second is not None else None
        checks.append(
            ClaimCheck(
                sample_id=sample.id,
                claim=claim,
                matched_statement=statements[best],
                similarity=round(best_sim, 3),
                verdict=verdicts[best].verdict,
                runner_up_statement=statements[second] if second is not None else None,
                runner_up_similarity=(
                    round(second_sim, 3) if second_sim is not None else None
                ),
                runner_up_verdict=(
                    verdicts[second].verdict if second is not None else None
                ),
                caught=verdicts[best].verdict == 0,
                needs_review=best_sim < REVIEW_BELOW
                or (second_sim is not None and best_sim - second_sim < CLOSE_MARGIN),
            )
        )
    return checks


def check_run(
    samples: list[AlignmentSample], run: JudgeRun, embed: Embed | None = None
) -> list[ClaimCheck]:
    """ClaimChecks for every unsupported claim in the dataset, for one judge run.

    embed defaults to the pipeline's BGE model's embed_documents. Claims and
    statements are compared symmetrically, so both must be embedded the same
    way, without BGE's query instruction.
    """
    if embed is None:
        # Imported here so tests with a fake embed don't load the model.
        from rag_pipeline.vector_store import create_embedding_model

        embed = create_embedding_model().embed_documents

    records = {r.id: r for r in run.records}
    missing = [s.id for s in samples if s.unsupported_claims and s.id not in records]
    if missing:
        raise ValueError(f"No judge record for: {', '.join(missing)}")
    return [
        check
        for s in samples
        if s.unsupported_claims
        for check in check_claims(s, records[s.id], embed)
    ]
