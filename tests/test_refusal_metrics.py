import pytest

from rag_pipeline.run_evaluation import score_refusals, validate_refusal_labels


def record(id: str, answerable: bool, refusal) -> dict:
    return {
        "id": id,
        "category": "general",
        "answerable": answerable,
        "refusal": refusal,
    }


def test_valid_labels_pass():
    validate_refusal_labels({"records": [record("q1", True, False)]})


def test_invalid_labels_are_all_listed():
    run = {
        "records": [
            record("q1", True, None),
            record("q2", True, "false"),
            {"id": "q3", "category": "general", "answerable": True},
            record("q4", True, True),
        ]
    }
    with pytest.raises(ValueError) as exc:
        validate_refusal_labels(run)
    assert "q1, q2, q3" in str(exc.value)
    assert "q4" not in str(exc.value)


def test_score_refusals_covers_all_outcomes():
    run = {
        "records": [
            record("ans_ok", True, False),
            record("ans_refused", True, True),
            record("unans_refused", False, True),
            record("unans_answered", False, False),
            record("unans_refused_2", False, True),
        ]
    }
    df, summary = score_refusals(run)
    assert df.set_index("id")["outcome"].to_dict() == {
        "ans_ok": "answered",
        "ans_refused": "false_refusal",
        "unans_refused": "correct_refusal",
        "unans_answered": "missed_refusal",
        "unans_refused_2": "correct_refusal",
    }
    assert summary["refusal_rate"] == pytest.approx(2 / 3)
    assert summary["missed_refusal_rate"] == pytest.approx(1 / 3)
    assert summary["false_refusal_rate"] == pytest.approx(1 / 2)


def test_no_unanswerable_questions_gives_no_refusal_rate():
    _, summary = score_refusals({"records": [record("q1", True, False)]})
    assert summary["refusal_rate"] is None
    assert summary["missed_refusal_rate"] is None
    assert summary["false_refusal_rate"] == 0
