"""A local app for rating and perturbing judge alignment samples.

uv run streamlit run rag_pipeline/judge_alignment/label_app.py

The YAML file stays the source of truth: it's re-read on every interaction, and
every change is validated against AlignmentSample and written straight back,
after copying the previous version to <file>.bak. The file's header comment
is kept as it is.
"""

import difflib
import html
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from rag_pipeline.judge_alignment.dataset import (
    DEFAULT_ALIGNMENT_SET_PATH,
    dump_samples,
    validate_entries,
)

LEVELS = ("fully_supported", "minor_unsupported", "major_unsupported")
SHORT = {
    "fully_supported": "full",
    "minor_unsupported": "minor",
    "major_unsupported": "major",
}
TARGET_PER_LEVEL = 10  # ADR 006
RUBRIC_DOC = Path(__file__).resolve().parents[2] / "docs" / "faithfulness_rubric.md"


# --- Data ---------------------------------------------------------------------


@dataclass
class Dataset:
    """The YAML file's samples as plain dicts, plus what's needed to write it back."""

    path: Path
    header: str  # the file's leading comment block, kept as it is
    entries: list[dict]

    @classmethod
    def load(cls, path: Path) -> "Dataset":
        text = path.read_text()
        header_lines = []
        for line in text.splitlines():
            if line.startswith("#") or not line.strip():
                header_lines.append(line)
            else:
                break
        header = "\n".join(header_lines).rstrip() + "\n"
        return cls(path, header, yaml.safe_load(text) or [])

    def save(self) -> list[str]:
        """Validate, back up the current file, then write. Returns any errors,
        in which case nothing is written."""
        errors = validate_entries(self.entries)
        if not errors:
            shutil.copy(self.path, self.path.with_name(self.path.name + ".bak"))
            self.path.write_text(self.header + "\n" + dump_samples(self.entries))
        return errors


@dataclass
class Filters:
    unrated_only: bool
    question: str | None  # None for all questions


# --- Sample logic (no Streamlit) ----------------------------------------------


def is_copy(sample: dict) -> bool:
    return sample.get("perturbation") is not None


def next_id(entries: list[dict]) -> str:
    numbers = [
        int(m.group(1)) for e in entries if (m := re.fullmatch(r"a(\d+)", e["id"]))
    ]
    return f"a{max(numbers, default=0) + 1:03d}"


def filter_ids(entries: list[dict], filters: Filters) -> list[str]:
    """Ids of the samples to show, in file order."""
    return [
        e["id"]
        for e in entries
        if not (filters.unrated_only and e.get("rating"))
        and filters.question in (None, e["question_id"])
    ]


def find_original(entries: list[dict], sample: dict) -> dict | None:
    """The original (unperturbed) answer to the same question, if there is one."""
    return next(
        (
            e
            for e in entries
            if e["question_id"] == sample["question_id"] and not is_copy(e)
        ),
        None,
    )


def copy_input_error(source: dict, answer: str, change: str) -> str | None:
    if not change.strip() or answer.strip() == source["answer"].strip():
        return "Change the answer and describe what you changed."
    return None


def add_copy(
    entries: list[dict], source: dict, answer: str, change: str, rating: str | None
) -> dict:
    """Insert a perturbed copy of source after the last sample for its question,
    so each question's samples stay together in the file. Returns the copy."""
    new = {
        **{k: source[k] for k in ("question_id", "question", "contexts")},
        "id": next_id(entries),
        "perturbation": change.strip(),
        "answer": answer.strip(),
        "rating": rating,
        "notes": None,
    }
    last = max(
        i for i, e in enumerate(entries) if e["question_id"] == source["question_id"]
    )
    entries.insert(last + 1, new)
    return new


def edit_copy(sample: dict, answer: str, change: str) -> None:
    """Update a perturbed copy. Clears its rating if the answer changed, since the
    old rating was for a different answer."""
    if answer.strip() != sample["answer"]:
        sample["rating"] = None
    sample.update(answer=answer.strip(), perturbation=change.strip())


# --- Display helpers ----------------------------------------------------------


def load_rubric() -> str:
    """The rubric's rules, from the first line after its title and intro onwards."""
    text = RUBRIC_DOC.read_text()
    start = text.find("Ground rules:")
    return text[start:] if start != -1 else text


def split_context(text: str) -> tuple[str, str]:
    """('Medicine · Section', body) from a chunk's prepended header lines."""
    medicine = re.search(r"^Medicine: (.*)$", text, re.MULTILINE)
    section = re.search(r"^Section: (.*)$", text, re.MULTILINE)
    body = re.sub(r"^(Medicine|Section): .*\n?", "", text, flags=re.MULTILINE).strip()
    title = " · ".join(m.group(1) for m in (medicine, section) if m)
    return title, body


def word_diff_html(old: str, new: str) -> str:
    """Word-level diff of new against old, with deletions struck through."""
    a, b = re.findall(r"\S+|\s+", old), re.findall(r"\S+|\s+", new)
    out = []
    matcher = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        removed, added = html.escape("".join(a[i1:i2])), html.escape("".join(b[j1:j2]))
        if tag == "equal":
            out.append(removed)
        if tag in ("delete", "replace"):
            out.append(f"<del style='background:#f8d7da'>{removed}</del>")
        if tag in ("insert", "replace"):
            out.append(f"<ins style='background:#d1e7dd'>{added}</ins>")
    return "<div style='white-space:pre-wrap'>" + "".join(out) + "</div>"


def coverage_table(entries: list[dict]) -> pd.DataFrame:
    """Questions × levels: how many samples have each rating."""
    rows = {}
    for e in entries:
        row = rows.setdefault(e["question_id"], {SHORT[lvl]: 0 for lvl in LEVELS})
        if e.get("rating"):
            row[SHORT[e["rating"]]] += 1
    return pd.DataFrame(rows).T.sort_index()


# --- Page sections ------------------------------------------------------------


def _save_and_rerun(
    data: Dataset, current_id: str | None = None, message: str | None = None
) -> None:
    """Save; on success, show message, move to current_id and redraw the page."""
    errors = data.save()
    if errors:
        st.error("Not saved:\n\n" + "\n".join(f"- {e}" for e in errors))
        return
    if message:
        st.toast(message)
    if current_id is None:
        st.session_state.pop("current_id", None)
    else:
        st.session_state.current_id = current_id
    st.rerun()


def _level_radio(label: str, value: str | None, **kwargs):
    return st.radio(
        label,
        LEVELS,
        index=LEVELS.index(value) if value else None,
        format_func=lambda lvl: SHORT[lvl],
        horizontal=True,
        **kwargs,
    )


def render_sidebar(entries: list[dict]) -> Filters:
    """Progress, coverage and filters."""
    with st.sidebar:
        st.subheader("Progress")
        for lvl in LEVELS:
            n = sum(e.get("rating") == lvl for e in entries)
            st.progress(
                min(n / TARGET_PER_LEVEL, 1.0),
                text=f"{SHORT[lvl]}: {n} / ~{TARGET_PER_LEVEL}",
            )
        n_unrated = sum(not e.get("rating") for e in entries)
        st.caption(f"{len(entries)} samples, {n_unrated} unrated")

        st.subheader("Coverage")
        st.caption("Number of samples with each rating")
        st.dataframe(coverage_table(entries), width="stretch")

        st.subheader("Filter")
        show = st.radio("Show", ["all", "unrated"], horizontal=True)
        questions = sorted({e["question_id"] for e in entries})
        question = st.selectbox("Question", ["all", *questions])
    return Filters(
        unrated_only=show == "unrated",
        question=None if question == "all" else question,
    )


def render_navigation(visible: list[str], entries: list[dict]) -> dict:
    """Previous/next buttons and the sample's heading. Returns the current sample."""
    current = st.session_state.get("current_id")
    if current not in visible:
        current = visible[0]
    st.session_state.current_id = current
    pos = visible.index(current)

    nav = st.columns([1, 1, 6])
    if nav[0].button("◀ Previous", disabled=pos == 0):
        st.session_state.current_id = visible[pos - 1]
        st.rerun()
    if nav[1].button("Next ▶", disabled=pos == len(visible) - 1):
        st.session_state.current_id = visible[pos + 1]
        st.rerun()

    sample = next(e for e in entries if e["id"] == current)
    origin = " · perturbed copy" if is_copy(sample) else " · original"
    nav[2].markdown(
        f"**{sample['id']}** · {sample['question_id']}{origin}"
        f" · {pos + 1} of {len(visible)}"
    )
    return sample


def render_sample(sample: dict, entries: list[dict]) -> None:
    """The question, answer, what was changed (for a copy) and the extracts."""
    st.markdown(f"#### {sample['question']}")
    st.markdown("**Answer**")
    st.info(sample["answer"])

    if is_copy(sample):
        st.markdown(f"**Perturbation**: {sample['perturbation']}")
        original = find_original(entries, sample)
        if original:
            with st.expander(
                f"Changes from the original answer ({original['id']})", expanded=True
            ):
                st.markdown(
                    word_diff_html(original["answer"], sample["answer"]),
                    unsafe_allow_html=True,
                )

    st.markdown("**Extracts**")
    expand = st.checkbox("Expand all extracts", value=True)
    for i, ctx in enumerate(sample["contexts"], start=1):
        title, body = split_context(ctx["text"])
        with st.expander(f"[{i}] {title}", expanded=expand):
            st.caption(ctx["chunk_id"])
            st.text(body)


def render_rating_form(sample: dict, data: Dataset) -> None:
    with st.form(f"rate_{sample['id']}"):
        st.markdown("**Rating**")
        rating = _level_radio(
            "Rating", sample.get("rating"), label_visibility="collapsed"
        )
        notes = st.text_area("Notes", value=sample.get("notes") or "", height=120)
        if st.form_submit_button("Save rating", type="primary"):
            sample["rating"] = rating
            sample["notes"] = notes.strip() or None
            _save_and_rerun(data, sample["id"], f"Saved {sample['id']}")


def render_copy_form(sample: dict, data: Dataset) -> None:
    with (
        st.expander("Make a perturbed copy"),
        st.form(f"copy_{sample['id']}", clear_on_submit=True),
    ):
        answer = st.text_area("Answer", value=sample["answer"], height=180)
        change = st.text_area("What you changed, and why", height=100)
        rating = _level_radio("Rating", None)
        if st.form_submit_button("Create copy"):
            error = copy_input_error(sample, answer, change)
            if error:
                st.error(error)
                return
            new = add_copy(data.entries, sample, answer, change, rating)
            _save_and_rerun(data, new["id"])


def render_edit_form(sample: dict, data: Dataset) -> None:
    with st.expander("Edit or delete this copy"):
        with st.form(f"edit_{sample['id']}"):
            answer = st.text_area("Answer", value=sample["answer"], height=180)
            change = st.text_area(
                "What you changed, and why", value=sample["perturbation"], height=100
            )
            if st.form_submit_button("Save changes"):
                edit_copy(sample, answer, change)
                _save_and_rerun(data, sample["id"])

        confirm = st.checkbox(f"Yes, delete {sample['id']}")
        if st.button("Delete copy", disabled=not confirm):
            data.entries.remove(sample)
            _save_and_rerun(data)


# --- App ----------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="Judge alignment labelling", layout="wide")
    data = Dataset.load(DEFAULT_ALIGNMENT_SET_PATH)
    filters = render_sidebar(data.entries)

    visible = filter_ids(data.entries, filters)
    if not visible:
        st.info("No samples match the filter.")
        return
    sample = render_navigation(visible, data.entries)

    left, right = st.columns([3, 2], gap="large")
    with left:
        render_sample(sample, data.entries)
    with right:
        render_rating_form(sample, data)
        with st.expander("Rubric", expanded=True):
            st.markdown(load_rubric())
        render_copy_form(sample, data)
        if is_copy(sample):
            render_edit_form(sample, data)


if __name__ == "__main__":
    main()
