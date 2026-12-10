"""Charts for judge alignment results, drawn from measure_alignment.py's per-sample table."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from rag_pipeline.chart_style import (
    BLUE,
    RC_PARAMS,
    SURFACE,
    TEXT_SECONDARY,
    style_axes,
    subtitle,
)
from rag_pipeline.judge_alignment.dataset import RATINGS


def _spread_ties(scores: pd.Series, step: float = 0.07) -> np.ndarray:
    """Horizontal offsets that place samples with the same score side by side,
    centred on the group, so no dot hides another."""
    offsets = np.zeros(len(scores))
    rounded = scores.round(6).to_numpy()
    for value in np.unique(rounded):
        idx = np.flatnonzero(rounded == value)
        offsets[idx] = (np.arange(len(idx)) - (len(idx) - 1) / 2) * step
    return offsets


def plot_scores_by_rating(table: pd.DataFrame, title: str, path: Path) -> None:
    """Strip chart: one dot per scored sample, grouped by rating. Disagreements
    (the table's `disagreement` column) are labelled with their sample id."""
    scored = table[table["outcome"] != "unscored"]

    with matplotlib.rc_context(RC_PARAMS):
        # A Figure rather than pyplot, so no window opens and no figure is
        # left open after saving.
        fig = Figure(figsize=(7, 4.5), dpi=150)
        ax = fig.subplots()

        ax.axhline(1.0, color=TEXT_SECONDARY, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(
            0.99,
            1.0,
            "score 1: not flagged",
            # x in axes coordinates (right edge), y in data coordinates.
            transform=ax.get_yaxis_transform(),
            color=TEXT_SECONDARY,
            fontsize=8,
            ha="right",
            va="bottom",
        )

        for x, rating in enumerate(RATINGS):
            group = scored[scored["rating"] == rating]
            xs = x + _spread_ties(group["judge_faithfulness_score"])
            ax.scatter(
                xs,
                group["judge_faithfulness_score"],
                s=70,
                color=BLUE,
                edgecolors=SURFACE,
                linewidths=1.5,
                zorder=3,
            )
            for xi, row in zip(xs, group.itertuples()):
                if row.disagreement:
                    ax.annotate(
                        row.id,
                        (xi, row.judge_faithfulness_score),
                        xytext=(7, -3),
                        textcoords="offset points",
                        fontsize=8,
                        color=TEXT_SECONDARY,
                    )

        counts = scored["rating"].value_counts()
        ax.set_xticks(
            range(len(RATINGS)),
            [
                f"{r.replace('_', ' ').capitalize()}\n(n={counts.get(r, 0)})"
                for r in RATINGS
            ],
        )
        ax.set_xlim(-0.5, len(RATINGS) - 0.5)
        ax.set_ylim(-0.05, 1.1)
        ax.set_ylabel("Judge faithfulness score")
        style_axes(ax, grid_axis="y")

        n_unscored = len(table) - len(scored)
        note = f"  ·  {n_unscored} unscored, not shown" if n_unscored else ""
        ax.set_title(title, pad=24)
        subtitle(ax, f"One dot per sample; labelled dots are disagreements{note}", 9)
        fig.tight_layout()
        fig.savefig(path)
