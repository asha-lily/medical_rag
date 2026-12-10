"""Shared chart styling, so every chart in the project looks the same.

Use RC_PARAMS for the base style: `plt.rcParams.update(RC_PARAMS)` in a
notebook, or `with matplotlib.rc_context(RC_PARAMS):` in library code, which
mustn't change global settings. Then call style_axes() on each Axes.

Colours are for a light chart surface. Text uses the ink colours, never a
series colour.
"""

from matplotlib.axes import Axes

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
NEUTRAL_FILL = "#f0efec"

# Categorical series colours, in the order to use them.
BLUE = "#2a78d6"
ORANGE = "#eb6834"

RC_PARAMS = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": TEXT_SECONDARY,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "text.color": TEXT,
    "font.size": 10,
    "hatch.color": SURFACE,
    "hatch.linewidth": 1.5,
}


def style_axes(ax: Axes, grid_axis: str | None = None) -> None:
    """Recessive axes: no top/right spines, optional hairline grid behind the marks."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def subtitle(ax: Axes, text: str, fontsize: float = 10) -> None:
    """A line of secondary text just above the plot area, under the title."""
    ax.text(
        0,
        1.02,
        text,
        transform=ax.transAxes,
        color=TEXT_SECONDARY,
        fontsize=fontsize,
        va="bottom",
    )
