"""Figure 4. Associations between compute configurations and activities."""

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from figure_typography import TEXT_STYLE
from plot_figure2_descriptive import audit_labels
from captions import figure4 as latex_caption
from exhibit_io import OUT
from rq2_data import CONFIGS, OUTCOMES, SPECS, load_results, require


TARGET = OUT / "figures"
ROWS = np.array([6.2, 5.2, 3.6, 2.6, 1.0, 0.0])
LIMITS = [(-10, 42), (-42, 10), (-10, 46), (-10, 40)]
DODGE = .16
NAVY, BRICK = "#1F4E79", "#B03A2E"
# Match Figures 2 and 3 when all three are placed at a 180 mm manuscript width.
FIGURE_WIDTH = 12.8
TYPE_SCALE = FIGURE_WIDTH * 25.4 / 180
TITLES = ("Foundation\nmodel topic", "Training and\nfine-tuning",
          "Prompting and\nagentic inference", "Benchmarking\nand evaluation")
STYLE = {
    **TEXT_STYLE,
    "font.size": 8 * TYPE_SCALE, "font.weight": "normal", "pdf.fonttype": 42, "ps.fonttype": 42,
    "svg.fonttype": "none", "svg.hashsalt": "figure4-rq2",
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": "#222222", "axes.linewidth": .8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "xtick.direction": "out", "ytick.direction": "out", "xtick.color": "#222222",
    "ytick.color": "#222222", "xtick.major.size": 3.2, "ytick.major.size": 3.2,
    "xtick.major.width": .7, "ytick.major.width": .7, "xtick.labelsize": 8 * TYPE_SCALE,
}


def require_matplotlib_panel_alignment(axes, spans):
    """Check physical scale, grouped rows, title baselines and space between markers."""
    np.testing.assert_allclose([ax.bbox.width / span for ax, span in zip(axes, spans)],
                               axes[0].bbox.width / spans[0])
    points = np.column_stack((np.zeros(len(ROWS)), ROWS))
    gaps = [b.bbox.x0 - a.bbox.x1 for a, b in zip(axes, axes[1:])]
    np.testing.assert_allclose(gaps, gaps[0])
    for ax in axes[1:]:
        np.testing.assert_allclose(ax.transData.transform(points)[:, 1],
                                   axes[0].transData.transform(points)[:, 1])
        for title, reference in zip(ax.texts, axes[0].texts):
            np.testing.assert_allclose(title.get_transform().transform(title.get_position())[1],
                                       reference.get_transform().transform(reference.get_position())[1])
        distance = ax.transData.transform((0, DODGE))[1] - ax.transData.transform((0, -DODGE))[1]
        require(distance > (5.4 + 1.4 + 5.2 + .6) / 2 * ax.figure.dpi / 72,
                "sample markers overlap vertically")


def build_figure(models, cells):
    mpl.rcParams.update(STYLE)
    spans = [right - left for left, right in LIMITS]
    fig = plt.figure(figsize=(FIGURE_WIDTH, 4.4), dpi=600)
    grid = fig.add_gridspec(1, 4, width_ratios=spans, wspace=.14,
                            left=.257, right=.982, top=.70, bottom=.19)
    axes = [fig.add_subplot(g) for g in grid]
    full, within = SPECS
    markers = {
        full: dict(color=NAVY, markerfacecolor="white", markersize=5.4, markeredgewidth=1.4),
        within: dict(color=BRICK, markerfacecolor=BRICK, markersize=5.2, markeredgewidth=.6),
    }
    labels = [v.replace("Local physical hardware", "Local hardware") for v in CONFIGS.values()]
    for i, (ax, outcome, (left, right), title) in enumerate(zip(axes, OUTCOMES, LIMITS, TITLES)):
        ax.set(xlim=(left, right), ylim=(-.7, 6.9))
        ticks = [x for x in range(-40, 41, 20) if left <= x <= right]
        ax.set_xticks(ticks)
        for x in ticks:
            if x != 0:
                ax.axvline(x, color="#ECECEC", lw=.6, zorder=0)
        ax.axvline(0, color="#333333", lw=.9, dashes=(3.5, 2.5), zorder=1)
        ax.set_yticks(ROWS, labels, fontsize=8.2 * TYPE_SCALE, fontweight="normal")
        ax.tick_params(axis="y", left=i == 0, labelleft=i == 0, pad=5)
        ax.spines["left"].set_visible(i == 0)
        heading = dict(transform=ax.transAxes, ha="left", va="baseline")
        ax.text(0, 1.25, "abcd"[i], size=11 * TYPE_SCALE, weight="bold", **heading)
        for line, baseline in zip(title.splitlines(), (1.25, 1.12)):
            ax.annotate(line, (0, baseline), xycoords=ax.transAxes, xytext=(15, 0),
                        textcoords="offset points", va="baseline", ha="left", size=9.5 * TYPE_SCALE,
                        weight="bold")

        for spec in (SPECS if i else (full,)):
            series = cells.xs((spec, outcome), level=("spec", "outcome")).loc[list(CONFIGS)]
            require(series.ci_low_pp.min() > left and series.ci_high_pp.max() < right,
                    f"{spec}/{outcome}: confidence interval outside panel limits")
            y = ROWS if i == 0 else ROWS + (DODGE if spec == full else -DODGE)
            errors = np.vstack((series.estimate_pp - series.ci_low_pp, series.ci_high_pp - series.estimate_pp))
            color = markers[spec]["color"]
            # Separate cap and circle strokes so markeredgewidth cannot override capthick.
            ax.errorbar(series.estimate_pp, y, xerr=errors, fmt="none", ecolor=color,
                        elinewidth=1.25, capsize=2, capthick=1, zorder=2)
            ax.plot(series.estimate_pp, y, ls="none", marker="o", markeredgecolor=color,
                    **markers[spec], zorder=3)

    handles = [Line2D([], [], ls="none", marker="o", markeredgecolor=markers[s]["color"],
                      **markers[s]) for s in SPECS]
    legend_labels = [f"{SPECS[s]} (N = {models.loc[s].n.iloc[0]:,})" for s in SPECS]
    fig.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(.5, .99), ncols=2,
               frameon=False, fontsize=8.5 * TYPE_SCALE, columnspacing=1.8, handlelength=1, handletextpad=.45)
    fig.text(.5, .041, "Conditional difference relative to local physical hardware only (percentage points)",
             ha="center", size=8.5 * TYPE_SCALE)
    audit_labels(fig)
    require_matplotlib_panel_alignment(axes, spans)
    return fig


def main():
    models, cells = load_results()
    fig = build_figure(models, cells)
    TARGET.mkdir(parents=True, exist_ok=True)
    fig.savefig(TARGET / "figure4_rq2_forest.pdf", metadata={"CreationDate": None})
    fig.savefig(TARGET / "figure4_rq2_forest.svg", metadata={"Date": None})
    fig.savefig(TARGET / "figure4_rq2_forest.png", dpi=600)
    plt.close(fig)
    print(f"Saved Figure 4 as PDF, SVG and PNG in {TARGET}")

    (TARGET / "figure4_rq2_forest_caption.tex").write_text(
        latex_caption(models), encoding="utf-8", newline="\n")
    rows = []
    for spec, label in SPECS.items():
        for outcome, activity in OUTCOMES.items():
            if (spec, outcome) not in models.index:
                continue
            for term, config in CONFIGS.items():
                cell = cells.loc[(spec, term, outcome)]
                rows.append([label, models.at[(spec, outcome), "n"], config, activity,
                             cell.estimate_pp, cell.ci_low_pp, cell.ci_high_pp])
    data = pd.DataFrame(rows, columns=["sample", "n", "configuration", "activity",
                                       "estimate_pp", "ci_low_pp", "ci_high_pp"])
    data.to_csv(TARGET / "fig4_rq2_forest_data.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
