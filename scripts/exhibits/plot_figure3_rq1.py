"""Figure 3. Support modalities, industry coauthorship, and annual compute access."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from figure_typography import TEXT_STYLE
from plot_figure2_descriptive import audit_labels
from captions import figure3 as latex_caption
from exhibit_io import OUT
from rq1_data import ANNUAL_TERMS, CELLS, CELL_SPECS, OUTCOMES, PP, TERMS, load_results


NAVY, CRIMSON, CHARCOAL, GRAY = "#00468B", "#B82E2E", "#1A1A1A", "#555555"
PRINT_STYLE = {
    **TEXT_STYLE,
    "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "svg.hashsalt": "figure3_rq1_print", "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.labelsize": 8.5, "axes.edgecolor": "black",
    "axes.linewidth": .8, "axes.spines.right": False, "axes.spines.top": False,
    "xtick.color": "black", "ytick.color": "black", "xtick.labelsize": 8, "ytick.labelsize": 8,
    "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 3,
    "ytick.major.size": 3, "xtick.major.width": .75, "ytick.major.width": .75,
    "axes.axisbelow": True, "grid.color": "#E5E5E5", "grid.linewidth": .5,
    "legend.frameon": False, "legend.fontsize": 8.5, "legend.borderpad": 0,
    "legend.borderaxespad": 0, "legend.handlelength": 1, "legend.handletextpad": .35,
    "legend.columnspacing": .95,
}
ZERO = dict(color="#333333", lw=.8, dashes=(3, 2), zorder=1)


def marker_key(color, marker, hollow=False):
    return Line2D([], [], linestyle="none", marker=marker, ms=5.2, mec=color,
                  mfc="white" if hollow else color, mew=1.35 if hollow else .6)


def coefficient_axis(ax, labels, limits, ticks):
    ax.set(yticks=[2, 1, 0], yticklabels=labels, ylim=(-.45, 2.45),
           xlim=limits, xticks=ticks, xlabel="Difference in probability (pp)")
    ax.grid(axis="x", zorder=0)
    ax.axvline(0, **ZERO)


def coefficient(ax, row, y, color, marker, *, hollow=False, size=5.2, label=True, bold=False):
    value, low, high = map(float, row[list(PP)])
    ax.errorbar(value, y, xerr=[[value - low], [high - value]], fmt=marker, ms=size,
                color=color, mfc="white" if hollow else color, mec=color,
                mew=1.35 if hollow else .8, elinewidth=1.35, capsize=2.5, zorder=3)
    if label:
        ax.annotate(f"{value:+.2f}", (high, y), (3.4, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=8, weight="bold" if bold else "normal")


def support_modalities(ax, data):
    rows = data.set_index(["term", "outcome"])
    coefficient_axis(ax, ["Monetary &\nin-kind", "In-kind\nonly", "Public funding\n(monetary only)"],
                     (-8, 69), [0, 15, 30, 45, 60])
    ax.axhline(.5, color="#BDBDBD", lw=.7, zorder=1)
    for y, term in [(2, "modality_both"), (1, "modality_inkind")]:
        coefficient(ax, rows.loc[(term, "l3_shared_hpc")], y + .16, NAVY, "o")
        coefficient(ax, rows.loc[(term, "l2_cloud")], y - .16, CRIMSON, "s")
    coefficient(ax, rows.loc[("public_gov", "l3_shared_hpc")], 0, NAVY, "o")
    ax.legend([marker_key(NAVY, "o"), marker_key(CRIMSON, "s")], ["Shared HPC", "Commercial cloud"],
              loc="lower left", bbox_to_anchor=(0, 1.045), ncols=2)


def industry_contrasts(ax, data):
    rows = data.set_index(["spec", "term"])
    coefficient_axis(ax, ["Academic +\nindustry funding", "Coauthored +\nindustry funding",
                          "Coauthored,\nno industry funding"], (-1.5, 14.2), [0, 3, 6, 9, 12])
    baseline, conditional = CELL_SPECS
    for y, term in zip([2, 1, 0], CELLS):
        color = GRAY if term == "cell_industry_coauth" else CRIMSON
        coefficient(ax, rows.loc[(baseline, term)], y + .15, color, "o", bold=True)
        coefficient(ax, rows.loc[(conditional, term)], y - .15, color, "o",
                    hollow=True, size=5, label=False)
    ax.legend([marker_key(CHARCOAL, "o"), marker_key(CHARCOAL, "o", hollow=True)],
              ["Baseline", "+ Modality controls"], loc="lower left", bbox_to_anchor=(0, 1.045), ncols=2)


def annual_slopes(axes, data):
    handles = []
    for ax, outcome, limits, ticks in zip(axes, ["l4_hosted_api", "l2_cloud"],
                                          [(-9, 8.5), (-10, 22)], [[-8, -4, 0, 4, 8], [-10, 0, 10, 20]]):
        ax.set(xticks=range(2020, 2026), xlim=(2019.55, 2025.45), ylim=limits, yticks=ticks)
        ax.set_title(OUTCOMES[outcome], fontsize=8.5, weight="bold", pad=3)
        ax.grid(axis="y", zorder=0)
        ax.axhline(0, **ZERO)
        ax.axvline(2022.5, color="#444444", lw=.85, dashes=(3, 2), zorder=1)
        for term, color, marker, shift in zip(ANNUAL_TERMS, [CHARCOAL, CRIMSON, NAVY], "os^", [-.10, 0, .10]):
            series = data.loc[data.outcome.eq(outcome) & data.term.eq(term)].sort_values("year")
            value, lo, hi = series[list(PP)].astype(float).to_numpy().T
            if min(lo) < limits[0] or max(hi) > limits[1]:
                raise ValueError(f"{outcome}/{term}: a confidence interval exceeds the printed scale")
            bars = ax.errorbar(series.year + shift, value, yerr=[value - lo, hi - value],
                               fmt=marker + "-", color=color, lw=1.45, ms=4.5, mew=.6,
                               elinewidth=.9, capsize=2, zorder=3)
            if ax is axes[0]:
                handles.append(bars.lines[0])
    axes[0].set_ylabel("Conditional slope (pp)")
    axes[0].figure.legend(handles, [TERMS[t] for t in ANNUAL_TERMS], loc="lower center",
                          bbox_to_anchor=(.5, .012), ncols=3)


def make_figure(frames):
    fig = plt.figure(figsize=(7.4, 5.3), dpi=600)
    grid = fig.add_gridspec(2, 1, left=.128, right=.985, bottom=.112, top=.877,
                            height_ratios=[1.08, 1], hspace=.48)
    upper = grid[0].subgridspec(1, 2, wspace=.42)
    lower = grid[1].subgridspec(1, 2, wspace=.24)
    a, b = [fig.add_subplot(cell) for cell in upper]
    annual = [fig.add_subplot(cell) for cell in lower]
    support_modalities(a, frames[0])
    industry_contrasts(b, frames[1])
    annual_slopes(annual, frames[2])
    for ax, title, pad in [(a, "a  Support modalities", 18), (b, "b  Industry funding vs. coauthorship", 18),
                           (annual[0], "c  Annual conditional slopes (2020–2025)", 15)]:
        fig.text(ax.get_position().x0, ax.get_position().y1 + pad / (fig.get_figheight() * 72),
                 title, fontsize=9.5, weight="bold", va="bottom")
    return fig


def main():
    _, _, frames = load_results()
    output = OUT / "figures"
    with mpl.rc_context(PRINT_STYLE):
        fig = make_figure(frames)
        audit_labels(fig)
        output.mkdir(parents=True, exist_ok=True)
        for fmt, meta in [("pdf", {"CreationDate": None}), ("svg", {"Date": None}), ("png", {})]:
            fig.savefig(output / f"figure3_rq1.{fmt}", dpi=600, metadata=meta)
        plt.close(fig)
    for letter, frame in zip("abc", frames):
        frame.to_csv(output / f"fig3_panel_{letter}_data.csv", index=False, lineterminator="\n")
    (output / "figure3_rq1_caption.tex").write_text(latex_caption(frames), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
