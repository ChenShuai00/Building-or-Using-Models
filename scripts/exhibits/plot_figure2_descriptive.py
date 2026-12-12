"""Figure 2. Annual and funding-source shares, cross-checked against Table 5."""

from itertools import combinations

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np
import pandas as pd

from figure_typography import TEXT_STYLE, fit_fallback

from captions import figure2 as latex_caption
from exhibit_io import RESULTS, OUT, read_papers

OUTPUT = OUT / "figures"
YEARS = np.arange(2020, 2026)
MODES = {"l1_physical": "Local hardware", "l4_hosted_api": "Hosted APIs",
         "l3_shared_hpc": "Shared HPC", "l2_cloud": "Commercial cloud"}
SOURCES = {"public_gov": "Public", "university_internal": "University internal",
           "industry": "Industry", "nonprofit_foundation": "Nonprofit & other",
           "ack_no_funder": "Unfunded"}
ACTIVITIES = {"task_train_ft": "Training & fine-tuning", "topic_llm_gen": "Foundation model topic",
              "task_eval_bench": "Benchmarking & evaluation", "task_prompt_agent": "Prompting & agentic"}
TIERS = {"api_only": "Hosted model APIs only", "hybrid": "Hybrid (controllable + APIs)",
         "controllable_only": "Controllable compute only"}
SLATE, TEAL, RED, BLUE, OCHRE = "#334E68", "#1F7A73", "#C8553D", "#2B6CB0", "#C98A2C"
INK, MUTED, GRID, BASE = "#334155", "#64748B", "#E2E8F0", "#CBD5E1"


def tabulate(groups, indicators, group_name, metric_name):
    rows = []
    for group, papers in groups:
        assert len(papers) and papers[list(indicators)].isin([0, 1]).all().all()
        for column, label in indicators.items():
            count = int(papers[column].sum())
            rows.append((group, label, count, len(papers), 100 * count / len(papers)))
    return pd.DataFrame(rows, columns=[group_name, metric_name, "count", "denominator", "percent"])


def compute():
    flags = ["acad", "ack", "disc", "fund_ref", *SOURCES, *MODES]
    papers = read_papers(["paper_id", "venue", "year", *flags, *ACTIVITIES])
    assert papers.paper_id.is_unique and papers.paper_id.notna().all()
    np.testing.assert_array_equal(sorted(papers.year.unique()), YEARS)
    assert papers.venue.notna().all() and papers.venue.nunique() == 14
    assert papers[list(MODES)].isin([0, 1]).all().all()
    assert papers.disc.eq(papers[list(MODES)].any(axis=1)).all()
    academic = papers.loc[papers.acad.eq(1)]
    a = academic.loc[academic.disc.eq(1)].copy()
    ack = a.loc[a.ack.eq(1)]
    b = ack.loc[ack.fund_ref.eq(1)]
    c = a.dropna(subset=list(ACTIVITIES))
    for key, actual, expected in [
        ("papers", len(papers), 107937), ("academic", len(academic), 102229),
        ("academic_disclosed", len(a), 63492), ("academic_ack_disclosed", len(ack), 52646),
    ]:
        assert actual == expected, key

    controllable = a[["l1_physical", "l2_cloud", "l3_shared_hpc"]].eq(1).any(axis=1)
    api = a.l4_hosted_api.eq(1)
    a["api_only"] = api & ~controllable
    a["hybrid"] = api & controllable
    a["controllable_only"] = ~api & controllable
    assert a[list(TIERS)].sum(axis=1).eq(1).all()
    funded = list(SOURCES)[:-1]
    assert b[funded].isin([0, 1]).all().all()
    assert b.ack_no_funder.eq(~b[funded].any(axis=1)).all()

    annual_a = tabulate(a.groupby("year"), TIERS, "year", "tier")
    by_source = tabulate(((name, b.loc[b[col].eq(1)]) for col, name in SOURCES.items()),
                         MODES, "funding_source", "mode")
    annual_c = tabulate(c.groupby("year"), ACTIVITIES, "year", "activity")
    totals = annual_a.groupby("year")
    np.testing.assert_array_equal(totals.size().index, YEARS)
    np.testing.assert_array_equal(totals["count"].sum(), totals.denominator.first())
    np.testing.assert_allclose(totals.percent.sum(), 100, rtol=0, atol=1e-6)
    assert totals.denominator.first().sum() == 63492

    ref_path = RESULTS / "table5_stats.csv"
    table5 = pd.read_csv(ref_path).set_index(["sample", "variable"])

    def check(sample, column, values):
        ref = table5.loc[(sample, column)]
        assert len(values) == ref.n, (sample, column)
        np.testing.assert_allclose(values.mean(), ref["mean"], rtol=0, atol=1e-12)

    for column in funded:
        check("disc", column, b[column])
    for column in MODES:
        check("disc", column, a[column])
        check("pub", column, b.loc[b.public_gov.eq(1), column])
    for column in ACTIVITIES:
        check("disc", column, c[column])
    check("disc", "config2", a.api_only)
    print(f"Corpus {len(papers):,} | venues 14 | years 2020-2025 | academic {len(academic):,}")
    print(f"a {len(a):,} | b {len(b):,} of {len(ack):,} with acknowledgments "
          f"({len(ack)-len(b):,} unclassified) | c {len(c):,} ({len(a)-len(c)} incomplete)")
    return (annual_a, by_source, annual_c), (len(a), len(b), len(c))


def style():
    mpl.rcParams.update({
        **TEXT_STYLE,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "figure2",
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.size": 8, "axes.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#475569",
        "axes.linewidth": .7, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": .5,
    })
    for axis in ["xtick", "ytick"]:
        mpl.rcParams.update({f"{axis}.color": INK, f"{axis}.major.size": 3,
                             f"{axis}.major.width": .6, f"{axis}.direction": "out",
                             f"{axis}.labelsize": 7.5})


def time_axis(ax, yticks):
    ax.set(xticks=[2020, 2022, 2025], yticks=yticks, ylim=(0, 100), xlabel="Year")
    ax.set_xticks(YEARS, minor=True)
    ax.grid(axis="y")
    ax.axvline(2022.5, color=INK, lw=.9, dashes=(3, 2), zorder=3)
    ax.text(2022.65, 98, "Post-2022", va="top", fontsize=7.5, style="italic")


def plot_a(ax, data):
    series = data.pivot(index="year", columns="tier", values="percent")[list(TIERS.values())]
    lower = np.zeros(len(YEARS))
    labels = ["API only", "Hybrid", "Controllable\ncompute only"]
    for i, (name, color) in enumerate(zip(series, ["#E1AAA1", "#98C7C3", "#DCE3EC"])):
        upper = lower + series[name].to_numpy()
        ax.fill_between(YEARS, lower, upper, facecolor=color, edgecolor="none", linewidth=0)
        if i:
            ax.plot(YEARS, lower, lw=.9, color="white")
        # Allow for the sloping left edge under each two-line label.
        y = np.interp(2023.65 if i == 0 else 2024.20, YEARS, (upper + lower) / 2)
        ax.text(2024.88, y, f"{labels[i]}\n{series[name].iloc[-1]:.1f}%", ha="right",
                va="center", weight="bold", fontsize=7.5, linespacing=1)
        lower = upper
    ax.set_xlim(2020, 2025)
    time_axis(ax, [0, 25, 50, 75, 100])


def plot_b(axes, data):
    values = data.pivot(index="funding_source", columns="mode", values="percent").loc[list(SOURCES.values())]
    scales = {"Local hardware": (116, [0, 40, 80]), "Hosted APIs": (52, [0, 20, 40]),
              "Shared HPC": (31, [0, 10, 20]), "Commercial cloud": (21, [0, 10, 20])}
    for i, (ax, mode, color) in enumerate(zip(axes, MODES.values(), [SLATE, RED, BLUE, OCHRE])):
        col = values[mode]
        peak = col.iloc[:-1].max()
        limit, ticks = scales[mode]
        ax.set(xlim=(0, limit), xticks=ticks, ylim=(4.42, -.85))
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.axhline(3.36, color=BASE, lw=.7, dashes=(3, 3))
        ax.set_title(mode.replace(" ", "\n"), fontsize=7.5, weight="bold", pad=5)
        for row, value in enumerate(col):
            winner = row < 4 and value == peak
            if i == 0:
                # Row headings span the four axes, so draw them above all axis backgrounds.
                ax.figure.text(0, row - .42, col.index[row], transform=ax.transData, va="center", size=8)
            ax.barh(row, value, height=.30, color=color if row < 4 else "#94A3B8",
                    alpha=(.95 if winner else .72) if row < 4 else .60, zorder=2)
            ax.annotate(f"{value:.1f}", (value, row), (1.3, 0), textcoords="offset points",
                        va="center", fontsize=7.5, weight="bold" if winner else "normal")


def separated_positions(values, gap):
    order = np.argsort(values)
    positions = np.array(values, dtype=float)
    for previous, current in zip(order, order[1:]):
        positions[current] = max(positions[current], positions[previous] + gap)
    # Share each required upward displacement between the labels in its cluster.
    for cluster in np.split(order, np.flatnonzero(np.diff(positions[order]) > gap + 1e-8) + 1):
        positions[cluster] -= np.mean(positions[cluster] - values[cluster])
    return positions


def plot_c(ax, data):
    values = data.pivot(index="year", columns="activity", values="percent")[list(ACTIVITIES.values())]
    ax.axvspan(2022.5, 2025.25, facecolor="#F1F5F9", alpha=.65, zorder=0)
    time_axis(ax, np.arange(0, 101, 20))
    ax.set_xlim(2019.75, 2028.8)
    ax.spines["bottom"].set_bounds(2019.75, 2025.15)
    ax.xaxis.set_label_coords((2022.5 - 2019.75) / (2028.8 - 2019.75), -.112)
    ax.grid(False, axis="y")
    ax.hlines(ax.get_yticks(), 2019.75, 2025.15, color=GRID, lw=.5, zorder=.5)
    final = values.iloc[-1].to_numpy()
    positions = separated_positions(final, 19)
    labels = ["Training &\nfine-tuning", "Foundation\nmodel topic",
              "Benchmarking\n& evaluation", "Prompting\n& agentic"]
    for i, (name, color, marker) in enumerate(zip(values, [SLATE, RED, OCHRE, TEAL], "osD^")):
        ax.plot(YEARS, values[name], color=color, lw=1.9, marker=marker, ms=5.2,
                markeredgecolor="white", markeredgewidth=.9, zorder=4)
        y = positions[i]
        if not np.isclose(y, final[i]):
            ax.plot([2025.08, 2025.32], [final[i], y], color=BASE, lw=.6)
        ax.text(2025.40, y, f"{labels[i]}\n{final[i]:.1f}%", va="center",
                fontsize=7.5, linespacing=1)


def audit_labels(fig):
    fit_fallback(fig)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for item in fig.findobj(Text):
        if item.get_visible() and item.get_text().strip():
            bounds = item.get_window_extent(renderer)
            assert fig.bbox.contains(*bounds.min) and fig.bbox.contains(*bounds.max), item.get_text()
            boxes.append((item.get_text(), bounds))
    for (first, box), (second, other) in combinations(boxes, 2):
        assert not box.overlaps(other), f"Text overlap: {first!r} / {second!r}"


def main():
    panels, sizes = compute()
    style()
    # Set type on the final 180 mm canvas to avoid scaling it down in the manuscript.
    fig = plt.figure(figsize=(180 / 25.4, 92 / 25.4), dpi=150)
    bottom, top = .154, .753
    a = fig.add_axes([.047, bottom, .207, top - bottom])
    strip = fig.add_gridspec(1, 4, left=.290, right=.644, bottom=bottom, top=top, wspace=.24)
    bars = [fig.add_subplot(strip[0])]
    for cell in list(strip)[1:]:
        bars.append(fig.add_subplot(cell, sharey=bars[0]))
    c = fig.add_axes([.712, bottom, .280, top - bottom])
    plot_a(a, panels[0])
    plot_b(bars, panels[1])
    plot_c(c, panels[2])
    titles = ["Compute provisioning\nstructure", "Compute modes by\nfunding source",
              "Evolution of\nresearch activities"]
    for letter, x, title in zip("abc", [.010, .283, .674], titles):
        fig.text(x, .961, letter, va="top", size=11, weight="bold")
        fig.text(x + .026, .958, title, va="top", size=9.5, weight="bold")
    for ax in [a, c]:
        ax.text(0, 1.035, "Share of papers (%)", transform=ax.transAxes, va="bottom", size=8)
    center = (bars[0].get_position().x0 + bars[-1].get_position().x1) / 2
    fig.text(center, .053, "Share disclosing mode (%)", ha="center", size=8)
    # Audit at final raster resolution, including tick labels and figure-level headings.
    fig.set_dpi(600)
    audit_labels(fig)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "figure2_descriptive_caption.tex").write_text(
        latex_caption(sizes), encoding="utf-8", newline="\n")
    for label, frame in zip("abc", panels):
        frame.to_csv(OUTPUT / f"fig2_panel_{label}_data.csv", index=False, lineterminator="\n")
    for fmt, meta in [("pdf", {"CreationDate": None}), ("svg", {"Date": None}), ("png", {})]:
        fig.savefig(OUTPUT / f"figure2_descriptive.{fmt}", dpi=600, metadata=meta)
    plt.close(fig)
    print(f"Table 5 and annual totals verified. Figure and three CSVs saved in {OUTPUT}")


if __name__ == "__main__":
    main()
