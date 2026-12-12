"""Figure 5. Compute provisioning, training, and citations among publicly funded papers."""

from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.text import Text
import numpy as np

from figure_typography import TEXT_STYLE, fit_fallback
from captions import figure5 as latex_caption
from exhibit_io import OUT
from rq4_data import BASE, CONFIGS, LOG, TOP, TRAIN, YEARS, load_results, specs

RED, TEAL, BLUE, OCHRE, SLATE = "#C8553D", "#1F7A73", "#2B6CB0", "#C98A2C", "#334E68"
MUTED, BORDER, GRID = "#555555", "#222222", "#E5E5E5"
FIGURE_WIDTH = 10.6
# Figure 4 also specifies type at a manuscript width of 180 mm.
TYPE_SCALE = FIGURE_WIDTH * 25.4 / 180
COLORS = dict(zip(CONFIGS, (RED, TEAL, OCHRE, TEAL, BLUE, TEAL)))
CROSS = dict(color=MUTED, lw=.85, linestyle=(0, (3, 2)), zorder=1.5)


def area(pp):
    return 48 + 16.5 * max(0, pp)


def interval(row):
    return [[row.estimate - row.ci_low], [row.ci_high - row.estimate]]


def panel(ax, letter, title):
    ax.text(0, 1.15, letter, transform=ax.transAxes, fontsize=11 * TYPE_SCALE,
            va="top", weight="bold")
    ax.annotate(title, (0, 1.15), xycoords=ax.transAxes, xytext=(15 * TYPE_SCALE, 0),
                textcoords="offset points", va="top", fontsize=9.5 * TYPE_SCALE,
                weight="bold", linespacing=1)
    ax.set_ylim(-.10, .72)
    ax.set_yticks([0, .2, .4, .6])
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set(color=BORDER, linewidth=.8)
    ax.tick_params(length=3.2, width=.7, direction="out", color=BORDER,
                   labelsize=8 * TYPE_SCALE, pad=4)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.5)
    ax.axhline(0, **CROSS)


def draw_configurations(ax, cells):
    panel(ax, "a", "Model training and citations\nby compute configuration")
    ax.set(xlim=(-36, 9), xticks=[-30, -20, -10, 0, 5],
           xlabel="Difference in the probability of training or fine-tuning (pp)",
           ylabel="Difference in cumulative log citations")
    ax.axvline(0, **CROSS)
    # Round in axes coordinates to keep the corner radii comparable on screen.
    patch = FancyBboxPatch((22.5/45, .42/.82), 9/45, .33/.82,
                           transform=ax.transAxes, boxstyle="round,pad=0,rounding_size=0.018",
                           facecolor="#EAF5F3", edgecolor="#99C7C2", lw=.65,
                           linestyle=(0, (3, 2)), alpha=.75, zorder=1)
    ax.add_patch(patch)

    labels = {
        "cfg2": ("Hosted model APIs only", -30.1, .535, "left"),
        "cfg3": ("Local\nhardware\n+ APIs", .75, .355, "left"),
        "cfg4": ("Commercial cloud (no API)", -4.7, .227, "right"),
        "cfg5": ("Commercial cloud + APIs", -16.3, .636, "right"),
        "cfg6": ("Shared HPC\n(no API)", .75, .14, "left"),
        "cfg7": ("Shared HPC + APIs", -15.6, .377, "right"),
    }
    for term, (label, xtext, ytext, align) in labels.items():
        train, log, top = (cells.loc[(BASE, term, o)] for o in (TRAIN, LOG, TOP))
        x, y = train.estimate, log.estimate
        color = COLORS[term]
        ax.errorbar(x, y, xerr=interval(train), yerr=interval(log), fmt="none",
                    ecolor=color, alpha=.78, elinewidth=1.15, capsize=2, zorder=2)
        uncertain = top.ci_low <= 0 <= top.ci_high
        ax.scatter(x, y, s=area(top.estimate), facecolor=to_rgba(color, .30 if uncertain else .92),
                   edgecolor=color if uncertain else "white", lw=1.3 if uncertain else 1.1, zorder=4)
        ax.annotate(label, (x, y), (xtext, ytext), fontsize=8 * TYPE_SCALE, va="center", ha=align, zorder=5,
                    arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=.6,
                                    shrinkA=2.5, shrinkB=area(top.estimate)**.5/2 + 1))

    ax.scatter(0, 0, marker="D", s=22, color=SLATE, edgecolor="white", lw=.6, zorder=4)
    ax.annotate("Local hardware only (ref.)", (0, 0), (-1.0, -.070), ha="right", fontsize=8 * TYPE_SCALE,
                va="center", arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=.6))

    # Use a common fill in the size key. Confidence intervals determine fill only for data points.
    ax.text(-24.6, .148, "Top 10% cited: difference (pp)", ha="center",
            fontsize=7.8 * TYPE_SCALE, weight="bold")
    for x, pp, label in [(-31.5, 0, "≤ 0"), (-24.6, 10, "+10"), (-17.7, 18, "+18")]:
        ax.scatter(x, .071, s=area(pp), facecolor=SLATE, edgecolor="white", lw=1, zorder=4)
        ax.text(x, -.030, label, fontsize=7.5 * TYPE_SCALE, ha="center", va="center")


def draw_sequence(ax, cells):
    panel(ax, "b", "Hosted model APIs only:\nsequential controls")
    ax.set(xlim=(-.75, 3.55), xticks=range(4),
           xticklabels=["Baseline", "+ FM\ntopic", "+ Topic &\n3 tasks", "Within FM\n+ 3 tasks"])
    ax.axvline(2.5, color="#94A3B8", lw=.85, ls=":", zorder=1.5)

    handles = []
    for year, dx, color, style, width, tag in [
        (2025, -.09, RED, "-", 1.6, "main"), (2024, .09, SLATE, "--", 1.4, "mature")
    ]:
        seq = specs(year)
        rows = [cells.loc[(seq[i], "cfg2", LOG)] for i in (0, 1, 2, 4)]
        x = np.arange(4) + dx
        y = np.array([r.estimate for r in rows])
        errors = [y - [r.ci_low for r in rows], [r.ci_high for r in rows] - y]
        marker = dict(marker="o", markersize=6.2, markerfacecolor=color if tag == "main" else "white",
                      markeredgecolor="white" if tag == "main" else color,
                      markeredgewidth=1 if tag == "main" else 1.4)
        ax.plot(x, y, drawstyle="steps-mid", color=color, ls=style, lw=width, zorder=2)
        ax.errorbar(x, y, yerr=errors, fmt="none", ecolor=color, lw=1.2, capsize=2.5, zorder=3)
        ax.plot(x, y, linestyle="none", **marker, zorder=4)
        handles.append(Line2D([], [], color=color, ls=style, lw=width, **marker,
                              label=f"2020–{year} ({tag})"))
        for i, (xpos, ypos) in enumerate(zip(x, y)):
            left = tag == "main" and i < 3
            align = "right" if left else "left"
            offset = (-4 if left else 4, -11 if tag == "main" else 8)
            if tag == "mature" and i == 2:
                align, offset = "center", (0, 35)
            ax.annotate(f"{ypos:.3f}", (xpos, ypos), xytext=offset, textcoords="offset points",
                        ha=align, va="center",
                        fontsize=8 * TYPE_SCALE, zorder=5)
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(.015, .16), frameon=False,
              borderaxespad=0, fontsize=8.5 * TYPE_SCALE, handlelength=1.6, labelspacing=.35)


def audit_labels(fig):
    fit_fallback(fig)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # Annotation.get_window_extent includes the entire leader, even the empty space
    # between its endpoints. Compare the rendered text rectangles themselves.
    labels = [(t.get_text(), Text.get_window_extent(t, renderer)) for t in fig.findobj(Text)
              if t.get_visible() and t.get_text().strip()]
    for label, box in labels:
        if not (fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max)):
            raise ValueError(f"Clipped label: {label}")
    for (a, first), (b, second) in combinations(labels, 2):
        if first.overlaps(second):
            raise ValueError(f"Overlapping labels: {a} / {b}")


def main():
    cells, models = load_results()
    plt.rcParams.update({**TEXT_STYLE, "pdf.fonttype": 42,
                         "axes.labelsize": 8.5 * TYPE_SCALE, "xtick.color": BORDER, "ytick.color": BORDER})
    fig, (a, b) = plt.subplots(1, 2, figsize=(FIGURE_WIDTH, 5.05), dpi=150, sharey=True,
                               gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": .24})
    fig.subplots_adjust(left=.082, right=.98, bottom=.17, top=.857)
    draw_configurations(a, cells)
    draw_sequence(b, cells)
    b.tick_params(labelleft=True)
    audit_labels(fig)
    out = OUT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    # Store only the point estimates and intervals used in the two panels.
    contrasts = [(BASE, term, outcome) for term in CONFIGS for outcome in (TRAIN, LOG, TOP)]
    sequence = [(specs(year)[i], "cfg2", LOG) for year in YEARS for i in (0, 1, 2, 4)]
    for letter, keys in zip("ab", [contrasts, sequence]):
        series = cells.loc[keys, ["estimate", "ci_low", "ci_high"]].reset_index()
        series["unit"] = series.outcome.map(lambda x: "log" if x == LOG else "pp")
        series.join(models[["n"]], on=["spec", "outcome"], validate="many_to_one").to_csv(
            out / f"fig5_panel_{letter}_data.csv", index=False, lineterminator="\n")
    for suffix in ("pdf", "png"):
        path = out / f"figure5_rq4.{suffix}"
        fig.savefig(path, dpi=600, metadata={"CreationDate": None} if suffix == "pdf" else {})
        print(path)
    plt.close(fig)
    (out / "figure5_rq4_caption.tex").write_text(latex_caption(models, cells), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
