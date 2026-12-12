"""Table 9. Research outcomes among publicly funded papers."""

from exhibit_io import OUT
from rq4_data import BASE, CONFIGS, LOG, OUTCOMES, TOP, YEARS, load_results, outcome_means, specs


def number(value, outcome):
    return f"{value:.{3 if outcome == LOG else 2}f}".replace("-", "$-$")


def estimates(label, cells):
    points, intervals = [label], [""]
    for cell in cells:
        outcome = cell.name[-1]
        point = number(cell.estimate, outcome)
        if cell.p < .05:
            point = r"\textbf{" + point + "}"
        stars = "*" * sum(cell.p < limit for limit in [.10, .05, .01])
        points.append(point + (r"\textsuperscript{" + stars + "}" if stars else ""))
        intervals.append(r"{\scriptsize{[" + number(cell.ci_low, outcome) + ", "
                         + number(cell.ci_high, outcome) + "]}}")
    return [" & ".join(points) + r" \\[-1.1pt]", " & ".join(intervals) + r" \\"]


def row(label, values):
    return " & ".join([label, *values]) + r" \\"


def build(cells, models, means):
    lines = [
        r"\begin{table}[!t]", r"\centering",
        r"\caption{Compute provisioning, research activities, and citation outcomes among publicly funded papers}",
        r"\label{tab:rq4_compute_citations}", r"\begin{minipage}{\linewidth}",
        r"\fontsize{7.8}{9.0}\selectfont", r"\setlength{\tabcolsep}{2.8pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccc@{}}", r"\toprule",
        r"\multicolumn{7}{@{}l}{\textbf{Panel A. Compute configurations relative to local physical hardware only, 2020--2025}} \\[2pt]",
        row("", [f"({i})" for i in range(1, 7)]),
        row("", ["Foundation", "Training", "Prompting", "Benchmarking", "Cumulative", r"Top 10\%"]),
        row("", ["model topic", "and fine-tuning", "and agentic", "and evaluation", "log citations", "cited"]),
        row("", ["(pp)", "(pp)", "inference (pp)", "(pp)", "(log)", "(pp)"]), r"\midrule",
    ]
    for term, label in CONFIGS.items():
        if term in ("cfg4", "cfg6"):
            lines.append(r"\addlinespace[3pt]")
        lines.extend(estimates(label, [cells.loc[(BASE, term, o)] for o in OUTCOMES]))
    main = models.loc[BASE].loc[list(OUTCOMES)]
    lines.extend([
        r"\addlinespace[3pt]",
        row("Outcome mean", [number(means[o], o) + ("" if o == LOG else r"\%") for o in OUTCOMES]),
        row(r"Within $R^2$", [f"{v:.3f}" for v in main.r2_within]),
        row(r"Effective sample ($N$)", [f"{n:,}" for n in main.n]),
        row(r"Venue $\times$ year / inst. clusters",
            [f"{m.clusters_venue_year:,} / {m.clusters_institution:,}" for m in main.itertuples()]),
        r"\bottomrule", r"\end{tabular*}", r"\par\smallskip",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccc@{}}", r"\toprule",
        r"\multicolumn{6}{@{}l}{\textbf{Panel B. Hosted model APIs only relative to local physical hardware only}} \\[2pt]",
        row("", ["(1) Baseline", "(2) + Foundation", r"(3) + Topic \&", "(4) Within FM", "(5) Within FM"]),
        row("", ["(Panel A)", "model topic", "three tasks", "topic only", "+ three tasks"]), r"\midrule",
    ])
    for year in YEARS:
        lines.append(r"\multicolumn{6}{@{}l}{\textit{2020--" + str(year) + r" publication window}} \\[1pt]")
        for outcome, label in [(LOG, "Cumulative log citations (log)"), (TOP, r"Top 10\% cited (pp)")]:
            lines.extend(estimates(label, [cells.loc[(s, "cfg2", outcome)] for s in specs(year)]))
        lines.append(r"\addlinespace[3pt]")
    lines.extend([
        row("Foundation model topic control", ["No", "Yes", "Yes", "Sample", "Sample"]),
        row("Three research task controls", ["No", "No", "Yes", "No", "Yes"]),
    ])
    for year in YEARS:
        lines.append(row(r"Effective $N$ (2020--" + str(year) + ", log cit.)",
                         [f"{models.at[(s, LOG), 'n']:,}" for s in specs(year)]))
    lines.extend([
        r"\addlinespace[2pt]",
        r"\multicolumn{6}{@{}p{\linewidth}@{}}{All models include paper controls, co-funding indicators, $\ln(1+\mathrm{funder\ count})$, combined cloud + HPC, and three-way fixed effects.} \\",
        r"\bottomrule", r"\end{tabular*}", r"\par\smallskip",
        r"\textbf{Notes.} Publicly funded academic-involved papers with acknowledgments and identifiable compute. "
        r"Binary outcomes are in pp and cumulative log citations in log points (December 2026 OpenAlex snapshot). "
        r"Brackets give two-way clustered 95\% CIs (venue $\times$ year and first-author institution). "
        r"Panel~B columns~(4)--(5) restrict the sample to foundation model (FM) topic papers. Bold indicates $p<0.05$. "
        r"Superscripts *, **, and *** denote $p<0.10$, $p<0.05$, and $p<0.01$, respectively.",
        r"\end{minipage}", r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def main():
    cells, models = load_results()
    means = outcome_means(models)
    content = build(cells, models, means)
    target = OUT / "tables/table9_rq4.tex"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    values = cells[["estimate", "ci_low", "ci_high", "p"]].reset_index()
    values["unit"] = values.outcome.map(lambda x: "log" if x == LOG else "pp")
    values["baseline_mean"] = values.outcome.map(means).where(values.spec.eq(BASE))
    stats = models[["n", "clusters_venue_year", "clusters_institution", "r2_within"]]
    values.join(stats, on=["spec", "outcome"], validate="many_to_one").to_csv(
        target.with_suffix(".csv"), index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
