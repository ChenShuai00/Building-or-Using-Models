"""Table 6. Funding, industry coauthorship, and reported compute access."""

from decimal import Decimal

from exhibit_io import OUT
from rq1_data import OUTCOMES, TABLE_SPECS, TERMS, estimation_sample, load_results


def number(value):
    return f"{value:.2f}".replace("-", "$-$")


def table_tex(data):
    cells = data.set_index(["spec", "term", "outcome"]).sort_index()
    lines = [
        r"\begin{table}[!t]", r"\centering",
        r"\caption{Funding, industry coauthorship, and reported compute access}",
        r"\label{tab:rq1_funding_compute}", r"\small",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccc@{}}", r"\toprule",
        r" & (1) Local physical & (2) Commercial & (3) Shared & (4) Hosted model \\",
        r" & hardware & cloud & HPC & APIs \\", r"\midrule",
    ]

    def row(label, values):
        lines.append(" & ".join([label, *values]) + r" \\")

    for spec, panel, controls in zip(TABLE_SPECS, [
        "Panel A: Baseline specification (without support modality controls)",
        "Panel B: Conditional on support modalities",
    ], ["No", "Yes"]):
        lines.append(r"\multicolumn{5}{@{}l}{\textbf{" + panel + r"}} \\[2pt]")
        for term, label in TERMS.items():
            estimates, intervals = [], []
            for outcome in OUTCOMES:
                r = cells.loc[(spec, term, outcome)]
                estimate = number(r.estimate_pp)
                if r.ci_excludes_zero:
                    estimate = r"\textbf{" + estimate + "}"
                if r.significance_stars:
                    estimate += r"\textsuperscript{" + r.significance_stars + "}"
                estimates.append(estimate)
                intervals.append(r"{\footnotesize{[" + number(r.ci_low_pp) + ", " + number(r.ci_high_pp) + "]}}")
            row(label, estimates)
            row("", intervals)
        row("Support modality controls", [controls] * 4)
        row(r"Within $R^2$", [f"{Decimal(cells.loc[(spec, 'public_gov', o)].r2_within):.4f}"
                               for o in OUTCOMES])
        lines.append(r"\midrule")
    diagnostic = cells.loc[(TABLE_SPECS[0], "public_gov"), :].reindex(OUTCOMES)
    row(r"Outcome mean (\%)", [f"{v:.2f}" for v in diagnostic.outcome_mean_pct])
    for label in ["Paper controls", r"Venue $\times$ year fixed effects", "OpenAlex primary topic fixed effects",
                  "First-author institution fixed effects"]:
        row(label, ["Yes"] * 4)
    row(r"Effective estimation sample ($N$)", [f"{n:,}" for n in diagnostic.n])
    row(r"Venue $\times$ year / institution clusters",
        [f"{r.clusters_venue_year:,} / {r.clusters_institution:,}" for r in diagnostic.itertuples()])
    lines.extend([r"\bottomrule", r"\end{tabular*}", r"\par\smallskip",
                  r"\begin{minipage}{\linewidth}\footnotesize",
                  r"\textit{Notes.} LPM coefficients in percentage points with two-way clustered 95\% CIs "
                  r"(venue $\times$ year and first-author institution) in brackets. Bold indicates $p<0.05$. "
                  r"Superscripts *, **, and *** denote $p<0.10$, $p<0.05$, and $p<0.01$, respectively. "
                  r"Paper controls include $\ln(\text{authors})$ and $\ln(1+\text{orgs.})$. "
                  r"Outcomes can overlap. Both panels use the same sample.",
                  r"\end{minipage}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def main():
    models, data, _ = load_results()
    sample = estimation_sample(models)
    positives = sample[list(OUTCOMES)].sum().astype(int).to_dict()
    data["outcome_count"] = data.outcome.map(positives)
    data["outcome_mean_pct"] = [Decimal(100 * k) / len(sample) for k in data.outcome_count]
    data["r2_within"] = [models.loc[(r.spec, r.outcome)].r2_within for r in data.itertuples()]
    data["ci_excludes_zero"] = (data.ci_low_pp > 0) | (data.ci_high_pp < 0)
    thresholds = (Decimal("0.10"), Decimal("0.05"), Decimal("0.01"))
    data["significance_stars"] = ["*" * sum(p < cutoff for cutoff in thresholds) for p in data.p_value]
    tex = table_tex(data)
    output = OUT / "tables"
    output.mkdir(parents=True, exist_ok=True)
    (output / "table6_rq1.tex").write_text(tex, encoding="utf-8", newline="\n")
    data.to_csv(output / "table6_rq1.csv", index=False, lineterminator="\n")
    print(data.loc[data.term.eq("public_gov"), ["spec", "outcome", "outcome_mean_pct", "r2_within"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
