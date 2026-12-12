"""Table 7. Compute provisioning configurations and research activities."""

from exhibit_io import OUT
from rq2_data import CONFIGS, OUTCOMES, SPECS, load_results


def number(value):
    return f"{value:.2f}".replace("-", "$-$")


def table_tex(models, cells):
    lines = [
        r"\begin{table}[!t]", r"\centering",
        r"\caption{Compute provisioning configurations and research activities}",
        r"\label{tab:rq2_compute_activities}", r"\begin{minipage}{\linewidth}",
        r"\fontsize{8.2}{9.6}\selectfont", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccc@{}}", r"\toprule",
        r" & (1) Foundation & (2) Training and & (3) Prompting and & (4) Benchmarking \\",
        r" & model topic & fine-tuning & agentic inference & and evaluation \\",
    ]

    def row(label, values, skip=""):
        lines.append(" & ".join([label, *values]) + r" \\" + skip)

    for spec, panel in zip(SPECS, ("Panel A: Full academic identifiable-provisioning sample",
                                   "Panel B: Within foundation model topic papers")):
        lines += [r"\midrule", r"\multicolumn{5}{@{}l}{\textbf{" + panel + r"}} \\[2pt]"]
        supported = models.loc[spec]
        for i, (term, label) in enumerate(CONFIGS.items()):
            if i in (2, 4):
                lines.append(r"\addlinespace[3.5pt]")
            estimates, intervals = [], []
            for outcome in OUTCOMES:
                if outcome not in supported.index:
                    estimates.append("---")
                    intervals.append("")
                    continue
                r = cells.loc[(spec, term, outcome)]
                estimate = number(r.estimate_pp)
                if r.p < .05:
                    estimate = r"\textbf{" + estimate + "}"
                stars = "*" * sum(r.p < t for t in (.1, .05, .01))
                if stars:
                    estimate += r"\textsuperscript{" + stars + "}"
                estimates.append(estimate)
                intervals.append(r"{\footnotesize{[" + number(r.ci_low_pp) + ", " + number(r.ci_high_pp) + "]}}")
            row(label, estimates, "[-1.2pt]")
            row("", intervals)
        lines.append(r"\addlinespace[2pt]")
        for label, fmt in [(r"Outcome mean (\%)", "{mean_pct:.2f}"), (r"Within $R^2$", "{r2_within:.4f}"),
                           (r"Effective estimation sample ($N$)", "{n:,}"),
                           (r"Venue $\times$ year / institution clusters", "{clusters_venue_year:,} / {clusters_institution:,}")]:
            row(label, [fmt.format_map(supported.loc[o]) if o in supported.index else "---" for o in OUTCOMES])
    lines.append(r"\midrule")
    row("Reference configuration", [r"\multicolumn{4}{c}{Local physical hardware only}"])
    for label in ["Both commercial cloud and shared HPC control", "Paper controls",
                  r"Venue $\times$ year fixed effects", "OpenAlex primary topic fixed effects",
                  "First-author institution fixed effects"]:
        row(label, ["Yes"] * 4)
    lines.extend([r"\bottomrule", r"\end{tabular*}", r"\par\smallskip",
                  r"\textbf{Notes.} LPM estimates in percentage points relative to local physical hardware only, "
                  r"with two-way clustered 95\% CIs in brackets. Paper controls include $\ln(\text{authors})$, "
                  r"$\ln(1+\text{orgs.})$, and industry coauthorship. Table~S6 reports the combined cloud "
                  r"and HPC control. Column~(1) is omitted in Panel~B by construction. Bold indicates $p<0.05$. "
                  r"Superscripts *, **, and *** denote $p<0.10$, $p<0.05$, and $p<0.01$, respectively.",
                  r"\end{minipage}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def main():
    models, cells = load_results()
    tex = table_tex(models, cells)
    target = OUT / "tables/table7_rq2_activities.tex"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(tex, encoding="utf-8", newline="\n")
    values = cells[["estimate_pp", "ci_low_pp", "ci_high_pp", "p"]].reset_index()
    stats = models[["n", "clusters_venue_year", "clusters_institution", "mean_pct", "r2_within"]]
    values.join(stats, on=["spec", "outcome"], validate="many_to_one").to_csv(
        target.with_suffix(".csv"), index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
