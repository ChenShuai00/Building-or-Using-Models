"""Table 8. Gelbach decomposition of funding associations with research outcomes."""

import numpy as np
import pandas as pd
from scipy.special import stdtr

from exhibit_io import RESULTS, OUT, read_papers

NAME = "table8_rq3_gelbach"
HEADERS = {
    "topic_llm_gen": ("Foundation", "model topic"),
    "task_train_ft": ("Training and", "fine-tuning"),
    "task_prompt_agent": ("Prompting and", "agentic inference"),
    "task_eval_bench": ("Benchmarking", "and evaluation"),
    "log_citations": ("Cumulative", "log citations"),
    "top_cited_10": (r"Top 10\%", "cited"),
}
PANELS = {
    "public_gov": "Public government funding",
    "industry": "Industry funding",
    "university_internal": "University and research institute internal funding",
}
FUNDING = [*PANELS, "nonprofit_foundation"]
MODES = [f"cfg{i}" for i in range(2, 9)]
CONTROLS = ["team_size", "organization_count", "industry_coauthorship"]
FE = ["vy", "topic", "inst"]
OUTCOMES = list(HEADERS)


def require(ok, message):
    if not ok:
        raise ValueError(f"Table 8 verification failed: {message}")


def read_main(name):
    path = RESULTS / f"rq3_{name}.csv"
    data = pd.read_csv(path)
    return data.loc[data.spec.eq("disclosed") & data.outcome.isin(HEADERS)].copy()


def scaled(value, outcome):
    return f"{value:.3f}" if outcome == "log_citations" else f"{100 * value:.2f}"


def load_results():
    cells = read_main("gelbach").query("block == 'mode'").set_index(["outcome", "target"])
    samples = read_main("samples").set_index("outcome")
    terms = (read_main("terms").query("block == 'mode'")
             .set_index(["outcome", "target", "mediator"]).sort_index())
    for frame, keys in [(cells, [OUTCOMES, FUNDING]), (terms, [OUTCOMES, FUNDING, MODES])]:
        require(frame.index.is_unique and set(frame.index) == set(pd.MultiIndex.from_product(keys)),
                "missing or duplicate main-specification cells")
    require(samples.index.is_unique and set(samples.index) == set(HEADERS), "sample rows")
    require(samples.institution.eq("inst").all() and samples.status.eq("ok").all()
            and cells.status.eq("ok").all(), "specification or estimation status")
    cells["base_p"] = 2 * stdtr(cells.df_r, -abs(cells.beta_base / cells.base_se))
    cells["full_p"] = 2 * stdtr(cells.df_r, -abs(cells.beta_full / cells.full_se))
    cells["share"] = np.nan
    for (outcome, target), r in cells.iterrows():
        key = (outcome, target)
        sample = samples.loc[outcome]
        require(r.n == sample.n_effective == (47752 if outcome == "top_cited_10" else 47828)
                and r.n_venue_year == sample.n_venue_year and r.n_institution == sample.n_institution
                and r.df_r == sample.df_r, f"{key} sample, clusters or degrees of freedom")
        require(abs(r.beta_base - r.beta_full - r.estimate) < 1e-10
                and abs(terms.loc[key, "contribution"].sum() - r.estimate) < 1e-10,
                f"{key} Gelbach identity")
        for value, lo, hi, p in [(r.beta_base, r.base_ci_low, r.base_ci_high, r.base_p),
                                 (r.beta_full, r.full_ci_low, r.full_ci_high, r.full_p),
                                 (r.estimate, r.ci_low, r.ci_high, r.p)]:
            require(lo <= value <= hi and 0 <= p <= 1 and (lo > 0 or hi < 0) == (p < .05),
                    f"{key} invalid inference")
        if r.base_ci_low > 0 or r.base_ci_high < 0:
            share = 100 * r.estimate / r.beta_base
            require(abs(share - r.share_pct) < 1e-9, f"{key} share")
            cells.at[key, "share"] = share
        else:
            require(pd.isna(r.share_pct), f"{key} share gate")
    return cells, terms, samples


def verify_anchors(cells):
    anchors = {
        "public_gov": {
            "beta_base": {1: "-2.73", 4: "-3.68", 5: "-0.063", 6: "-1.61"},
            "estimate": {2: "0.69", 3: "-0.91"},
            "share": {1: "29.2", 2: "---", 3: "---", 4: "15.2", 5: "20.8", 6: "24.3"}},
        "industry": {
            "beta_base": {1: "1.72", 3: "1.31", 5: "0.098", 6: "3.16"},
            "beta_full": {1: "1.01"}, "share": {1: "41.2", 5: "13.9", 6: "14.2"}},
        "university_internal": {"estimate": {2: "0.58", 3: "-0.68"}, "share": {2: "---", 3: "---"}},
    }
    for target, rows in anchors.items():
        for field, expected in rows.items():
            for col, anchor in expected.items():
                outcome = OUTCOMES[col - 1]
                value = cells.at[(outcome, target), field]
                if field == "share":
                    actual = "---" if pd.isna(value) else f"{value:.1f}"
                else:
                    actual = scaled(value, outcome)
                require(actual == anchor, f"{target}/{field}/{outcome}: expected {anchor}, got {actual}")
    require(cells.at[(OUTCOMES[0], "industry"), "full_p"] >= .05, "industry full, column 1")


def within(values, sample):
    """Apply the three fixed-effect demeaning operators until all group means vanish."""
    groups = []
    for fe in FE:
        codes = pd.factorize(sample[fe])[0]
        groups.append((codes, np.bincount(codes)))
    values = np.array(values, order="F", dtype=float, copy=True)
    for _ in range(2000):
        largest = 0.
        for codes, counts in groups:
            for col in values.T:
                means = np.bincount(codes, weights=col) / counts
                largest = max(largest, abs(means).max())
                col -= means[codes]
        if largest < 1e-12:
            return values
    raise ValueError("Fixed-effect demeaning did not converge")


def diagnostics(cells, terms, samples):
    variables = [*FUNDING, *MODES, *CONTROLS, *FE]
    papers = read_papers(["paper_id", "year", "acad", "ack", "fund_ref", "disc",
                          *variables, *OUTCOMES])
    require(papers.paper_id.is_unique, "duplicate paper ID")
    eligible = papers.query("2020 <= year <= 2025 and acad == ack == fund_ref == disc == 1")
    for outcome in HEADERS:
        d = samples.loc[outcome]
        sample = eligible.dropna(subset=[outcome, *variables])
        require((len(eligible), len(sample)) == (d.n_eligible, d.n_complete), f"{outcome} selection")
        previous = -1
        while len(sample) != previous:
            previous = len(sample)
            for fe in FE:
                sample = sample.loc[sample[fe].duplicated(keep=False)]
        require((len(sample), sample.vy.nunique(), sample.inst.nunique())
                == (d.n_effective, d.n_venue_year, d.n_institution), f"{outcome} effective sample")
        y = sample[outcome].to_numpy(dtype=float)
        if outcome != "log_citations":
            require(np.isin(y, [0, 1]).all(), f"{outcome} units")
        samples.loc[outcome, "mean"] = y.mean()
        betas = cells.loc[outcome].loc[FUNDING]
        psi = terms.loc[outcome, "psi"].unstack("mediator")[MODES]
        require(psi.nunique().eq(1).all(), f"{outcome} frozen configuration coefficients")
        f = sample[FUNDING].to_numpy(dtype=float)
        m = sample[MODES].to_numpy(dtype=float)
        base = y - f @ betas.beta_base
        full = y - f @ betas.beta_full - m @ psi.iloc[0]
        # Published slopes are fixed. The two residual sums of squares only need the
        # part orthogonal to the FEs and the three unreported common paper controls.
        w = within(np.column_stack([y, base, full, sample[CONTROLS]]), sample)
        q, _ = np.linalg.qr(w[:, 3:])
        residuals = w[:, 1:3] - q @ (q.T @ w[:, 1:3])
        # The frozen funding and configuration slopes must satisfy the score equations.
        require(abs(f.T @ residuals).max() / len(y) < 1e-10
                and abs(m.T @ residuals[:, 1]).max() / len(y) < 1e-10,
                f"{outcome} frozen coefficients disagree with diagnostic sample")
        r2 = 1 - np.sum(residuals**2, axis=0) / (w[:, 0] @ w[:, 0])
        require(0 <= r2[0] <= r2[1] <= 1, f"{outcome} within R-squared")
        samples.loc[outcome, ["base_r2", "full_r2"]] = r2


def make_table(cells, samples):
    lines = [r"\begin{table}[!t]", r"\centering",
             r"\caption{Gelbach decomposition of funding associations with research outcomes}",
             r"\label{tab:rq3_gelbach}", r"\begin{minipage}{\linewidth}",
             r"\fontsize{8}{9.5}\selectfont", r"\setlength{\tabcolsep}{1pt}",
             r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l*{6}{c}@{}}", r"\toprule"]
    summary = []

    def row(label, values, skip=""):
        lines.append(" & ".join([label, *values]) + r" \\" + skip)

    row("", [f"({i})" for i in range(1, 7)])
    for labels in zip(*HEADERS.values()):
        row("", labels)
    for letter, (target, title) in zip("ABC", PANELS.items()):
        lines += [r"\midrule", r"\multicolumn{7}{@{}l}{\textbf{Panel "
                  + letter + ". " + title + r"}} \\[2pt]"]
        for label, beta, lo, hi, p in [
                ("Base", "beta_base", "base_ci_low", "base_ci_high", "base_p"),
                ("Full", "beta_full", "full_ci_low", "full_ci_high", "full_p"),
                ("Compute component", "estimate", "ci_low", "ci_high", "p")]:
            estimates, intervals, plain = [], [], []
            for outcome in HEADERS:
                r = cells.loc[(outcome, target)]
                v, low, high = [scaled(r[k], outcome) for k in (beta, lo, hi)]
                stars = "*" * sum(r[p] < level for level in (.1, .05, .01))
                plain.append(f"{v}{stars} [{low}, {high}]")
                v = v.replace("-", "$-$")
                estimates.append((rf"\textbf{{{v}}}" if r[p] < .05 else v)
                                 + (rf"\textsuperscript{{{stars}}}" if stars else ""))
                intervals.append(f"[{low}, {high}]".replace("-", "$-$"))
            row(label, estimates, "[-1pt]")
            row("", intervals, "[1pt]")
            summary.append([letter + " " + label, *plain])
        shares = cells.xs(target, level="target").share.reindex(OUTCOMES)
        values = ["---" if pd.isna(s) else f"{s:.1f}%" for s in shares]
        row(r"\textit{Explained share}", [r"\textit{---}" if v == "---" else
            r"\textit{" + v.replace("-", "$-$").replace("%", r"\%") + "}" for v in values])
        summary.append([letter + " share", *values])
    lines.append(r"\midrule")
    s = samples.loc[OUTCOMES]
    for label, values in [
            ("Outcome mean", [scaled(m, o) + ("" if o == "log_citations" else r"\%")
                              for o, m in s["mean"].items()]),
            (r"Within $R^2$ (base / full)", [f"{r.base_r2:.3f} / {r.full_r2:.3f}" for r in s.itertuples()]),
            (r"Estimation sample ($N$)", [f"{n:,}" for n in s.n_effective]),
            ("Clusters", [f"{r.n_venue_year:,} / {r.n_institution:,}" for r in s.itertuples()])]:
        row(label, values)
        summary.append([label.replace("$", ""), *[v.replace(r"\%", "%") for v in values]])
    lines += [r"\bottomrule", r"\end{tabular*}", r"\par\smallskip",
              r"\textbf{Notes.} Academic-involved papers (2020--2025) with acknowledgments and identifiable compute. "
              r"Base models include four funding indicators, paper controls, and three-way fixed effects. "
              r"Full models add seven compute configurations relative to local physical hardware only. "
              r"The compute component equals the base coefficient minus the full coefficient. "
              r"The explained share divides this component by the base coefficient. Dashes indicate that the base "
              r"95\% CI includes zero. Estimates are in pp except column~(5) (log units), with two-way clustered "
              r"95\% CIs (venue $\times$ year / institution). Bold indicates $p<0.05$. "
              r"Superscripts *, **, and *** denote $p<0.10$, $p<0.05$, and $p<0.01$, respectively.",
              r"\end{minipage}", r"\end{table}"]
    return "\n".join(lines) + "\n", pd.DataFrame(summary, columns=["Row", *map(str, range(1, 7))])


def main():
    cells, terms, samples = load_results()
    verify_anchors(cells)
    diagnostics(cells, terms, samples)
    tex, summary = make_table(cells, samples)
    require(all(v.lower() not in tex.lower() for v in [*OUTCOMES, *FUNDING, *MODES, "L1_Only"]
                if v != "industry"), "raw variable name in output")
    dest = OUT / "tables"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / (NAME + ".tex")).write_text(tex, encoding="utf-8", newline="\n")
    summary.to_csv(dest / (NAME + ".csv"), index=False, lineterminator="\n")
    print("Gelbach identities, effective samples, within R-squared and manuscript checks passed.")


if __name__ == "__main__":
    main()
