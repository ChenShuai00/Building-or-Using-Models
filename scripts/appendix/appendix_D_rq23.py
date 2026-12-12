"""Tables S5–S10 from the frozen Stata regressions and supplemental fit diagnostics."""
import numpy as np
import pandas as pd

from appendix_D_common import est

DATA = "appendix"
RQ2_FILES = ["rq2_coefficients.csv", "rq2_models.csv", "appendix/rq2_diagnostics.csv"]
RQ3_FILES = ["rq3_gelbach.csv", "rq3_samples.csv", "rq3_terms.csv", "appendix/rq3_diagnostics.csv"]
CHANNELS = dict(zip(["l1_physical", "l2_cloud", "l3_shared_hpc", "l4_hosted_api"],
                    ["Local physical hardware", "Commercial cloud", "Shared HPC", "Hosted model APIs"]))
CONFIGS = dict(zip([f"cfg{i}" for i in range(2, 9)], [
    "Hosted model APIs only", "Local hardware + hosted APIs", "Commercial cloud (no APIs)",
    "Commercial cloud + hosted APIs", "Shared HPC (no APIs)", "Shared HPC + hosted APIs",
    "Both commercial cloud and shared HPC"]))
FUNDS = {"public_gov": "Public funding", "industry": "Industry funding",
         "university_internal": "University internal funding", "nonprofit_foundation": "Nonprofit funding"}
ACT = {"topic_llm_gen": "Foundation model topic", "task_train_ft": "Training and fine-tuning",
       "task_prompt_agent": "Prompting and agentic inference", "task_eval_bench": "Benchmarking and evaluation"}
CITE = {"log_citations": "Cumulative log citations", "top_cited_10": "Top 10% cited",
        "top_cited_5": "Top 5% cited", "top_cited_1": "Top 1% cited"}
OUTCOMES = {**ACT, **CITE}
BASIC = "Paper controls include log team size and log organization count. The institution fixed effect and institution cluster use the same author."
GEL_NOTES = ["Baseline and full models use the same papers. The baseline includes four funding indicators, industry coauthorship, paper controls and fixed effects. The full model also includes the indicated decomposition blocks.",
             "Shares divide each contribution by the baseline coefficient. A dash in a share row denotes a baseline 95% confidence interval containing zero. Binary outcomes are in percentage points and cumulative log citations are in log units.", BASIC]
GEL_MAP = ("In rq3_gelbach.csv select spec/outcome/target/block. Use beta_base, base_ci_low/high, beta_full, full_ci_low/high, estimate, ci_low/high. "
           "Verify n and both cluster counts with rq3_samples.csv and each block against sum(contribution) from rq3_terms.csv. "
           "Compute shares from the full-precision values conditional on the baseline interval. The supplementary diagnostic export records both locked-sample means and Stata e(r2)/e(r2_within) at both model stages.")
RQ2_MAP = ("The coefficient key is (spec, outcome, term), with estimate and ci_low/ci_high in probability units. "
           "For each model compare n, clusters_venue_year, clusters_institution and r2_within in rq2_models.csv with the Stata diagnostic export. "
           "The latter adds mean on e(sample) and total e(r2). Weighted means use the regression weights.")


def read(results, path):
    return pd.read_csv(results / path)


def table(number, title, panels, notes, sources, mapping):
    return dict(number=number, title=title, panels=panels, notes=notes, sources=sources, mapping=mapping)


def panel(title, headers, rows):
    return dict(title=title, headers=headers, rows=rows)


def fnum(value, digits):
    return f"{value:,.{digits}f}"


def indexed(data, cols):
    keyed = data.set_index(cols)
    if not keyed.index.is_unique:
        raise ValueError(f"Duplicate records for {cols}")
    return keyed.sort_index()


def format_mean(outcome, value):
    return fnum(value, 3) if outcome == "log_citations" else fnum(100*value, 2)+"%"


def format_effect(outcome, r, fields=("estimate", "ci_low", "ci_high"), contribution=False):
    values = [r[field] for field in fields]
    if outcome == "log_citations":
        return est(*values, digits=4 if contribution else 3, scale=1)
    return est(*values)


def diagnostics_rows(models, paired=False):
    """models contains (outcome, e(sample) diagnostics, author) in table column order."""
    rows = []
    def add(label, fmt):
        rows.append([label, *[fmt(y, d, fe) for y, d, fe in models]])
    add("Outcome mean", lambda y, d, fe: format_mean(y, d["mean"]))
    for label, field in [("Total R²", "r2"), ("Within R²", "r2_within")]:
        if paired:
            add(label+" (baseline)", lambda y, d, fe: fnum(d[field+"_base"], 4))
            add(label+" (full)", lambda y, d, fe: fnum(d[field], 4))
        else:
            add(label, lambda y, d, fe: fnum(d[field], 4))
    for label in ["Paper controls", "Venue × year FE", "Primary topic FE"]:
        add(label, lambda y, d, fe: "Yes")
    add("Institution FE", lambda y, d, fe: fe)
    for label, field in [("Observations", "n"), ("Venue × year clusters", "g_vy"),
                         ("Institution clusters", "g_inst")]:
        add(label, lambda y, d, fe: fnum(d[field], 0))
    return rows


def ipw_panels(results):
    ipw = read(results, "ipw_diagnostics.csv").iloc[0]
    summary = read(results, "appendix/ipw_summary.csv").iloc[0]
    logit = indexed(read(results, "appendix/ipw_first_stage.csv"), ["term"])
    first = []
    logit_vars = {**FUNDS, "team_size": "Log team size", "organization_count": "Log organization count",
                  "industry_coauthorship": "Industry coauthorship"}
    if set(logit.index) != set(logit_vars):
        raise ValueError("S6 first-stage regressors differ from the disclosure model")
    for var, name in logit_vars.items():
        row = logit.loc[var]
        first.append([name, est(row.estimate, row.ci_low, row.ci_high, 3, 1)])
    rate = ipw.disclosed_support / ipw.logit_sample
    if not (0 < rate < 1 and 0 <= summary.auc <= 1 and
            1 <= summary.min_raw <= summary.median_raw <= summary.p95_raw <= ipw.p99_raw_weight <= ipw.max_raw_weight and
            ipw.mean_capped_weight <= ipw.mean_raw_weight and 0 < ipw.effective_n <= ipw.disclosed_support):
        raise ValueError("Invalid S6 support or first-stage distribution")
    first.extend([["Outcome mean", f"{100 * rate:.2f}%"], ["McFadden pseudo R²", fnum(summary.pseudo_r2, 4)],
                  ["In-sample AUC", fnum(summary.auc, 4)], ["Venue × year FE", "Yes"], ["Primary topic FE", "Yes"],
                  ["Institution FE", "None"], ["Observations", fnum(ipw.logit_sample, 0)]])
    wt = [["Disclosed support", fnum(ipw.disclosed_support, 0)]]
    for label, value in [("Minimum", summary.min_raw), ("Median", summary.median_raw), ("Mean before capping", ipw.mean_raw_weight),
                         ("95th percentile", summary.p95_raw), ("99th percentile (cap)", ipw.p99_raw_weight),
                         ("Maximum before capping", ipw.max_raw_weight), ("Maximum after capping", ipw.p99_raw_weight),
                         ("Mean after capping", ipw.mean_capped_weight)]:
        wt.append([label, fnum(value, 3)])
    wt += [["Weights capped", fnum(ipw.cap_count, 0)], ["Kish effective sample size", fnum(ipw.effective_n, 0)]]
    return [panel("Panel G1. Disclosure propensity", ["Predictor or diagnostic", "Logit coefficient or value"], first),
            panel("Panel G2. Weight distribution", ["Diagnostic", "Value"], wt)]


def rq2(results, diag):
    coefs = indexed(read(results, RQ2_FILES[0]), ["spec", "term", "outcome"])
    models = indexed(read(results, RQ2_FILES[1]), ["spec", "outcome"])

    def reg(title, spec, terms):
        outcomes = list(ACT)[1:] if spec.startswith("frontier") else list(ACT)
        rows = []
        for term, name in terms.items():
            rr = coefs.loc[spec, term].loc[outcomes]
            if not rr.status.eq("ok").all():
                raise ValueError(f"Nonestimable RQ2 term: {spec} {term}")
            rows.append([name, *[format_effect(y, rr.loc[y]) for y in outcomes]])
        ds = []
        for y in outcomes:
            m, d = models.loc[spec, y], diag.loc[spec, y, "model"]
            if m.status != "ok" or not np.allclose([m.n, m.clusters_venue_year, m.clusters_institution, m.r2_within],
                                                  [d.n, d.g_vy, d.g_inst, d.r2_within], rtol=0, atol=1e-7):
                raise ValueError(f"Mismatch in diagnostics: {spec} {y}")
            ds.append((y, d, "Last-author" if m.institution_fe == "last" else "First-author"))
        return panel(title, ["Compute channel" if terms == CHANNELS else "Configuration", *[ACT[y] for y in outcomes]],
                     rows + diagnostics_rows(ds))

    s5 = table(5, "Conditional associations between non-mutually exclusive compute channels and research activities (RQ2 alternative specification)",
               [reg("Panel A. Full academic sample", "main_channels", CHANNELS),
                reg("Panel B. Within foundation-model papers", "frontier_channels", CHANNELS)],
               ["All four channels enter together. Coefficients are percentage-point differences conditional on the other channels, industry coauthorship and paper controls.", BASIC],
               RQ2_FILES, "Use main_channels and frontier_channels, with the three task outcomes in the latter. "+RQ2_MAP)
    specs = {"Panel A1. Full academic sample": "main", "Panel A2. Acknowledged foundation-model papers": "frontier_ack",
             "Panel B. Academic-only subsample": "academic_only", "Panel C. Last-author institution FE": "last_author",
             "Panel D. 2023–2025 subsample": "high_disclosure", "Panel E. Excluding dual-affiliation-only papers": "exclude_dual",
             "Panel F1. Common support, unweighted": "ipw_unweighted", "Panel F2. Common support, IPW-weighted": "ipw_weighted"}
    s6 = table(6, "Full eight-category configuration estimates, robustness checks, and inverse probability weighting diagnostics for RQ2",
               [reg(title, spec+"_configs", CONFIGS) for title, spec in specs.items()] + ipw_panels(results),
               ["Local physical hardware only is the reference configuration. Coefficients in Panels A–F are percentage-point differences. Panel E retains papers classified as free of dual-affiliation-only collaboration. Panel F uses identical papers before and after weighting. Weighted outcome means use the fitted model weights.",
                "Panel G1 reports log-odds coefficients and conventional maximum-likelihood 95% intervals from the archived first-stage logit. The model includes venue-by-year and topic indicators. Panel G2 summarizes the inverse disclosure probabilities among disclosed papers in the logit sample. The 99th percentile caps the weights used in Panel F.", BASIC],
               RQ2_FILES + ["ipw_diagnostics.csv", "appendix/ipw_first_stage.csv", "appendix/ipw_summary.csv"],
               "In panel order, use configuration specifications " + ", ".join(spec+"_configs" for spec in specs.values()) + ". " + RQ2_MAP +
               " Panel G uses the first-stage logit and empirical ROC area from 05_stata_data.do. The weight distribution is computed on disclosed support before and after capping.")
    return [s5, s6]

def rq3(results, diag):
    def combined(kind):
        old = read(results, f"rq3_{kind}.csv")
        extra = read(results, f"{DATA}/s09_extra_{kind}.csv")
        return pd.concat([old, extra], ignore_index=True)
    records = combined("gelbach")
    keys = ["spec", "outcome", "target", "block"]
    gel = indexed(records, keys)
    samples = indexed(combined("samples"), ["spec", "outcome"])
    terms = combined("terms").groupby(keys, sort=False).contribution.sum()
    maxerr = read(results, "rq3_samples.csv").max_identity_error.max()
    totals = records.loc[records.block.eq("total")].set_index(keys[:-1])
    blocks = records.loc[~records.block.eq("total")].set_index(keys)
    if not np.allclose(blocks.estimate, terms.loc[blocks.index], atol=1e-12, rtol=0):
        raise ValueError("Individual mediator products do not sum to the block")
    if not np.allclose(totals.estimate, (totals.beta_base-totals.beta_full), atol=1e-12, rtol=0):
        raise ValueError("Total contribution differs from the baseline/full difference")
    blocksum = blocks.groupby(level=keys[:-1]).estimate.sum()
    if not np.allclose(totals.estimate, blocksum.loc[totals.index], atol=1e-12, rtol=0):
        raise ValueError("Decomposition blocks do not sum to total explained")

    def get_cells(cols, target, split=None):
        rows = []
        def values(label, func):
            row = [label]
            for spec, outcome in cols:
                cells = gel.loc[spec, outcome, target]
                item = cells.loc["total"]
                if item.n != samples.loc[spec, outcome].n_effective:
                    raise ValueError(f"{spec}/{outcome} estimation sample mismatch")
                row.append(func(cells, item, outcome))
            rows.append(row)
        values("Baseline estimate", lambda c, r, y: format_effect(y, r, ("beta_base", "base_ci_low", "base_ci_high")))
        values("Full model estimate", lambda c, r, y: format_effect(y, r, ("beta_full", "full_ci_low", "full_ci_high")))
        values("Total explained" if split else "Compute configuration contribution",
               lambda c, r, y: format_effect(y, r, contribution=True))

        def component(cells, name, y):
            if name in cells.index:
                return format_effect(y, cells.loc[name], contribution=True)
            if name == "disclosure" and y == "topic_llm_gen":
                return "—"
            raise ValueError(f"Missing component {name} for {y}")

        if split:
            values("Compute configurations component", lambda c, r, y: component(c, "mode", y))
            values(split[1]+" component", lambda c, r, y: component(c, split[0], y))
        def share(cells, r, block):
            if r.base_ci_low <= 0 <= r.base_ci_high or block not in cells.index:
                return "—"
            pct = 100 * cells.loc[block].estimate / r.beta_base
            if block == "mode" and not np.isclose(pct, cells.loc[block].share_pct):
                raise ValueError("Computed configuration share differs from frozen share")
            return fnum(pct, 1)
        values("Share explained (%)", lambda c, r, y: share(c, r, "total"))
        if split:
            values("Compute configurations share (%)", lambda c, r, y: share(c, r, "mode"))
            values(split[1]+" share (%)", lambda c, r, y: share(c, r, split[0]))
        return rows

    def diag_rows(cols):
        ds = []
        for spec, outcome in cols:
            s = samples.loc[spec, outcome]
            full, base = diag.loc[spec, outcome, "full"].copy(), diag.loc[spec, outcome, "base"]
            chk = ["n", "g_vy", "g_inst"]
            if ([s.n_effective, s.n_venue_year, s.n_institution] != full[chk].tolist()
                or not np.allclose(base[chk+["mean"]], full[chk+["mean"]], atol=1e-12, rtol=0)):
                raise ValueError(f"Gelbach sample diagnostics mismatch: {spec}/{outcome}")
            full["r2_base"], full["r2_within_base"] = base["r2"], base.r2_within
            ds.append((outcome, full, "Last-author" if s.institution == "last" else "First-author"))
        return diagnostics_rows(ds, paired=True)

    def funding_panels(columns, split=None):
        keys = list(columns)
        headers = ["Quantity", *columns.values()]
        panels = [panel(f"Panel {letter}. {title}", headers, get_cells(keys, target, split))
                  for letter, (target, title) in zip("ABCD", FUNDS.items())]
        return panels + [panel("Model diagnostics", headers, diag_rows(keys))]
    def columns(spec, outcomes):
        return {(spec, y): OUTCOMES[y] for y in outcomes}
    s7 = table(7, "Complete Gelbach conditional decomposition of funding differences across research activities and citation impact",
               funding_panels(columns("disclosed", OUTCOMES)), [
                   "The estimation sample comprises academic-involved, acknowledged papers with identifiable compute. Seven indicators compare configurations with local physical hardware only.",
                   f"The largest absolute decomposition residual across all archived specifications is {maxerr:.3g} in original outcome units.",
                   *GEL_NOTES], RQ3_FILES, "Use spec=disclosed and blocks mode/total for all eight outcomes and four funding targets. "+GEL_MAP)
    s8 = table(8, "Gelbach decomposition separating compute configurations and identifiability status in the full acknowledgment sample",
               funding_panels(columns("all_ack", OUTCOMES), ("disclosure", "Identifiability status")), [
                   "The expanded acknowledgment sample includes empirical papers with undisclosed compute and nonempirical papers without identified compute. These two indicators form the identifiability-status component. Foundation-model topic is observed only when provisioning is identifiable, so its status component and corresponding share are inestimable (dash).",
                   *GEL_NOTES], RQ3_FILES, "Use spec=all_ack, with total, mode and disclosure components. For topic_llm_gen, status=block_no_variation in rq3_samples.csv. "+GEL_MAP)
    windows = {"citations_tasks": "2020–2025", "citations_tasks_2020_2024": "2020–2024"}
    s9cols = {(spec, y): f"{title} ({window})" for spec, window in windows.items() for y, title in CITE.items()}
    s9 = table(9, "Joint Gelbach decomposition of citation differences into compute configurations and research tasks",
               funding_panels(s9cols, ("tasks", "Research tasks")), [
                   "The task block includes training and fine-tuning, prompting and agentic inference, and benchmarking and evaluation. Both publication windows use the same citation snapshot. The cumulative-log-citation columns use archived results. The six threshold columns extend the same joint model to the frozen citation indicators.",
                   *GEL_NOTES], RQ3_FILES + [f"{DATA}/s09_extra_{kind}.csv" for kind in ("gelbach", "samples", "terms")],
               "Use citations_tasks and citations_tasks_2020_2024, blocks mode/tasks/total. The frozen variants cover log_citations. The additional top_cited_10, top_cited_5 and top_cited_1 fits call the same rq3_fit on the original sample restrictions for both windows. "+GEL_MAP)
    specs = {"Panel A. 2020–2024 publication window": ("disclosed_2020_2024", CITE, FUNDS),
             "Panel B. Academic-only subsample": ("academic_only", OUTCOMES, FUNDS),
             "Panel C. Last-author institution FE": ("last_author", OUTCOMES, FUNDS),
             "Panel D. Body-text-only compute configurations": ("body_only", OUTCOMES, FUNDS),
             "Panel E. Industry coauthorship as the decomposition target":
                 ("coauthorship_target", OUTCOMES, {"industry_coauthorship": "Industry coauthorship"})}
    s10_panels = []
    for title, (spec, outcomes, targets) in specs.items():
        cols = columns(spec, outcomes)
        rows = []
        for target, label in targets.items():
            for quantity, *cells in get_cells(list(cols), target):
                rows.append([label+" — "+quantity, *cells])
        s10_panels.append(panel(title, ["Target and quantity", *cols.values()], rows+diag_rows(list(cols))))
    s10 = table(10, "Robustness checks for the Gelbach conditional decomposition (RQ3)", s10_panels, [
        "Panel D reclassifies compute using only body-text evidence and retains a category for papers with no surviving body-text evidence. Panel E treats industry coauthorship as the target and adjusts for all four funding indicators. Industry coauthorship is constant in Panel B.",
        *GEL_NOTES], RQ3_FILES, "Select disclosed_2020_2024 (citations), academic_only, last_author, body_only and coauthorship_target. Panel E selects only target=industry_coauthorship. "+GEL_MAP)
    return [s7, s8, s9, s10]


def build(results):
    def fit(file):
        return indexed(read(results, file), ["spec", "outcome", "fit"])
    return rq2(results, fit(RQ2_FILES[-1])) + rq3(results, fit(RQ3_FILES[-1]))
