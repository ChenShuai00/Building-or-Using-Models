"""Appendix D, RQ1. Use the original model and coefficient keys for each cell."""

import csv

from appendix_D_common import est, PAPERS


COEF = "rq1_coefficients.csv"
MODEL = "rq1_models.csv"
DIAG = "appendix/rq1_diagnostics.csv"
SLOPES = "rq1_annual_slopes.csv"
WINDOW = "rq1_body_coverage.csv"
OVERLAP = "rq1_portfolio_overlap.csv"
CHANNEL = {"l1_physical": "Local physical hardware", "l2_cloud": "Commercial cloud",
           "l3_shared_hpc": "Shared HPC", "l4_hosted_api": "Hosted model APIs"}
CONFIG = dict(zip((f"cfg{i}" for i in range(1, 9)), (
    "Local physical hardware only", "Hosted model APIs only", "Local hardware + hosted APIs",
    "Commercial cloud (no APIs)", "Commercial cloud + hosted APIs", "Shared HPC (no APIs)",
    "Shared HPC + hosted APIs", "Both commercial cloud and shared HPC")))
PRED = {"public_gov": "Public funding", "industry": "Industry funding",
        "university_internal": "University internal funding", "nonprofit_foundation": "Nonprofit funding",
        "industry_coauthorship": "Industry coauthorship"}
PAPER = "Paper controls comprise log team size and log organization count."
UNITS = ("Linear probability coefficients are in percentage points. Brackets give pointwise 95% "
         "confidence intervals clustered by venue × year and the indicated author’s institution.")


def indexed(results, path, keys):
    with (results / path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {tuple(row[k] for k in keys): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"{path}: duplicate {keys}")
    return result


def model_cols(spec, outcomes):
    return [(spec, key, label) for key, label in outcomes.items()]


def panel(title, stub, headers, rows):
    return {"title": title, "headers": [stub, *headers], "rows": rows}


def table(number, title, panels, notes, mapping, extra_sources=()):
    return {"number": number, "title": title, "panels": panels, "notes": notes,
            "sources": [COEF, MODEL, DIAG, *extra_sources],
            "mapping": mapping + " Multiply estimate, ci_low and ci_high by 100 for percentage points. "
            "Model counts, cluster counts and within R² come from rq1_models.csv. "
            "The 10_rq1.do models supply outcome_mean over e(sample) and total_r2 from e(r2)."}


def build(results):
    coef = indexed(results, COEF, ["spec", "outcome", "term"])
    models = indexed(results, MODEL, ["spec", "outcome"])
    diag = indexed(results, DIAG, ["spec", "outcome"])
    annual = indexed(results, SLOPES, ["outcome", "predictor", "year"])
    audit = indexed(results, WINDOW, ["channel", "modality"])
    overlap = indexed(results, OVERLAP, ["no_funder", "no_modality"])
    # Reconstruct the sampling note directly from the released paper indicators.
    with PAPERS.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        acad, ack, ref = (header.index(c) for c in ("acad", "ack", "fund_ref"))
        acknowledged = excluded = 0
        for row in rows:
            if row[acad] == row[ack] == "1":
                acknowledged += 1
                excluded += row[ref] == "0"
    if acknowledged - excluded != int(models["stage1_flags_main", "any_disclosed"]["n_eligible"]):
        raise ValueError("S1 eligibility disagrees with the paper-level inputs")

    def diagnostics(columns):
        rows = []
        items = [models[s, o] for s, o, _ in columns]
        extra = [diag[s, o] for s, o, _ in columns]
        for model, supplement in zip(items, extra):
            if (model["status"] != "ok" or model["n"] != supplement["n"]
                    or abs(float(model["r2_within"]) - float(supplement["r2_within"])) > 1e-8):
                raise ValueError(f"Stata estimates differ for {model['spec']}/{model['outcome']}")
        rows.append(["Outcome mean (%)", *(f"{100 * float(r['outcome_mean']):.2f}" for r in extra)])
        rows.append(["Total R²", *(f"{float(r['total_r2']):.4f}" for r in extra)])
        rows.append(["Within R²", *(f"{float(r['r2_within']):.4f}" for r in items)])
        for label in ["Paper controls", "Venue × year FE", "Primary topic FE"]:
            rows.append([label, *["Yes"] * len(columns)])
        rows.append(["Institution FE", *[{"inst": "First-author", "last": "Last-author"}[r["institution_fe"]]
                                          for r in items]])
        for name, field in [("Observations", "n"), ("Venue × year clusters", "clusters_venue_year"),
                            ("Institution clusters", "clusters_institution")]:
            rows.append([name, *(f"{int(r[field]):,}" for r in items)])
        return rows

    def model_panel(title, stub, columns, terms, additional=()):
        rows = []
        for term, label in terms.items():
            cells = []
            for spec, outcome, _ in columns:
                r = coef[spec, outcome, term]
                if r["status"] != "ok" or r["institution_fe"] != models[spec, outcome]["institution_fe"]:
                    raise ValueError(f"Coefficient unavailable or inconsistent: {spec}/{outcome}/{term}")
                cells.append(est(r["estimate"], r["ci_low"], r["ci_high"]))
            rows.append([label, *cells])
        rows.extend(additional)
        rows.extend(diagnostics(columns))
        return panel(title, stub, [c[2] for c in columns], rows)

    s1_cols = model_cols("stage1_flags_main", {
        "any_disclosed": "Any identifiable compute provisioning",
        "undisclosed_empirical": "Undisclosed compute (empirical tasks)"})
    s1 = table(1, "Identifiability of compute provisioning modes across funding sources and industry coauthorship",
               [model_panel("", "Predictor", s1_cols, PRED, [
                   ["Model-eligible papers", *(f"{int(models[s, o]['n_eligible']):,}" for s, o, _ in s1_cols)]])],
               [f"Of {acknowledged:,} academic-participation papers with acknowledgments, "
                f"{excluded:,} lack a valid funding group. "
                "The second column also requires at least one empirical research task. "
                "Observations count complete cases after recursive singleton removal.", PAPER, UNITS],
               "Use stage1_flags_main with outcomes any_disclosed and undisclosed_empirical. "
               "The sampling note uses acad, ack and fund_ref in data/analysis/papers.csv.")
    cells = {"cell_industry_fund": "Academic-only, with industry funding",
             "cell_industry_coauth": "Industry-coauthored, no industry funding",
             "cell_industry_both": "Industry-coauthored, with industry funding"}
    s2 = table(2, "Industry funding and industry coauthorship 2×2 interactions across compute provisioning modes", [
        model_panel(title, "Industry involvement", model_cols(spec, CHANNEL), cells) for title, spec in [
            ("Panel A. Without support modality controls", "s2_2x2_matched_total"),
            ("Panel B. Controlling for support modality", "s2_2x2_conditional")]],
        ["The reference group comprises academic-only papers without industry funding. Both panels control "
         "for public, university internal and nonprofit funding on the same estimation sample.", PAPER, UNITS],
        "Use cell_industry_fund, cell_industry_coauth and cell_industry_both from "
        "s2_2x2_matched_total and s2_2x2_conditional.")
    s3 = table(3, "Compute provisioning differences by support modality among funded papers", [
        model_panel("", "Support modality", model_cols("s2_funded_delivery", CHANNEL),
                    {"modality_inkind": "In-kind compute only", "modality_both": "Monetary and in-kind"},
                    [["Log funder count", *["Yes"] * 4]])],
        ["Monetary only is the reference modality. Models include the four funding-source indicators, "
         "industry coauthorship and log(1 + funder count).", PAPER, UNITS],
        "Use modality_inkind and modality_both in s2_funded_delivery for funded papers with known modality.")

    p4 = []
    post = {"post_" + k: label + " × Post-2022" for k, label in PRED.items()}
    for letter, outcomes, terms in [("A", CHANNEL, PRED | post), ("B", CONFIG, post)]:
        for i, (spec, form) in enumerate([("s2_main_post_total", "without support modality controls"),
                                          ("s2_main_post_conditional", "with support modality controls")], 1):
            p4.append(model_panel(f"Panel {letter}{i}. Period interactions {form}", "Predictor",
                                  model_cols(spec, outcomes), terms))
    cols = model_cols("s2_annual_total", CHANNEL)
    year_rows = []
    for year in range(2020, 2026):
        for key, label in PRED.items():
            estimates = []
            for spec, outcome, _ in cols:
                row = annual[outcome, key, str(year)]
                if row["status"] != "ok" or row["n"] != models[spec, outcome]["n"]:
                    raise ValueError(f"Invalid annual slope {outcome}/{key}/{year}")
                estimates.append(est(row["estimate"], row["ci_lo"], row["ci_hi"]))
            year_rows.append([f"{year} · {label}", *estimates])
    p4.append(panel("Panel C. Annual slopes without support modality controls", "Year and predictor",
                    CHANNEL.values(), year_rows + diagnostics(cols)))
    s4 = table(4, "Post-2022 structural shifts and annual dynamic slopes in funding-to-compute mapping (2020–2025)",
               p4, ["The main effects in Panel A are slopes for 2020–2022. Interaction terms give changes "
                    "in slopes for 2023–2025. Each column in Panel B models membership in one mutually "
                    "exclusive configuration. Panel C reports year-specific linear combinations from a "
                    "pooled model, so the diagnostics refer to the full estimation sample.", PAPER, UNITS],
               "s2_main_post_total and s2_main_post_conditional use all four channels and cfg1–cfg8. "
               "Panel C uses rq1_annual_slopes.csv estimate, ci_lo and ci_hi by outcome/predictor/year, "
               "with s2_annual_total model diagnostics.", [SLOPES])

    audrows = []
    for key, name in CHANNEL.items():
        r = audit[key, "0"]
        full, body, lost = [int(r[k]) for k in ("full_positive", "body_positive", "excluded_window_only")]
        if body + lost != full or abs(float(r["excluded_share_of_full"]) - lost / full) > 1e-12:
            raise ValueError(f"Window audit does not reconcile for {key}")
        audrows.append([name, f"{full:,}", f"{body:,}", f"{100 * body / full:.1f}%", f"{100 * lost / full:.1f}%"])
    p17 = [panel("Panel A. Evidence retained in the body text", "Compute channel",
                 ["Full-text positives (n)", "Body-text-only retained (n)", "Body-text retention rate (%)",
                  "Acknowledgment or shared window only (%)"], audrows)]
    for title, suffix in [("Panel B. All matched papers", ""), ("Panel C. Monetary-only support", "_monetary")]:
        cols = []
        for i, (key, name) in enumerate(CHANNEL.items(), 1):
            cols.extend([(f"s2_full_body{suffix}_total", key, name + " (full text)"),
                         (f"s2_body{suffix}_total", f"body_l{i}", name + " (body text only)")])
        p17.append(model_panel(title, "Predictor", cols, PRED))
    combined = float(audit["l3_shared_hpc", "4"]["excluded_share_of_full"])
    s17 = table(17, "Body-text-only compute provisioning audit and RQ1 re-estimation", p17,
                [f"Among papers with monetary and in-kind support, {100 * combined:.1f}% of full-text "
                 "shared HPC positives occur only in acknowledgments or shared resource windows. "
                 "For each channel, full-text and body-text regressions use matched papers and omit support "
                 "modality controls. The monetary-only subsample undergoes its own singleton removal.", PAPER, UNITS],
                "Panel A uses rq1_body_coverage.csv, modality 0 for overall retention and 4 for the "
                "combined-modality note. Panels B/C pair s2_full_body[_monetary]_total "
                "and s2_body[_monetary]_total.", [WINDOW])
    portfolio = {"portfolio2": "Public funding without industry funding",
                 "portfolio3": "Industry funding without public funding",
                 "portfolio4": "University internal or nonprofit only", "portfolio5": "Public and industry"}
    sources = {k: v for k, v in PRED.items() if k != "industry_coauthorship"}
    p18 = [model_panel(title, "Funding portfolio" if spec == "s2_portfolio_total" else "Predictor",
                       model_cols(spec, CHANNEL), terms)
           for title, spec, terms in [
               ("Panel A. Mutually exclusive funding portfolios", "s2_portfolio_total", portfolio),
               ("Panel B. Academic-only papers", "s2_acad_only_total", sources),
               ("Panel C. Strict university-only papers", "s2_strict_uni_total", sources),
               ("Panel D. Last-author institution fixed effects and clustering", "s2_last_author_total", PRED)]]
    n_no_fund = sum(int(r["n"]) for k, r in overlap.items() if k[0] == "1")
    n_no_mod = sum(int(r["n"]) for k, r in overlap.items() if k[1] == "1")
    s18 = table(18, "Alternative funding portfolio and institutional boundary robustness checks for RQ1", p18,
                ["Unfunded with acknowledgments is the portfolio reference. Panel A controls for industry "
                 f"coauthorship and omits modality owing to near-complete overlap between the {n_no_fund:,} "
                 f"unfunded papers and the {n_no_mod:,} papers with unidentified modality. "
                 "University internal and nonprofit funding may co-occur with public or industry funding. "
                 "Panels B–D also omit modality. "
                 "Industry coauthorship has no within-sample variation in Panels B and C. "
                 "In Panel C all listed institutions belong to the academic sector and have an education "
                 "type in the frozen Research Organization Registry data.", PAPER, UNITS],
                "s2_portfolio_total (portfolio2–portfolio5), s2_acad_only_total, s2_strict_uni_total and "
                "s2_last_author_total. rq1_portfolio_overlap.csv aggregates n by no_funder/no_modality.",
                [OVERLAP])
    return [s1, s2, s3, s4, s17, s18]


def anchors(tables):
    """Specification values, addressed to the exact rendered model or contrast."""
    by_id = tables if isinstance(tables, dict) else {t["number"]: t for t in tables}
    for r in range(5):
        if not by_id[1]["panels"][0]["rows"][r][1].significant:
            raise ValueError(f"S1, identifiable provisioning, predictor {r}: CI must exclude zero.")
    for r in (0, 3):
        if by_id[1]["panels"][0]["rows"][r][2].significant:
            raise ValueError(f"S1, empirical nondisclosure, predictor {r}: CI must cover zero.")
    for r, b in enumerate((-1.58, 2.46, 1.47, -3.46, 2.14)):
        yield 1, 0, r, 1, b
    for r, b in [(1, -2.54), (2, -1.67), (4, -2.06)]:
        yield 1, 0, r, 2, b
    yield 1, 0, 13, 1, "76,316"
    yield 1, 0, 13, 2, "59,853"
    for r, value in enumerate([(9.54, 7.25, 11.83), (1.07, 0.48, 1.66), (8.41, 5.83, 10.99)]):
        yield 2, 0, r, 2, value
    for r, value in enumerate([7.08, 1.19, 6.99]):
        yield 2, 1, r, 2, value
    for p in (0, 1):
        yield 2, p, 10, 2, "47,828"
    for r, value in enumerate([(44.07, 38.31, 49.83), (50.97, 45.57, 56.38)]):
        yield 3, 0, r, 3, value
    for r, value in enumerate([22.34, 16.99]):
        yield 3, 0, r, 2, value
    yield 3, 0, 10, 3, "44,570"
    for p, r, c, value in [
        (0, 9, 4, (5.09, 3.18, 7.01)), (1, 9, 4, 5.00),
        (0, 6, 4, (2.83, 0.59, 5.07)), (0, 6, 2, (-3.18, -6.29, -0.07)),
        (2, 4, 3, 4.16), (2, 1, 4, -6.23), (2, 1, 5, 2.45),
        (2, 0, 2, (-2.50, -4.23, -0.76)),
        (4, 14, 4, (-5.07, -7.54, -2.60)), (4, 24, 4, (3.19, 1.45, 4.92)),
        (4, 29, 4, (0.29, -1.18, 1.75))]:
        yield 4, p, r, c, value
    for r, values in enumerate([("39,360", "39,041", "99.2%"), ("2,165", "944", "43.6%"),
                                ("6,077", "268", "4.4%"), ("14,261", "14,222", "99.7%")]):
        for c, value in enumerate(values, 1):
            yield 17, 0, r, c, value
    yield 17, 0, 2, 4, "95.6%"
    for p, r, c, value in [(1, 0, 7, -2.68), (1, 0, 8, -2.63), (1, 1, 7, 1.62), (1, 1, 8, 1.62),
                           (1, 1, 3, 8.66), (1, 1, 4, 0.73), (1, 0, 5, 3.48),
                           (1, 0, 6, (-0.01, -0.29, 0.26)), (2, 0, 5, (-0.42, -1.77, 0.92)),
                           (2, 0, 6, -0.29), (1, 12, 1, "47,828"), (2, 12, 1, "40,368")]:
        yield 17, p, r, c, value
    for p, value in [(1, 3.52), (2, 4.48), (3, 3.11)]:
        yield 18, p, 0, 3, value
