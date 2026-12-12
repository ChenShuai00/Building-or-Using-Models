"""Build Tables S11–S16 from the public-funding Stata models and contrast ledger."""

import csv

from appendix_D_common import est

DATA = "appendix/"
COEFS = "rq4_coefficients.csv"
MODELS = "rq4_models.csv"
DIAGS = DATA + "rq4_diagnostics.csv"
NEW_COEFS = DATA + "rq4_2024_activity_coefficients.csv"
NEW_MODELS = DATA + "rq4_2024_activity_models.csv"
SUPPORT = "rq4_co_provisioning_support.csv"
CONTRASTS = "rq4_co_provisioning_contrasts.csv"
WEIGHTS = "ipw_diagnostics.csv"

CONFIG = {
    "cfg1": "Local physical hardware only",
    "cfg2": "Hosted model APIs only",
    "cfg3": "Local hardware + hosted APIs",
    "cfg4": "Commercial cloud (no APIs)",
    "cfg5": "Commercial cloud + hosted APIs",
    "cfg6": "Shared HPC (no APIs)",
    "cfg7": "Shared HPC + hosted APIs",
    "cfg8": "Both commercial cloud and shared HPC",
}
LABELS = {
    "topic_llm_gen": "Foundation model topic",
    "task_train_ft": "Training and fine-tuning",
    "task_prompt_agent": "Prompting and agentic inference",
    "task_eval_bench": "Benchmarking and evaluation",
    "log_citations": "Cumulative log citations",
    "top_cited_10": "Top 10% cited",
    "top_cited_5": "Top 5% cited",
    "top_cited_1": "Top 1% cited",
}
ALL = tuple(LABELS)
CORE = ALL[:6]
CITATIONS = ALL[4:]
LOG = "log_citations"
TOP = "top_cited_10"
WINDOWS = (2025, 2024)
LEVELS = ("nested_baseline", "nested_topic", "nested_topic_tasks", "frontier_baseline", "frontier_tasks")
STEPS = ("1. Baseline", "2. Add foundation model topic", "3. Add three research tasks",
         "4. Foundation-model papers", "5. Foundation-model papers, with tasks")
GPU_LABEL = "Log total peak non-Tensor FP16 throughput"
REFERENCE = "Each configuration coefficient compares publicly funded papers against publicly funded papers using local physical hardware only."
CONTROLS = ("The models adjust for industry, university internal and nonprofit funding, log funder count, "
            "log team size, log organization count and industry coauthorship, where these vary within the sample.")
UNITS = ("Binary outcome contrasts are in percentage points and their outcome means are percentages. "
         "Cumulative log citations are measured in log units. Intervals are pointwise 95% confidence intervals "
         "with two-way clustering by venue × year and the institution used for fixed effects.")


def read(results, name):
    with (results / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def keyed(rows, *columns):
    result = {}
    for row in rows:
        key = tuple(row[c] for c in columns)
        if key in result:
            raise ValueError(f"Duplicate RQ4 record {key}")
        result[key] = row
    return result


def estimate(row, outcome):
    if row["status"] == "omitted":
        return "Omitted"
    if row["status"] != "ok":
        raise ValueError(f"Non-estimable RQ4 record {row}")
    return est(row["estimate"], row["ci_low"], row["ci_high"],
               digits=3 if outcome == LOG else 2, scale=1 if outcome == LOG else 100)


def panel(title, headers, rows):
    return dict(title=title, headers=headers, rows=rows)


def table(number, title, panels, notes, mapping, extra=()):
    return dict(number=number, title=title, panels=panels, notes=notes, mapping=mapping,
                sources=[COEFS, MODELS, DIAGS, *extra])


class Models:
    def __init__(self, results):
        self.results = results
        self.b = keyed(read(results, COEFS) + read(results, NEW_COEFS), "spec", "outcome", "term")
        self.meta = keyed(read(results, MODELS) + read(results, NEW_MODELS), "spec", "outcome")
        self.diag = keyed(read(results, DIAGS), "spec", "outcome")
        if self.meta.keys() != self.diag.keys():
            raise ValueError("Incomplete RQ4 diagnostic replay")
        for key, m in self.meta.items():
            d = self.diag[key]
            if m["status"] != "ok" or any(int(m[k]) != int(d[k]) for k in (
                    "n", "clusters_venue_year", "clusters_institution")):
                raise ValueError(f"RQ4 sample mismatch {key}")
            if abs(float(m["r2_within"]) - float(d["r2_within"])) > 1e-8:
                raise ValueError(f"RQ4 within R-squared mismatch {key}")

    def diagnostics(self, columns):
        rows = []
        for field in ("Outcome mean (% / log)", "Total R²", "Within R²", "Paper controls",
                      "Venue × year FE", "Primary topic FE", "Institution FE", "Observations",
                      "Venue × year clusters", "Institution clusters"):
            cells = []
            for key in columns:
                _, outcome = key
                m, d = self.meta[key], self.diag[key]
                mean = float(d["outcome_mean"])
                values = {
                    "Outcome mean (% / log)": f"{mean:.3f}" if outcome == LOG else f"{100 * mean:.2f}",
                    "Total R²": f"{float(d['r2_total']):.4f}",
                    "Within R²": f"{float(m['r2_within']):.4f}",
                    "Institution FE": {"last": "Last-author", "inst": "First-author"}[m["institution_fe"]],
                    "Observations": f"{int(m['n']):,}",
                    "Venue × year clusters": f"{int(m['clusters_venue_year']):,}",
                    "Institution clusters": f"{int(m['clusters_institution']):,}",
                }
                cells.append(values.get(field, "Yes"))
            rows.append([field, *cells])
        return rows

    def configs(self, title, columns, headers=None, gpu=False):
        headers = headers or [LABELS[o] for _, o in columns]
        rows = [[label, *[estimate(self.b[s, o, term], o) for s, o in columns]]
                for term, label in CONFIG.items() if term != "cfg1"]
        if gpu:
            rows.append([GPU_LABEL, *[estimate(self.b[s, o, "gpu_scale"], o)
                         if s.startswith("nlp_gpu_adjusted_") else "—" for s, o in columns]])
        return panel(title, ["Compute configuration", *headers], rows + self.diagnostics(columns))


def s11(m):
    columns = [("baseline_2024", o) for o in CORE]
    return table(11, "Compute provisioning configurations, research activities, and citation impact among publicly funded papers (2020–2024 window)",
                 [m.configs("Publicly funded papers published in 2020–2024", columns)],
                 [REFERENCE, CONTROLS, UNITS, "The four activity regressions apply the baseline specification to the "
                  "2020–2024 window using the frozen analysis data. The citation snapshot is December 7, 2026."],
                 "Use cfg2–cfg8 from baseline_2024. The main RQ4 CSV supplies the two citation outcomes. "
                 "The four activity regressions use the same sample restriction and explanatory variables. "
                 "The e(sample) summaries provide outcome means and e(r2) for S11–S16. Within R², cluster "
                 "counts and observations are cross-checked against the frozen model ledger.", [NEW_COEFS, NEW_MODELS])


def s12(m):
    cols = [(f"baseline_{y}", o) for y in WINDOWS for o in ALL[-2:]]
    panels = [m.configs("Panel A. Strict top-cited thresholds", cols,
                        [f"{LABELS[o]} (2020–{y})" for y in WINDOWS for o in ALL[-2:]])]
    for j, year in enumerate(WINDOWS):
        for k, outcome in enumerate((LOG, TOP)):
            cols = [(f"{level}_{year}", outcome) for level in LEVELS]
            estimates = [estimate(m.b[s, o, "cfg2"], o) for s, o in cols]
            rows = [[CONFIG["cfg2"], *estimates],
                    ["% of Step 1", *[f"{100 * z.value / estimates[0].value:.1f}" for z in estimates]]]
            rows.extend(m.diagnostics(cols))
            title = f"Panel B{1 + 2 * j + k}. {LABELS[outcome]}, 2020–{year}"
            panels.append(panel(title, ["Measure", *STEPS], rows))
    return table(12, "Strict top-cited thresholds and sequential topic-and-task controls for hosted model APIs among publicly funded papers",
                 panels, [REFERENCE, CONTROLS, UNITS,
                          "Steps 1–3 use a common estimation sample. Steps 4–5 use the common sample within foundation-model papers. "
                          "Each retention percentage divides the step coefficient by Step 1 for the same outcome and window."],
                 "Panel A uses baseline_2025 and baseline_2024 for top_cited_5 and top_cited_1. Panels B1–B4 use cfg2 for "
                 "log_citations and top_cited_10 in nested_baseline, nested_topic, nested_topic_tasks, frontier_baseline, "
                 "and frontier_tasks, within each publication window.")


def s13(m):
    panels = []
    for letter, key, label in [
        ("A", "no_industry_funder", "Publicly funded, excluding industry funding"),
        ("B", "academic_no_industry_funder", "Academic-only, publicly funded, excluding industry funding"),
    ]:
        for idx, year in enumerate(WINDOWS, start=1):
            outcomes = CORE if year == 2025 else (LOG, TOP)
            panels.append(m.configs(f"Panel {letter}{idx}. {label}, 2020–{year}",
                                    [(f"{key}_{year}", o) for o in outcomes]))
    return table(13, "Strict pure-public funding boundary robustness checks for RQ4 (2020–2025 and 2020–2024 windows)",
                 panels, [REFERENCE, CONTROLS, UNITS, "Industry funding is constant in both restricted samples. "
                          "Industry coauthorship enters Panel A and is constant in the academic-only sample in Panel B."],
                 "no_industry_funder and academic_no_industry_funder crossed with publication window. "
                 "The four activity outcomes were estimated only in the full window. Industry funding is omitted in both samples. "
                 "Industry coauthorship is also omitted in academic_no_industry_funder.")


def s14(m):
    panels = []
    for idx, year in enumerate(WINDOWS, start=1):
        outcomes = ALL if year == 2025 else CITATIONS
        panels.append(m.configs(f"Panel A{idx}. Last-author institution fixed effects and clustering, 2020–{year}",
                                [(f"last_author_{year}", o) for o in outcomes]))
    for idx, year in enumerate(WINDOWS, start=1):
        outcomes = ALL if year == 2025 else CITATIONS
        for suffix, key, label in [("a", "ipw_unweighted", "Unweighted"), ("b", "ipw_weighted", "IPW-weighted")]:
            panels.append(m.configs(f"Panel B{idx}{suffix}. {label} on common support, 2020–{year}",
                                    [(f"{key}_{year}", o) for o in outcomes]))
    cap, = read(m.results, WEIGHTS)
    return table(14, "Last-author institution fixed effects and inverse probability weighting robustness checks for RQ4",
                 panels, [REFERENCE, CONTROLS, UNITS, "Panels B1a–B2b show matched unweighted and weighted estimates "
                          "on identical papers for each outcome. Weighted outcome means use the regression weights. "
                          f"The 99th-percentile cap is {float(cap['p99_raw_weight']):.3f}. Table S6, Panel G describes the disclosure model."],
                 "last_author, ipw_unweighted and ipw_weighted models for 2025 and 2024. The Stata workflow checks "
                 "row-level equality of both IPW estimation samples. Means for weighted fits use IPW on e(sample).", [WEIGHTS])


def s15(m):
    panels = []
    for letter, year in zip("AB", WINDOWS):
        outcomes = ALL if year == 2025 else CITATIONS
        for start in range(0, len(outcomes), 2):
            pair = outcomes[start:start + 2]
            columns = [(f"nlp_gpu_{adj}_{year}", o) for o in pair for adj in ("unadjusted", "adjusted")]
            headers = [f"{LABELS[o]} — {label}" for o in pair for label in ("without throughput", "with throughput")]
            panels.append(m.configs(f"Panel {letter}{1 + start // 2}. GPU hardware subsample, 2020–{year}",
                                    columns, headers, gpu=True))
    return table(15, "Controlling for physical GPU throughput in the ACL, EMNLP, and NAACL hardware subsample (RQ4)",
                 panels, [REFERENCE, CONTROLS, UNITS, "Paired fits for each outcome use the same papers. The hardware control "
                          "is the natural logarithm of one plus GPU count times peak non-Tensor FP16 throughput per GPU, "
                          "measured in TFLOP/s [[hardware-citation]]. Omitted indicates a configuration coefficient "
                          "that the hardware sample does not identify. The dash identifies specifications without the throughput control."],
                 "nlp_gpu_unadjusted and nlp_gpu_adjusted models for 2025 and 2024, paired by outcome. The Stata workflow "
                 "asserts equal e(sample) within each pair. The top-cited thresholds have fewer valid observations "
                 "than log citations. Coefficient status governs every omitted entry.")


def s16(m):
    support = keyed(read(m.results, SUPPORT), "last_year", "config", "outcome")
    contrast = keyed(read(m.results, CONTRASTS), "last_year", "config", "outcome")
    panels, diagnostics, omitted = [], [], []
    headers = ["Compute configuration", "Outcome (unit)", "Monetary only (n)", "Monetary + in-kind (n)",
               "Effective N", "Difference", "95% CI", "95% CI excludes zero"]
    for letter, year in zip("AB", WINDOWS):
        outcomes = ALL if year == 2025 else CITATIONS
        columns = [(f"co_provisioning_{year}", o) for o in outcomes]
        rows = []
        for term, label in CONFIG.items():
            for outcome in outcomes:
                key = (str(year), term.removeprefix("cfg"), outcome)
                s = support[key]
                n0, n1 = int(s["monetary_n"]), int(s["co_n"])
                keep = min(n0, n1) >= 50
                if s["fit_status"] != "ok" or keep != (s["threshold_met"] == "1") or keep != (key in contrast):
                    raise ValueError(f"RQ4 contrast eligibility mismatch {key}")
                if not keep:
                    omitted.append(f"2020–{year}, {label}, {LABELS[outcome]} ({n0:,} and {n1:,})")
                    continue
                c = contrast[key]
                model = m.meta[f"co_provisioning_{year}", outcome]
                if not (int(c["n"]) == int(model["n"]) and c["monetary_n"] == s["monetary_n"] and
                        c["co_n"] == s["co_n"] and c["clusters_vy"] == model["clusters_venue_year"] and
                        c["clusters_institution"] == model["clusters_institution"]):
                    raise ValueError(f"Inconsistent contrast or model counts for {key}")
                value = estimate(c, outcome)
                rows.append([label, f"{LABELS[outcome]} ({'log' if outcome == LOG else 'pp'})",
                             f"{n0:,}", f"{n1:,}", f"{int(c['n']):,}", value, "@ci",
                             "Yes" if value.significant else "No"])
        panels.append(panel(f"Panel {letter}. Within-configuration contrasts, 2020–{year}", headers, rows))
        diag_letter = "C" if year == 2025 else "D"
        diagnostics.append(panel(f"Panel {diag_letter}. Diagnostics for the pooled interaction models, 2020–{year}",
                                 ["Measure", *[LABELS[o] for o in outcomes]], m.diagnostics(columns)))
    if (len(support), len(contrast), len(omitted)) != (96, 92, 4):
        raise ValueError("Unexpected contrast ledger coverage")
    return table(16, "Within-configuration comparison of combined monetary and in-kind support versus monetary-only funding among publicly funded papers",
                 panels + diagnostics, [CONTROLS, UNITS, "Differences compare combined monetary and in-kind support against "
                 "monetary-only funding within a configuration. Group counts use the effective model sample. Effective N counts "
                 "all papers in the pooled interaction regression for that outcome. "
                 f"Of {len(support)} candidate comparisons, {len(contrast)} have at least 50 papers in each group. "
                 "Excluded comparisons, with monetary-only and combined counts respectively, are " + ". ".join(omitted) + "."],
                 "The support and contrast ledgers join on last_year, config and outcome. The four threshold exclusions "
                 "are identified directly from monetary_n and co_n and checked against threshold_met. Metadata come from "
                 "co_provisioning_{2025,2024}. Effective N is the pooled regression N and differs from the configuration cell size.",
                 [SUPPORT, CONTRASTS])


def build(results):
    models = Models(results)
    return [fn(models) for fn in (s11, s12, s13, s14, s15, s16)]
