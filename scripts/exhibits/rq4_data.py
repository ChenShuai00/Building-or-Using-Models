"""Read the frozen Stata outputs and validate the inputs for Table 9 and Figure 5."""


import numpy as np
import pandas as pd

from exhibit_io import RESULTS, read_papers

CONFIGS = {
    "cfg2": "Hosted model APIs only",
    "cfg3": "Local hardware + hosted APIs",
    "cfg4": "Commercial cloud (no API)",
    "cfg5": "Commercial cloud + hosted APIs",
    "cfg6": "Shared HPC (no API)",
    "cfg7": "Shared HPC + hosted APIs",
}
TOPIC, TRAIN, PROMPT, BENCH, LOG, TOP = OUTCOMES = (
    "topic_llm_gen", "task_train_ft", "task_prompt_agent", "task_eval_bench",
    "log_citations", "top_cited_10",
)
BASE = "baseline_2025"
LEVELS = ("nested_baseline", "nested_topic", "nested_topic_tasks", "frontier_baseline", "frontier_tasks")
YEARS = (2025, 2024)


def specs(year):
    return [f"{level}_{year}" for level in LEVELS]


def check(actual, target, tolerance, label):
    if not np.isfinite(actual) or abs(actual - target) > tolerance:
        raise ValueError(f"{label}: frozen {actual}, manuscript {target}, "
                         f"difference {actual-target:+.10g}, tolerance {tolerance}")


def load_results():
    paths = [RESULTS / f"rq4_{name}.csv" for name in ("coefficients", "models")]
    for path in paths:
        print(f"RQ4 main and sequential models, both periods: {path.name}", flush=True)
    raw, metadata = (pd.read_csv(path).query("rq == 'RQ4' and institution_fe == 'inst'")
                     for path in paths)
    cells = raw.set_index(["spec", "term", "outcome"])
    models = metadata.set_index(["spec", "outcome"])
    if not cells.index.is_unique or not models.index.is_unique:
        raise ValueError("Duplicate RQ4 model or coefficient keys.")
    keys = [(BASE, term, outcome) for term in CONFIGS for outcome in OUTCOMES]
    keys += [(spec, "cfg2", outcome) for year in YEARS for spec in specs(year)
             for outcome in (LOG, TOP)]
    cells = cells.loc[keys].copy()
    diagnostics = models.loc[list(dict.fromkeys((s, o) for s, _, o in keys))].copy()
    valid = (cells.status.eq("ok") & cells.estimate.between(cells.ci_low, cells.ci_high)
             & cells.p.between(0, 1))
    if not valid.all() or not diagnostics.status.eq("ok").all():
        raise ValueError("Invalid frozen coefficient, interval, p-value, or model status")
    values = ["estimate", "ci_low", "ci_high"]
    binary = cells.index.get_level_values("outcome") != LOG
    cells.loc[binary, values] *= 100

    anchors = {
        "cfg2": {TRAIN: -30.93, LOG: .454, TOP: 13.03},
        "cfg3": {TRAIN: -7.61, LOG: .384, TOP: 11.83},
        "cfg4": {LOG: .076, TOP: 2.19},
        "cfg5": {TRAIN: -9.56, LOG: .573, TOP: 16.94},
        "cfg6": {TRAIN: 2.72, BENCH: 2.36, LOG: .013, TOP: -.38},
        "cfg7": {TOPIC: 33.18, TRAIN: -10.37, LOG: .446, TOP: 15.01},
    }
    for term, outcomes in anchors.items():
        for outcome, target in outcomes.items():
            key = (BASE, term, outcome)
            check(cells.at[key, "estimate"], target, .002 if outcome == LOG else .01, key)
        if term in ("cfg4", "cfg6"):
            for outcome in (LOG, TOP):
                row = cells.loc[(BASE, term, outcome)]
                if row.p < .10 or not row.ci_low <= 0 <= row.ci_high:
                    raise ValueError(f"{term}/{outcome}: expected n.s., got p={row.p}, "
                                     f"CI [{row.ci_low}, {row.ci_high}]")
    for outcome in OUTCOMES:
        check(diagnostics.at[(BASE, outcome), "n"], 40393 if outcome == TOP else 40447,
              0, f"Panel A/{outcome}/N")
    for year, log_targets, top_targets in [
        (2025, [.454, .265, .215, .214], [13.03, 5.57]),
        (2024, [.587, .364, .308, .370], [16.37, 9.65]),
    ]:
        sequence = specs(year)
        for outcome, indices, targets in [(LOG, [0, 1, 2, 4], log_targets),
                                           (TOP, [0, 4], top_targets)]:
            for i, target in zip(indices, targets):
                key = (sequence[i], "cfg2", outcome)
                check(cells.at[key, "estimate"], target, .002 if outcome == LOG else .01, key)
    for spec in specs(2025)[3:]:
        check(diagnostics.at[(spec, LOG), "n"], 16557, 0, f"{spec}/log citations/N")
    print("All manuscript coefficient, significance and sample-size anchors passed.")
    return cells, diagnostics


def outcome_means(models):
    """Reconstruct each baseline e(sample) using the selection in 40_rq4.do."""
    fe = ["vy", "topic", "inst"]
    rhs = [*CONFIGS, "cfg8", "industry", "university_internal", "nonprofit_foundation",
           "funder_count", "team_size", "organization_count", "industry_coauthorship"]
    papers = read_papers(["year", "public_gov", "ack", "acad", "disc", "config",
                          *OUTCOMES, *fe, *rhs])
    eligible = papers.query("2020 <= year <= 2025 and ack == acad == disc == public_gov == 1")
    for i, term in enumerate([*CONFIGS, "cfg8"], 2):
        if not eligible[term].eq(eligible.config.eq(i)).all():
            raise ValueError(f"Configuration indicator mismatch: {term}")
    if not eligible.config.between(1, 8).all() or not eligible.config.eq(1).any():
        raise ValueError("Missing or invalid local-hardware reference configuration")
    means = {}
    for outcome in OUTCOMES:
        sample = eligible.dropna(subset=[outcome, *rhs, *fe])
        complete = len(sample)
        while True:
            previous = len(sample)
            for group in fe:
                sample = sample.loc[sample[group].duplicated(keep=False)]
            if len(sample) == previous:
                break
        observed = [len(eligible), complete, complete-len(sample), len(sample),
                    sample.vy.nunique(), sample.inst.nunique()]
        fields = ["n_eligible", "n_complete", "singleton_drops", "n",
                  "clusters_venue_year", "clusters_institution"]
        for field, value in zip(fields, observed):
            check(value, models.at[(BASE, outcome), field], 0, f"{outcome}/{field}")
        means[outcome] = sample[outcome].mean() * (1 if outcome == LOG else 100)
    print("All six effective samples, singleton counts and cluster counts matched.")
    return means

