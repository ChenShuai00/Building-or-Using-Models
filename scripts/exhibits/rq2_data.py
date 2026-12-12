"""Frozen estimates and effective-sample diagnostics shared by Table 7 and Figure 4."""

import pandas as pd

from exhibit_io import RESULTS, read_papers

SPECS = {"main_configs": "Full academic sample", "frontier_configs": "Within foundation model topic"}
OUTCOMES = {
    "topic_llm_gen": "Foundation model topic",
    "task_train_ft": "Training & fine-tuning",
    "task_prompt_agent": "Prompting & agentic inference",
    "task_eval_bench": "Benchmarking & evaluation",
}
# Code 1 is the reference. Code 8 remains in the regression and is shown in Table S6.
CONFIGS = {
    "cfg2": "Hosted model APIs only",
    "cfg3": "Local physical hardware + hosted APIs",
    "cfg4": "Commercial cloud (no API)",
    "cfg5": "Commercial cloud + hosted APIs",
    "cfg6": "Shared HPC (no API)",
    "cfg7": "Shared HPC + hosted APIs",
}
HYBRIDS = ("cfg3", "cfg5", "cfg7")
FE = ["vy", "topic", "inst"]
CONTROLS = ["team_size", "organization_count", "industry_coauthorship"]


def require(condition, detail):
    if not condition:
        raise ValueError(f"RQ2 verification failed: {detail}")


def read_results(name):
    path = RESULTS / f"rq2_{name}.csv"
    data = pd.read_csv(path)
    return data.loc[data.spec.isin(SPECS) & data.rq.eq("RQ2") & data.institution_fe.eq("inst")].copy()


def verify_anchors(cells):
    a, b = SPECS
    topic, train, prompt, bench = OUTCOMES

    def check(spec, term, outcome, low, high=None):
        high = low if high is None else high
        value = cells.at[(spec, term, outcome), "estimate_pp"]
        require(low - .015 <= value <= high + .015,
                f"{spec}/{term}/{outcome} = {value} pp, expected [{low}, {high}] +/- 0.015 pp")

    for outcome, target in zip(OUTCOMES, (30.27, -30.89, 38.64, 27.59)):
        check(a, "cfg2", outcome, target)
    check(a, "cfg6", train, 1.77)
    check(a, "cfg6", bench, 2.97)
    require(cells.at[(a, "cfg6", prompt), "estimate_pp"] < 0, "shared HPC prompting sign")
    for term in HYBRIDS:
        for outcome, bounds in zip(OUTCOMES, [(27.96, 30.32), (-10, -7.43), (25.64, 27.32), (16.67, 23.62)]):
            check(a, term, outcome, *bounds)
    for outcome, target in zip((train, prompt, bench), (-31.23, 38.35, 27.66)):
        check(b, "cfg2", outcome, target)
    check(b, "cfg3", train, -5.83)
    for spec in SPECS:
        base = cells.at[(spec, "cfg2", train), "estimate_pp"]
        for term in HYBRIDS:
            coef = cells.at[(spec, term, train), "estimate_pp"]
            narrowing = 100 * (1 - abs(coef / base))
            print(f"{SPECS[spec]}, {CONFIGS[term]}: training gap narrowing = {narrowing:.10f}%")
            if spec == a:
                require(narrowing > 66.7, f"{spec}/{term}: narrowing {narrowing}%")


def load_results():
    models = read_results("models").set_index(["spec", "outcome"])
    require(models.index.is_unique, "duplicate model")
    raw = read_results("coefficients")
    terms = [*CONFIGS, "cfg8", *CONTROLS]
    require(raw.status.eq("ok").all() and models.status.eq("ok").all(), "model or coefficient status")
    require(not raw.duplicated(["spec", "term", "outcome"]).any(), "duplicate coefficient")
    for spec, outcome in models.index:
        fitted = raw.loc[raw.spec.eq(spec) & raw.outcome.eq(outcome), "term"]
        require(set(fitted) == set(terms), f"{spec}/{outcome}: configuration or controls missing")
    data = raw.loc[raw.term.isin(CONFIGS)].copy()
    for src, dst in [("estimate", "estimate_pp"), ("ci_low", "ci_low_pp"), ("ci_high", "ci_high_pp")]:
        data[dst] = 100 * data[src]
    require(data.estimate_pp.between(data.ci_low_pp, data.ci_high_pp).all() and data.p.between(0, 1).all(),
            "interval or p-value out of bounds")
    cells = data.set_index(["spec", "term", "outcome"])
    verify_anchors(cells)

    # Reconstruct each outcome's e(sample) separately using the Stata estimation inputs.
    papers = read_papers(["paper_id", "acad", "disc", *OUTCOMES, *terms, *FE])
    require(papers.paper_id.is_unique, "duplicate paper ID")
    full = papers.loc[papers.acad.eq(1) & papers.disc.eq(1)]
    for spec, expected_n in zip(SPECS, (60049, 25952)):
        eligible = full if spec == "main_configs" else full.loc[full.topic_llm_gen.eq(1)]
        outcomes = list(OUTCOMES) if spec == "main_configs" else list(OUTCOMES)[1:]
        require(set(models.loc[spec].index) == set(outcomes), f"{spec}: unexpected model outcomes")
        for outcome in outcomes:
            model = models.loc[(spec, outcome)]
            sample = eligible.dropna(subset=[outcome, *terms, *FE])
            complete = len(sample)
            while True:
                previous = len(sample)
                for fe in FE:
                    sample = sample.loc[sample[fe].duplicated(keep=False)]
                if len(sample) == previous:
                    break
            n = len(sample)
            counts = [len(eligible), complete, complete - n, n, sample.vy.nunique(), sample.inst.nunique()]
            fields = ["n_eligible", "n_complete", "singleton_drops", "n", "clusters_venue_year", "clusters_institution"]
            require(counts == list(model[fields]) and n == expected_n,
                    f"{spec}/{outcome}: reconstructed {counts}, frozen {list(model[fields])}, expected N {expected_n}")
            if spec == "main_configs":
                require(counts[-2:] == [74, 1513], f"{spec}/{outcome}: clusters {counts[-2:]}")
            require(sample[outcome].isin([0, 1]).all(), f"nonbinary {outcome}")
            positives = int(sample[outcome].sum())
            models.loc[(spec, outcome), "mean_pct"] = 100 * positives / n
            print(f"{SPECS[spec]}, {OUTCOMES[outcome]}: candidate={len(eligible):,}, N={n:,}, "
                  f"clusters={counts[-2]:,}/{counts[-1]:,}, mean=100*{positives}/{n}="
                  f"{100 * positives / n:.10f}%, within R2={model.r2_within}")
    print("All manuscript anchors and effective-sample diagnostics passed.")
    return models, cells
