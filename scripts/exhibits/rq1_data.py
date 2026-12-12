"""Verified inputs shared by the RQ1 table and figure. CSV coefficients are probabilities."""

import hashlib
from decimal import Decimal

import pandas as pd

from exhibit_io import RESULTS, read_papers

OUTCOMES = {"l1_physical": "Local physical hardware", "l2_cloud": "Commercial cloud",
            "l3_shared_hpc": "Shared HPC", "l4_hosted_api": "Hosted model APIs"}
TERMS = {"public_gov": "Public funding", "industry": "Industry funding",
         "university_internal": "University internal funding",
         "nonprofit_foundation": "Nonprofit and other funding",
         "industry_coauthorship": "Industry coauthorship"}
TABLE_SPECS = ("s2_main_total", "s2_main_conditional")
CELL_SPECS = ("s2_2x2_matched_total", "s2_2x2_conditional")
CELLS = ("cell_industry_fund", "cell_industry_both", "cell_industry_coauth")
ANNUAL_TERMS = ("industry_coauthorship", "industry", "public_gov")
PP = ("estimate_pp", "ci_low_pp", "ci_high_pp")


def require(condition, detail):
    if not condition:
        raise ValueError(f"RQ1 verification failed: {detail}")


def read_results(name):
    path = RESULTS / f"rq1_{name}.csv"
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def in_pp(row, columns):
    values = [Decimal(row[k]) * 100 for k in columns]
    require(all(v.is_finite() for v in values) and values[1] <= values[0] <= values[2],
            f"invalid estimate or interval for {row.name}")
    return dict(zip(PP, values))


def anchor(row, expected):
    for key, target in zip(PP, expected):
        require(abs(row[key] - Decimal(str(target))) <= Decimal("0.01"),
                f"{row.get('spec')} / {row['outcome']} / {row['term']} / {row.get('year', '')} "
                f"{key}: manuscript {target}, frozen output {row[key]} pp")
    return row


def load_results():
    models = read_results("models").set_index(["spec", "outcome"])
    coefficients = read_results("coefficients")
    coefficients = coefficients.loc[coefficients.institution_fe.eq("inst")].set_index(
        ["spec", "outcome", "term"])
    require(models.index.is_unique and coefficients.index.is_unique, "duplicate model or coefficient")

    def coefficient(spec, outcome, term, n=47828):
        m = models.loc[(spec, outcome)]
        r = coefficients.loc[(spec, outcome, term)]
        require(m.status == r.status == "ok" and m.institution_fe == "inst" and int(m.n) == n,
                f"{spec}/{outcome}/{term}: status or N differs (N = {m.n})")
        if n == 47828:
            require((m.clusters_venue_year, m.clusters_institution) == ("73", "1292"),
                    f"{spec}/{outcome}: cluster counts")
        return dict(spec=spec, outcome=outcome, term=term, n=n,
                    clusters_venue_year=int(m.clusters_venue_year),
                    clusters_institution=int(m.clusters_institution),
                    **in_pp(r, ["estimate", "ci_low", "ci_high"]))

    table = []
    for spec, expected in zip(TABLE_SPECS, [(3.48, 1.98, 4.99), (.68, -.91, 2.26)]):
        for outcome in OUTCOMES:
            for term in TERMS:
                row = coefficient(spec, outcome, term)
                p = Decimal(coefficients.at[(spec, outcome, term), "p"])
                require(p.is_finite() and 0 <= p <= 1, f"{spec}/{outcome}/{term}: invalid p-value {p}")
                row["p_value"] = p
                if outcome == "l3_shared_hpc" and term == "public_gov":
                    anchor(row, expected)
                table.append(row)

    a = []
    for term, hpc, cloud in [("modality_both", (50.97, 45.57, 56.38), 16.99),
                             ("modality_inkind", (44.07, 38.31, 49.83), 22.34)]:
        for outcome, expected in [("l3_shared_hpc", hpc), ("l2_cloud", (cloud,))]:
            a.append(anchor(coefficient("s2_funded_delivery", outcome, term, 44570), expected))
    money = coefficient("s2_full_body_monetary_total", "l3_shared_hpc", "public_gov", 40368)
    a.append(anchor(money, (-.42,)))
    require(money["ci_low_pp"] <= 0 <= money["ci_high_pp"], "monetary-only CI must include zero")

    b = []
    for spec, estimates in zip(CELL_SPECS, [(9.54, 8.41, 1.07), (7.08, 6.99, 1.19)]):
        for term, estimate in zip(CELLS, estimates):
            b.append(anchor(coefficient(spec, "l2_cloud", term), (estimate,)))

    annual = read_results("annual_slopes").set_index(["outcome", "predictor", "year"])
    require(annual.index.is_unique, "duplicate annual slope")
    c = []
    for outcome in ("l4_hosted_api", "l2_cloud"):
        for term in ANNUAL_TERMS:
            for year in range(2020, 2026):
                r = annual.loc[(outcome, term, str(year))]
                require((r.status, r.n, r.clusters_vy, r.clusters_inst) == ("ok", "47828", "73", "1292"),
                        f"annual sample/status for {outcome}/{term}/{year}")
                row = dict(spec="s2_annual_total", outcome=outcome, term=term, year=year, n=int(r.n),
                           n_year=int(r.n_year), clusters_venue_year=int(r.clusters_vy),
                           clusters_institution=int(r.clusters_inst), **in_pp(r, ["estimate", "ci_lo", "ci_hi"]))
                checks = {2022: -5.07, 2024: 3.19, 2025: .29}
                if outcome == "l4_hosted_api" and term == "industry_coauthorship" and year in checks:
                    anchor(row, (checks[year],))
                c.append(row)
    return models, pd.DataFrame(table), [pd.DataFrame(rows) for rows in (a, b, c)]


def estimation_sample(models):
    """Apply 10_rq1.do eligibility, complete-case and recursive reghdfe singleton rules."""
    fe = ["vy", "topic", "inst"]
    regressors = [*TERMS, "team_size", "organization_count"]
    cols = ["paper_id", "year", "acad", "ack", "disc", "config", "funding_modality", "fund_ref",
            *fe, *regressors, *OUTCOMES]
    papers = read_papers(cols)
    require(papers.paper_id.is_unique, "duplicate paper ID")
    eligible = papers.query("acad == 1 and ack == 1 and disc == 1 and fund_ref == 1").dropna(
        subset=["config", "funding_modality"])
    sample = eligible.dropna(subset=[*regressors, *fe, *OUTCOMES])
    n_complete = len(sample)
    while True:
        previous = len(sample)
        for col in fe:
            sample = sample.loc[sample[col].duplicated(keep=False)]
        if len(sample) == previous:
            break
    counts = [len(eligible), n_complete, n_complete - len(sample), len(sample),
              sample.vy.nunique(), sample.inst.nunique()]
    for spec in TABLE_SPECS:
        for outcome in OUTCOMES:
            diagnostic = models.loc[(spec, outcome)]
            fields = ["n_eligible", "n_complete", "singleton_drops", "n",
                      "clusters_venue_year", "clusters_institution"]
            require(counts == list(map(int, diagnostic[fields])), f"{spec}/{outcome}: sample {counts}")
    # Reference digest of zero-based rows of papers.csv in the original Stata e(sample).
    digest = hashlib.sha256("\n".join(map(str, sample.index)).encode()).hexdigest()
    require(digest == "98f5384e9f828d98301f0536996e52700617c9507704a9c0939bce07c0fc2e3a",
            "estimation rows differ from Stata e(sample)")
    require(sample[list(OUTCOMES)].isin([0, 1]).all().all(), "non-binary outcome in estimation sample")
    return sample
