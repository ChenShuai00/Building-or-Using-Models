"""Check model samples and identities, then write the two primary extracts."""

import csv
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data/results"
OUTPUT = ROOT / "generated/checks"
ACTIVITIES = {"topic_llm_gen", "task_train_ft", "task_prompt_agent", "task_eval_bench"}
CITATIONS = {"log_citations", "top_cited_10", "top_cited_5", "top_cited_1"}
CHANNELS = {"l1_physical", "l2_cloud", "l3_shared_hpc", "l4_hosted_api"}
MODES = CHANNELS | {f"cfg{i}" for i in range(1, 9)}
TARGETS = {"public_gov", "industry", "university_internal", "nonprofit_foundation"}
REMOVED_RQ1_SPECS = {"s2_portfolio_conditional", "s2_portfolio_post_conditional"}


def read(name):
    with (RESULTS / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def num(row, column):
    val = row.get(column, "")
    return float(val) if val and val != "." else None


def pick(rows, **fields):
    selected = [row for row in rows if all(row[k] == v for k, v in fields.items())]
    assert len(selected) == 1, (fields, len(selected))
    return selected[0]


def write_rows(name, rows):
    with (OUTPUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def require_models(rows, spec, outcomes):
    selected = [row for row in rows if row["spec"] == spec and row["status"] == "ok"]
    assert {row["outcome"] for row in selected} == outcomes, spec


def validate_models(models):
    for rows in models.values():
        for row in rows:
            if row["status"] != "ok":
                continue
            n = num(row, "n")
            full = num(row, "n_complete")
            drops = num(row, "singleton_drops")
            assert 0 < n <= num(row, "n_eligible"), row
            assert full is None or drops is None or full == n + drops, row
            assert num(row, "df") > 0, row
    require_models(models[1], "stage1_flags_main", {"any_disclosed", "undisclosed_empirical"})
    require_models(models[1], "stage1_portfolio_main", {"any_disclosed", "undisclosed_empirical"})
    for spec in ["s2_main_total", "s2_main_conditional", "s2_main_post_total", "s2_main_post_conditional"]:
        require_models(models[1], spec, MODES)
    for spec in ["s2_portfolio_total", "s2_portfolio_post_total", "s2_funded_delivery"]:
        require_models(models[1], spec, MODES)
    assert not REMOVED_RQ1_SPECS.intersection(row["spec"] for row in models[1])
    for spec in ["main_channels", "main_configs", "acknowledged_configs"]:
        require_models(models[2], spec, ACTIVITIES)
    require_models(models[2], "frontier_configs", ACTIVITIES - {"topic_llm_gen"})
    for spec, outcomes in [
        ("baseline_2025", ACTIVITIES | CITATIONS),
        ("baseline_2024", CITATIONS),
        ("academic_no_industry_funder_2025", ACTIVITIES | CITATIONS),
        ("academic_no_industry_funder_2024", CITATIONS),
    ]:
        require_models(models[4], spec, outcomes)
    ipw_pairs = {}
    for i in (2, 4):
        pairs = [row for row in models[i] if row["spec"].startswith("ipw_unweighted_")]
        assert len(pairs) == {2: 8, 4: 12}[i]
        for row in pairs:
            weighted = pick(models[i], spec=row["spec"].replace("unweighted", "weighted"),
                            outcome=row["outcome"])
            assert row["status"] == weighted["status"] == "ok", row
            assert row["n"] == weighted["n"], row
        ipw_pairs[f"RQ{i}"] = len(pairs)
    return ipw_pairs


def run(results, output):
    global RESULTS, OUTPUT
    RESULTS, OUTPUT = results, output
    OUTPUT.mkdir(parents=True, exist_ok=True)
    models = {i: read(f"rq{i}_models") for i in (1, 2, 4)}
    coeffs = {i: read(f"rq{i}_coefficients") for i in (1, 2, 4)}
    ipw_pairs = validate_models(models)
    assert not REMOVED_RQ1_SPECS.intersection(row["spec"] for row in coeffs[1])
    window = {row["channel"]: row for row in read("rq1_body_coverage") if row["modality"] == "0"}
    overlap = {(r["no_funder"], r["no_modality"]): int(r["n"]) for r in read("rq1_portfolio_overlap")}
    assert set(window) == CHANNELS and len(overlap) == 4
    for channel, row in window.items():
        full = pick(models[1], spec="s2_full_body_total", outcome=channel)
        assert row["n"] == full["n"] and num(row, "n") == sum(overlap.values())
        assert num(row, "excluded_window_only") == num(row, "full_positive") - num(row, "body_positive")
    gels, samples = read("rq3_gelbach"), read("rq3_samples")
    core_gels = [row for row in gels if row["spec"] == "disclosed" and row["block"] == "mode"]
    assert {(row["outcome"], row["target"]) for row in core_gels} == {
        (outcome, target) for outcome in ACTIVITIES | CITATIONS for target in TARGETS
    }
    valid_gel = [row for row in samples if num(row, "max_identity_error") is not None]
    gel_max = max(num(row, "max_identity_error") for row in valid_gel)
    assert gel_max < 1e-9
    assert Counter(row["status"] for row in samples) == {"ok": 59, "block_no_variation": 1}
    for i, size in ((1, 340), (2, 92), (4, 148)):
        assert len(models[i]) == size and all(r["status"] == "ok" for r in models[i])
    for row in gels:
        if num(row, "share_pct") is not None:
            assert num(row, "base_ci_low") * num(row, "base_ci_high") > 0, row
    annual = read("rq1_annual_slopes")
    assert len(annual) == 360
    assert len({(row["outcome"], row["predictor"], row["year"]) for row in annual}) == 360
    support = read("rq4_co_provisioning_support")
    contrasts = read("rq4_co_provisioning_contrasts")
    for row in contrasts:
        assert num(row, "monetary_n") >= 50 and num(row, "co_n") >= 50, row
    expected_support = {(row["outcome"], row["last_year"], row["config"]) for row in support
                        if row["threshold_met"] == "1" and row["fit_status"] == "ok"}
    assert expected_support == {(row["outcome"], row["last_year"], row["config"]) for row in contrasts}

    specs = {
        1: {"stage1_flags_main", "stage1_portfolio_main", "s2_main_total", "s2_main_conditional",
            "s2_main_post_total", "s2_main_post_conditional"},
        2: {"main_configs", "main_channels", "acknowledged_configs", "frontier_configs"},
        4: {"baseline_2025", "baseline_2024", "academic_no_industry_funder_2025",
            "academic_no_industry_funder_2024"},
    }
    primary = []
    for i, wanted in specs.items():
        stats = {(row["spec"], row["outcome"], row["institution_fe"]): row for row in models[i]}
        for row in coeffs[i]:
            if row["spec"] not in wanted:
                continue
            stat = stats[row["spec"], row["outcome"], row["institution_fe"]]
            primary.append({**row, **{key: stat[key] for key in
                           ["n", "clusters_venue_year", "clusters_institution", "df"]}})
    write_rows("primary_regressions.csv", primary)
    write_rows("primary_gelbach.csv", core_gels)
    status = {f"RQ{i}": Counter(row["status"] for row in models[i]) for i in models}
    coef_status = {f"RQ{i}": Counter(row["status"] for row in coeffs[i]) for i in coeffs}
    gel_status = Counter(row["status"] for row in samples)
    gel_contrib_status = Counter(row["status"] for row in gels)
    (OUTPUT / "validation.json").write_text(json.dumps({
        "regression_model_status": status, "regression_coefficient_status": coef_status,
        "gelbach_sample_status": gel_status, "gelbach_contribution_status": gel_contrib_status,
        "gelbach_max_identity_error": gel_max,
        "ipw_matched_model_pairs": ipw_pairs,
        "portfolio_none_disagreement": overlap["0", "1"] + overlap["1", "0"],
        "body_window_full_positive": {channel: int(r["full_positive"]) for channel, r in window.items()},
        "body_window_body_positive": {channel: int(r["body_positive"]) for channel, r in window.items()},
        "annual_status": Counter(row["status"] for row in annual),
        "co_provisioning_support_rows": len(support),
        "co_provisioning_contrast_rows": len(contrasts),
    }, indent=2) + "\n", encoding="utf-8")


    print("Validated 580 regression fits, 60 decomposition samples and 20 matched IPW pairs.")


if __name__ == "__main__":
    run(RESULTS, OUTPUT)
