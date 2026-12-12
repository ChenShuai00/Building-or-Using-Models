* Write model diagnostics with the same keys as the frozen CSVs.
args rq
postclose fitdiag
use "$PROJECT/work/`rq'_diagnostics.dta", clear
isid spec outcome fit
if "`rq'" == "rq1" {
    * The supplement reports outcome means and R-squared for these models.
    keep if inlist(spec,"stage1_flags_main","s2_2x2_matched_total","s2_2x2_conditional", ///
        "s2_funded_delivery","s2_main_post_total","s2_main_post_conditional","s2_annual_total") | ///
        inlist(spec,"s2_full_body_total","s2_body_total","s2_full_body_monetary_total", ///
        "s2_body_monetary_total","s2_portfolio_total","s2_acad_only_total", ///
        "s2_strict_uni_total","s2_last_author_total")
    drop if substr(outcome,1,3) == "cfg" & !inlist(spec,"s2_main_post_total","s2_main_post_conditional")
    * Match the storage types of the archived ancillary summaries.
    recast float mean r2, force
    drop fit g_vy g_inst
    rename mean outcome_mean
    rename r2 total_r2
    order spec outcome n r2_within outcome_mean total_r2
    sort spec outcome
}
if "`rq'" == "rq4" {
    recast float mean r2, force
    drop fit
    rename mean outcome_mean
    rename r2 r2_total
    rename g_vy clusters_venue_year
    rename g_inst clusters_institution
    order spec outcome n clusters_venue_year clusters_institution r2_within r2_total outcome_mean
    format %24.17g r2_within r2_total outcome_mean
    export delimited using "$RESULTS/appendix/rq4_diagnostics.csv", replace datafmt
    * Keep the four extra activity fits distinct from the main RQ4 files.
    foreach kind in models coefficients {
        use "$PROJECT/work/rq4_`kind'.dta", clear
        local extra spec == "baseline_2024" & ///
            inlist(outcome,"topic_llm_gen","task_train_ft","task_prompt_agent","task_eval_bench")
        export delimited if `extra' using "$RESULTS/appendix/rq4_2024_activity_`kind'.csv", replace
        drop if `extra'
        save "$PROJECT/work/rq4_`kind'.dta", replace
    }
}
else {
    export delimited using "$RESULTS/appendix/`rq'_diagnostics.csv", replace
}
