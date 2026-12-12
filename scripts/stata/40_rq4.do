* RQ4. Research and citation outcomes within public-funded provisioning portfolios.
use "$ANALYSIS", clear

local activities topic_llm_gen task_train_ft task_prompt_agent task_eval_bench
local tasks task_train_ft task_prompt_agent task_eval_bench
local citations log_citations top_cited_10 top_cited_5 top_cited_1
local configs cfg2 cfg3 cfg4 cfg5 cfg6 cfg7 cfg8
local cofund industry university_internal nonprofit_foundation funder_count
local base "acad == 1 & ack == 1 & public_gov == 1 & disc == 1"
local rhs `configs' `cofund' $Z

capture confirm numeric variable gpu_scale
local gpu_available = (_rc == 0)
if !`gpu_available' {
    model_note, rq(RQ4) spec(nlp_gpu) status(input_unavailable) ///
        detail("No verified paper-level GPU scale in the analysis data")
}

tempvar support
foreach cutoff in 2025 2024 {
    local outcomes `citations'
    if `cutoff' == 2025 {
        local outcomes `activities' `citations'
    }
    local window "inrange(year, 2020, `cutoff')"
    foreach outcome of local outcomes {
        run_hdfe `outcome' `rhs' if `base' & `window', ///
            rq(RQ4) spec(baseline_`cutoff') fe(inst) terms(`rhs')
        run_hdfe `outcome' `rhs' if `base' & `window' & industry == 0, ///
            rq(RQ4) spec(no_industry_funder_`cutoff') fe(inst) terms(`rhs')
        run_hdfe `outcome' `rhs' if `base' & `window' & acad_only == 1 & industry == 0, ///
            rq(RQ4) spec(academic_no_industry_funder_`cutoff') fe(inst) terms(`rhs')
        run_hdfe `outcome' `rhs' if `base' & `window', ///
            rq(RQ4) spec(last_author_`cutoff') fe(last) terms(`rhs')

        run_hdfe `outcome' `rhs' if `base' & `window' & ipw > 0 & ipw < ., ///
            rq(RQ4) spec(ipw_unweighted_`cutoff') fe(inst) terms(`rhs')
        if e(N) < . {
            generate byte `support' = e(sample)
            run_hdfe `outcome' `rhs' if `support' [pw=ipw], ///
                rq(RQ4) spec(ipw_weighted_`cutoff') fe(inst) terms(`rhs')
            if e(N) < . {
                assert e(sample) == `support'
            }
            drop `support'
        }

        if `gpu_available' {
            run_hdfe `outcome' `rhs' if `base' & `window' & gpu_scale < . ///
                & inlist(lower(venue), "acl", "emnlp", "naacl"), ///
                rq(RQ4) spec(nlp_gpu_unadjusted_`cutoff') fe(inst) terms(`rhs')
            if e(N) < . {
                generate byte `support' = e(sample)
                run_hdfe `outcome' `rhs' gpu_scale if `support', ///
                    rq(RQ4) spec(nlp_gpu_adjusted_`cutoff') fe(inst) terms(`rhs' gpu_scale)
                if e(N) < . {
                    assert e(sample) == `support'
                }
                drop `support'
            }
        }
    }

    foreach outcome of local citations {
        * The full diagnostic defines eligibility for every nested specification.
        capture quietly reghdfe `outcome' `rhs' topic_llm_gen `tasks' if `base' & `window', ///
            absorb(vy topic inst)
        if _rc == 0 {
            generate byte `support' = e(sample)
            foreach level in baseline topic topic_tasks {
                local added
                if inlist("`level'", "topic", "topic_tasks") {
                    local added topic_llm_gen
                }
                if "`level'" == "topic_tasks" {
                    local added `added' `tasks'
                }
                run_hdfe `outcome' `rhs' `added' if `support', ///
                    rq(RQ4) spec(nested_`level'_`cutoff') fe(inst) terms(`rhs' `added')
                if e(N) < . {
                    assert e(sample) == `support'
                }
            }
            drop `support'
        }
        else {
            model_note, rq(RQ4) spec(nested_`outcome'_`cutoff') status(screen_failed) ///
                detail("Unable to determine common sample for topic and task adjustment")
        }

        * Inside the frontier, the topic indicator is constant.
        capture quietly reghdfe `outcome' `rhs' `tasks' ///
            if `base' & `window' & topic_llm_gen == 1, absorb(vy topic inst)
        if _rc == 0 {
            generate byte `support' = e(sample)
            run_hdfe `outcome' `rhs' if `support', ///
                rq(RQ4) spec(frontier_baseline_`cutoff') fe(inst) terms(`rhs')
            if e(N) < . {
                assert e(sample) == `support'
            }
            run_hdfe `outcome' `rhs' `tasks' if `support', ///
                rq(RQ4) spec(frontier_tasks_`cutoff') fe(inst) terms(`rhs' `tasks')
            if e(N) < . {
                assert e(sample) == `support'
            }
            drop `support'
        }
        else {
            model_note, rq(RQ4) spec(frontier_`outcome'_`cutoff') status(screen_failed) ///
                detail("Unable to determine common sample within the foundation-model topic")
        }
    }
}

* Equation (5b). Compare papers with both modalities against monetary-only papers.
local delivery "inlist(funding_modality, 2, 4)"
assert co_provisioning == (funding_modality == 4) if `base' & `delivery'
forvalues c = 2/8 {
    generate byte co_cfg`c' = cfg`c' * co_provisioning if `delivery'
}
forvalues c = 1/8 {
    local config_name_`c' : label (config) `c'
}

tempname counts contrasts fitted omitted
tempfile counts_data contrast_data
postfile `counts' str32 outcome int last_year byte config str20 configuration long monetary_n co_n ///
    byte threshold_met str28 fit_status using "`counts_data'", replace
postfile `contrasts' str32 outcome int last_year byte config str20 configuration long monetary_n co_n ///
    double estimate se ci_low ci_high p n clusters_vy clusters_institution ///
    str28 status using "`contrast_data'", replace

foreach cutoff in 2025 2024 {
    local outcomes `citations'
    if `cutoff' == 2025 {
        local outcomes `activities' `citations'
    }
    foreach outcome of local outcomes {
        capture quietly reghdfe `outcome' `rhs' co_provisioning ///
            if `base' & inrange(year, 2020, `cutoff') & `delivery', absorb(vy topic inst)
        if _rc != 0 {
            model_note, rq(RQ4) spec(co_`outcome'_`cutoff') status(screen_failed) ///
                detail("Unable to determine effective monetary-only and co-provisioning sample")
            forvalues c = 1/8 {
                post `counts' ("`outcome'") (`cutoff') (`c') ("`config_name_`c''") ///
                    (.) (.) (.) ("screen_failed")
            }
            continue
        }
        generate byte `support' = e(sample)

        * The candidate sample can only shrink. Select interactions again if it does.
        local stable 0
        local fit_status ok
        while !`stable' {
            local interactions
            forvalues c = 1/8 {
                quietly count if `support' & config == `c' & co_provisioning == 0
                local monetary_`c' = r(N)
                quietly count if `support' & config == `c' & co_provisioning == 1
                local both_`c' = r(N)
                local pass_`c' = (`monetary_`c'' >= 50 & `both_`c'' >= 50)
                if `c' > 1 & `pass_`c'' {
                    local interactions `interactions' co_cfg`c'
                }
            }
            capture quietly reghdfe `outcome' `rhs' co_provisioning `interactions' ///
                if `support', absorb(vy topic inst)
            if _rc != 0 {
                local fit_status fit_failed
                continue, break
            }
            quietly count if e(sample) != `support'
            local stable = (r(N) == 0)
            if !`stable' {
                quietly replace `support' = e(sample)
            }
        }

        if "`fit_status'" == "ok" {
            run_hdfe `outcome' `rhs' co_provisioning `interactions' if `support', ///
                rq(RQ4) spec(co_provisioning_`cutoff') fe(inst) ///
                terms(`rhs' co_provisioning `interactions')
            if e(N) < . {
                assert e(sample) == `support'
                matrix `fitted' = e(b)
                quietly _ms_omit_info `fitted'
                matrix `omitted' = r(omit)
            }
            else {
                local fit_status fit_failed
            }
        }

        forvalues c = 1/8 {
            post `counts' ("`outcome'") (`cutoff') (`c') ("`config_name_`c''") (`monetary_`c'') ///
                (`both_`c'') (`pass_`c'') ("`fit_status'")
            if "`fit_status'" != "ok" | !`pass_`c'' {
                continue
            }

            local expression co_provisioning
            local reported co_provisioning
            if `c' > 1 {
                local expression `expression' + co_cfg`c'
                local reported `reported' co_cfg`c'
            }
            local estimable 1
            foreach term of local reported {
                local index = colnumb(`fitted', "`term'")
                if missing(`index') {
                    local estimable 0
                }
                else if `omitted'[1, `index'] != 0 {
                    local estimable 0
                }
            }
            if `estimable' {
                capture quietly lincom `expression', level(95)
                local estimable = (_rc == 0)
            }
            if `estimable' {
                local estimable = (r(se) > 0 & r(se) < .)
            }
            if `estimable' {
                post `contrasts' ("`outcome'") (`cutoff') (`c') ("`config_name_`c''") (`monetary_`c'') ///
                    (`both_`c'') (r(estimate)) (r(se)) (r(lb)) (r(ub)) (r(p)) ///
                    (e(N)) (e(N_clust1)) (e(N_clust2)) ("ok")
            }
            else {
                post `contrasts' ("`outcome'") (`cutoff') (`c') ("`config_name_`c''") (`monetary_`c'') ///
                    (`both_`c'') (.) (.) (.) (.) (.) ///
                    (e(N)) (e(N_clust1)) (e(N_clust2)) ("unidentified_or_zero_se")
            }
        }
        drop `support'
    }
}

postclose `counts'
postclose `contrasts'
preserve
use "`counts_data'", clear
export delimited using "$RESULTS/rq4_co_provisioning_support.csv", replace
restore
preserve
use "`contrast_data'", clear
export delimited using "$RESULTS/rq4_co_provisioning_contrasts.csv", replace
restore

* S11 extends the 2020-2024 baseline to the four activity outcomes.
foreach outcome in `activities' {
    run_hdfe `outcome' `rhs' if `base' & inrange(year,2020,2024), ///
        rq(RQ4) spec(baseline_2024) fe(inst) terms(`rhs')
}
