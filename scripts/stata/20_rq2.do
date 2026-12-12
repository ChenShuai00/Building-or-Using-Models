* RQ2. Compute provisioning and the division of research activities.
use "$ANALYSIS", clear

local activities topic_llm_gen task_train_ft task_prompt_agent task_eval_bench
local tasks task_train_ft task_prompt_agent task_eval_bench
local channels l1_physical l2_cloud l3_shared_hpc l4_hosted_api
local configs cfg2 cfg3 cfg4 cfg5 cfg6 cfg7 cfg8
local base "acad == 1 & disc == 1"
local subsets main acknowledged frontier frontier_ack academic_only high_disclosure last_author
local restriction_main "`base'"
local restriction_acknowledged "`base' & ack == 1"
local restriction_frontier "`base' & topic_llm_gen == 1"
local restriction_frontier_ack "`base' & topic_llm_gen == 1 & ack == 1"
local restriction_academic_only "`base' & acad_only == 1"
local restriction_high_disclosure "`base' & inrange(year, 2023, 2025)"
local restriction_last_author "`base'"

capture confirm numeric variable dual_affiliation_only
if _rc == 0 {
    local subsets `subsets' dual_classified exclude_dual dual_only
    local restriction_dual_classified "`base' & dual_affiliation_only < ."
    local restriction_exclude_dual "`base' & dual_affiliation_only == 0"
    local restriction_dual_only "`base' & dual_affiliation_only == 1"
}
else {
    model_note, rq(RQ2) spec(dual_affiliation) status(input_unavailable) ///
        detail("No verified author-level dual-affiliation flag in the analysis data")
}

foreach subset of local subsets {
    local outcomes `activities'
    if inlist("`subset'", "frontier", "frontier_ack") {
        local outcomes `tasks'
    }
    local institution inst
    if "`subset'" == "last_author" {
        local institution last
    }
    foreach track in channels configs {
        local regressors ``track''
        foreach outcome of local outcomes {
            run_hdfe `outcome' `regressors' $Z if `restriction_`subset'', ///
                rq(RQ2) spec(`subset'_`track') fe(`institution') terms(`regressors' $Z)
        }
    }
}

* The unweighted model fixes the exact support after complete-case and singleton pruning.
tempvar support
foreach track in channels configs {
    local regressors ``track''
    foreach outcome of local activities {
        run_hdfe `outcome' `regressors' $Z if `base' & ipw > 0 & ipw < ., ///
            rq(RQ2) spec(ipw_unweighted_`track') fe(inst) terms(`regressors' $Z)
        if e(N) < . {
            generate byte `support' = e(sample)
            run_hdfe `outcome' `regressors' $Z if `support' [pw=ipw], ///
                rq(RQ2) spec(ipw_weighted_`track') fe(inst) terms(`regressors' $Z)
            if e(N) < . {
                assert e(sample) == `support'
            }
            drop `support'
        }
    }
}
