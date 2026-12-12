import delimited using "$ROOT/data/analysis/papers.csv", varnames(1) clear encoding("UTF-8") asdouble
drop openalex_id doi
isid paper_id
assert _N == 107937
foreach fe in vy topic inst last {
    egen long `fe' = group(`fe'_key)
}
assert year >= 2020 & year <= 2025
assert inlist(disc,0,1) & any_disclosed == disc
assert (config < .) == disc
assert abs(cfg2 + cfg3 + cfg4 + cfg5 + cfg6 + cfg7 + cfg8 - (disc & config != 1)) < .001
assert ack == 1 & fund_ref == 1 if ack_no_funder == 1
label define config_labels 1 "L1_Only" 2 "L4_Only" 3 "L1+L4_Hybrid" ///
    4 "L2_Cloud_NoAPI" 5 "L2_Cloud+API" 6 "L3_HPC_NoAPI" 7 "L3_HPC+API" 8 "L2+L3_Both"
label values config config_labels
label define portfolio 1 "Ack_No_Funder" 2 "Pure_Public" 3 "Pure_Industry" ///
    4 "Intramural_or_Nonprofit_Only" 5 "Public_Industry_Hybrid"
label values funding_portfolio portfolio
label define modality 1 "none" 2 "monetary_grant" 3 "in_kind_compute" 4 "both"
label values funding_modality modality

* The propensity model has venue-year and topic FE with no institution FE.
quietly count if acad == 1 & ack == 1 & empirical == 1
local ipw_pop = r(N)
generate byte ipw_logit_eligible = acad == 1 & ack == 1 & empirical == 1 & ///
    !missing(public_gov, industry, university_internal, nonprofit_foundation, ///
             team_size, organization_count, industry_coauthorship, vy, topic)
quietly count if ipw_logit_eligible
local ipw_complete = r(N)
* A venue-year or topic FE with only one outcome perfectly predicts that outcome.
* Remove these groups recursively before fitting the unrestricted FE logit.
tempvar minimum maximum
local removed = 1
while `removed' {
    quietly count if ipw_logit_eligible
    local previous = r(N)
    foreach group in vy topic {
        bysort `group': egen byte `minimum' = min(cond(ipw_logit_eligible, disc, .))
        by `group': egen byte `maximum' = max(cond(ipw_logit_eligible, disc, .))
        quietly replace ipw_logit_eligible = 0 if ipw_logit_eligible & `minimum' == `maximum'
        drop `minimum' `maximum'
    }
    quietly count if ipw_logit_eligible
    local removed = `previous' - r(N)
}
local ipw_prefit = r(N)
logit disc $F $Z i.vy i.topic if ipw_logit_eligible, nolog iterate(100)
assert e(converged) == 1
local ipw_fit = e(N)
generate byte ipw_logit_sample = e(sample)
predict double ipw_pscore if ipw_logit_sample, pr
generate double ipw_raw = 1/ipw_pscore if disc == 1 & ipw_logit_sample & ipw_pscore > 0 & ipw_pscore < .
quietly summarize ipw_raw, detail
* Preserve the percentile at full precision when counting strictly larger weights.
* A decimal macro can otherwise count the cutoff observation as capped.
tempname cap
scalar `cap' = r(p99)
local q99 = r(p99)
local support = r(N)
local raw_max = r(max)
local raw_mean = r(mean)
assert `support' > 0 & `q99' >= 1 & `q99' < .
generate double ipw = min(ipw_raw, `cap') if ipw_raw < .
quietly summarize ipw, meanonly
local wt_mean = r(mean)
local wt_sum = r(sum)
tempvar sqweight
generate double `sqweight' = ipw^2 if ipw < .
quietly summarize `sqweight', meanonly
local effective_n = `wt_sum'^2 / r(sum)
quietly count if ipw_raw > `cap' & ipw_raw < .
local truncated = r(N)
quietly summarize ipw_pscore if ipw < ., meanonly
local minp = r(min)
local maxp = r(max)
tempname diag
file open `diag' using "$RESULTS/ipw_diagnostics.csv", write text replace
file write `diag' "eligible,complete,nonseparated_fe_support,logit_sample,disclosed_support,p99_raw_weight,max_raw_weight,mean_raw_weight,mean_capped_weight,cap_count,min_pscore,max_pscore,effective_n" _n
file write `diag' "`ipw_pop',`ipw_complete',`ipw_prefit',`ipw_fit',`support',`q99',`raw_max',`raw_mean',`wt_mean',`truncated',`minp',`maxp',`effective_n'" _n
file close `diag'
drop `sqweight'
* S6, panel G. Export the first-stage logit and distribution of the weights.
* Keep the original estimation data and order intact.
preserve
tempname first
tempfile stage_one
postfile `first' str32 term double(estimate ci_low ci_high) using "`stage_one'"
foreach term in $F $Z {
    post `first' ("`term'") (_b[`term']) (_b[`term'] - invnormal(.975)*_se[`term']) ///
        (_b[`term'] + invnormal(.975)*_se[`term'])
}
postclose `first'
local pseudo = e(r2_p)
* Empirical ROC area from average ranks, giving half credit for ties.
tempvar ranks
quietly egen double `ranks' = rank(ipw_pscore) if ipw_logit_sample
quietly summarize `ranks' if ipw_logit_sample & disc == 1, meanonly
assert r(N) == `support'
local auc = (r(sum) - `support'*(`support'+1)/2) / (`support'*(`ipw_fit'-`support'))
quietly summarize ipw_raw, detail
local min_w = r(min)
local median_w = r(p50)
local p95_w = r(p95)
file open `diag' using "$RESULTS/appendix/ipw_summary.csv", write text replace
file write `diag' "pseudo_r2,auc,min_raw,median_raw,p95_raw" _n
file write `diag' "`pseudo',`auc',`min_w',`median_w',`p95_w'" _n
file close `diag'
use "`stage_one'", clear
format %24.17g estimate ci_low ci_high
export delimited using "$RESULTS/appendix/ipw_first_stage.csv", replace datafmt
restore
compress
save "$ANALYSIS", replace
