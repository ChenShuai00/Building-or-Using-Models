* Candidate-sample descriptives (Table 5 in the analysis files).
use "$ANALYSIS", clear
isid paper_id
assert inlist(acad, 0, 1) & inlist(ack, 0, 1) & inlist(disc, 0, 1)

gen byte sample_ack  = acad == 1 & ack == 1
gen byte sample_disc = acad == 1 & disc == 1
gen byte sample_pub  = sample_ack & sample_disc & public_gov == 1
quietly count if sample_ack
assert r(N) == 84220
quietly count if sample_disc
assert r(N) == 63492
quietly count if sample_pub
assert r(N) == 42761
quietly count if sample_ack & sample_disc
assert r(N) == 52646

* Each channel is observed for every paper: 1 = disclosed, 0 = not disclosed.
* A supply configuration can only be classified for a paper with disclosure.
local channels l1_physical l2_cloud l3_shared_hpc l4_hosted_api
foreach v of local channels {
    assert inlist(`v', 0, 1)
}
assert disc == (l1_physical | l2_cloud | l3_shared_hpc | l4_hosted_api)
assert !missing(config) == (disc == 1)
assert inrange(config, 1, 8) if !missing(config)
assert inrange(funding_modality, 1, 4) if !missing(funding_modality)
forvalues k = 1/4 {
    gen byte modality`k' = funding_modality == `k' if !missing(funding_modality)
}
forvalues k = 1/8 {
    gen byte config`k' = config == `k' if !missing(config)
}

local sources public_gov industry university_internal nonprofit_foundation
local forms modality1 modality2 modality3 modality4
local configs config1 config2 config3 config4 config5 config6 config7 config8
local activities topic_llm_gen task_train_ft task_prompt_agent task_eval_bench
local outcomes log_citations top_cited_10
local controls team_size organization_count industry_coauthorship funder_count
local vars `sources' `forms' `channels' `configs' `activities' `outcomes' `controls'

* The regression funding indicators require a valid source or an explicit
* acknowledgement with no funder. Funder count is a funded-only control.
gen byte confirmed_funded = fund_ref == 1 & ///
    (public_gov == 1 | industry == 1 | university_internal == 1 | nonprofit_foundation == 1)
foreach v of local sources {
    replace `v' = . if fund_ref != 1
}
replace funder_count = . if !confirmed_funded

tempname table
tempfile estimates
postfile `table' str4 sample str32 variable long n double mean double sd using "`estimates'"
foreach s in ack disc pub {
    foreach v of local vars {
        quietly summarize `v' if sample_`s', detail
        assert r(N) >= 2
        post `table' ("`s'") ("`v'") (r(N)) (r(mean)) (r(sd))
    }
}
postclose `table'
use "`estimates'", clear
isid sample variable
assert _N == 90
assert !missing(n, mean, sd) & sd >= 0
assert mean == 1 & sd == 0 if sample == "pub" & variable == "public_gov"
format mean sd %24.17g
export delimited using "$RESULTS/table5_stats.csv", datafmt replace
