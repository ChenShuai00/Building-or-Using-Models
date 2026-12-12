* RQ1. Funding and the disclosure, configuration, and timing of compute use.
use "$ANALYSIS", clear

local channels l1_physical l2_cloud l3_shared_hpc l4_hosted_api
local configs cfg1 cfg2 cfg3 cfg4 cfg5 cfg6 cfg7 cfg8
capture confirm variable cfg1
if _rc generate byte cfg1 = config == 1 if disc == 1 & !missing(config)
local modes `channels' `configs'

* The nondisclosure outcome compares papers with at least one of the three tasks.
* An observation with a missing task flag needs a positive task to enter this group.
capture confirm variable strict_university_only
local has_strict = (_rc == 0)
if !`has_strict' {
    model_note, rq(RQ1) spec(strict_university_only) status(unavailable) ///
        detail("A verified strict university affiliation flag is unavailable.")
}
else {
    quietly count if strict_university_only == 1 & acad == 1
    local has_strict = r(N) > 0
    if !`has_strict' {
        model_note, rq(RQ1) spec(strict_university_only) status(unavailable) ///
            detail("The strict university flag has no positive academic observations.")
    }
}

local subgroups main acad_only last_author
if `has_strict' local subgroups `subgroups' strict_uni
foreach subgroup of local subgroups {
    local filter 1
    local fe inst
    if "`subgroup'" == "acad_only" local filter acad_only == 1
    if "`subgroup'" == "last_author" local fe last
    if "`subgroup'" == "strict_uni" local filter strict_university_only == 1
    foreach outcome in any_disclosed undisclosed_empirical {
        local stage1 acad == 1 & ack == 1 & (`filter')
        if "`outcome'" == "undisclosed_empirical" local stage1 `stage1' & empirical == 1
        run_hdfe `outcome' $F $Z if `stage1' & fund_ref == 1, ///
            rq(RQ1) spec(stage1_flags_`subgroup') fe(`fe')
        run_hdfe `outcome' ib1.funding_portfolio $Z if `stage1' & !missing(funding_portfolio), ///
            rq(RQ1) spec(stage1_portfolio_`subgroup') fe(`fe')
    }
}

* Generate explicit indicator names so exported coefficients identify each contrast.
foreach group in 2 3 4 5 {
    generate byte portfolio`group' = funding_portfolio == `group' if !missing(funding_portfolio)
}
local portfolio portfolio2 portfolio3 portfolio4 portfolio5
generate byte modality_monetary = funding_modality == 2 if !missing(funding_modality)
generate byte modality_inkind = funding_modality == 3 if !missing(funding_modality)
generate byte modality_both = funding_modality == 4 if !missing(funding_modality)
local W modality_monetary modality_inkind modality_both

generate byte post_2022 = year >= 2023 if !missing(year)
foreach term in $F `portfolio' industry_coauthorship `W' {
    generate byte post_`term' = post_2022 * `term'
}

capture program drop rq1_mode_pair
program define rq1_mode_pair
    syntax varname(numeric) [if], PREFIX(name) FE(name) FUNDING(varlist) [UNCONDITIONAL]
    marksample eligible, novarlist

    local delivery modality_monetary modality_inkind modality_both
    local post_funding post_industry_coauthorship
    foreach term of local funding {
        local post_funding `post_funding' post_`term'
    }
    local post_delivery post_modality_monetary post_modality_inkind post_modality_both

    * All four specifications share candidate rows and the post-singleton sample.
    * The monetary-only stratum uses the total forms. Portfolio models also
    * use those forms because the no-funder and no-modality bases nearly coincide.
    tempvar reference
    ereturn clear
    run_hdfe `varlist' `funding' $Z if `eligible', ///
        rq(RQ1) spec(`prefix'_total) fe(`fe')
    if "`e(cmd)'" == "reghdfe" quietly generate byte `reference' = e(sample)

    if "`unconditional'" == "" {
        ereturn clear
        run_hdfe `varlist' `funding' `delivery' $Z if `eligible', ///
            rq(RQ1) spec(`prefix'_conditional) fe(`fe')
        if "`e(cmd)'" == "reghdfe" {
            capture confirm variable `reference'
            if !_rc assert `reference' == e(sample)
        }
    }

    ereturn clear
    run_hdfe `varlist' `funding' `post_funding' $Z if `eligible', ///
        rq(RQ1) spec(`prefix'_post_total) fe(`fe')
    if "`e(cmd)'" == "reghdfe" {
        capture confirm variable `reference'
        if !_rc assert `reference' == e(sample)
    }

    if "`unconditional'" == "" {
        ereturn clear
        run_hdfe `varlist' `funding' `post_funding' `delivery' `post_delivery' $Z if `eligible', ///
            rq(RQ1) spec(`prefix'_post_conditional) fe(`fe')
        if "`e(cmd)'" == "reghdfe" {
            capture confirm variable `reference'
            if !_rc assert `reference' == e(sample)
        }
    }
end

local disclosed acad == 1 & ack == 1 & disc == 1 & !missing(config)
local stage2 `disclosed' & !missing(funding_modality)
local main_mode `stage2' & fund_ref == 1

foreach outcome of local modes {
    foreach subgroup of local subgroups {
        local filter 1
        local fe inst
        if "`subgroup'" == "acad_only" local filter acad_only == 1
        if "`subgroup'" == "last_author" local fe last
        if "`subgroup'" == "strict_uni" local filter strict_university_only == 1
        rq1_mode_pair `outcome' if `main_mode' & (`filter'), ///
            prefix(s2_`subgroup') fe(`fe') funding($F)
    }
    rq1_mode_pair `outcome' if `stage2' & !missing(funding_portfolio), ///
        prefix(s2_portfolio) fe(inst) funding(`portfolio') unconditional
}

* Keep the funded-only delivery comparison separate. Monetary grants are the
* reference, and known funding with a delivery label of none is excluded.
local funded_only acad == 1 & ack == 1 & disc == 1 & inrange(funding_modality, 2, 4) ///
    & (public_gov == 1 | industry == 1 | university_internal == 1 | nonprofit_foundation == 1)
foreach outcome of local modes {
    run_hdfe `outcome' $F modality_inkind modality_both $Z funder_count if `funded_only', ///
        rq(RQ1) spec(s2_funded_delivery) fe(inst)
}

* The three cells jointly parameterize the enterprise funding and coauthor terms.
* Their reference is Academic_only with no explicit enterprise funding.
generate byte cell_industry_fund = industry == 1 & industry_coauthorship == 0 ///
    if !missing(industry, industry_coauthorship)
generate byte cell_industry_coauth = industry == 0 & industry_coauthorship == 1 ///
    if !missing(industry, industry_coauthorship)
generate byte cell_industry_both = industry == 1 & industry_coauthorship == 1 ///
    if !missing(industry, industry_coauthorship)
local factorial cell_industry_fund cell_industry_coauth cell_industry_both
foreach outcome of local modes {
    run_hdfe `outcome' `factorial' public_gov university_internal nonprofit_foundation ///
        team_size organization_count if `disclosed' & fund_ref == 1, ///
        rq(RQ1) spec(s2_2x2_total) fe(inst)
    run_hdfe `outcome' `factorial' public_gov university_internal nonprofit_foundation ///
        team_size organization_count if `main_mode', ///
        rq(RQ1) spec(s2_2x2_matched_total) fe(inst)
    run_hdfe `outcome' `factorial' public_gov university_internal nonprofit_foundation ///
        team_size organization_count `W' if `main_mode', rq(RQ1) spec(s2_2x2_conditional) fe(inst)
}

capture confirm variable body_l1 body_l2 body_l3 body_l4
if _rc {
    model_note, rq(RQ1) spec(body_text) status(unavailable) ///
        detail("Verified body-only compute indicators are unavailable.")
}
else {
    local body_support !missing(body_l1, body_l2, body_l3, body_l4)
    forvalues layer = 1/4 {
        local full : word `layer' of `channels'
        foreach stratum in all monetary {
            local window `main_mode' & `body_support'
            local form
            local suffix
            if "`stratum'" == "monetary" {
                local window `window' & funding_modality == 2
                local form unconditional
                local suffix _monetary
            }
            tempvar body_sample
            rq1_mode_pair body_l`layer' if `window', ///
                prefix(s2_body`suffix') fe(inst) funding($F) `form'
            if "`e(cmd)'" == "reghdfe" quietly generate byte `body_sample' = e(sample)
            rq1_mode_pair `full' if `window', ///
                prefix(s2_full_body`suffix') fe(inst) funding($F) `form'
            if "`e(cmd)'" == "reghdfe" {
                capture confirm variable `body_sample'
                if !_rc assert `body_sample' == e(sample)
            }
        }
    }
}

* Fit slopes at their 2020 levels plus 2021–2025 deviations. Venue-year FE
* absorb the year main effects. Report annual slopes, each with a pointwise CI.
local exposures $F industry_coauthorship
local annual_terms
foreach term of local exposures {
    forvalues y = 2021/2025 {
        local suffix = `y' - 2000
        generate byte ay`suffix'_`term' = (year == `y') * `term' if !missing(year, `term')
        local annual_terms `annual_terms' ay`suffix'_`term'
    }
}

tempname dynamic omissions
tempfile dynamic_results
postfile `dynamic' str24 outcome str24 predictor int year long n n_year ///
    int clusters_vy clusters_inst double estimate se ci_lo ci_hi p_value str18 status ///
    using "`dynamic_results'", replace
foreach outcome of local modes {
    ereturn clear
    run_hdfe `outcome' $F $Z `annual_terms' if `main_mode' & inrange(year, 2020, 2025), ///
        rq(RQ1) spec(s2_annual_total) fe(inst)
    if "`e(cmd)'" != "reghdfe" continue
    local n = e(N)
    local g_vy = e(N_clust1)
    local g_inst = e(N_clust2)
    tempvar annual_sample
    quietly generate byte `annual_sample' = e(sample)
    quietly _ms_omit_info e(b)
    matrix `omissions' = r(omit)
    forvalues y = 2020/2025 {
        quietly count if `annual_sample' & year == `y'
        local n_year = r(N)
        foreach term of local exposures {
            local contrast `term'
            local estimable = `n_year' > 0
            if `y' > 2020 {
                local suffix = `y' - 2000
                local contrast `contrast' ay`suffix'_`term'
            }
            foreach coefficient of local contrast {
                local j = colnumb(e(b), "`coefficient'")
                if missing(`j') local estimable 0
                else if `omissions'[1, `j'] == 1 local estimable 0
            }
            if !`estimable' {
                post `dynamic' ("`outcome'") ("`term'") (`y') (`n') (`n_year') ///
                    (`g_vy') (`g_inst') (.) (.) (.) (.) (.) ("not_estimable")
                continue
            }
            local expression : subinstr local contrast " " " + ", all
            capture quietly lincom `expression'
            if _rc {
                post `dynamic' ("`outcome'") ("`term'") (`y') (`n') (`n_year') ///
                    (`g_vy') (`g_inst') (.) (.) (.) (.) (.) ("not_estimable")
            }
            else if missing(r(se)) | r(se) <= 0 {
                post `dynamic' ("`outcome'") ("`term'") (`y') (`n') (`n_year') ///
                    (`g_vy') (`g_inst') (r(estimate)) (.) (.) (.) (.) ("no_valid_se")
            }
            else {
                post `dynamic' ("`outcome'") ("`term'") (`y') (`n') (`n_year') ///
                    (`g_vy') (`g_inst') (r(estimate)) (r(se)) (r(lb)) (r(ub)) (r(p)) ("ok")
            }
        }
    }
    drop `annual_sample'
}
postclose `dynamic'

use "`dynamic_results'", clear
sort outcome predictor year
isid outcome predictor year
export delimited using "$RESULTS/rq1_annual_slopes.csv", replace

