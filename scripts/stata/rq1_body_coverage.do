* Cross-tabulations on the same estimation rows used in RQ1's matched window regressions.
use "$ANALYSIS", clear
quietly reghdfe l3_shared_hpc $F $Z if acad == 1 & ack == 1 & disc == 1 ///
    & fund_ref == 1 & !missing(config, funding_modality, body_l1, body_l2, body_l3, body_l4), ///
    absorb(vy topic inst) vce(cluster vy inst) tolerance(1e-10)
keep if e(sample)
assert !missing(funding_portfolio)
assert _N > 0

tempname window overlap
file open `window' using "$RESULTS/rq1_body_coverage.csv", write text replace
file write `window' "channel,modality,n,full_positive,body_positive,excluded_window_only,excluded_share_of_full" _n
local channels l1_physical l2_cloud l3_shared_hpc l4_hosted_api
forvalues layer = 1/4 {
    local channel : word `layer' of `channels'
    assert body_l`layer' <= `channel'
    forvalues modality = 0/4 {
        local eligible 1
        if `modality' local eligible funding_modality == `modality'
        quietly count if `eligible'
        local n = r(N)
        quietly count if `eligible' & `channel' == 1
        local full = r(N)
        quietly count if `eligible' & body_l`layer' == 1
        local body = r(N)
        local lost = `full' - `body'
        local share = `lost' / `full'
        file write `window' "`channel',`modality',`n',`full',`body',`lost',`share'" _n
    }
}
file close `window'

file open `overlap' using "$RESULTS/rq1_portfolio_overlap.csv", write text replace
file write `overlap' "no_funder,no_modality,n" _n
forvalues f = 0/1 {
    forvalues w = 0/1 {
        quietly count if (funding_portfolio == 1) == `f' & (funding_modality == 1) == `w'
        file write `overlap' "`f',`w'," (r(N)) _n
    }
}
file close `overlap'

