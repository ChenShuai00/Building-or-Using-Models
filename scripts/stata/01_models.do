* Common estimator and exports. The institution cluster follows the institution FE.
capture program drop model_note
program define model_note
    syntax , RQ(name) SPEC(name) STATUS(name) DETAIL(string) [ OUTCOME(name) FE(name) ]
    post modeltracker ("`rq'") ("`spec'") ("`outcome'") ("`fe'") ("`status'") ///
        (`"`detail'"') (.) (.) (.) (.) (.) (.) (.) (.) (.)
end

capture program drop run_hdfe
program define run_hdfe
    syntax anything(name=model) [if] [pweight aweight], RQ(name) SPEC(name) ///
        FE(name) [ TERMS(string) ]
    gettoken outcome regressors : model
    assert inlist("`fe'", "inst", "last")
    marksample eligible, novarlist
    quietly count if `eligible'
    local eligible_n = r(N)
    local weighting
    if "`weight'" != "" local weighting [`weight'`exp']
    ereturn clear
    capture quietly reghdfe `model' if `eligible' `weighting', ///
        absorb(vy topic `fe') vce(cluster vy `fe') tolerance(1e-10)
    local code = _rc
    if `code' {
        post modeltracker ("`rq'") ("`spec'") ("`outcome'") ("`fe'") ("failed") ///
            ("reghdfe returned a Stata error; see rc") (`code') (`eligible_n') (.) (.) (.) (.) (.) (.) (.)
        display as error "`rq' `spec' `outcome' failed with r(`code')"
        ereturn clear
        exit
    }
    local fit_status ok
    local detail ""
    if e(converged) != 1 & e(converged) < . {
        local fit_status nonconverged
        local detail "FE projection convergence criterion not reached"
    }
    post modeltracker ("`rq'") ("`spec'") ("`outcome'") ("`fe'") ("`fit_status'") ///
        ("`detail'") (0) (`eligible_n') (e(N_full)) (e(N)) (e(num_singletons)) ///
        (e(N_clust1)) (e(N_clust2)) (e(df_r)) (e(r2_within))
    * Appendix diagnostics on the exact e(sample) used for each outcome.
    local meanweight
    if "`weight'" != "" local meanweight [aw`exp']
    quietly summarize `outcome' if e(sample) `meanweight', meanonly
    post fitdiag ("`spec'") ("`outcome'") ("model") (r(mean)) (e(r2)) (e(r2_within)) ///
        (e(N)) (e(N_clust1)) (e(N_clust2))
    tempname b V omit coef se lo hi p
    matrix `b' = e(b)
    matrix `V' = e(V)
    quietly _ms_omit_info `b'
    matrix `omit' = r(omit)
    if "`terms'" == "" local terms : colnames `b'
    local cv = invttail(e(df_r), .025)
    foreach term of local terms {
        if "`term'" == "_cons" continue
        local col = colnumb(`b', "`term'")
        scalar `coef' = .
        scalar `se' = .
        scalar `lo' = .
        scalar `hi' = .
        scalar `p' = .
        local status absent
        if `col' < . {
            if `omit'[1, `col'] {
                local status omitted
            }
            else {
                scalar `coef' = `b'[1, `col']
                scalar `se' = sqrt(`V'[`col', `col'])
                local status no_variance
                if `se' > 0 & `se' < . & `cv' < . {
                    scalar `lo' = `coef' - `cv' * `se'
                    scalar `hi' = `coef' + `cv' * `se'
                    scalar `p' = 2 * ttail(e(df_r), abs(`coef'/`se'))
                    local status `fit_status'
                }
            }
        }
        post coeftracker ("`rq'") ("`spec'") ("`outcome'") ("`fe'") ("`term'") ///
            ("`status'") (`coef') (`se') (`lo') (`hi') (`p')
    }
end
