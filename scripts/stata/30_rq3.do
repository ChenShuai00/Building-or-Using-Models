version 19.0
adopath ++ "$ROOT/scripts/stata"
* Gelbach (2016), https://doi.org/10.1086/683668
* Cluster meat: Cameron, Gelbach, and Miller (2011).
* The contributions are changes in conditional associations.

capture program drop rq3_fit
capture mata: mata drop rq3_cluster_meat()
capture mata: mata drop rq3_calculate()

mata:
real rowvector rq3_cluster_meat(real matrix score, real colvector groups)
{
    real colvector perm
    real matrix sorted_score, panels, sums
    real scalar g

    perm = order(groups, 1)
    sorted_score = score[perm,.]
    panels = panelsetup(groups[perm], 1)
    sums = J(rows(panels), cols(score), 0)
    for (g=1; g<=rows(panels); g++) {
        sums[g,.] = quadcolsum(panelsubmatrix(sorted_score, g, panels))
    }
    return(quadcolsum(sums:^2))
}

void rq3_calculate(real matrix data, real colvector sample)
{
    real matrix x, m, r, hx, hr, gamma, aux_resid, clusters
    real matrix values, terms, out, ps
    real colvector y, b_base, b_full, psi, u_base, u_full
    real rowvector target_index, labels, gvars, iq, used, variances, b_obs, f_obs
    real scalar f, b, j, k, row, df, q, ci, beta_error, score_error, sum_error
    real scalar bv, fv, total, share, base_se, full_se, estimate, se, t, p
    real scalar block_count, target_count, mediator_count

    if (rows(sample)!=st_nobs() | rows(data)!=st_nobs()) {
        errprintf("RQ3: within projection changed the count (sample %g, data %g, locked %g)\n",
            rows(sample), rows(data), st_nobs())
        _error(459)
    }
    if (!all(sample :== (1::st_nobs()))) {
        errprintf("RQ3: within projection row indices differ from the locked sample\n")
        _error(459)
    }
    if (cols(data)!=1+cols(tokens(st_local("kept_x")))+cols(tokens(st_local("kept_m")))) {
        errprintf("RQ3: within projection dropped an estimable regressor\n")
        _error(459)
    }
    assert(!hasmissing(data))
    y = data[,1]
    k = strtoreal(st_local("kx"))
    x = data[,2..(k+1)]
    m = data[,(k+2)..cols(data)]
    r = (x,m)
    hx = x*invsym(quadcross(x,x))
    hr = r*invsym(quadcross(r,r))
    b_base = quadcross(hx,y)
    b_full = quadcross(hr,y)
    psi = b_full[(k+1)..rows(b_full)]
    gamma = quadcross(hx,m)
    aux_resid = m - x*gamma
    u_base = y - x*b_base
    u_full = y - r*b_full

    used = strtoreal(tokens(st_local("base_indices")))
    b_obs = st_matrix(st_local("bbase"))
    beta_error = max(abs(b_base :- b_obs[1,used]'))
    used = strtoreal(tokens(st_local("full_indices")))
    f_obs = st_matrix(st_local("bfull"))
    beta_error = max((beta_error, max(abs(b_full :- f_obs[1,used]'))))

    clusters = st_data(., ("vy", st_local("inst"), st_local("intersection")))
    labels = strtoreal(tokens(st_local("blocks")))
    gvars = uniqrows(sort(labels', 1))'
    block_count = cols(gvars)
    mediator_count = cols(m)
    target_index = strtoreal(tokens(st_local("target_indices")))
    target_count = cols(target_index)
    df = st_numscalar(st_local("df"))
    q = st_numscalar(st_local("q"))
    ci = invttail(df,.025)
    values = J(target_count*(block_count+1), 17, .)
    terms = J(target_count*mediator_count, 5, .)
    score_error = sum_error = 0

    for (f=1; f<=target_count; f++) {
        j = target_index[f]
        ps = J(rows(x), block_count, 0)
        out = J(1, block_count, 0)
        for (b=1; b<=block_count; b++) {
            iq = selectindex(labels :== gvars[b])
            out[b] = gamma[j,iq] * psi[iq]
            // Delta-method product rule on the auxiliary/full estimating scores.
            ps[,b] = (hx[,j] :* (aux_resid[,iq]*psi[iq]) :+
                u_full :* (hr[,k:+iq]*gamma[j,iq]'))
        }
        total = sum(out)
        sum_error = max((sum_error, abs(b_base[j] - b_full[j] - total)))
        score_error = max((score_error, max(abs(rowsum(ps) :-
            (hx[,j] :* u_base :- hr[,j] :* u_full)))))
        ps = (ps, rowsum(ps))

        variances = q :* (rq3_cluster_meat(ps, clusters[,1]) :+
            rq3_cluster_meat(ps, clusters[,2]) :-
            rq3_cluster_meat(ps, clusters[,3]))

        used = strtoreal(tokens(st_local("base_indices")))
        bv = st_matrix(st_local("vbase"))[used[j],used[j]]
        used = strtoreal(tokens(st_local("full_indices")))
        fv = st_matrix(st_local("vfull"))[used[j],used[j]]
        base_se = bv>0 & bv<. ? sqrt(bv) : .
        full_se = fv>0 & fv<. ? sqrt(fv) : .
        for (b=1; b<=block_count+1; b++) {
            estimate = b<=block_count ? out[b] : total
            se = variances[b]>0 & variances[b]<. ? sqrt(variances[b]) : .
            t = estimate / se
            p = 2*ttail(df,abs(t))
            share = .
            if (base_se<. & abs(b_base[j])>ci*base_se & b<=block_count) {
                if (gvars[b]==1) share = 100*estimate/b_base[j]
            }
            row = (f-1)*(block_count+1) + b
            // Columns: block, estimate, SE, CI, p, base, full, gap, share, raw V.
            values[row,.] = ((b<=block_count ? gvars[b] : 0), estimate, se,
                estimate-ci*se, estimate+ci*se, p,
                b_base[j], base_se, b_base[j]-ci*base_se, b_base[j]+ci*base_se,
                b_full[j], full_se, b_full[j]-ci*full_se, b_full[j]+ci*full_se,
                b_base[j]-b_full[j], share, variances[b])
        }
        for (b=1; b<=mediator_count; b++) {
            terms[(f-1)*mediator_count+b,.] = (
                labels[b], gamma[j,b], psi[b], gamma[j,b]*psi[b], b)
        }
    }
    st_matrix(st_local("results"), values)
    st_matrix(st_local("components"), terms)
    st_numscalar(st_local("identity_error"), sum_error)
    st_numscalar(st_local("influence_error"), score_error)
    st_numscalar(st_local("coefficient_error"), beta_error)
}
end

program define rq3_fit
    syntax varname(numeric) [if], SPEC(name) INST(name) MODES(varlist numeric) ///
        [DISCLOSURE(varlist numeric) TASKS(varlist numeric) ///
         TARGETS(varlist numeric) CONTROLS(varlist numeric)]

    if "`targets'" == "" local targets "$F"
    if "`controls'" == "" local controls "$Z"
    local xvars `targets' `controls'
    local mvars `modes' `disclosure' `tasks'
    marksample eligible, novarlist
    quietly count if `eligible'
    local n_eligible = r(N)
    markout `eligible' `varlist' `xvars' `mvars' vy topic `inst'
    quietly count if `eligible'
    local n_complete = r(N)
    if `n_complete' == 0 {
        post rq3_samples ("`spec'") ("`varlist'") ("`inst'") (`n_eligible') ///
            (`n_complete') (.) (.) (.) (.) (.) (.) (.) (.) ("") ("no_complete_rows")
        exit
    }

    preserve
    quietly keep if `eligible'
    quietly keep `varlist' `xvars' `mvars' vy topic `inst'
    tempname bbase bfull vbase vfull df q results components ///
        identity_error influence_error coefficient_error
    quietly reghdfe `varlist' `xvars' `mvars', absorb(vy topic `inst') ///
        vce(cluster vy `inst') noconstant tolerance(1e-12)
    if e(converged) != 1 {
        display as error "RQ3 `spec'/`varlist': full model did not converge"
        exit 430
    }
    local n_final = e(N)
    local g_vy = e(N_clust1)
    local g_inst = e(N_clust2)
    scalar `df' = e(df_r)
    * Apply reghdfe's full-model finite-sample multiplier to the joint score.
    scalar `q' = (e(N)-1)/(e(N)-e(df_m)-e(df_a)-(e(df_a_nested)>0)) * ///
        e(N_clust)/(e(N_clust)-1)
    quietly summarize `varlist' if e(sample), meanonly
    post fitdiag ("`spec'") ("`varlist'") ("full") (r(mean)) (e(r2)) (e(r2_within)) ///
        (e(N)) (e(N_clust1)) (e(N_clust2))
    matrix `bfull' = e(b)
    matrix `vfull' = e(V)
    quietly keep if e(sample)
    assert _N == `n_final'
    quietly _ms_omit_info `bfull'
    tempname omitfull omitbase
    matrix `omitfull' = r(omit)

    quietly reghdfe `varlist' `xvars', absorb(vy topic `inst') ///
        vce(cluster vy `inst') noconstant tolerance(1e-12)
    assert e(converged) == 1
    assert e(N) == `n_final'
    assert e(sample) == 1
    assert e(df_r) == `df'
    quietly summarize `varlist' if e(sample), meanonly
    post fitdiag ("`spec'") ("`varlist'") ("base") (r(mean)) (e(r2)) (e(r2_within)) ///
        (e(N)) (e(N_clust1)) (e(N_clust2))
    matrix `bbase' = e(b)
    matrix `vbase' = e(V)
    quietly _ms_omit_info `bbase'
    matrix `omitbase' = r(omit)

    local i 0
    local kx 0
    local omitted
    local kept_x
    local target_indices
    local base_indices
    local retained_targets
    local unmatched 0
    foreach name of local xvars {
        local ++i
        if `omitbase'[1,`i'] != `omitfull'[1,`i'] local unmatched 1
        if `omitbase'[1,`i'] | `omitfull'[1,`i'] {
            local omitted `omitted' `name'
        }
        else {
            local ++kx
            local kept_x `kept_x' `name'
            local base_indices `base_indices' `i'
            if `: list name in targets' {
                local retained_targets `retained_targets' `name'
                local target_indices `target_indices' `kx'
            }
        }
    }

    local full_indices `base_indices'
    local kept_m
    local blocks
    local mediator_collinear 0
    foreach name of local mvars {
        local ++i
        if `omitfull'[1,`i'] {
            local omitted `omitted' `name'
            quietly summarize `name', meanonly
            if r(min) != r(max) local mediator_collinear 1
            continue
        }
        local block 1
        if `: list name in disclosure' local block 2
        if `: list name in tasks' local block 3
        local blocks `blocks' `block'
        local kept_m `kept_m' `name'
        local full_indices `full_indices' `i'
    }
    local blocks_seen : list uniq blocks
    local block_count : word count `blocks_seen'
    local mode_id 1
    if `unmatched' | `mediator_collinear' | !`: list mode_id in blocks_seen' | ///
        "`target_indices'" == "" {
        post rq3_samples ("`spec'") ("`varlist'") ("`inst'") (`n_eligible') ///
            (`n_complete') (`n_final') (`g_vy') (`g_inst') (`df') ///
            (`q') (.) (.) (.) ("`omitted'") ("aliased_design")
        restore
        exit
    }

    tempvar intersection
    quietly egen long `intersection' = group(vy `inst')
    * The programming interface exposes one within transformation for the
    * common sample. Each mediator auxiliary uses its corresponding column.
    rq3_within `varlist' `kept_x' `kept_m', absorb(vy topic `inst') ///
        noregress dof(none) tolerance(1e-12)
    mata: rq3_calculate(rq3_partialled_data, rq3_partialled_sample)
    mata: mata drop rq3_partialled_data rq3_partialled_sample
    assert `identity_error' < 1e-9
    assert `influence_error' < 1e-9
    assert `coefficient_error' < 1e-8

    local row = 0
    local termrow = 0
    local bnames "mode disclosure tasks"
    local block_rows = `block_count' + 1
    foreach name of local retained_targets {
        forvalues k = 1/`block_rows' {
            local ++row
            local bidx = `results'[`row',1]
            local bname "total"
            if `bidx' > 0 local bname : word `bidx' of `bnames'
            local status "ok"
            if missing(`results'[`row',3]) local status "nonpositive_cluster_variance"
            post rq3_gelbach ("`spec'") ("`varlist'") ("`name'") ("`bname'") ///
                (`results'[`row',2]) (`results'[`row',3]) (`results'[`row',4]) ///
                (`results'[`row',5]) (`results'[`row',6]) (`results'[`row',7]) ///
                (`results'[`row',8]) (`results'[`row',9]) (`results'[`row',10]) ///
                (`results'[`row',11]) (`results'[`row',12]) (`results'[`row',13]) ///
                (`results'[`row',14]) (`results'[`row',15]) (`results'[`row',16]) ///
                (`results'[`row',17]) (`n_final') (`g_vy') (`g_inst') (`df') ///
                ("`status'")
        }
        foreach mediator of local kept_m {
            local ++termrow
            local bidx = `components'[`termrow',1]
            local bname : word `bidx' of `bnames'
            post rq3_terms ("`spec'") ("`varlist'") ("`name'") ("`bname'") ///
                ("`mediator'") (`components'[`termrow',2]) (`components'[`termrow',3]) ///
                (`components'[`termrow',4])
        }
    }
    local sample_status "ok"
    local required = 1 + ("`disclosure'" != "") + ("`tasks'" != "")
    if `block_count' < `required' local sample_status "block_no_variation"
    post rq3_samples ("`spec'") ("`varlist'") ("`inst'") (`n_eligible') ///
        (`n_complete') (`n_final') (`g_vy') (`g_inst') (`df') ///
        (`q') (`identity_error') (`influence_error') (`coefficient_error') ///
        ("`omitted'") ("`sample_status'")
    restore
end

use "$ANALYSIS", clear
local outcomes topic_llm_gen task_train_ft task_prompt_agent task_eval_bench
local citations log_citations top_cited_10 top_cited_5 top_cited_1
local modes cfg2 cfg3 cfg4 cfg5 cfg6 cfg7 cfg8
local disclosure undisclosed_empirical nonemp_no_compute
local tasks task_train_ft task_prompt_agent task_eval_bench
local ack_sample acad == 1 & ack == 1 & fund_ref == 1
local disclosed `ack_sample' & disc == 1

tempfile gelbach samples terms
capture postclose rq3_gelbach
capture postclose rq3_samples
capture postclose rq3_terms
postfile rq3_gelbach str36 spec str32 outcome str32 target str12 block ///
    double(estimate se ci_low ci_high p beta_base base_se base_ci_low base_ci_high ///
    beta_full full_se full_ci_low full_ci_high delta_beta share_pct cluster_variance) ///
    long(n n_venue_year n_institution) double(df_r) str32 status using "`gelbach'"
postfile rq3_samples str36 spec str32 outcome str12 institution ///
    long(n_eligible n_complete n_effective n_venue_year n_institution) ///
    double(df_r cluster_multiplier max_identity_error max_score_error max_beta_error) ///
    str244 omitted str32 status using "`samples'"
postfile rq3_terms str36 spec str32 outcome str32 target str12 block str32 mediator ///
    double(gamma psi contribution) using "`terms'"

local body body_cfg2 body_cfg3 body_cfg4 body_cfg5 body_cfg6 body_cfg7 body_cfg8
local body_rule
capture confirm variable body_none
if _rc == 0 local body `body' body_none
else local body_rule "& inrange(body_config,1,8)"
local has_body 1
foreach name in `body' {
    capture confirm variable `name'
    if _rc local has_body 0
}
if "`body_rule'" != "" {
    capture confirm variable body_config
    if _rc local has_body 0
}
if `has_body' == 0 {
    model_note, rq(RQ3) spec(body_only) status(missing_input) ///
        detail("Body-only provisioning categories unavailable.")
}

foreach y in `outcomes' `citations' {
    display as text "RQ3 Gelbach: `y'"
    rq3_fit `y' if `disclosed', spec(disclosed) inst(inst) modes(`modes')
    rq3_fit `y' if `ack_sample', spec(all_ack) inst(inst) modes(`modes') ///
        disclosure(`disclosure')
    rq3_fit `y' if `disclosed' & acad_only == 1, spec(academic_only) inst(inst) ///
        modes(`modes')
    rq3_fit `y' if `disclosed', spec(last_author) inst(last) modes(`modes')
    rq3_fit `y' if `disclosed', spec(coauthorship_target) inst(inst) modes(`modes') ///
        targets(industry_coauthorship $F) controls(team_size organization_count)
    if `has_body' {
        rq3_fit `y' if `disclosed' `body_rule', spec(body_only) inst(inst) modes(`body')
    }
    if `: list y in citations' {
        rq3_fit `y' if `disclosed' & inrange(year,2020,2024), ///
            spec(disclosed_2020_2024) inst(inst) modes(`modes')
        rq3_fit `y' if `ack_sample' & inrange(year,2020,2024), ///
            spec(all_ack_2020_2024) inst(inst) modes(`modes') disclosure(`disclosure')
    }
}
rq3_fit log_citations if `disclosed', spec(citations_tasks) inst(inst) ///
    modes(`modes') tasks(`tasks')
rq3_fit log_citations if `disclosed' & inrange(year,2020,2024), ///
    spec(citations_tasks_2020_2024) inst(inst) modes(`modes') tasks(`tasks')
rq3_fit log_citations if `ack_sample', spec(all_ack_citations_tasks) inst(inst) ///
    modes(`modes') disclosure(`disclosure') tasks(`tasks')
rq3_fit log_citations if `ack_sample' & inrange(year,2020,2024), ///
    spec(all_ack_cite_tasks_2020_2024) inst(inst) modes(`modes') ///
    disclosure(`disclosure') tasks(`tasks')

* S9 extends the joint decomposition to the three top-cited thresholds.
foreach y in top_cited_10 top_cited_5 top_cited_1 {
    rq3_fit `y' if `disclosed', spec(citations_tasks) inst(inst) modes(`modes') tasks(`tasks')
    rq3_fit `y' if `disclosed' & inrange(year,2020,2024), ///
        spec(citations_tasks_2020_2024) inst(inst) modes(`modes') tasks(`tasks')
}
postclose rq3_gelbach
postclose rq3_samples
postclose rq3_terms
foreach kind in gelbach samples terms {
    use "``kind''", clear
    local supplement inlist(spec,"citations_tasks","citations_tasks_2020_2024") & ///
        inlist(outcome,"top_cited_10","top_cited_5","top_cited_1")
    export delimited if `supplement' using "$RESULTS/appendix/s09_extra_`kind'.csv", replace
    export delimited if !(`supplement') using "$RESULTS/rq3_`kind'.csv", replace
}

