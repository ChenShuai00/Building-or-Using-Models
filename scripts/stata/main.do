version 19.0
clear all
set more off
set linesize 100
set varabbrev off
capture set processors 2
args root project task libs
global ROOT "`root'"
assert inlist("`task'", "all", "prep", "rq1", "rq2", "rq3", "rq4")

global PROJECT "`project'"
global RESULTS "$PROJECT/results"
global ANALYSIS "$PROJECT/work/papers.dta"
global F public_gov industry university_internal nonprofit_foundation
global Z team_size organization_count industry_coauthorship


capture log close
log using "$PROJECT/logs/`task'.log", text replace
foreach package in ftools reghdfe {
    if "`package'" == "ftools" local revision 2.49.1
    if "`package'" == "reghdfe" local revision 6.12.5
    if "`libs'" != "" adopath ++ "`libs'/`package'-`revision'/src"
    which `package'
}
capture mkdir "$PROJECT/work/ado"
adopath ++ "$PROJECT/work/ado"

if inlist("`task'", "prep", "all") {
    do "$ROOT/scripts/stata/05_stata_data.do"
    do "$ROOT/scripts/stata/table5_stats.do"
}
if "`task'" == "prep" {
    display "PREP COMPLETE"
    log close
    exit
}

do "$ROOT/scripts/stata/01_models.do"
foreach rq in rq1 rq2 rq3 rq4 {
    if !inlist("`task'", "all", "`rq'") continue
    local file = substr("`rq'", 3, 1) + "0_`rq'.do"
    do "$ROOT/scripts/appendix/start.do" "`rq'"
    postfile modeltracker str4 rq str90 spec str32 outcome str8 institution_fe ///
        str24 status str180 detail int rc long n_eligible n_complete n singleton_drops ///
        int clusters_venue_year clusters_institution double df r2_within ///
        using "$PROJECT/work/`rq'_models.dta", replace
    postfile coeftracker str4 rq str90 spec str32 outcome str8 institution_fe ///
        str64 term str24 status double estimate se ci_low ci_high p ///
        using "$PROJECT/work/`rq'_coefficients.dta", replace
    do "$ROOT/scripts/stata/`file'"
    if "`rq'" == "rq1" do "$ROOT/scripts/stata/rq1_body_coverage.do"
    postclose modeltracker
    postclose coeftracker
    do "$ROOT/scripts/appendix/finish.do" "`rq'"
    use "$PROJECT/work/`rq'_models.dta", clear
    if _N export delimited using "$RESULTS/`rq'_models.csv", replace
    use "$PROJECT/work/`rq'_coefficients.dta", clear
    if _N export delimited using "$RESULTS/`rq'_coefficients.csv", replace
    display upper("`rq'") " COMPLETE"
}
log close
