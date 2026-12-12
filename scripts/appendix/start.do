* Diagnostics accompany the main models without a second estimation pass.
args rq
postfile fitdiag str90 spec str32 outcome str8 fit double(mean r2 r2_within) ///
    long(n g_vy g_inst) using "$PROJECT/work/`rq'_diagnostics.dta", replace
