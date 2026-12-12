program define rq3_within
    version 19.0
    quietly reghdfe `0'
    mata: rq3_partialled_data = HDFE.solution.data :* HDFE.solution.stdevs
    mata: rq3_partialled_sample = HDFE.sample
end

* Register the reghdfe class in this ado-file's Mata namespace.
include "reghdfe.mata", adopath
