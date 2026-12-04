# Filtering and smoothing

[`GSSFilter`](#awesometmc.filter.gss_filter.GSSFilter) is the filter of the library: in
mode `"ngh_kf"` it is the exact linear-time filter of the AB-constrained models; mode
`"gpb2"` handles any model; mode `"cgo"` is the exact filter of the models with
\(C = 0\).

## Filter

::: awesometmc.filter.gss_filter.GSSFilter

::: awesometmc.filter.gss_filter.FilterResult

## Smoothers and likelihood

::: awesometmc.filter.gss_smoother.regime_smoother

::: awesometmc.filter.gss_smoother.reweight_smoother

::: awesometmc.filter.gss_smoother.constant_gain_smoother

::: awesometmc.filter.gss_smoother.lag1_constant_gain_smoother

::: awesometmc.filter.gss_smoother.chain_log_likelihood

::: awesometmc.filter.gss_smoother.family_lrt
