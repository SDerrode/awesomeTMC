# Reference filters

The baseline filters used to assess the exact filter. The three approximate switching
filters (IMM, GPB2, RBPF) return `(E_x, Var_x, pi, log_lik)`. Start them from the
stationary law with [`with_stationary_init`](#awesometmc.experiments.reference_filters.with_stationary_init)
to compare them with `GSSFilter(mode="ngh_kf")`, which starts from that law.

::: awesometmc.experiments.reference_filters
    options:
      show_root_heading: false
      members:
        - with_stationary_init
        - stationary_moments
        - imm_filter
        - gpb2_filter
        - rbpf_filter
        - single_kalman_filter
        - oracle_filter
        - exact_mixture_filter
