# AB constraint and exactness

## AB constraint

::: awesometmc.utils.ab_constraint
    options:
      show_root_heading: false
      members:
        - compute_AB
        - apply_AB_constraint
        - compute_ab_block_residuals
        - ab_residual_max
        - validate_ngh_msm
        - is_ngh_msm
        - pu_residual_max

## Exactness domains of the IMM and GPB2 filters

::: awesometmc.utils.exactness
    options:
      show_root_heading: false
      members:
        - exactness_domains
        - assumption_g
        - imm_domain_residual
        - gpb2_domain_residual
        - cross_annihilation_residual
        - residual_memory
