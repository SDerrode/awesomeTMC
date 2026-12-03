# Models and parameters

A model is described by its transition matrix and, for every regime, the blocks
\(A, B, C, D\) of the dynamics and \(\Sigma_U, \Delta, \Sigma_V\) of the noise
covariance. [`BaseGSSModel`](#awesometmc.models.base_gss_model.BaseGSSModel) is the class
to subclass to write a model; [`GSSParams`](#awesometmc.classes.GSSParams.GSSParams)
validates and holds the parameters used by the simulator and the filters.

## Writing a model

::: awesometmc.models.base_gss_model.BaseGSSModel

::: awesometmc.models.presets.PresetEntry

## Parameters

::: awesometmc.classes.GSSParams.GSSParams

::: awesometmc.classes.GSSParams.NGHMSMParams

::: awesometmc.classes.PairGSSParams.PairGSSParams

## Building blocks

::: awesometmc.classes.FMatrix.FMatrix

::: awesometmc.classes.NoiseCovariance.GSSNoiseCovariance

## Models of the paper's simulation study

::: awesometmc.experiments.models_paper.get_params
