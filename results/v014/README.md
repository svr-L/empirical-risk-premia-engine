# Empirical results — ERP v0.14.0

**Executed 5 December 2026.** Both notebooks report ERP 0.14.0 and complete all analytical cells without errors. This report uses full-precision CSV exports supplied alongside the notebooks. The publication step does not estimate new models.

[Equity executed notebook](evidence/equity_v014_executed.ipynb) · [Rates executed notebook](evidence/rates_v014_executed.ipynb) · [Evidence manifest](evidence/manifest.json) · [Methods](../../docs/consolidation-v014.md)

## Equity

### Original 80/50 experiment and cross-asset increment

Jan 2012–Sep 2026 (177 months); 72-calendar-month rolling formation, quarterly refit. Mean pricing RMSE is the cross-sectional root mean squared **time-average** of OOS errors, multiplied by 12, not monthly forecast RMSE. The original and funded-Rates panels use identical evaluation dates.

![equity_pricing](figures/equity_pricing.png)

| estimator | fixed | expanding | rolling |
| --- | --- | --- | --- |
| FMB | 9.307% | 4.259% | 1.956% |
| FMB_SHRINK | 6.907% | 3.421% | 1.681% |
| GMM | 8.754% | 4.144% | 2.142% |

![equity_bootstrap](figures/equity_bootstrap.png)

| comparison | gain (bp) | 95% CI (bp) | p | holm_p |
| --- | --- | --- | --- | --- |
| FMB shrinkage | 27.5 | [-85.4, 118.0] | 0.733 | 1.0 |
| versus historical mean | 7.0 | [-97.6, 115.2] | 0.9325 | 1.0 |
| CRP11 increment | 11.2 | [-44.2, 40.2] | 0.5175 | 1.0 |
| joint Rates+RP12 | 9.7 | [-35.0, 45.7] | 0.5845 | 1.0 |
| Rates only | -1.2 | [-31.9, 48.6] | 0.9405 | 1.0 |
| RP12 only | 2.4 | [-64.5, 56.7] | 0.928 | 1.0 |

Positive gains favor the challenger. None of the mean-pricing intervals excludes zero. The 6- and 24-month block sensitivities are in the exports. Monthly MSE gain under shrinkage has positive nominal intervals at all three block lengths against both raw FMB and historical mean on the original panel; this is not a test of traded factor timing. Rates-only worsens mean pricing RMSE numerically. Joint improvement cannot be attributed solely to Rates.

[Core scores](tables/equity/original_equity/scores.csv) · [Funded-Rates scores](tables/equity/funded_rates/scores.csv) · [All paired tests](tables/equity_paired_all.csv)

### Separate discovery and validation universes

50 Size–Value/Size–Momentum discovery portfolios; 49 industry validation portfolios, Jan 2016–Sep 2026 (129 months). Prices are estimated on discovery only; historical industry returns estimate validation exposures. Underlying stocks may overlap. The 120-month formation / quarterly refit and sample differ from the original experiment.

![equity_industry_holdout](figures/equity_industry_holdout.png)

| model | estimator | annual mean pricing RMSE | monthly RMSE |
| --- | --- | --- | --- |
| GX_LATENT | LATENT | 6.600% | 7.063% |
| HIST_ASSET_MEAN | MEAN | 6.852% | 7.073% |
| FF_RP | FMB | 7.032% | 7.059% |
| FF_RP | FMB_SHRINK | 7.049% | 7.054% |
| FF | FMB | 7.327% | 7.064% |
| LP_LATENT | LATENT | 7.344% | 7.067% |
| FF | FMB_SHRINK | 7.346% | 7.058% |
| FF_RP | GMM | 8.179% | 7.195% |
| FF | GMM_REG | 8.204% | 7.076% |
| FF_RP | GMM_REG | 8.597% | 7.073% |
| FF | GMM | 8.777% | 7.086% |

GX latent has the lowest point pricing RMSE; gain versus FF shrinkage is 74.6 bp/year (95% interval −89.1 to +170.4 bp, p = 0.2655). The raw FMB vs shrinkage comparison does not favor shrinkage on this target. No mean-pricing comparison is significant after Holm correction.

[Industry scores](tables/equity/strict_holdout_scores.csv) · [Paired tests](tables/equity/strict_holdout_paired_tests.csv) · [Refit audit](tables/equity/strict_holdout_refits.csv)

### Formation inference and direct traded-factor forecasts

![equity_gx_risk_prices](figures/equity_gx_risk_prices.png)

Eight latent directions, formation through 2005, 399 synchronized block refits. Nominal formation intervals are not weak-identification robust or adjusted for multiplicity.

| factor | price | 95% CI | projection R² |
| --- | --- | --- | --- |
| MKT | 5.81% | [0.79%, 10.54%] | 98.5% |
| SMB | 2.89% | [-0.65%, 6.50%] | 97.1% |
| HML | 5.72% | [1.68%, 9.21%] | 95.6% |
| RMW | 0.31% | [-2.57%, 3.86%] | 55.4% |
| CMA | 3.54% | [0.73%, 6.17%] | 59.7% |
| MOM | 10.09% | [6.12%, 14.05%] | 97.8% |
| BAB | 8.56% | [3.51%, 13.04%] | 59.9% |
| QMJ | -0.90% | [-3.04%, 1.17%] | 65.9% |

Direct factor forecast comparison (original panel, 8 FF/AQR factors, 177 months; root of the mean squared factor RMSE):

| estimator | pooled monthly RMSE | RMSE annual mean bias |
| --- | --- | --- |
| DIRECT_MEAN | 3.1165% | 1.637% |
| DIRECT_SHRINK | 3.1053% | 1.727% |
| FMB | 3.1473% | 5.077% |
| FMB_SHRINK | 3.1208% | 4.584% |
| GMM | 3.1343% | 3.000% |

FMB/GMM estimates of risk prices are not necessarily forecasts of traded-factor returns. Direct mean estimates remain important allocation benchmarks.

[All formation inference](tables/equity/formation_full_refit_inference.csv) · [Individual factor scores](tables/equity/original_equity/factor_scores.csv) · [Direct-forecast summary](tables/equity_factor_forecast_summary.csv)

## Rates

### Matched total excess-return forecast experiment

Kim–Wright fitted zero curve, FEDFUNDS funding, October 2026 cutoff. Five original predictor families, direct learners, MacroAnchor transfer, lagged-CPI sensitivity and affine challengers are evaluated on a common origin intersection within each horizon: 170/166/155 observations.

![rates_matched_forecasts](figures/rates_matched_forecasts.png)

| model | 3M | 6M | 12M |
| --- | --- | --- | --- |
| ACM | -69.09% | -91.27% | -78.65% |
| BASE_STATE | -37.00% | -105.56% | -120.18% |
| CARRY_ONLY | 2.15% | 6.02% | 13.01% |
| CP | 1.37% | 1.73% | 14.17% |
| CP_STATE | -28.58% | -95.61% | -138.75% |
| DIRECT_CP | -3.37% | -6.04% | -7.27% |
| DIRECT_FB | 1.33% | 5.38% | 1.75% |
| FB | -0.07% | 1.99% | -5.58% |
| FB_STATE | -48.17% | -118.74% | -150.34% |
| MACROANCHOR_CPI_LAG2 | 1.64% | 0.97% | 6.33% |
| MACROANCHOR_SIGNAL | 2.33% | 2.55% | 8.40% |
| UNCONDITIONAL | 0.00% | 0.00% | 0.00% |
| YIELD_Q | -676.35% | -355.30% | -115.36% |

Pooled R² compares aggregate squared losses against unconditional. Carry-only has nominal block-bootstrap p = 0.034 (6M) and 0.006 (12M); neither MacroAnchor nor CP establishes significant pooled superiority on this test. Paired comparisons against FB are separately Holm-adjusted. Calendar gaps (including a failed affine refit) make compressed block inference approximate.

![rates_factor_forecasts_12m](figures/rates_factor_forecasts_12m.png)

Mean factor-level R² weights Level, Slope and Curvature equally, unlike pooled raw-loss R². A factor-specific combination remains a future walk-forward experiment; do not select a model retrospectively from the matrix.

[Matched scores](tables/rates/rates_v014/matched_scores.csv) · [By factor](tables/rates/rates_v014/matched_by_factor.csv) · [Mean factor R²](tables/rates_mean_factor_r2.csv) · [Tests vs FB](tables/rates/rates_v014/matched_tests_vs_FB.csv) · [Coverage](tables/rates/rates_v014/challenger_coverage.csv)

### Affine calibration audit

| method | n_refits | n_success | median_yield_rmse_bp | max_yield_rmse_bp | median_Q_radius |
| --- | --- | --- | --- | --- | --- |
| ACM | 27 | 26 | 11.73 | 16.86 | 0.9986 |
| YIELD_Q | 27 | 26 | 59.03 | 100.56 | 0.9585 |

Both methods fail the December 2018 refit due to an unstable physical VAR. The ACM-style adaptation has near-unit-root Q dynamics; constant-risk-price fit errors are large. These are results for the tested specification, not a verdict on official ACM or affine models generally.

[All calibration checkpoints](tables/rates/rates_v014/affine_calibration_audit.csv)

### Bond-return PCA and RP-PCA

![rates_factor_pricing](figures/rates_factor_pricing.png)

| factor | premium/year | alpha/year | alpha t | Holm p |
| --- | --- | --- | --- | --- |
| BOND_RP-1_PC1 | 2.774% | 0.245% | 1.38 | 0.4700 |
| BOND_RP-1_PC2 | -0.049% | 0.096% | 2.07 | 0.1929 |
| BOND_RP-1_PC3 | 0.048% | 0.015% | 1.57 | 0.4683 |
| BOND_RP11_PC1 | 2.732% | 0.220% | 1.29 | 0.4700 |
| BOND_RP11_PC2 | 0.037% | 0.148% | 2.44 | 0.0892 |
| BOND_RP11_PC3 | 0.018% | 0.017% | 1.42 | 0.4700 |

Gross-one funded research exposures, 286 observations in premium tests; no incremental alpha survives Holm at 5%. In the separate 166-date pricing test, return PCA with shrinkage is numerically best, not RP-PCA. No independent maturity holdout.

[All factor premia](tables/rates/rates_v014/bond_rppca_premia.csv) · [Pricing scores](tables/rates/rates_v014/bond_rppca_pricing_scores.csv)

### Rotation: realized economic value

![rates_rotation](figures/rates_rotation.png)

The original v0.9 grid uses identical execution, limits and 5 bp costs; common strategy months are 185/179/168. The 12M macro-state model has a higher point Sharpe (0.287 vs unconditional 0.040), but the mean spread is not significant. New affine and MacroAnchor forecasts are not traded here.

[Rotation metrics](tables/rates/rates_v09/rates_v09_common_sample/rates_v09_rotation.csv) · [Paired strategy inference](tables/rates/rates_v09/rates_v09_common_sample/rates_v09_rotation_spreads.csv) · [Execution audit](tables/rates/rates_v09/rates_v09_common_sample/rates_v09_signal_execution.csv) · [v0.9 predictive scores](tables/rates/rates_v09/rates_v09_common_sample/rates_v09_predictive.csv)

## Evidence and reproduction

The 38 exact-byte files below `tables/equity/` and `tables/rates/` originate from the two complete Colab ZIP exports. Their original member names and hashes are recorded in `evidence/manifest.json`. Five aggregate tables at `tables/` and eight PNGs at `figures/` are report products from `python scripts/build_v014_results.py` (no estimation or market downloads). All unrounded numeric values remain in the CSVs. The displayed percentages are rounded only for readability.

The large forecast/realized-return/weight panels remain in the author's separate ZIPs (`erp_equity_v014_results.zip`, `erp_rates_v014_output.zip`). They are not repackaged into the public repo; public summaries suffice to rebuild the report, not to recompute inference from individual residuals. Archive hashes are retained for audit. Executed notebooks preserve analytical code and outputs with transient Colab metadata/interactive MIME entries stripped. Earlier results remain in the parent directory.

Retrospective samples, overlapping assets and horizons, revised data, calibration gaps, limited model-family inference and broader research multiplicity constrain interpretation. No newly established risk premium, robust factor-timing alpha or live performance is claimed.
