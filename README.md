# Empirical Risk Premia Engine

**Cross-asset empirical asset pricing · Equity & Treasury rates · Risk identification, pricing and conditional premium forecasting**

A modular Python research framework for discovering systematic risks, estimating their prices and forecasting the returns of funded factor portfolios. The research separates realized factor attribution, pricing of expected returns, conditional forecast skill and economic value after trading costs. The eventual application is systematic allocation across risk premia, rather than a claim of established timing alpha.

**v0.14.0 — empirical consolidation | 5 December 2026**  
[Detailed empirical results](results/v014/README.md) · [Model specifications](docs/consolidation-v014.md) · [Evidence and provenance](results/README.md) · [Technical validation](docs/validation-v014.md)

## Selected findings

| Experiment | Benchmark | Challenger | Result |
|---|---:|---:|---|
| Equity: rolling FMB shrinkage, 50 evaluation portfolios, 177 months | 1.956% | 1.681% | 14.1% lower mean pricing RMSE; p = 0.733 |
| Equity: incremental funded Rates + RP12, same sample | 1.681% | 1.584% | 5.8% further reduction; p = 0.585 |
| Equity: separate discovery / industry validation, 129 months | 7.346% | 6.600% (GX latent) | 10.2% lower mean pricing RMSE; p = 0.266 |
| Rates: matched total excess-return forecasting | Unconditional | MacroAnchor | Pooled OOS R²: 2.33% / 2.55% / 8.40% (3/6/12M) |
| Rates: matched 12M forecasting | Unconditional | CP / carry-only | Pooled OOS R²: 14.17% / 13.01% |

Equity p-values are paired 12-month block-bootstrap tests conditional on the fitted forecast paths (all three Holm-adjusted p-values = 1). The improvements are **point estimates, not statistically established superiority**. Rates results use 170/166/155 common forecast origins by horizon; no extrapolation of missing models. Both v0.14 notebooks completed in Colab, with all requested model families executed. The earlier v0.13 results remain available as [historical evidence](docs/historical-v013.md), not substituted for the updated figures.

## 1. Research architecture

```mermaid
flowchart TD
  E[Equity: FF/AQR + characteristic portfolios] --> D[Residual PCA / LP mean-penalty factors]
  D --> M[FMB / Gaussian shrinkage / GMM / GX]
  Y[Treasury zero curve + cash funding] --> F[Funded Level / Slope / Curvature]
  Y --> RP[Bond-return PCA / RP-PCA]
  F --> B[Carry/roll + curve repricing]
  B --> C[FB / CP / state / direct forecasts]
  Y --> A[ACM-style and affine P/Q]
  Y --> H[Original MacroAnchor bridge]
  F --> X[Cross-asset economic decomposition]
  D --> X
  M --> V[Matched pricing and forecast tests]
  C --> V
  A --> V
  H --> V
  RP --> V
  X --> V
  V --> W[Downstream risk-premia allocation research]
```

| Layer | Implementation |
|---|---|
| Equity benchmarks | CAPM, FF3/FF5/FF6, Carhart, BAB/QMJ; rolling attribution, spanning and pricing |
| Factor discovery | Residual covariance null, rolling PCA, Lettau–Pelger balanced-panel RP-PCA objective and preformation factor/dollar neutrality |
| Risk-price estimation | Fama–MacBeth, Gaussian posterior shrinkage, normalized two-step HAC SDF/GMM, regularized challenger and Giglio–Xiu-style three-pass latent pricing |
| Treasury rates | Kim–Wright fitted zero curve, funded factor-mimicking portfolios, exact aged-bond repricing, FB/CP-style 3/6/12M forecasts |
| Affine and macro models | ACM-style three regressions, constant-risk-price Q-yield calibration, physical expected bond prices, original macro-anchored Hull–White signal |
| Cross-asset | Funded Rates, Jarociński–Karadi shocks, FRED proxies, managed factors, Credit/FX/Commodity/Volatility ETF proxies |
| Validation | Formation-only estimates, separate pricing / validation universes, matched dates, HAC and block bootstrap, Holm within predeclared test families, strategy costs |

## 2. Equity: from pricing to robust estimation

The original design uses 80 discovery portfolios (Size–Value, industries and Size–Momentum) and 50 evaluation portfolios (Size–Profitability and Size–Investment). The v0.14 re-run spans Jan 2012–Sep 2026 (177 monthly evaluation dates). The strict alternative estimates prices on 50 style portfolios and validates on 49 industry portfolios, using their returns only to fit historical exposures and assess subsequent pricing. Industry portfolios may share constituents with the style universe; this is not stock-level independent validation.

![Equity pricing](results/v014/figures/equity_pricing.png)

Gaussian shrinkage of rolling risk prices uses the prior covariance $D$ and HAC sampling covariance $V$:

$$\widehat\lambda_{post}=D(D+V)^{-1}\widehat\lambda.$$

Mean pricing RMSE is $12\sqrt{N^{-1}\sum_i(\overline{e}_i)^2}$ for monthly errors $e_{it}=r_{it}-\widehat\mu_{i,t-1}$. This is not the RMSE of individual monthly forecasts. The original panel shows a modest improvement in monthly forecast MSE under shrinkage, with nominal positive paired intervals at 6/12/24-month block lengths. The mean pricing gains are inconclusive and the industry holdout does not replicate the shrinkage advantage.

![Equity pricing uncertainty](results/v014/figures/equity_bootstrap.png)

The 49-industry horse race favors centered latent GX on mean pricing RMSE (6.600% vs historical mean 6.852%, FF shrinkage 7.346%), without significant superiority over the latter. Formation-only GX inference through 2005 identifies positive nominal risk prices for MKT, HML, CMA, MOM and BAB with eight latent factors; these are not out-of-sample traded premium forecasts. Direct historical factor means and their shrinkage variants remain strong forecast baselines. [Industry comparison, formation inference, direct forecasts and full tables](results/v014/README.md#equity).

## 3. Treasury rates: funded factors and conditional premia

Yield-change PCA extracts Level/Slope/Curvature directions. Funded factor-mimicking portfolios convert these shocks into excess returns with explicit carry/roll and exact curve-repricing components. Forecast targets are future total simple excess returns. The new affine models separate physical and risk-neutral state dynamics; the original MacroAnchor signal is transferred to the common zero-coupon curve without replacing the original research model or its archived dataset.

![Matched Rates forecasts](results/v014/figures/rates_matched_forecasts.png)

Pooled R² weights losses implicitly by factor scale; the mean of individual factor R² gives a different ranking. At 12M, MacroAnchor delivers 6.66%, 37.51% and 37.18% individual R² on Level, Slope and Curvature, while CP is relatively effective on Level and FB on Slope. MacroAnchor's pooled 8.40% remains below carry-only and CP. The ACM-style and constant-risk-price affine challengers perform poorly on pooled forecasting; their calibration diagnostics are retained rather than dropping failed models.

![Factor-specific Rates forecasting](results/v014/figures/rates_factor_forecasts_12m.png)

Bond-return PCA and RP-PCA are trained using trailing 120 months and gross-normalized funded exposures. Return PCA with shrinkage reduces mean pricing RMSE numerically from 2.897% to 2.535%; the RP-PCA counterpart is 2.596%. RP-PCA PC2 has a nominal incremental alpha of 14.8 bp/year (HAC t = 2.44), but Holm p = 0.0892 across six candidates. A new priced risk is not established.

The v0.9 common-sample rotation grid, now executed, does not demonstrate a robust trading advantage at the 5 bp cost assumption. The affine and MacroAnchor challengers are not yet included in rotation. [Complete Rates forecast, calibration, factor discovery and rotation results](results/v014/README.md#rates).

## 4. Run and reproduce

Python 3.10+ (3.11 recommended).

```bash
git clone https://github.com/svr-L/empirical-risk-premia-engine.git
cd empirical-risk-premia-engine
python -m venv .venv
# Activate: source .venv/bin/activate (Linux/macOS)
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[notebook,test,report]"
python -m jupyter lab
```

| Entry point | Purpose |
|---|---|
| [04 Equity consolidation](notebooks/04_equity_consolidation.ipynb) | v0.14 original and industry validation, inference, direct forecast diagnostics |
| [02 Rates bond premia](notebooks/02_rates_bond_premia.ipynb) | v0.14 matched forecasting, affine, MacroAnchor and bond-return factors |
| [01 Equity discovery](notebooks/01_equity_factor_discovery_and_pricing.ipynb) | v0.13 cross-asset, macroeconomic and dynamic experiments |
| [03 Equity standard benchmarks](notebooks/03_equity_standard_benchmarks.ipynb) | FF/AQR benchmark suite |

Standalone Colab notebooks: [Equity v0.14](notebooks/portable/Equity_Consolidation_v0_14_PORTABLE.ipynb) · [Rates v0.14](notebooks/portable/Rates_Consolidation_v0_14_PORTABLE.ipynb). The checked-out notebooks import the same source; portable notebooks embed that source and reference input. The [executed notebooks](results/v014/evidence/) are preserved as evidence, not entry points.

### Inputs

| Provider | Required data / fallback |
|---|---|
| [Kenneth French library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | Factor and sorted-portfolio ZIPs, including [49 industries](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_CSV.zip) |
| [AQR BAB](https://www.aqr.com/Insights/Datasets/Betting-Against-Beta-Equity-Factors-Monthly), [QMJ](https://www.aqr.com/Insights/Datasets/Quality-Minus-Junk-Factors-Monthly) | Original factor workbooks / `AQR_PATHS` |
| [Federal Reserve curve](https://www.federalreserve.gov/data/yield-curve-tables/feds200533.csv), [FEDFUNDS](https://fred.stlouisfed.org/series/FEDFUNDS) | Kim–Wright zero curve and verified funding series; local CSV paths supported |
| [Rates macro CSV](https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL,INDPRO,T10YIE) | CPI, industrial production, 10Y breakeven inflation; `MACRO_CSV_PATH` (original CSV/ZIP) |
| [Equity macro CSV](https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL,INDPRO,DGS10,DGS2,BAA10Y,VIXCLS), [JK shocks](https://github.com/marekjarocinski/jkshocks_update_fed) | Optional historical v0.13 economic experiments |
| Yahoo Finance | Optional adjusted ETF prices, local `ETF_ADJUSTED_CSV` fallback |
| MacroAnchor | Included frozen US paper panel and original source functions; hash verified |

The executed Rates run used an uploaded original FRED macro ZIP after a download timeout. No synthetic observations substitute for unavailable vendor data. Revised macro history is not a real-time vintage. Provider snapshots may change; exact raw vendor archives are not included.

### Rebuild reports without market downloads

```bash
python scripts/build_results.py         # historical v0.13/v0.2.5 report
python scripts/build_v014_results.py    # current figures and derived summary tables
python -m pytest -q
```

The current report builder verifies hashes of 38 original exported files and both published executed notebooks; it rebuilds eight figures and five derived tables from these exports, without estimating new models. The two original complete output ZIPs are separately retained by the author; their names and SHA-256 hashes are in the [manifest](results/v014/evidence/manifest.json). Large per-asset forecast paths and raw realized-return exports are intentionally not duplicated in the public package. See [results provenance](results/v014/README.md).

## 5. Layout and scientific boundaries

```text
src/erp/         shared Python estimators and data adapters
data/reference/ frozen MacroAnchor paper panel
notebooks/      four source notebooks and two portable v0.14 copies
results/v014/   executed evidence, exact exported tables, derived tables, figures
results/        frozen historical evidence and reports
docs/           methods, historical release record and validation
scripts/        notebook builders, CLI runners and report builders
tests/          offline unit / regression suite
legacy/         two reference notebook fixtures used in tests
.github/        CI for regression and report rebuilding
```

Technical validation of the v0.14 estimators: 91 tests passed in three groups before the market runs. The public packaging audit is documented [here](docs/publication-audit-v014.md). The code is research software, not a production trading system. Latent/RP-PCA and affine methods are adaptations, not full replications of analytical weak-factor-robust inference or the official NY Fed ACM series. FMB/GMM prices of risk are not automatically expected traded factor returns. Historical holdouts overlap in underlying constituents; retrospective comparisons and multiplicity limit inference. Credit/FX/Commodities/Volatility are currently proxies, not full independent premium modules. Economic decomposition by OLS and historical driver means is attribution, not an independently estimated conditional premium. Next steps: past-only factor-specific forecast combinations, volatility-normalized evaluation, dynamic conditional premia and genuine external validation.

## References

[Fama–MacBeth (1973)](https://doi.org/10.1086/260061) · [Fama–Bliss (1987)](https://www.jstor.org/stable/1814539) · [Cochrane–Piazzesi (2005)](https://www.aeaweb.org/articles?id=10.1257/0002828053828581) · [Adrian–Crump–Moench (2013)](https://www.newyorkfed.org/research/staff_reports/sr340.html) · [Lettau–Pelger](https://www.nber.org/papers/w24618) · [Giglio–Xiu (2021)](https://doi.org/10.1086/714090) · [MacroAnchor working paper](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7684104).

Independent research in a personal capacity. Original data remain subject to provider terms; no live performance or investment recommendation is implied.
