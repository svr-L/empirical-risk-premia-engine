"""Build focused v0.14 research entry point and self-contained Colab variants.
Run from repo root. Historical evidence notebooks are never rewritten.
"""
from pathlib import Path
import base64, io, zipfile
import nbformat as nb
ROOT=Path(__file__).resolve().parents[1]
N=ROOT/'notebooks'

def md(s):return nb.v4.new_markdown_cell(s)
def code(s):return nb.v4.new_code_cell(s)

def make_equity():
    n=nb.v4.new_notebook(cells=[md('''# Equity — scientific consolidation · ERP 0.14
**Two distinct experiments:** reproduce the v0.13 comparisons (same design, original data vintages needed for exact numerical parity); then price a less-overlapping industry validation universe using prices estimated only from discovery assets. The 49 industry portfolios are a mutually exclusive industry partition at each formation, but their stocks can overlap the characteristic portfolios and FF construction. This is not CRSP stock-level validation. Retrospective OOS is not a new independent confirmation sample.
All reported risk prices and means use monthly decimal excess returns. No new parameter selection using evaluation outcomes.'''),code('''from pathlib import Path
import sys
import numpy as np
import pandas as pd
from IPython.display import display
roots=[Path.cwd(),*Path.cwd().parents,Path('/content/empirical-risk-premia-engine')]
REPO=next((p for p in roots if (p/'src/erp/__init__.py').exists()),None)
if REPO is None: raise RuntimeError('Clone/extract repository first, or use standalone Colab notebook.')
sys.path.insert(0,str(REPO/'src'))
for m in list(sys.modules):
    if m=='erp' or m.startswith('erp.'): del sys.modules[m]
from erp import (__version__,EquityData,analyze_equity_residuals,analyze_equity_v012,constrained_rp_rolling,analyze_dynamic_premia,RatesData,RatesPremiaEngine,load_rates_factor_returns,paired_pricing_tests,full_refit_inference,lp_fit,strict_equity_horse_race)
from erp.equity_extensions import _aligned
from erp.data import load_french_monthly
assert __version__=='0.14.0'
print('ERP',__version__)'''),md('''## 1. Configuration and market data
Use the historical cutoff for comparability. Original AQR workbook and French ZIP fallbacks may be placed in the cache/configuration; do not synthesize missing histories. Funded Rates can be loaded from the exact previous ERP export, or reconstructed from original Fed curve/funding files. If unavailable, the funded Rates comparison is explicitly marked incomplete.'''),code('''AS_OF='2026-10-31'; TRAIN_END='2005-12-31'; MODEL='FF6_BAB_QMJ'
CACHE=Path('erp_cache'); OUT=Path('erp_equity_v014_results'); OUT.mkdir(exist_ok=True,parents=True)
AQR_PATHS={}; RATES_FACTORS_CSV=None; RATES_CURVE_PATH=None; RATES_FUNDING_PATH=None
BOOT_DRAWS=1999; REFIT_DRAWS=399
DISC=('SIZE_BM_25','INDUSTRY_30','SIZE_MOM_25'); VALID=('SIZE_OP_25','SIZE_INV_25')
# Optional independent stock/portfolio panel, wide CSVs of monthly decimal total returns.
# User must supply genuine historical membership and delisting-aware returns.
EXTERNAL_DISCOVERY_CSV=None; EXTERNAL_HOLDOUT_CSV=None
data=EquityData.from_public_sources(cache_dir=CACHE,aqr=True,aqr_paths=AQR_PATHS)
print('Observed factors and portfolio coverage:',data.factors(MODEL)[0].index.max(),[(k,v.shape) for k,v in data.universes.items()])'''),md('''## 2. v0.13 comparison on the original 80/50 universe
Retain all original rolling RP/CRP candidate families to reproduce the Equity common calendar. The funded-Rates panel keeps only RP0/RP12 as in v0.13. Paired inference concerns **annualized RMSE of mean forecast errors**, not monthly forecast RMSE. Report both, with 6/12/24-month block sensitivity and Holm correction within each predeclared panel/block. Bootstrap holds fitted forecasts fixed; not full selection-adjusted inference over the prior research history.'''),code('''base=analyze_equity_residuals(data,model=MODEL,discovery_universes=DISC,validation_universes=VALID,train_end=TRAIN_END,as_of=AS_OF,n_pcs=5)
f,d,y,_=_aligned(data,base)
old=analyze_equity_v012(data,base,formation_window=120,rebalance_months=12,n_pcs=3,gammas=(0.,12.))
crp,diag,w=constrained_rp_rolling(data,base,window=120,step=12,k=3,gammas=(-1.,11.))
rp=pd.concat([old.rolling_returns,crp],axis=1)
print('Original rolling factors:',list(rp))
res=analyze_dynamic_premia(f,rp,y,d,as_of=AS_OF,window=72,min_train=60,step=3,k=8,draws=399)
res.export(OUT/'original_equity'); display(res.scores.round(6))
comparisons=[('FMB shrinkage',('rolling','FF','FMB'),('rolling','FF','FMB_SHRINK')),('versus historical mean',('rolling','HIST_ASSET_MEAN','MEAN'),('rolling','FF','FMB_SHRINK')),('CRP11 increment',('rolling','FF','FMB_SHRINK'),('rolling','FF_CRP11','FMB_SHRINK'))]
tests=paired_pricing_tests(res.forecasts,comparisons,draws=BOOT_DRAWS);tests.to_csv(OUT/'original_equity_paired_tests.csv',index=False);display(tests.round(6));display(res.factor_scores.query("scheme=='rolling' and model=='FF'").round(5))
del res'''),code('''funded_status='not estimated'
try:
    if RATES_FACTORS_CSV:
        rates_f=load_rates_factor_returns(RATES_FACTORS_CSV)
    else:
        for pattern,var in [('feds200533*.csv','RATES_CURVE_PATH'),('FEDFUNDS*.csv','RATES_FUNDING_PATH')]:
            hits=sorted(Path('/content').glob(pattern)) if Path('/content').exists() else []
            if hits and globals()[var] is None: globals()[var]=str(hits[-1])
        rd=RatesData.from_fred(cache_dir=CACHE,curve_source='board',local_curve_path=RATES_CURVE_PATH,local_fedfunds_path=RATES_FUNDING_PATH)
        re=RatesPremiaEngine(rd);re.fit(as_of=AS_OF);rates_f=re.factor_returns.add_prefix('XA_RATES_')
    xa=analyze_dynamic_premia(f,old.rolling_returns,y,d,extras=rates_f,extra_traded=True,as_of=AS_OF,window=72,min_train=60,step=3,k=8,draws=399)
    xa.export(OUT/'funded_rates'); display(xa.scores.round(6));
    cmp=[('joint Rates+RP12',('rolling','FF','FMB_SHRINK'),('rolling','FF_RP12_EXTRA','FMB_SHRINK')),('Rates only',('rolling','FF','FMB_SHRINK'),('rolling','FF_EXTRA','FMB_SHRINK')),('RP12 only',('rolling','FF','FMB_SHRINK'),('rolling','FF_RP12','FMB_SHRINK'))]
    xt=paired_pricing_tests(xa.forecasts,cmp,draws=BOOT_DRAWS);xt.to_csv(OUT/'funded_rates_paired_tests.csv',index=False);display(xt.round(6));display(xa.factor_scores.query("scheme=='rolling' and model=='FF_RP12_EXTRA'").round(5));funded_status='completed';del xa
except (ConnectionError,FileNotFoundError,ValueError,RuntimeError) as e:
    print('Funded Rates comparison NOT estimated:',e);funded_status=str(e)
(OUT/'funded_rates_status.txt').write_text(funded_status)'''),md('''## 3. Alternative validation universe and stricter separation of pricing assets
Default: Size–Value + Size–Momentum (50 discovery portfolios), 49 French industry portfolios for validation. No industry portfolios enter discovery. Industry constituents may overlap style portfolios. Under this design, pricing uses discovery returns only; holdout pre-origin data estimate exposure, not risk prices. The optional external CSVs must have disjoint column identifiers and documented point-in-time universes, not surviving-stock backfills.'''),code('''if (EXTERNAL_DISCOVERY_CSV is None)!=(EXTERNAL_HOLDOUT_CSV is None): raise ValueError('Provide both external panels or neither')
if EXTERNAL_DISCOVERY_CSV:
    def raw(path):
        p=pd.read_csv(path,index_col=0,parse_dates=True).sort_index();p.index=p.index+pd.offsets.MonthEnd(0)
        if p.index.has_duplicates or p.columns.has_duplicates:raise ValueError('Duplicate date or asset identifier')
        return p.astype(float)
    dd=raw(EXTERNAL_DISCOVERY_CSV); yy=raw(EXTERNAL_HOLDOUT_CSV)
    if set(dd)&set(yy):raise ValueError('External discovery/holdout labels overlap')
    data.universes.update(EXTERNAL_DISC=dd,EXTERNAL_VALID=yy);new_disc=('EXTERNAL_DISC',);new_valid=('EXTERNAL_VALID',)
else:
    data.universes['INDUSTRY_49']=load_french_monthly('INDUSTRY_49',CACHE)
    new_disc=('SIZE_BM_25','SIZE_MOM_25');new_valid=('INDUSTRY_49',)
new=analyze_equity_residuals(data,model=MODEL,discovery_universes=new_disc,validation_universes=new_valid,train_end=TRAIN_END,as_of=AS_OF,n_pcs=3)
f2,d2,y2,tr2=_aligned(data,new)
rp2,diag2,w2=constrained_rp_rolling(data,new,window=120,step=12,k=3,gammas=(11.,))
diag2.to_csv(OUT/'industry_rp_formation.csv',index=False);w2.to_csv(OUT/'industry_rp_weights.csv');rp2.to_csv(OUT/'industry_rp_returns.csv')
print('Alternative panel:',d2.shape,y2.shape)'''),md('''## 4. FMB, normalized two-step GMM, LP moment estimator and GX
Run the complete refit bootstrap on a **long formation sample** ending in 2005, not a 72-month window. GX uses discovery returns in both factor extraction and latent-price estimation. The GMM moment covariance profiles the estimated factor mean, with a separate regularized variant. Unregularized J statistic is asymptotic and only a diagnostic under strong identification and full rank; no J p-value for penalized weighting. The full-refit block bootstrap re-estimates each step but is not published weak-factor robust GX inference. LP is the balanced-panel mean-penalty objective, not a replication of missing-data/large-panel asymptotics.'''),code('''g=[]
for k in (5,8,12):
    q=full_refit_inference(d2.loc[tr2],y2.loc[tr2],f2.loc[tr2],k=k,draws=REFIT_DRAWS,block=12);q['latent_k']=k;g.append(q)
g=pd.concat(g,ignore_index=True);g.to_csv(OUT/'formation_full_refit_inference.csv',index=False);display(g.round(6))
lp=[]
for gamma in (-1.,0.,11.):
    a=lp_fit(d2.loc[tr2],k=5,gamma=gamma);lp.append({'gamma':gamma,'formation_pricing_rmse_ann':12*a['pricing_rmse'],'objective':a['objective']})
display(pd.DataFrame(lp));pd.DataFrame(lp).to_csv(OUT/'lp_formation_objective.csv',index=False)'''),md('''## 5. Strict common-calendar horse race
Risk-price fitting uses 120-calendar-month rolling windows; quarterly refit. Begin after enough genuine rolling RP returns exist. All candidates must succeed at each refit; failed refits are logged, and all candidates for that block are excluded. Compare FMB/GMM, regularized variants, centered PCA/GX latent pricing, unconstrained LP and historical holdout mean. The last is deliberately allowed to use past holdout means as a competitive forecast benchmark.'''),code('''fc,score,refits=strict_equity_horse_race(f2,rp2,d2,y2,window=120,step=3,as_of=AS_OF,k=5)
fc.to_csv(OUT/'strict_holdout_forecasts.csv',index=False);score.to_csv(OUT/'strict_holdout_scores.csv',index=False);refits.to_csv(OUT/'strict_holdout_refits.csv',index=False);display(score.round(6));display(refits.status.value_counts())
base_key=('rolling','FF','FMB_SHRINK')
cs=[('shrink',('rolling','FF','FMB'),base_key),('RP increment',base_key,('rolling','FF_RP','FMB_SHRINK')),('GMM',base_key,('rolling','FF','GMM')),('GMM regularized',base_key,('rolling','FF','GMM_REG')),('GX latent',base_key,('rolling','GX_LATENT','LATENT')),('LP latent',base_key,('rolling','LP_LATENT','LATENT')),('historical mean',('rolling','HIST_ASSET_MEAN','MEAN'),base_key)]
st=paired_pricing_tests(fc,cs,draws=BOOT_DRAWS);st.to_csv(OUT/'strict_holdout_paired_tests.csv',index=False);display(st.round(6))'''),md('''## 6. Export and interpretation
The archived v0.13 results are retained. The new comparison is retrospective and uses a different asset partition and a shorter matched period; no automatic equivalence to the headline metric. Inspect rank, J and coverage before interpreting premia. Download the ZIP containing all raw score and inference exports, not just the notebook.'''),code('''import shutil
from IPython.display import FileLink
path=shutil.make_archive(str(OUT),'zip',OUT);print('Exported:',path);display(FileLink(path))''')]);return n

def extend_rates():
    p=N/'02_rates_bond_premia.ipynb';n=nb.read(p,as_version=4)
    if any('Affine P/Q' in c.source for c in n.cells if c.cell_type=='markdown'):return n
    n.cells[0].source=n.cells[0].source.replace('# Treasury rates — funded factors & conditional bond premia','# Treasury rates — funded factors, conditional bond premia and affine pricing · ERP 0.14')
    n.cells[1].source=n.cells[1].source.replace('0.13.0','0.14.0')
    n.cells[3].source=n.cells[3].source.replace("OUT_DIR=Path('erp_v09_output')","OUT_DIR=Path('erp_rates_v014_output')")+'''\n# Original uploaded data, when already present. The macro content is validated before selection.\nfor pattern,var in [('feds200533*.csv','BOARD_CSV_PATH'),('FEDFUNDS*.csv','FEDFUNDS_CSV_PATH')]:\n    candidates=sorted(Path('/content').glob(pattern)) if Path('/content').exists() else []\n    if candidates and globals()[var] is None:globals()[var]=str(candidates[-1])\nif MACRO_CSV_PATH is None and Path('/content').exists():\n    for p in sorted(Path('/content').glob('fredgraph*')):\n        if p.suffix.lower() not in ('.csv','.zip'):continue\n        try:\n            load_macro_panel(cache_dir=CACHE_DIR,source='local',path=p,as_of=AS_OF)\n            MACRO_CSV_PATH=str(p);MACRO_SOURCE='local';print('Validated original Rates macro:',p);break\n        except (ValueError,OSError):pass\n'''
    n.cells.extend([md('''## 10 — Affine P/Q models: return-regression ACM adaptation vs constant-risk-price Q fit
A trailing 120-month PCA of yield **levels** supplies pricing states (distinct from the standardized yield-change risk decomposition). Fit the physical VAR, the monthly log FEDFUNDS gross rate as short-rate proxy, and the ACM three regressions on aged zero-coupon log excess returns. Recursively price bonds under Q; independently fit a restricted Q drift to yields, with Phi_Q=Phi_P. Neither model is an exact NY Fed ACM replication: interpolated Kim–Wright returns and cash proxy differ, and bias correction is not implemented. Instability is logged, not clipped. Forecast arithmetic holding-period returns with Gaussian Jensen terms using observed entry prices and model horizon prices; fund with modeled log cash accrual. Annualized model term premium is fitted Q yield minus physical expected average log short rate (includes convexity); keep observed fit error separate.'''),code('''from erp import (rolling_affine_forecasts,rates_rppca,rates_rp_pricing,matched_affine_comparison,macroanchor_forecasts,build_transferred_signal)
from erp.rates_affine import fit_affine,term_premium_decomposition
out14=OUT_DIR/'rates_v014';out14.mkdir(parents=True,exist_ok=True)
affine,affine_diag=rolling_affine_forecasts(rates,horizons=HORIZONS,window=120,step=12)
affine.to_csv(out14/'affine_forecasts.csv',index=False);affine_diag.to_csv(out14/'affine_calibration_audit.csv',index=False);display(affine_diag.tail(12).round(6));display(affine_diag.groupby(['method','status']).size())'''),md('''## 11 — MacroAnchor: original HW source, transferred to the same zero curve
The author's original `build_anchor`, `fit_hw`, `vas_B`, `vas_yield`, and `expanding_hw_tp` functions are extracted from original notebook 08 in the 14 November archive. The included hash-matched US frozen panel supplies TB3MS and CPI only; ERP Kim–Wright yields remain the pricing/return target. Compare the original anchor configuration and the conservative CPI-lag-2 sensitivity. The frozen CPI vintage is revised, not real-time ALFRED. No CMT-to-zero substitution; no assertion that the paper's headline performance is replicated. Use expanding regression on each tenor's H-month simple excess return, labels complete by origin; then project onto identical funded weights.'''),code('''panel=REPO/'data/reference/paper_config_monthly_panel.csv'; ma=[]
for lag,name in [(0,'MACROANCHOR_SIGNAL'),(2,'MACROANCHOR_CPI_LAG2')]:
    signal,diag_ma=build_transferred_signal(rates.zero_curve_sample,panel,cpi_lag=lag)
    signal.to_csv(out14/(name+'_signal.csv'));diag_ma.to_csv(out14/(name+'_fit.csv'))
    pr=macroanchor_forecasts(signal,rates,research,horizons=HORIZONS,min_train=MIN_TRAIN)
    if len(pr):pr['method']=name;ma.append(pr)
    print(name,'signal dates',len(signal),'forecast rows',len(pr))
challengers=pd.concat([affine,*ma],ignore_index=True)
challengers.to_csv(out14/'all_challenger_forecasts.csv',index=False)
matched,byf,loss,tests,coverage=matched_affine_comparison(research,v09,challengers,draws=999)
for name,tab in [('matched_scores',matched),('matched_by_factor',byf),('matched_loss_by_date',loss),('matched_tests_vs_FB',tests),('challenger_coverage',coverage)]:tab.to_csv(out14/(name+'.csv'),index=False)
print('Coverage before strict intersection');display(coverage);print('Common total excess-return forecast scores');display(matched.round(6));print('Paired inference versus Fama–Bliss');display(tests.round(6))'''),md('''## 12 — Bond-return PCA vs RP-PCA
Extract factors from realized **bond excess returns**, not changes in yields. Gross-one funded weights are formed from trailing 120 months and applied to subsequent monthly returns; align loadings using previous estimates. Compare centered PCA and mean-pricing-penalized RP-PCA, with HAC mean/alpha and Holm correction versus funded yield PCs. Compare temporal mean pricing errors across the original nine tenors. There is no independent cross-sectional asset universe here: these factors and assets share the same bonds. No claim that all PCs are distinct structural priced risks.'''),code('''rpr,rpw=rates_rppca(rates,window=120,step=12,k=3,gammas=(-1.,11.));rpr.to_csv(out14/'bond_rppca_returns.csv');rpw.to_csv(out14/'bond_rppca_weights.csv')
prem,pricing_scores,pricing_fc=rates_rp_pricing(rates,rpr,window=120,step=12)
prem.to_csv(out14/'bond_rppca_premia.csv',index=False);pricing_scores.to_csv(out14/'bond_rppca_pricing_scores.csv',index=False);pricing_fc.to_csv(out14/'bond_rppca_pricing_forecasts.csv',index=False)
display(prem.round(6));display(pricing_scores.round(6))'''),md('''## 13 — Export all evidence
The v0.9 rotation grid (original models, costs) is preserved. New affine and MacroAnchor challengers are forecast/pricing comparisons only, not additional realized trading backtests. Keep the v0.9 common-sample results separate from the intersection including the new challengers. Download all results to allow paired inference and audit.'''),code('''import shutil
from IPython.display import FileLink
path=shutil.make_archive(str(OUT_DIR),'zip',OUT_DIR);print('Exported:',path);display(FileLink(path))''')]);return n

def portable(n,name):
    # Embedded source and original frozen input; no stale repo dependency.
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted((ROOT/'src').rglob('*.py')):z.write(p,p.relative_to(ROOT))
        p=ROOT/'data/reference/paper_config_monthly_panel.csv';z.write(p,p.relative_to(ROOT))
    payload=base64.b64encode(buffer.getvalue()).decode()
    init=code('''# ERP 0.14 standalone: embedded source and exact MacroAnchor frozen panel.
import base64, io, zipfile, sys
from pathlib import Path
REPO=Path('/content/erp_v014_runtime') if Path('/content').exists() else Path('erp_v014_runtime').resolve()
REPO.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode('''+repr(payload)+''')),'r') as z:z.extractall(REPO)
sys.path.insert(0,str(REPO/'src'))
for key in list(sys.modules):
    if key=='erp' or key.startswith('erp.'):del sys.modules[key]
print('Embedded ERP source:',REPO)''')
    clone=nb.from_dict(n.copy());clone.cells=list(n.cells)
    # retain imports/assert, remove lookup/reset to use embedded root
    boot=clone.cells[1].source
    a=boot.index('roots') if 'roots' in boot else -1
    b=boot.index('from erp import',a) if a>=0 else -1
    if a<0:raise ValueError('Missing source lookup in first code cell')
    clone.cells[1]=code(boot[:a]+boot[b:]);clone.cells.insert(1,init)
    p=ROOT/'notebooks'/'portable';p.mkdir(exist_ok=True);nb.write(clone,p/name);return p/name

if __name__=='__main__':
    # Current standard/Equity notebook entry points remain available.
    for name in ('01_equity_factor_discovery_and_pricing.ipynb','03_equity_standard_benchmarks.ipynb'):
        p=N/name;n=nb.read(p,as_version=4);n.cells[1].source=n.cells[1].source.replace('0.13.0','0.14.0');nb.write(n,p)
    e=make_equity();r=extend_rates();nb.write(e,N/'04_equity_consolidation.ipynb');nb.write(r,N/'02_rates_bond_premia.ipynb')
    for n,name in [(e,'Equity_Consolidation_v0_14_PORTABLE.ipynb'),(r,'Rates_Consolidation_v0_14_PORTABLE.ipynb')]:print(portable(n,name))
