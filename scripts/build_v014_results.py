"""Rebuild v0.14 figures/derived summary from byte-verified exports (no network).
Preserves full-precision tables from the completed Equity and Rates runs.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
ROOT=Path(__file__).resolve().parents[1]
O=ROOT/'results/v014'; T=O/'tables'; F=O/'figures'; F.mkdir(exist_ok=True)
m=json.loads((O/'evidence/manifest.json').read_text())
for item in m['tables']:
    assert hashlib.sha256((O/item['published']).read_bytes()).hexdigest()==item['sha256'],item['published']
for item in m['notebooks'].values():
    assert hashlib.sha256((O/'evidence'/item['published']).read_bytes()).hexdigest()==item['published_sha256']
def read(p):return pd.read_csv(T/p)
def row(d,**kw):
    for k,v in kw.items():d=d[d[k]==v]
    assert len(d)==1,kw
    return d.iloc[0]
eq=read('equity/original_equity/scores.csv');fr=read('equity/funded_rates/scores.csv'); hold=read('equity/strict_holdout_scores.csv');tests=pd.concat([read('equity/original_equity_paired_tests.csv').assign(panel='original'),read('equity/funded_rates_paired_tests.csv').assign(panel='funded_rates'),read('equity/strict_holdout_paired_tests.csv').assign(panel='industry')],ignore_index=True);tests.to_csv(T/'equity_paired_all.csv',index=False)
rs=read('rates/rates_v014/matched_scores.csv');rf=read('rates/rates_v014/matched_by_factor.csv');rot=read('rates/rates_v09/rates_v09_common_sample/rates_v09_rotation.csv');g=read('equity/formation_full_refit_inference.csv').query('method=="GX" and latent_k==8');cal=read('rates/rates_v014/affine_calibration_audit.csv');bp=read('rates/rates_v014/bond_rppca_pricing_scores.csv')
fs=read('equity/original_equity/factor_scores.csv').query('scheme=="rolling" and model=="FF"');fs=fs.groupby('estimator').agg(n_factors=('factor','size'),pooled_monthly_rmse=('monthly_rmse',lambda x:np.sqrt(np.mean(x*x))),rmse_annualized_mean_bias=('bias_ann',lambda x:np.sqrt(np.mean(x*x)))).reset_index();assert (fs.n_factors==8).all();fs.to_csv(T/'equity_factor_forecast_summary.csv',index=False)
def score(d,m,e,s='rolling'):return float(row(d,scheme=s,model=m,estimator=e).mean_pricing_rmse_ann)
head=[]
for panel,label,b,c in [('original','FMB shrinkage',score(eq,'FF','FMB'),score(eq,'FF','FMB_SHRINK')),('funded_rates','joint Rates+RP12',score(fr,'FF','FMB_SHRINK'),score(fr,'FF_RP12_EXTRA','FMB_SHRINK')),('industry','GX latent',score(hold,'FF','FMB_SHRINK'),score(hold,'GX_LATENT','LATENT'))]:
    q=row(tests,panel=panel,comparison=label,block=12); assert np.isclose(q.benchmark_rmse_ann,b) and np.isclose(q.challenger_rmse_ann,c)
    head.append(dict(panel=panel,comparison=label,n_dates=q.n_dates,benchmark=b,challenger=c,relative_reduction_pct=100*(1-c/b),ci_low_gain=q.ci_low,ci_high_gain=q.ci_high,p=q.p,holm_p=q.holm_p))
pd.DataFrame(head).to_csv(T/'headline_equity_v014.csv',index=False)
rf.groupby(['horizon','model']).agg(mean_factor_r2=('oos_r2_total_vs_uncond','mean'),n_factors=('factor','size')).reset_index().to_csv(T/'rates_mean_factor_r2.csv',index=False)
cal.groupby('method').agg(n_refits=('status','size'),n_success=('status',lambda x:(x=='completed').sum()),median_yield_rmse_bp=('yield_rmse_bp','median'),max_yield_rmse_bp=('yield_rmse_bp','max'),median_Q_radius=('Q_radius','median')).reset_index().to_csv(T/'rates_affine_summary.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'text.color':'#20384b','axes.labelcolor':'#20384b','xtick.color':'#334155','ytick.color':'#334155','figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})
navy='#264b63';teal='#16817e';gray='#a6b3be';orange='#b35e3c';light='#e0e6ea'
def setup(title,subtitle,h=4.8,left=.17,bottom=.22):
    fig,ax=plt.subplots(figsize=(9.6,h));fig.subplots_adjust(left=left,right=.96,top=.77,bottom=bottom);fig.text(.055,.945,title,fontsize=17,fontweight='bold');fig.text(.055,.875,subtitle,fontsize=10,color='#526375');ax.set_axisbelow(True);return fig,ax
def save(fig,name,note):
    fig.text(.055,.045,note,fontsize=9,color='#526375');fig.savefig(F/(name+'.png'),dpi=180,bbox_inches='tight',pad_inches=.15);plt.close(fig)
def bars_horizontal(title,sub,labels,vals,name,note,unit,colors=None,h=5):
    fig,ax=setup(title,sub,h=h,left=.29,bottom=.19);b=ax.barh(range(len(vals)),vals,color=colors or [navy]*len(vals),height=.62);ax.set_yticks(range(len(vals)),labels);ax.invert_yaxis();ax.grid(axis='x',color=light);ax.set_xlabel(unit);ax.bar_label(b,fmt='%.3f',padding=4,fontsize=9);ax.set_xlim(0,max(vals)*1.20);save(fig,name,note)
# 1 original and cross-asset matched sample
labs=['FMB','Historical mean','FMB + shrinkage','+ RP12','+ Rates','+ RP12 + Rates','+ constrained RP']
vals=[100*score(eq,'FF','FMB'),100*score(eq,'HIST_ASSET_MEAN','MEAN'),100*score(eq,'FF','FMB_SHRINK'),100*score(fr,'FF_RP12','FMB_SHRINK'),100*score(fr,'FF_EXTRA','FMB_SHRINK'),100*score(fr,'FF_RP12_EXTRA','FMB_SHRINK'),100*score(eq,'FF_CRP11','FMB_SHRINK')]
bars_horizontal('Equity | rolling mean pricing','Original 50 evaluation portfolios · Jan 2012–Sep 2026 · 177 months',labs,vals,'equity_pricing','Source: v0.14 exports. All paired mean-pricing improvements remain statistically inconclusive.','Annualized mean pricing RMSE (%)',[navy,gray,teal,gray,gray,teal,teal],5.4)
# 2 all predeclared tests of core and cross-asset on 12-month block
q=tests.query('block==12 and panel!="industry"').copy();q['label']=q.comparison.replace({'FMB shrinkage':'Shrinkage vs FMB','versus historical mean':'Shrinkage vs historical mean','CRP11 increment':'Constrained RP addition','joint Rates+RP12':'Rates + RP12 addition','Rates only':'Rates only addition','RP12 only':'RP12 only addition'})
fig,ax=setup('Equity | uncertainty of pricing improvements','Paired date-block bootstrap · 12-month blocks · gain = benchmark minus challenger',5.3,left=.30,bottom=.19)
x=q.gain_ann.to_numpy()*1e4;lo=q.ci_low.to_numpy()*1e4;hi=q.ci_high.to_numpy()*1e4;ax.errorbar(x,np.arange(len(q)),xerr=[x-lo,hi-x],fmt='o',color=teal,capsize=4);ax.axvline(0,color=gray,ls='--');ax.set_yticks(range(len(q)),q.label);ax.invert_yaxis();ax.grid(axis='x',color=light);ax.set_xlabel('Annualized pricing RMSE improvement (bp)');save(fig,'equity_bootstrap','95% percentile intervals, conditional on fitted paths. All include zero; see 6/12/24-month tests in tables.')
# 3 industry comparison all models
q=hold.sort_values('mean_pricing_rmse_ann'); labels=[{'GX_LATENT':'GX latent','LP_LATENT':'LP latent','HIST_ASSET_MEAN':'Historical mean'}.get(r.model,('FF/AQR' if r.model=='FF' else 'FF/AQR + RP')+' / '+r.estimator.replace('FMB_SHRINK','shrinkage').replace('GMM_REG','GMM reg.')) for r in q.itertuples()]
bars_horizontal('Equity | separate pricing and validation universes','50 discovery style portfolios · 49 industry portfolios · Jan 2016–Sep 2026',labels,100*q.mean_pricing_rmse_ann.to_numpy(),'equity_industry_holdout','Industry portfolios may share constituents with discovery. GX vs shrinkage: nominal bootstrap p = 0.266.','Annualized mean pricing RMSE (%)',[teal if v=='GX latent' else gray if v=='Historical mean' else navy for v in labels],6.6)
# 4 risk prices
fig,ax=setup('Equity | observed factor risk prices','GX-style three-pass · 8 latent directions · formation through 2005 · 399 full refits',5.5,left=.12,bottom=.19);x=g.price_ann.to_numpy()*100;lo=g.ci_low_ann.to_numpy()*100;hi=g.ci_high_ann.to_numpy()*100;ax.errorbar(x,np.arange(len(g)),xerr=[x-lo,hi-x],fmt='o',color=teal,capsize=4);ax.set_yticks(range(len(g)),g.factor);ax.invert_yaxis();ax.axvline(0,color=gray,ls='--');ax.grid(axis='x',color=light);ax.set_xlabel('Annualized price of risk (%)');save(fig,'equity_gx_risk_prices','Nominal 95% bootstrap intervals; in-formation estimates, not forward traded returns or weak-ID robust inference.')
# 5 full common rates matrix: preserve extreme negative values without flattening useful rows
order=['CARRY_ONLY','FB','CP','DIRECT_FB','DIRECT_CP','MACROANCHOR_SIGNAL','MACROANCHOR_CPI_LAG2','BASE_STATE','FB_STATE','CP_STATE','ACM','YIELD_Q'];names=['Carry-only','Fama–Bliss','Cochrane–Piazzesi','Direct FB','Direct CP','MacroAnchor','MacroAnchor (CPI lag 2)','Macro state','FB + state','CP + state','ACM-style','Affine constant risk price']
mat=rs.pivot(index='model',columns='horizon',values='pooled_oos_r2_total_vs_uncond').loc[order,[3,6,12]].to_numpy()*100
fig,ax=setup('Rates | matched total-return forecast skill','Same funded Level / Slope / Curvature portfolios · 170 / 166 / 155 dates',7.0,left=.30,bottom=.15);im=ax.imshow(mat,aspect='auto',cmap='RdBu',norm=TwoSlopeNorm(vmin=-40,vcenter=0,vmax=20));ax.set_yticks(range(len(names)),names);ax.set_xticks(range(3),['3M','6M','12M']);
for i in range(len(names)):
    for j in range(3):ax.text(j,i,f'{mat[i,j]:+.2f}%',ha='center',va='center',color='white' if mat[i,j]<-27 or mat[i,j]>15 else '#20384b',fontsize=10)
save(fig,'rates_matched_forecasts','Pooled OOS R² vs unconditional. Color clipped at −40%/+20%; annotations show actual values.')
# 6 12M by factor (all methods, explicit numbers)
mat=rf.query('horizon==12').pivot(index='model',columns='factor',values='oos_r2_total_vs_uncond').loc[order,['Level','Slope','Curvature']].to_numpy()*100
fig,ax=setup('Rates | factor-specific forecast skill at 12M','Common 155 origins · each factor scored against its own unconditional benchmark',7,left=.30,bottom=.15);ax.imshow(mat,aspect='auto',cmap='RdBu',norm=TwoSlopeNorm(vmin=-70,vcenter=0,vmax=70));ax.set_yticks(range(len(names)),names);ax.set_xticks(range(3),['Level','Slope','Curvature'])
for i in range(len(names)):
    for j in range(3):ax.text(j,i,f'{mat[i,j]:+.1f}%',ha='center',va='center',color='white' if abs(mat[i,j])>45 else '#20384b',fontsize=10)
save(fig,'rates_factor_forecasts_12m','Individual R² values are not pooled R². Color clipped at ±70%; no ex-post model-selection claim.')
# 7 factor representation
q=bp.set_index('model');keys=['HIST_ASSET_MEAN','YIELD_PCA_SHRINK','RETURN_PCA_SHRINK','RETURN_RP_PCA_SHRINK'];vals=100*q.loc[keys].mean_pricing_rmse_ann.to_numpy();bars_horizontal('Rates | pricing by factor representation','Nine maturities · matched temporal sample · 166 dates',['Historical mean','Yield PCA + shrinkage','Return PCA + shrinkage','Return RP-PCA + shrinkage'],vals,'rates_factor_pricing','No independent maturity holdout; no inference of superior expected returns from these point estimates.','Annualized mean pricing RMSE (%)',[gray,navy,teal,navy])
# 8 rotation all families
order2=['UNCONDITIONAL','CARRY_ONLY','BASE_STATE','FB','FB_STATE','CP','CP_STATE','DIRECT_FB','DIRECT_CP'];mat=rot.pivot(index='model',columns='horizon',values='Sharpe').loc[order2,[3,6,12]].to_numpy();fig,ax=setup('Rates | realized common-sample rotation','v0.9 strategy grid · 5 bp trading-cost assumption · new affine/MacroAnchor models not traded',6.2,left=.25,bottom=.15);ax.imshow(mat,aspect='auto',cmap='RdBu',norm=TwoSlopeNorm(vmin=-.3,vcenter=0,vmax=.3));ax.set_yticks(range(len(order2)),['Unconditional','Carry-only','Macro state','FB','FB + state','CP','CP + state','Direct FB','Direct CP']);ax.set_xticks(range(3),['3M','6M','12M'])
for i in range(len(order2)):
    for j in range(3):ax.text(j,i,f'{mat[i,j]:+.3f}',ha='center',va='center',color='white' if abs(mat[i,j])>.18 else '#20384b')
save(fig,'rates_rotation','Reported Sharpe. 12M macro-state advantage is not statistically significant; no demonstrated timing alpha.')
print('Verified',len(m['tables']),'original exports; generated',len(list(F.glob('*.png'))),'figures and 5 derived tables.')
