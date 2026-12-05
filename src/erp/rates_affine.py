"""Treasury affine P/Q challengers, rolling RP-PCA and matched H-month forecasts.
ACM-style regression using Kim-Wright yields and FEDFUNDS funding, not official NY Fed ACM.
Monthly states extracted at each formation, annual yields in decimals.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from .rates import FACTOR_NAMES
from .rates_research import build_horizon_zero_coupon_data
from .equity_v013 import rp_basis


def _affine_coeff(mu,phi,S,d0,d1,nmax=120):
    a=np.zeros(nmax+1);b=np.zeros((nmax+1,len(mu)))
    for n in range(nmax):
        a[n+1]=a[n]+b[n]@mu+.5*b[n]@S@b[n]-d0
        b[n+1]=phi.T@b[n]-d1
    return a,b


def _stable(phi):return np.max(np.abs(np.linalg.eigvals(phi)))<1


def fit_affine(z, cash, k=3, method='ACM'):
    """ACM three regressions or restricted Q yield fit, common P VAR.
    Short rate uses observed monthly funding log gross, not a 1M zero yield.
    ACM return regressions use interpolated aged zero prices, common residual variance.
    Q yield-fit challenger imposes Phi_Q=Phi_P (constant risk prices) and fits drift.
    """
    z=z.dropna();cash=cash.reindex(z.index);p=pd.concat([z,cash.rename('cash')],axis=1).dropna()
    if len(p)<60 or not np.all(np.diff(p.index.to_period('M').asi8)==1):raise ValueError('Affine training requires >=60 contiguous months')
    z=p[z.columns]; y=z.to_numpy(); center=y.mean(0); _,_,v=np.linalg.svd(y-center,full_matrices=False); L=v[:k].T; raw=(y-center)@L; scale=raw.std(0); X=raw/scale
    if np.any(scale<1e-10):raise ValueError('rank deficient curve states')
    Z=np.column_stack([np.ones(len(X)-1),X[:-1]]); coef=np.linalg.lstsq(Z,X[1:],rcond=None)[0]; mu=coef[0]; phi=coef[1:].T; innovations=X[1:]-Z@coef; S=innovations.T@innovations/len(innovations)
    if not _stable(phi):raise ValueError('Unstable physical VAR; no silently clipped eigenvalues')
    # cash[t] = annual funding at month end known at origin; model log monthly gross
    c=np.log1p(p.cash.to_numpy()/12); delta=np.linalg.lstsq(np.column_stack([np.ones(len(X)),X]),c,rcond=None)[0]; d0,d1=delta[0],delta[1:]
    m=np.arange(2,11); rem=m-1/12
    aged=np.vstack([np.interp(rem,np.arange(1,11),v) for v in y[1:]])
    rx=-aged*rem+y[:-1,1:]*m-c[:-1,None]
    design=np.column_stack([np.ones(len(innovations)),innovations,X[:-1]])
    cf=np.linalg.lstsq(design,rx,rcond=None)[0]; a=cf[0]; B=cf[1:1+k].T; C=cf[1+k:].T; err=rx-design@cf; sigma2=np.mean(err**2)
    if np.linalg.matrix_rank(B)<k:raise ValueError('ACM beta rank deficiency')
    lam0=np.linalg.lstsq(B,a+.5*(np.einsum('ij,jk,ik->i',B,S,B)+sigma2),rcond=None)[0];lam1=np.linalg.lstsq(B,C,rcond=None)[0]
    muq=mu-lam0; phiq=phi-lam1
    if method=='YIELD_Q':
        # Constant price of risk challenger: Phi_Q=Phi_P, drift estimated by
        # linear least squares on the training yield panel. In this restriction
        # the yield intercept is affine in mu_Q; no optimizer instability.
        mats=np.arange(12,121,12); phiq=phi.copy()
        base_a,bq=_affine_coeff(np.zeros(k),phiq,S,d0,d1)
        design=[]
        for j in range(k):
            v=np.zeros(k);v[j]=1.;aj,_=_affine_coeff(v,phiq,S,d0,d1)
            design.append(-(aj[mats]-base_a[mats])/(mats/12))
        design=np.column_stack(design)
        base=-(base_a[mats]+X@bq[mats].T)/(mats/12)
        muq=np.linalg.lstsq(design,(y-base).mean(0),rcond=None)[0]
    elif method!='ACM':raise ValueError(method)
    if not _stable(phiq):raise ValueError('Unstable Q VAR')
    aq,bq=_affine_coeff(muq,phiq,S,d0,d1); mats=np.arange(12,121,12); fit=-(aq[mats]+X@bq[mats].T)/(mats/12)
    return dict(center=center,L=L,scale=scale,mu=mu,phi=phi,S=S,d0=d0,d1=d1,muq=muq,phiq=phiq,aq=aq,bq=bq,lambda0=mu-muq,lambda1=phi-phiq,yield_rmse_bp=1e4*np.sqrt(np.mean((fit-y)**2)),beta_condition=np.linalg.cond(B),P_radius=np.max(abs(np.linalg.eigvals(phi))),Q_radius=np.max(abs(np.linalg.eigvals(phiq))))


def affine_forecast(model, curve, h):
    """Conditional arithmetic excess returns: E[P(t+H)/P(t)]-E[cash gross].
    Physical Gaussian VAR; model prices at horizon, actual entry prices.
    Cash modeled as exp(sum fitted monthly log funding); no Jensen omission.
    """
    q=model; x=(np.asarray(curve)-q['center'])@q['L']/q['scale']; mu=q['mu'];phi=q['phi'];S=q['S'];d0=q['d0'];d1=q['d1'];k=len(mu)
    # Augmented state [X, accumulated log cash]. Cash accrues at beginning of each month.
    A=np.zeros((k+1,k+1));A[:k,:k]=phi;A[-1,:k]=d1;A[-1,-1]=1;u=np.r_[mu,d0];V=np.zeros_like(A);V[:k,:k]=S
    m=np.r_[x,0.]; C=np.zeros_like(A)
    for _ in range(h):m=A@m+u;C=A@C@A.T+V
    n=np.arange(24,121,12); remaining=n-h; a=q['aq'][remaining];b=q['bq'][remaining]; logp0=-(n/12)*np.asarray(curve)[1:]; gross=np.exp(a+b@m[:k]+.5*np.einsum('ij,jk,ik->i',b,C[:k,:k],b)-logp0);cash=np.exp(m[-1]+.5*C[-1,-1]);
    return gross-cash


def rolling_affine_forecasts(rates, horizons=(3,6,12),window=120,step=12):
    z=rates.zero_curve_sample; cash=rates.data.fedfunds; rows=[]; diag=[]
    for i in range(window-1,len(z),step):
        for method in ('ACM','YIELD_Q'):
            try:q=fit_affine(z.iloc[i-window+1:i+1],cash,k=3,method=method)
            except (ValueError,np.linalg.LinAlgError,OverflowError) as e:diag.append(dict(formation=z.index[i],method=method,status=str(e)));continue
            tp=term_premium_decomposition(q,z.iloc[i]); last=tp.iloc[-1]; diag.append(dict(formation=z.index[i],method=method,status='completed',**{k:q[k] for k in ('yield_rmse_bp','beta_condition','P_radius','Q_radius')},term_premium_10y=last.term_premium_model,expected_short_10y=last.expected_short_P,yield_fit_residual_10y=last.yield_fit_residual,lambda0_norm=float(np.linalg.norm(q['lambda0'])),lambda1_norm=float(np.linalg.norm(q['lambda1']))))
            for j in range(i,min(i+step,len(z))):
                t=z.index[j]
                for h in horizons:
                    if j+h>=len(z):continue
                    pred=affine_forecast(q,z.iloc[j],h)
                    if not np.isfinite(pred).all():continue
                    for factor in FACTOR_NAMES:
                        w=rates.mimic_weights_panel[factor]
                        if t not in w.index:continue
                        v=w.loc[t].reindex([f'ZC{m}Y' for m in range(2,11)])
                        rows.append(dict(date=t,factor=factor,method=method,horizon=h,formation=z.index[i],total_mean_h=float(v@pred)))
    return pd.DataFrame(rows),pd.DataFrame(diag)


def rates_rppca(rates, window=120,step=12,k=3,gammas=(-1.,11.)):
    """LP objective on actual bond excess returns (not yield changes). Funded gross-one FMP.
    Factor direction/sign matched using previous loadings only; realized returns strictly later.
    """
    r=rates.asset_excess_returns.dropna(); ret=[]; weights=[]; diag=[]
    for gamma in gammas:
        prev=None
        for i in range(window,len(r),step):
            x=r.iloc[i-window:i];V,e=rp_basis(x.to_numpy(),gamma,k=k)
            if prev is None:V*=np.where(V[np.argmax(abs(V),axis=0),np.arange(k)]<0,-1,1)
            else:
                a,b=linear_sum_assignment(-abs(prev.T@V));V=V[:,b[np.argsort(a)]];V*=np.where(np.sum(prev*V,axis=0)<0,-1,1)
            W=V/abs(V).sum(0); prev=V
            names=[f'BOND_RP{gamma:g}_PC{j+1}' for j in range(k)]
            ret.append(pd.DataFrame(r.iloc[i:i+step].to_numpy()@W,index=r.index[i:i+step],columns=names))
            for j,name in enumerate(names):weights.append(pd.Series(W[:,j],index=r.columns,name=(r.index[i-1],name)))
    # each gamma has distinct columns; concatenate rows within gamma
    out=pd.concat([pd.concat([x for x in ret if x.columns[0].startswith(f'BOND_RP{g:g}_')]) for g in gammas],axis=1)
    return out,pd.DataFrame(weights).rename_axis(index=['formation','factor'])


def macroanchor_forecasts(signal, rates, research, *,horizons=(3,6,12),min_train=60):
    """Bridge to original MacroAnchor term-premium signal (date, ZC2Y..ZC10Y).
    Input must be origin-available, not full-sample fitted; no surrogate generated.
    For each tenor/horizon expanding predictive regression on total excess returns.
    """
    cols=[f'ZC{n}Y' for n in range(2,11)]; signal=signal[cols].sort_index(); signal.index=pd.DatetimeIndex(signal.index)+pd.offsets.MonthEnd(0)
    if signal.index.has_duplicates:raise ValueError('Duplicate MacroAnchor dates')
    z=rates.zero_curve_sample; current=rates.data.fedfunds.reindex(z.index)/12; rows=[]
    for h in horizons:
        actual=build_horizon_zero_coupon_data(z,list(range(2,11)),rates.cash_returns,current,h)['excess'];
        for t in research.factor_targets[h]['total'].dropna().index.intersection(signal.dropna().index):
            cutoff=t-pd.offsets.MonthEnd(h); common=actual.index.intersection(signal.index);common=common[common<=cutoff]; pred=[]
            for c in cols:
                xy=pd.concat([signal[c].rename('x'),actual[c].rename('y')],axis=1).loc[common].dropna()
                if len(xy)<min_train:break
                a,b=np.linalg.lstsq(np.column_stack([np.ones(len(xy)),xy.x]),xy.y,rcond=None)[0];pred.append(a+b*signal.loc[t,c])
            if len(pred)!=len(cols):continue
            for f in FACTOR_NAMES:
                if t in rates.mimic_weights_panel[f].index:rows.append(dict(date=t,factor=f,method='MACROANCHOR_SIGNAL',horizon=h,formation=t,total_mean_h=float(rates.mimic_weights_panel[f].loc[t,cols]@pred)))
    return pd.DataFrame(rows)


def term_premium_decomposition(model,curve):
    """Annualized fitted Q yield minus P expected average monthly log short rate.
    Includes convexity; observed curve fit error is kept separate.
    """
    q=model;x=(np.asarray(curve)-q['center'])@q['L']/q['scale'];m=x.copy();cum=0.;out=[]
    for n in range(1,121):
        cum+=q['d0']+q['d1']@m;m=q['mu']+q['phi']@m
        if n%12==0:
            yq=-(q['aq'][n]+q['bq'][n]@x)/(n/12);exp=12*cum/n;obs=float(np.asarray(curve)[n//12-1])
            out.append((n//12,yq,exp,yq-exp,obs-yq,obs-exp))
    return pd.DataFrame(out,columns=['maturity','fitted_yield_Q','expected_short_P','term_premium_model','yield_fit_residual','observed_minus_expected'])


def rates_rp_pricing(rates,rp,window=120,step=12):
    """Temporal pricing comparison on nine tenors. RP factors use same bond
    universe: NOT cross-sectional holdout. Full-rank and conditioning diagnostics.
    """
    from .equity_v013 import _fmb
    from .equity_residual import _hac_alpha,_holm
    y=rates.asset_excess_returns; f=rates.factor_returns
    p=pd.concat([y,f,rp],axis=1).dropna(); Y=p[y.columns];Z=p[list(f)+list(rp)]
    groups={'YIELD_PCA':list(f),'RETURN_PCA':[c for c in rp if c.startswith('BOND_RP-1_')],'RETURN_RP_PCA':[c for c in rp if c.startswith('BOND_RP11_')]}
    rows=[];premia=[]
    for c in rp:
        m=_hac_alpha(rp[c]); a=_hac_alpha(rp[c],f)
        premia.append(dict(factor=c,mean_ann=12*m['alpha_monthly'],mean_t=m['t_hac'],mean_p=m['p_hac'],alpha_vs_yield_pc_ann=12*a['alpha_monthly'],alpha_t=a['t_hac'],alpha_p=a['p_hac'],nobs=a['nobs']))
    premia=pd.DataFrame(premia);premia['holm_alpha_p']=_holm(premia.alpha_p)
    for i in range(window,len(p),step):
        dt=p.index[i];ix=np.flatnonzero(p.index[:i]>=dt-pd.offsets.MonthEnd(window))
        if len(ix)<window-12:continue
        yt=Y.iloc[ix].to_numpy(); pred={'HIST_ASSET_MEAN':(yt.mean(0),np.nan)}
        for name,cols in groups.items():
            z=Z.iloc[ix][cols].to_numpy()
            for shrink in (False,True):
                b,_,_,cond=_fmb(yt,z,shrink);pred[name+('_SHRINK' if shrink else '')]=(b,cond)
        for j in range(i,min(i+step,len(p))):
            for model,(b,cond) in pred.items():
                for a,m,r in zip(Y.columns,b,Y.iloc[j]):rows.append(dict(date=p.index[j],formation=p.index[ix[-1]],asset=a,model=model,forecast=m,actual=r,condition=cond))
    fc=pd.DataFrame(rows); scores=[]
    if len(fc):
        for model,g in fc.groupby('model'):
            e=g.assign(err=g.actual-g.forecast).pivot(index='date',columns='asset',values='err').to_numpy();scores.append(dict(model=model,n_dates=len(e),mean_pricing_rmse_ann=12*np.sqrt(np.mean(e.mean(0)**2)),monthly_rmse=np.sqrt(np.mean(e*e)),max_condition=g.condition.max()))
    return premia,pd.DataFrame(scores),fc


def matched_affine_comparison(research,v09,challenger,draws=999):
    """Combine original/direct v09 forecasts and every *available* challenger;
    report coverage explicitly. Strict intersection per H, separate v09 scores
    retained by caller. Paired loss tests vs Fama-Bliss as well as unconditional.
    """
    from .rates_v09 import aligned_forecast_evaluation, _p, hac_mean_test, circular_block_bootstrap_mean
    from .equity_residual import _holm
    extra=dict(v09.direct_forecasts);coverage=[]
    for h in sorted(research.factor_targets):
        for m in ['ACM','YIELD_Q','MACROANCHOR_SIGNAL','MACROANCHOR_CPI_LAG2']:
            s=challenger[(challenger.horizon==h)&(challenger.method==m)] if len(challenger) else pd.DataFrame()
            coverage.append(dict(horizon=h,model=m,n_origins=s.date.nunique() if len(s) else 0,status='available' if len(s) else 'not estimated'))
            if len(s):extra[(h,m)]=s.set_index(['date','factor'])[['total_mean_h']]
    scores,by_factor,loss,samples=aligned_forecast_evaluation(research,extra,bootstrap_reps=draws,seed=140)
    out=[]
    for h,idx in samples.items():
        if (h,'FB') not in research.forecasts:continue
        y=research.factor_targets[h]['total'].loc[idx];fb=_p(research.forecasts[(h,'FB')]).loc[idx]
        for (hh,method),frame in extra.items():
            if h!=hh:continue
            f=_p(frame).loc[idx];gain=((y-fb)**2-(y-f)**2).mean(1);test=hac_mean_test(gain,max(6,h-1));boot=circular_block_bootstrap_mean(gain,max(12,2*h),draws,seed=140+h)
            out.append(dict(horizon=h,model=method,n_dates=len(idx),gain_vs_FB=gain.mean(),t_hac=test['t_hac'],p_hac=test['p_hac'],ci_low=boot['ci_low'],ci_high=boot['ci_high'],p_block=boot['bootstrap_p_two_sided']))
    tests=pd.DataFrame(out)
    if len(tests):tests['holm_p_block']=_holm(tests.p_block)
    return scores,by_factor,loss,tests,pd.DataFrame(coverage)
