"""ERP 0.14: preregistered pricing and inference challengers.
All returns monthly decimals. Resample complete date vectors, not individual assets.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import chi2
from .equity_v012 import _hac_moment_cov
from .equity_v013 import rp_basis, gx_three_pass
from .equity_residual import _holm


def blocks(n, draws=399, block=12, seed=140):
    rng=np.random.default_rng(seed); block=min(block,n)
    return ((rng.integers(n,size=(draws,int(np.ceil(n/block))))[:,:,None]+np.arange(block))%n).reshape(draws,-1)[:,:n]


def sdf_gmm(y, f, lags=6, regularize=False):
    """Linear normalized SDF m=1-z'b. Two-step GMM, HAC sandwich.
    J diagnostic only for unpenalized full-rank weighting and moments. The
    covariance profiles the estimated factor mean; full refit bootstrap below.
    """
    y,f=np.asarray(y,float),np.asarray(f,float); T,N=y.shape; K=f.shape[1]
    if T<=N+K or N<=K: raise ValueError('GMM requires T>N+K and N>K')
    sd=f.std(0); 
    if np.any(sd<1e-12):raise ValueError('constant factor')
    z=(f-f.mean(0))/sd; C=y.T@z/T; mu=y.mean(0)
    if np.linalg.matrix_rank(C)<K:raise ValueError('rank-deficient pricing Jacobian')
    b=np.linalg.lstsq(C,mu,rcond=None)[0]
    def moment_influence(coef):
        # Profiled nuisance mean of f: influence of estimating E[f].
        return y*(1-z@coef)[:,None]+(z@coef)[:,None]*mu[None,:]
    S=_hac_moment_cov(moment_influence(b),lags)
    if regularize:S=.5*S+.5*np.trace(S)/N*np.eye(N)
    if np.linalg.matrix_rank(S)<N:raise ValueError('rank-deficient moment covariance')
    W=np.linalg.inv(S); H=C.T@W@C; b=np.linalg.solve(H,C.T@W@mu)
    g=y*(1-z@b)[:,None]; S2=_hac_moment_cov(moment_influence(b),lags); G=np.linalg.solve(H,C.T@W); V=G@S2@G.T/T
    j=T*g.mean(0)@W@g.mean(0)
    return dict(pred=C@b,prices=(f-f.mean(0)).T@z@b/T,coef=b,se=np.sqrt(np.maximum(np.diag(V),0)),J=j,J_p=float(chi2.sf(j,N-K)) if not regularize else np.nan,rank=np.linalg.matrix_rank(C),condition=np.linalg.cond(H),sdf_negative_fraction=float(np.mean(1-z@b<0)))


def lp_fit(r,k=3,gamma=11.):
    """Balanced-panel LP moment eigenproblem, no post-extraction hedging.
    Normalization F'F/T is not required for fitted projection; B'B=I.
    gamma=-1 yields centered PCA; gamma=0 uncentered PCA.
    """
    r=np.asarray(r,float); V,e=rp_basis(r,gamma,k=k)
    f=r@V; residual=r-f@V.T
    return dict(loadings=V,factors=f,eigenvalues=e,pricing_rmse=np.sqrt(np.mean(residual.mean(0)**2)),objective=np.mean(np.sum(residual**2,axis=1))+gamma*np.sum(residual.mean(0)**2))


def full_refit_inference(discovery,assets,factors,*,k=8,draws=399,block=12,seed=140):
    """Full refit joint-block intervals for GX and normalized SDF prices.
    Not weak-factor robust or a replication of published analytical GX variance.
    """
    d,y,f=map(np.asarray,(discovery,assets,factors)); n=len(y); out=[]
    for name in ('FMB','GX','GMM','GMM_REG'):
        def estimate(ix):
            if name=='FMB':
                from .equity_v013 import _fmb
                _,p,_,c=_fmb(d[ix],f[ix]);return p,np.full(f.shape[1],np.nan),c,np.nan
            if name=='GX':
                _,p,r2,c=gx_three_pass(d[ix],d[ix],f[ix],k);return p,r2,c,np.nan
            g=sdf_gmm(d[ix],f[ix],regularize=name=='GMM_REG');return g['prices'],np.full(f.shape[1],np.nan),g['condition'],g['J_p']
        try: p,r2,c,j=estimate(np.arange(n))
        except (ValueError,np.linalg.LinAlgError) as e:
            out.append(dict(method=name,status=str(e)));continue
        vals=[]
        for ix in blocks(n,draws,block,seed):
            try:
                x=estimate(ix)[0]
                if np.isfinite(x).all(): vals.append(x)
            except (ValueError,np.linalg.LinAlgError): pass
        if len(vals)<.8*draws:
            out.append(dict(method=name,status='insufficient successful bootstrap draws',successful=len(vals)));continue
        lo,hi=np.quantile(vals,[.025,.975],axis=0)
        for i,col in enumerate(factors.columns):out.append(dict(method=name,factor=col,price_ann=12*p[i],ci_low_ann=12*lo[i],ci_high_ann=12*hi[i],projection_r2=r2[i],condition=c,J_p=j,successful=len(vals),status='completed'))
    return pd.DataFrame(out)


def paired_pricing_tests(forecasts,comparisons,*,draws=1999,block_lengths=(6,12,24),seed=140):
    """Fixed-forecast OOS inference on the actual reported mean pricing RMSE.
    Centered paired bootstrap p-values; Holm within each block-length family.
    Also reports monthly MSE loss differences. Retrospective, not confirmatory.
    """
    panels={k:g.assign(error=g.actual-g.forecast).pivot(index='date',columns='asset',values='error').sort_index().sort_index(axis=1) for k,g in forecasts.groupby(['scheme','model','estimator'])}
    rows=[]
    for label,bkey,akey in comparisons:
        if bkey not in panels or akey not in panels:continue
        b,a=panels[bkey].align(panels[akey],join='inner'); ok=b.notna().all(1)&a.notna().all(1);b,a=b.loc[ok],a.loc[ok]
        if len(b)<24:continue
        B,A=b.to_numpy(),a.to_numpy()
        def metric(x):return 12*np.sqrt(np.mean(x.mean(axis=-2)**2,axis=-1))
        delta=metric(B)-metric(A); loss=np.mean(B*B-A*A,axis=1)
        for L in block_lengths:
            ix=blocks(len(B),draws,L,seed); sim=metric(B[ix])-metric(A[ix]); ls=loss[ix].mean(1); lo,hi=np.quantile(sim,[.025,.975]); ml,mh=np.quantile(ls,[.025,.975]); p=(1+np.sum(abs(sim-sim.mean())>=abs(delta)))/(draws+1)
            rows.append(dict(comparison=label,benchmark='/'.join(bkey),challenger='/'.join(akey),n_dates=len(B),n_assets=B.shape[1],first=b.index[0],last=b.index[-1],block=L,benchmark_rmse_ann=metric(B),challenger_rmse_ann=metric(A),gain_ann=delta,ci_low=lo,ci_high=hi,p=p,monthly_mse_gain=loss.mean(),monthly_mse_ci_low=ml,monthly_mse_ci_high=mh))
    result=pd.DataFrame(rows)
    if len(result):result['holm_p']=result.groupby('block')['p'].transform(_holm)
    return result


def _latent(d,y,k=5,gamma=-1.):
    """Latent factor model calibrated on discovery returns only; holdout betas
    trained before evaluation. For GX use centered PCA; for LP use raw returns
    with the mean-pricing penalty. FMP scale arbitrary for pricing projection.
    """
    V,_=rp_basis(d,gamma,k=k);z=d@V
    Zd=z-z.mean(0);Z=Zd/np.maximum(Zd.std(0),1e-12)
    bd=np.linalg.lstsq(np.column_stack([np.ones(len(Z)),Z]),d,rcond=None)[0][1:].T
    bh=np.linalg.lstsq(np.column_stack([np.ones(len(Z)),Z]),y,rcond=None)[0][1:].T
    lam=np.linalg.lstsq(bd,d.mean(0),rcond=None)[0]
    return bh@lam,float(np.linalg.cond(bd))


def strict_equity_horse_race(ff,rp,discovery,holdout,*,window=120,step=3,first_oos='2012-01-31',as_of='2026-10-31',k=5):
    """Cross-sectional training separated from validation. No holdout asset
    mean used for fitting risk prices. Holdout pre-origin betas only. Quarterly
    refit, common dates for all candidates. LP and GX latent fit on discovery.
    """
    from .equity_v013 import _posterior
    cols=list(ff); rc=list(rp);dc=list(discovery);hc=list(holdout)
    all_=pd.concat([ff,rp,discovery,holdout],axis=1).loc[:as_of].dropna()
    if all_.columns.has_duplicates:raise ValueError('Duplicated asset/factor labels')
    idx=all_.index; first=max(window,int(idx.searchsorted(pd.Timestamp(first_oos))))
    if len(idx)-first<24:raise ValueError('Insufficient strict horse-race OOS dates')
    f,d,y=all_[cols+rc],all_[dc],all_[hc]; rows=[]; status=[]
    for i in range(first,len(idx),step):
        start=i-window
        # Calendar-window check; complete-case gaps must be disclosed.
        t=idx[i];tr=(idx[:i]>=t-pd.offsets.MonthEnd(window)); ids=np.flatnonzero(tr)
        if len(ids)<max(window-12,len(dc)+len(cols)+len(rc)+2):
            status.append(dict(origin=t,status='insufficient training after alignment'));continue
        D=d.iloc[ids].to_numpy();Y=y.iloc[ids].to_numpy(); pred={};diag={}
        try:
            for group,fc in [('FF',cols),('FF_RP',cols+rc)]:
                Z=f.iloc[ids][fc].to_numpy(); X=np.column_stack([np.ones(len(Z)),Z]); bd=np.linalg.lstsq(X,D,rcond=None)[0][1:].T; bh=np.linalg.lstsq(X,Y,rcond=None)[0][1:].T
                A=np.column_stack([np.ones(len(bd)),bd]);H=np.column_stack([np.ones(len(bh)),bh]); lamb=np.linalg.lstsq(A,D.T,rcond=None)[0].T; m=lamb.mean(0); cov=_hac_moment_cov(lamb,6)/len(lamb)
                if np.linalg.matrix_rank(A)<A.shape[1]:raise ValueError('Rank deficient FMB')
                prior=np.r_[.10,np.maximum(.25*Z.std(0,ddof=1),1e-8)]; post,_=_posterior(m,cov,prior)
                pred[(group,'FMB')]=H@m;pred[(group,'FMB_SHRINK')]=H@post
                for method,reg in [('GMM',False),('GMM_REG',True)]:
                    g=sdf_gmm(D,Z,regularize=reg); std=(Z-Z.mean(0))/Z.std(0);pred[(group,method)]=(Y.T@std/len(std))@g['coef']
                    diag[f'{group}_{method}_J_p']=g['J_p'];diag[f'{group}_{method}_condition']=g['condition']
            for name,gamma in [('GX_LATENT',-1.),('LP_LATENT',11.)]:
                pred[(name,'LATENT')],diag[name+'_condition']=_latent(D,Y,k,gamma)
            pred[('HIST_ASSET_MEAN','MEAN')]=Y.mean(0)
        except (ValueError,np.linalg.LinAlgError) as e:
            status.append(dict(origin=t,status=str(e)));continue
        status.append(dict(origin=t,status='completed',formation=idx[ids[-1]],n_train=len(ids),**diag))
        for j in range(i,min(i+step,len(idx))):
            for (name,method),p in pred.items():
                for a,m,r in zip(hc,p,y.iloc[j]):rows.append(dict(date=idx[j],formation=idx[ids[-1]],scheme='rolling',model=name,estimator=method,asset=a,forecast=m,actual=r))
    out=pd.DataFrame(rows)
    if out.empty:raise ValueError('No common successful refits; inspect rank/sample')
    metrics=[]
    for key,g in out.groupby(['scheme','model','estimator']):
        e=g.assign(error=g.actual-g.forecast).pivot(index='date',columns='asset',values='error').to_numpy();metrics.append(dict(zip(['scheme','model','estimator'],key),n_dates=len(e),mean_pricing_rmse_ann=12*np.sqrt(np.mean(e.mean(0)**2)),monthly_rmse=np.sqrt(np.mean(e*e))))
    return out,pd.DataFrame(metrics),pd.DataFrame(status)
