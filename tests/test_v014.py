import numpy as np
import pandas as pd
from pathlib import Path
from erp.consolidation import lp_fit,sdf_gmm,full_refit_inference,paired_pricing_tests,strict_equity_horse_race
from erp.rates_affine import (_affine_coeff,fit_affine,affine_forecast,term_premium_decomposition,rolling_affine_forecasts,rates_rppca,rates_rp_pricing,matched_affine_comparison)
from erp.macroanchor_bridge import build_transferred_signal
from erp.rates import RatesData,RatesPremiaEngine
from types import SimpleNamespace


def eq_fixture(n=200):
    rng=np.random.default_rng(42);idx=pd.date_range('1998-01-31',periods=n,freq='ME');f=rng.normal(.004,.03,(n,3));d=f@rng.normal(size=(3,14))+rng.normal(0,.01,(n,14));y=f@rng.normal(size=(3,9))+rng.normal(0,.01,(n,9));return (pd.DataFrame(f[:,:2],idx,['F1','F2']),pd.DataFrame(f[:,2:],idx,['RP12_PC1']),pd.DataFrame(d,idx,[f'd{i}' for i in range(14)]),pd.DataFrame(y,idx,[f'y{i}' for i in range(9)]))


def rate_fixture(n=220):
    rng=np.random.default_rng(42);ix=pd.date_range('1990-01-31',periods=n,freq='ME');phi=np.diag([.97,.85,.7]);S=np.diag([.00003,.00008,.00015]);x=np.zeros((n,3))
    for i in range(1,n):x[i]=phi@x[i-1]+rng.multivariate_normal(np.zeros(3),S)
    d0=.003;d1=np.array([.04,.02,.01]);a,b=_affine_coeff(np.array([.0001,0.,0.]),np.diag([.93,.75,.6]),S,d0,d1);m=np.arange(12,121,12);y=-(a[m]+x@b[m].T)/(m/12);z=pd.DataFrame(y,index=ix,columns=[f'{i}Y' for i in range(1,11)]);cash=pd.Series(12*np.expm1(d0+x@d1),index=ix);return z,cash


def test_lp_objective_and_centered_pca():
    f,r,d,y=eq_fixture();x=d.to_numpy();a=lp_fit(x,3,-1);b=lp_fit(x,3,11);v=b['loadings'];assert np.allclose(v.T@v,np.eye(3));assert b['pricing_rmse']<=a['pricing_rmse']+1e-12; assert np.allclose(a['eigenvalues'],np.linalg.eigvalsh(np.cov(x,rowvar=False,bias=True))[::-1][:3])


def test_gmm_rank_and_full_refit_bootstrap():
    f,r,d,y=eq_fixture();g=sdf_gmm(d,f);assert np.isfinite(g['J_p']);assert g['rank']==2; assert np.isnan(sdf_gmm(d,f,regularize=True)['J_p']);q=full_refit_inference(d,y,f,k=3,draws=19);assert set(q[q.status=='completed'].method)=={'FMB','GX','GMM','GMM_REG'};assert q.successful.min()>=16


def test_strict_holdout_not_used_to_estimate_prices_and_no_lookahead():
    f,r,d,y=eq_fixture();kw=dict(window=72,step=12,first_oos='2006-01-31',k=3);fc,s,diag=strict_equity_horse_race(f,r,d,y,**kw);assert (fc.formation<fc.date).all();assert s.n_dates.nunique()==1;assert len(s)==11;start=fc.date.min();y.loc[start:]+=1;fc2,_,_=strict_equity_horse_race(f,r,d,y,**kw);np.testing.assert_allclose(fc[fc.date==start].forecast,fc2[fc2.date==start].forecast)
    q=paired_pricing_tests(fc,[('shrink',('rolling','FF','FMB'),('rolling','FF','FMB_SHRINK'))],draws=29);assert len(q)==3;assert np.isfinite(q.holm_p).all()


def test_affine_recursion_and_pq_forecasts():
    z,cash=rate_fixture();
    for m in ['ACM','YIELD_Q']:
        q=fit_affine(z,cash,method=m); assert q['P_radius']<1 and q['Q_radius']<1;assert np.allclose(q['aq'][1],-q['d0']);assert np.allclose(q['bq'][1],-q['d1']);assert np.isfinite(affine_forecast(q,z.iloc[-1],12)).all(); tp=term_premium_decomposition(q,z.iloc[-1]);np.testing.assert_allclose(tp.fitted_yield_Q,tp.expected_short_P+tp.term_premium_model);np.testing.assert_allclose(tp.observed_minus_expected,tp.term_premium_model+tp.yield_fit_residual)
        if m=='YIELD_Q':assert np.allclose(q['lambda1'],0)


def test_rates_rp_and_affine_timestamp():
    z,cash=rate_fixture(260);eng=RatesPremiaEngine(RatesData(z,cash));eng.fit(pca_train_end='1998-12-31');rp,w=rates_rppca(eng,window=72);assert np.allclose(w.abs().sum(1),1);p,s,fc=rates_rp_pricing(eng,rp,window=72);assert len(p)==6 and len(s)==7;assert (fc.formation<fc.date).all();a,d=rolling_affine_forecasts(eng,window=100,step=24);assert len(a)>0;assert (a.formation<=a.date).all();assert set(a.method)<= {'ACM','YIELD_Q'}


def test_macroanchor_frozen_signal_and_no_future_curve_input():
    panel=Path(__file__).resolve().parents[1]/'data/reference/paper_config_monthly_panel.csv';p=pd.read_csv(panel,parse_dates=['date']).set_index('date');z=pd.DataFrame(np.tile(np.linspace(.03,.04,10),(len(p),1)),index=p.index,columns=[f'{i}Y' for i in range(1,11)]);a,d=build_transferred_signal(z,panel,2);z.iloc[-10:]+=1;b,_=build_transferred_signal(z,panel,2);pd.testing.assert_frame_equal(a.iloc[:-10],b.iloc[:-10]);assert a.index.max()==pd.Timestamp('2026-05-31');assert len(a.columns)==9


def test_matched_affine_comparison():
    idx=pd.date_range('2000-01-31',periods=60,freq='ME');rng=np.random.default_rng(19);names=['Level','Slope','Curvature'];y=pd.DataFrame(rng.normal(size=(60,3)),idx,names);z=y*0
    def tab(x):return x.stack().rename('total_mean_h').rename_axis(['date','factor']).to_frame()
    r=SimpleNamespace(factor_targets={3:{'total':y,'curve':y,'carry':z}},forecasts={(3,'FB'):tab(y*.2)},unconditional_forecasts={3:tab(z)},carry_only_forecasts={3:tab(z)})
    v=SimpleNamespace(direct_forecasts={(3,'DIRECT_FB'):tab(y*.1)});c=tab(y*.3).reset_index().assign(horizon=3,method='ACM');s,b,l,t,k=matched_affine_comparison(r,v,c,draws=29);assert s.n_dates.nunique()==1;assert len(t)==2 and len(k)==4
