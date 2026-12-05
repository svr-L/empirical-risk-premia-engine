"""Original MacroAnchor functions extracted verbatim from author notebook 08, archive 2026-11-14.
Only the research bridge below is new. No substitution of CMT for zero yields.
Notebook SHA-256: 43eb61e77c274388812d3de9ee0335ff9bcbd27d32e6f4912f5ca423b5a6e683
"""
import numpy as np
import pandas as pd
from pathlib import Path
import hashlib
PI_HL=36
RSTAR_HL=120
PAPER_ANCHOR_INIT="post_ewma_bfill"
MINW=120
MATS_L=[1,2,3,5,7,10]


def build_anchor(dates, short, cpi_idx, hlw=None, pi_hl=PI_HL,
                 rstar_hl=RSTAR_HL, initialization=PAPER_ANCHOR_INIT):
    """
    theta_t = r*_t + pi_e,t.

    `post_ewma_bfill` is the new canonical specification: both EWMAs are computed
    from available history first, and only their final initial gaps are backfilled.
    `strict` leaves initial values missing. `draft_pre_rstar_bfill` reproduces the
    old draft ordering in which trend inflation was backfilled before entering r*.
    """
    cpi_yoy = pd.Series(cpi_idx, index=dates).pct_change(12)
    pi_raw = cpi_yoy.ewm(halflife=pi_hl).mean()
    short_s = pd.Series(short, index=dates)

    if hlw is not None:
        pi_trend = pi_raw
        rstar = pd.Series(np.asarray(hlw), index=dates).reindex(dates).interpolate(limit_area="inside").ffill()
        rstar_src = "HLW (NY Fed)"
        if initialization in ("post_ewma_bfill", "draft_pre_rstar_bfill"):
            pi_trend = pi_trend.bfill(); rstar = rstar.bfill()
        elif initialization != "strict":
            raise ValueError("Unknown anchor initialization")
    else:
        if initialization == "draft_pre_rstar_bfill":
            pi_trend = pi_raw.bfill()
            rstar = (short_s - pi_trend).ewm(halflife=rstar_hl).mean().bfill()
        else:
            pi_trend = pi_raw
            rstar = (short_s - pi_trend).ewm(halflife=rstar_hl).mean()
            if initialization == "post_ewma_bfill":
                pi_trend = pi_trend.bfill(); rstar = rstar.bfill()
            elif initialization != "strict":
                raise ValueError(
                    "initialization must be 'post_ewma_bfill', 'strict', "
                    "or 'draft_pre_rstar_bfill'"
                )
        rstar_src = f"proxy: EWMA real short (hl={rstar_hl}m)"
    anchor_sr = (rstar + pi_trend).to_numpy()
    return anchor_sr, rstar.to_numpy(), pi_trend.to_numpy(), rstar_src


def fit_hw(rw, anc):
    """HW gap regression with finite-pair masking. Returns (kappa, sigma, t-gap)."""
    rw = np.asarray(rw, float); anc = np.asarray(anc, float)
    m = np.isfinite(rw[:-1]) & np.isfinite(rw[1:]) & np.isfinite(anc[:-1])
    g = anc[:-1][m] - rw[:-1][m]; d = rw[1:][m] - rw[:-1][m]
    if len(g) < 24 or np.sum((g-g.mean())**2) <= 0:
        return np.nan, np.nan, np.nan
    X = np.column_stack([np.ones(len(g)), g]); a0, sl = np.linalg.lstsq(X, d, rcond=None)[0]
    e = d - (a0 + sl * g)
    seb = np.sqrt(np.sum(e * e) / max(len(g) - 2, 1) / np.sum((g - g.mean()) ** 2))
    k = float(np.clip(sl * 12, 1e-4, 20)); s = float(np.std(e)) * np.sqrt(12)
    return k, s, float(sl / seb) if seb > 0 else np.nan


def vas_B(tau, k):
    k = max(k, 1e-4); return (1 - np.exp(-k * tau)) / k


def vas_yield(tau, rr, k, th, s):
    k = max(k, 1e-4); B = vas_B(tau, k)
    lnA = (th - s * s / (2 * k * k)) * (B - tau) - s * s * B * B / (4 * k)
    return (-lnA + B * rr) / tau


def expanding_hw_tp(Y, r, anchor_sr, taus=None, minw=MINW, freeze_at=None):
    # Fast HW-only path: expanding (kappa, sigma) + the TP_HW matrix. If
    # freeze_at=t*, parameters are FROZEN at t* for all t>t* (theta_t still moves:
    # the anchor is an exogenous input) - the 'kappa frozen in 1997' experiment.
    taus_ = np.array(MATS_L, float) if taus is None else np.asarray(taus, float)
    Tn = len(r); kk = np.full(Tn, np.nan); ss = np.full(Tn, np.nan)
    TP = np.full((Tn, len(taus_)), np.nan)
    for t in range(minw, Tn):
        if freeze_at is not None and t > freeze_at:
            k, s = kk[freeze_at], ss[freeze_at]
        else:
            k, s, _ = fit_hw(r[:t + 1], anchor_sr[:t + 1])
        kk[t], ss[t] = k, s
        for j, tau in enumerate(taus_):
            TP[t, j] = Y[t, j] - vas_yield(tau, r[t], k, anchor_sr[t], s)
    return kk, ss, TP


PAPER_PANEL_SHA="67ed3093d17cf5ed849a8cfa3fa95ac5fb2c1f47d58a69110f96a366a1fbd7f5"

def build_transferred_signal(curve, frozen_panel, cpi_lag=0):
    """Apply original MacroAnchor P-HW signal to ERP's Kim-Wright yields.
    Original frozen US CMT panel supplies short rate and CPI only; yield input
    is ERP zero-coupon curve. Original revised vintage, not ALFRED real-time.
    Lag variant delays CPI by two months; it does not remove vintage revision.
    Initialization strict for lagged variant; canonical bfill used for original
    specification, which has a 120-month initial parameter estimation period.
    """
    path=Path(frozen_panel)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=PAPER_PANEL_SHA:raise ValueError('MacroAnchor frozen panel hash mismatch')
    p=pd.read_csv(path,parse_dates=['date']).set_index('date').sort_index()
    r=p.TB3MS.to_numpy(); cpi=p.CPIAUCSL.shift(cpi_lag).to_numpy()
    anc,*_=build_anchor(p.index,r,cpi,initialization='post_ewma_bfill' if cpi_lag==0 else 'strict')
    # Use original long prehistory; pass NaN where Kim-Wright is absent. The
    # short-rate model does not depend on observed bond yields in the estimation.
    cols=[f'{n}Y' for n in range(2,11)]; y=curve.reindex(p.index)[cols].to_numpy()
    kk,ss,tp=expanding_hw_tp(y,r,anc,taus=np.arange(2,11))
    out=pd.DataFrame(tp,index=p.index,columns=['ZC'+c for c in cols]).dropna()
    return out,pd.DataFrame({'anchor':anc,'kappa':kk,'sigma':ss},index=p.index)
