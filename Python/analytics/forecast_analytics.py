"""BeyondOutliers | Unified forecast diagnostics (not a trading backtest).

Run from repo root:
    python Python/analytics/forecast_analytics.py --models racoon chihuahuan_raven

All forecasts must predict the team's one-trading-day forward residual return
in decimal return units at the decision timestamp (US/Eastern, 10:00–15:00).
No model is fitted here. Test data are never used to learn ensemble weights.
See --help for validation forecasts and output options.
Risk diagnostics remain optional; no risk adapter is required.
Render notebooks/forecast_analytics_report.qmd from the saved CSV outputs.
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

TZ = "US/Eastern"
KEYS = ["ts", "ticker"]
TEST_START, TEST_END = "2025-01-01", "2025-12-31"
TRAIN_START = "2019-05-02"
HOURS = set(range(10, 16))


def find_root(root=None):
    if root is not None:
        p = Path(root).resolve()
        if not (p / "data/target/1h_bar.parquet").is_file():
            raise FileNotFoundError(f"Missing team target under {p}")
        return p
    for base in (Path.cwd(), Path(__file__).resolve().parent):
        for p in (base, *base.parents):
            if (p / "data/target/1h_bar.parquet").is_file():
                return p
    raise FileNotFoundError("Run inside BeyondOutliers or provide --root.")


def normalize_panel(d, value, start, end, label="panel"):
    """Validate decision keys. Missing/nonfinite values are counted, not imputed."""
    if "ts" not in d.columns:
        d = d.reset_index()
    d = d.rename(columns={"symbol": "ticker"})
    if not d.columns.is_unique or not set(KEYS + [value]).issubset(d.columns):
        raise ValueError(f"{label}: expected unique columns ts, ticker/symbol, {value}")
    d = d[KEYS + [value]].copy()
    d["ts"] = pd.to_datetime(d.ts)
    if d.ts.dt.tz is None:
        raise ValueError(f"{label}: timezone-aware timestamps required")
    if d[KEYS].isna().any().any():
        raise ValueError(f"{label}: missing keys")
    d["ts"] = d.ts.dt.tz_convert(TZ)
    d = d.loc[d.ts.ge(start) & d.ts.lt(end)].copy()
    if d.duplicated(KEYS).any():
        raise ValueError(f"{label}: duplicate (ts,ticker) keys")
    if not (d.ts.dt.hour.isin(HOURS) & d.ts.eq(d.ts.dt.floor("h"))).all():
        raise ValueError(f"{label}: timestamps must be hourly 10:00–15:00 ET")
    d[value] = pd.to_numeric(d[value], errors="raise")
    n = len(d)
    d = d.loc[np.isfinite(d[value])].sort_values(KEYS).reset_index(drop=True)
    return d, n


def load_panel(path, value, start, end):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {value} input: {path}")
    return normalize_panel(pd.read_parquet(path), value, start, end, str(path))


def days(ts):
    return ts.dt.tz_localize(None).dt.normalize()


def hac_mean(s, lags=5):
    """Bartlett Newey-West on observed daily values; gaps are not filled."""
    if isinstance(s, pd.Series):
        s = s.sort_index()
    x = np.asarray(s, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    mean = x.mean() if n else np.nan
    if n < 2:
        return mean, np.nan, np.nan
    d = x - mean
    lag = min(lags, n - 1)
    lrv = d @ d / n + 2 * sum((1-k/(lag+1)) * (d[k:] @ d[:-k])/n for k in range(1, lag+1))
    se = np.sqrt(lrv/n) if lrv > 0 else np.nan
    return mean, se, mean/se if se > 0 else np.nan


def hac_t(s, lags=5):
    return hac_mean(s, lags)[2]


def pseudo_weights(scores):
    """Dollar neutral, unit gross; zero weights for constant signals."""
    v = np.asarray(scores, dtype=float)
    if not len(v) or np.ptp(v) == 0:
        return np.zeros_like(v)
    v = v - v.mean()
    gross = np.abs(v).sum()
    return v/gross if gross > 0 else np.zeros_like(v)


def weighted_coverage(forecast, target):
    f = forecast.copy()
    centered = f.forecast - f.groupby("ts").forecast.transform("mean")
    gross = centered.abs().groupby(f.ts).transform("sum")
    varies = f.groupby("ts").forecast.transform("nunique").gt(1)
    f["weight"] = centered.div(gross.where((gross > 0) & varies)).fillna(0.)
    m = f.merge(target, on=KEYS, how="left", validate="one_to_one")
    covered = m.ret.notna()
    g = m.weight.abs().sum()
    return dict(forecast_rows=len(f), matched_rows=int(covered.sum()),
                forecast_matching=covered.mean(), target_coverage=covered.sum()/len(target),
                weighted_return_coverage=m.loc[covered,"weight"].abs().sum()/g if g else np.nan)


def distribution_summary(forecast, target):
    """Pooled forecasts before target matching; matched scale ratio uses identical keys."""
    x = forecast.forecast.astype(float)
    m = forecast.merge(target, on=KEYS, how="inner", validate="one_to_one")
    fs, ys = m.forecast.std(ddof=1), m.ret.std(ddof=1)
    return dict(forecast_rows=len(x), mean_bps=1e4*x.mean(), std_bps=1e4*x.std(ddof=1),
                skewness=x.skew(), excess_kurtosis=x.kurt(), min_bps=1e4*x.min(),
                max_bps=1e4*x.max(), zero_forecast_share=x.eq(0).mean(),
                **{f"p{q:02d}_bps":1e4*x.quantile(q/100) for q in [1,5,50,95,99]},
                matched_rows=len(m), matched_forecast_std_bps=1e4*fs,
                matched_target_std_bps=1e4*ys,
                matched_scale_ratio=fs/ys if pd.notna(ys) and ys>0 else np.nan)


def position_concentration(forecast, min_cs=2):
    """Weights formed from forecasts alone. Average active books equally by day.

    Concentration is undefined for zero-gross books; report their frequency
    instead of assigning them a fictitious effective position count.
    """
    cols = ["ts","n_tickers","active","effective_n","hhi","max_abs_weight","top10_gross_share"]
    rows=[]
    for ts,g in forecast.groupby("ts",sort=True):
        if len(g)<min_cs:
            continue
        w=np.abs(pseudo_weights(g.forecast.to_numpy(float)))
        active=bool(w.sum()>0)
        hhi=float(w@w) if active else np.nan
        rows.append(dict(ts=ts,n_tickers=len(g),active=active,
                         effective_n=1/hhi if active else np.nan,hhi=hhi,
                         max_abs_weight=float(w.max()) if active else np.nan,
                         top10_gross_share=float(np.sort(w)[-10:].sum()) if active else np.nan))
    h=pd.DataFrame(rows,columns=cols)
    metrics=["effective_n","hhi","max_abs_weight","top10_gross_share"]
    if h.empty:
        d=pd.DataFrame(columns=["date",*metrics])
    else:
        h["date"]=days(h.ts)
        d=h.loc[h.active].groupby("date",as_index=False)[metrics].mean()
    n_active=int(h.active.sum())
    info=dict(eligible_books=len(h),active_books=n_active,
              active_book_share=n_active/len(h) if len(h) else np.nan,
              active_days=len(d),**{f"mean_{c}":d[c].mean() for c in metrics})
    return info,d


def sample_coverage(forecast, target, valid_hourly, min_cs=2):
    """Time coverage relative to observed finite team targets, not a calendar.

    Count matched books with too few stocks, constant scores/targets, or further
    shared-sample restrictions. Forecast coverage is independent of IC validity.
    """
    m=forecast.merge(target,on=KEYS,how="inner",validate="one_to_one")
    target_n=target.groupby("ts").size().rename("target_rows")
    f_n=forecast.groupby("ts").size().rename("forecast_rows")
    sizes=m.groupby("ts").agg(matched_rows=("ret","size"),score_nunique=("forecast","nunique"),target_nunique=("ret","nunique"))
    time=pd.concat([target_n,f_n,sizes],axis=1).fillna(0).sort_index()
    time["has_target"]=time.target_rows.gt(0)
    time["has_match"]=time.matched_rows.gt(0)
    time["small_cs"]=time.has_match & time.matched_rows.lt(min_cs)
    time["constant_cs"]=time.matched_rows.ge(min_cs) & (time.score_nunique.lt(2)|time.target_nunique.lt(2))
    time["valid_ic"]=time.index.isin(valid_hourly.ts)
    time["other_excluded"]=time.has_match & ~time.small_cs & ~time.constant_cs & ~time.valid_ic
    time=time.reset_index()
    time["date"]=days(time.ts)
    time["hour"]=time.ts.dt.hour
    n_target=int(time.has_target.sum())
    n_matched=int(time.has_match.sum())
    n_valid=int(time.valid_ic.sum())
    target_days=time.loc[time.has_target,"date"].nunique()
    matched_days=time.loc[time.has_match,"date"].nunique()
    valid_days=time.loc[time.valid_ic,"date"].nunique()
    expected_by_day=time.loc[time.has_target].groupby("date").size()
    valid_by_day=time.loc[time.valid_ic].groupby("date").size().reindex(expected_by_day.index,fill_value=0)
    info=dict(target_timestamps=n_target,forecast_timestamps=int(time.forecast_rows.gt(0).sum()),
              matched_timestamps=n_matched,valid_ic_timestamps=n_valid,
              missing_match_timestamps=n_target-n_matched,small_cs_timestamps=int(time.small_cs.sum()),
              constant_cs_timestamps=int(time.constant_cs.sum()),other_excluded_timestamps=int(time.other_excluded.sum()),
              target_days=target_days,matched_days=matched_days,valid_ic_days=valid_days,
              complete_target_days=int(valid_by_day.eq(expected_by_day).sum()),
              valid_timestamp_share=n_valid/n_target if n_target else np.nan,
              valid_day_share=valid_days/target_days if target_days else np.nan,
              median_matched_tickers=time.loc[time.has_match,"matched_rows"].median(),
              min_matched_tickers=time.loc[time.has_match,"matched_rows"].min())
    hour=time.groupby("hour",as_index=False).agg(target_timestamps=("has_target","sum"),
              matched_timestamps=("has_match","sum"),valid_ic_timestamps=("valid_ic","sum"),
              small_cs_timestamps=("small_cs","sum"),constant_cs_timestamps=("constant_cs","sum"),
              target_rows=("target_rows","sum"),matched_rows=("matched_rows","sum"))
    hour["valid_timestamp_share"]=hour.valid_ic_timestamps.div(hour.target_timestamps.where(hour.target_timestamps>0))
    return info,hour



def cross_sections(panel, models, min_cs=2, buckets=5):
    """One row per model/time. All models share valid timestamps in this call.

    Bucket and matched-sample PnL are conditional diagnostics, not executable
    positions. Ties in nonconstant scores are split by sorted ticker order.
    """
    rows, tails = [], []
    for ts, g in panel.sort_values(KEYS).groupby("ts", sort=True):
        if len(g) < min_cs:
            continue
        a = g[[*models, "ret"]]
        pc = a.corr().ret
        rc = a.rank().corr().ret
        if not np.isfinite(pc[models]).all() or not np.isfinite(rc[models]).all():
            continue
        y = g.ret.to_numpy(float)
        yc = y - y.mean()
        for name in models:
            f = g[name].to_numpy(float)
            fc = f - f.mean()
            slope = float(fc @ yc / (fc @ fc))
            w = pseudo_weights(f)
            rec = dict(ts=ts, model=name, n=len(g), ic=pc[name], rank_ic=rc[name],
                       calibration_slope=slope, calibration_intercept=y.mean()-slope*f.mean(),
                       forecast_bias=(f-y).mean(), sse=((y-f)**2).sum(), sse_zero=(y*y).sum(),
                       matched_signal_return=w @ y)
            if len(g) >= buckets:
                q = pd.qcut(pd.Series(f).rank(method="first"), buckets, labels=False).to_numpy()+1
                for k in range(1, buckets+1):
                    rec[f"Q{k}"] = y[q==k].mean()
                rec["spread"] = rec[f"Q{buckets}"]-rec["Q1"]
                tails.append(pd.DataFrame({"model":name, "bucket":q, "ret":y}))
            rows.append(rec)
    columns=["ts","model","n","ic","rank_ic","calibration_slope","calibration_intercept",
             "forecast_bias","sse","sse_zero","matched_signal_return",*[f"Q{k}" for k in range(1,buckets+1)],"spread"]
    h = pd.DataFrame(rows,columns=columns)
    if h.empty:
        h["date"]=pd.Series(dtype="datetime64[ns]")
        d=pd.DataFrame(columns=["date",*columns[1:]])
    else:
        h["date"] = days(h.ts)
        d = h.groupby(["date","model"], as_index=False).mean(numeric_only=True)
    t = pd.concat(tails, ignore_index=True) if tails else pd.DataFrame(columns=["model","bucket","ret"])
    return h, d, t


def summarize(hourly, daily, lags=5):
    out = []
    for name, g in daily.groupby("model", sort=False):
        g = g.set_index("date").sort_index()
        h = hourly.loc[hourly.model.eq(name)]
        ic, se, t = hac_mean(g.ic, lags)
        sd = g.ic.std(ddof=1)
        p = g.matched_signal_return
        ps = p.std(ddof=1)
        q05 = p.quantile(.05)
        slope, slope_se, slope_t = hac_mean(g.calibration_slope, lags)
        out.append(dict(model=name, rows=int(h.n.sum()), valid_timestamps=len(h), valid_days=len(g),
                        mean_ic=ic, mean_rank_ic=g.rank_ic.mean(), hac_t_ic=t,
                        hac_t_rank_ic=hac_t(g.rank_ic,lags), ic_ci_low=ic-1.96*se, ic_ci_high=ic+1.96*se,
                        ic_std=sd, annualized_icir=ic/sd*np.sqrt(252) if sd>0 else np.nan,
                        positive_ic_ratio=g.ic.gt(0).mean(), calibration_slope=slope,
                        hac_t_slope_vs_zero=slope_t,
                        hac_t_slope_vs_one=(slope-1)/slope_se if slope_se>0 else np.nan,
                        calibration_intercept_bps=1e4*g.calibration_intercept.mean(),
                        forecast_bias_bps=1e4*g.forecast_bias.mean(),
                        oos_r2_vs_zero=1-h.sse.sum()/h.sse_zero.sum() if h.sse_zero.sum()>0 else np.nan,
                        rmse_bps=1e4*np.sqrt(h.sse.sum()/h.n.sum()),
                        q_spread_bps=1e4*g.spread.mean() if "spread" in g else np.nan,
                        hac_t_q_spread=hac_t(g.spread,lags) if "spread" in g else np.nan,
                        matched_pseudo_mean_bps=1e4*p.mean(), hac_t_pseudo=hac_t(p,lags),
                        matched_pseudo_sharpe_like=p.mean()/ps*np.sqrt(252) if ps>0 else np.nan,
                        pseudo_hit_rate=p.gt(0).mean(), pseudo_p05_bps=1e4*q05,
                        pseudo_tail_mean_bps=1e4*p[p.le(q05)].mean()))
    columns=["model","rows","valid_timestamps","valid_days","mean_ic","mean_rank_ic","hac_t_ic",
             "hac_t_rank_ic","ic_ci_low","ic_ci_high","ic_std","annualized_icir","positive_ic_ratio",
             "calibration_slope","hac_t_slope_vs_zero","hac_t_slope_vs_one","calibration_intercept_bps",
             "forecast_bias_bps","oos_r2_vs_zero","rmse_bps","q_spread_bps","hac_t_q_spread",
             "matched_pseudo_mean_bps","hac_t_pseudo","matched_pseudo_sharpe_like","pseudo_hit_rate",
             "pseudo_p05_bps","pseudo_tail_mean_bps"]
    return pd.DataFrame(out,columns=columns).set_index("model")


def complete_summary(hourly,daily,models,lags):
    s=summarize(hourly,daily,lags).reindex(models)
    s.index.name="model"
    for c in ["rows","valid_timestamps","valid_days"]:
        s[c]=s[c].fillna(0).astype(int)
    return s


def quintile_summary(daily, tails, buckets=5):
    if tails.empty:
        return pd.DataFrame(columns=["model","bucket","mean_bps","count","positive_rate","p01_bps","p05_bps","p95_bps","p99_bps"])
    out = []
    for (name, k), g in tails.groupby(["model","bucket"]):
        d = daily.loc[daily.model.eq(name), f"Q{k}"]
        out.append(dict(model=name,bucket=k,mean_bps=1e4*d.mean(),count=len(g),
                        positive_rate=g.ret.gt(0).mean(),
                        **{f"p{int(q*100):02d}_bps":1e4*g.ret.quantile(q) for q in [.01,.05,.95,.99]}))
    return pd.DataFrame(out)


def forecast_correlations(panel, models, min_cs=2):
    """Cross-sectional correlation per decision time, then equal daily averages.
    Use common forecast keys, not realized-target availability."""
    rec = []
    for ts,g in panel.groupby("ts",sort=True):
        if len(g)<min_cs:
            continue
        a = g[models]
        if (a.nunique()<2).any():
            continue
        for method, matrix in (("pearson",a.corr()),("spearman",a.rank().corr())):
            for i,m in enumerate(models):
                for j,n in enumerate(models):
                    rec.append((ts,method,m,n,matrix.iloc[i,j]))
    x = pd.DataFrame(rec,columns=["ts","method","model","other","corr"])
    if x.empty:
        return {k:pd.DataFrame(index=models,columns=models,dtype=float) for k in ["pearson","spearman"]}
    x["date"] = days(x.ts)
    a = x.groupby(["date","method","model","other"])["corr"].mean()
    a = a.groupby(level=["method","model","other"]).mean()
    return {k:a.xs(k,level="method").unstack().reindex(index=models,columns=models) for k in ["pearson","spearman"]}


def paired_ic(hourly, a, b, lags=5):
    """Difference at the same stock-time cross-section, then equal daily average."""
    w=hourly.pivot(index="ts",columns="model",values="ic").reindex(columns=[a,b]).dropna()
    if w.empty:
        return dict(delta_ic=np.nan,hac_t_delta=np.nan,days=0,timestamps=0)
    diff=w[a]-w[b]
    d=diff.groupby(diff.index.tz_localize(None).normalize()).mean()
    return dict(delta_ic=d.mean(),hac_t_delta=hac_t(d,lags),days=len(d),timestamps=len(diff))


def paired_delta(hourly, benchmark, lags=5, models=None):
    names=list(models) if models is not None else list(hourly.model.unique())
    return pd.DataFrame([dict(model=m,benchmark=benchmark,**paired_ic(hourly,m,benchmark,lags))
                         for m in names if m!=benchmark],
                        columns=["model","benchmark","delta_ic","hac_t_delta","days","timestamps"])


def positive_weights(summary, rule, models):
    """Prespecified heuristic; no optimization on test labels."""
    if rule=="equal":
        return dict.fromkeys(models,1/len(models))
    col={"ic":"mean_ic","icir":"annualized_icir"}[rule]
    values=pd.to_numeric(summary.loc[models,col],errors="coerce")
    if not np.isfinite(values).all():
        raise ValueError("Undefined validation scores on the shared sample; cannot learn weights.")
    v=values.clip(lower=0)
    if v.sum()<=0:
        raise ValueError("All validation scores are nonpositive; use a prespecified equal rule or review validation.")
    return (v/v.sum()).to_dict()


def validate_weights(weights, models):
    if set(weights)!=set(models):
        raise ValueError("Weight names must match the selected models exactly")
    w=np.array([weights[m] for m in models],float)
    if not np.isfinite(w).all() or (w<0).any() or not np.isclose(w.sum(),1):
        raise ValueError("Weights must be finite, nonnegative and sum to one")
    return w


def risk_adjusted_weights(f, cov):
    """Dollar-neutral mean-variance direction, rescaled to unit gross.
    The risk-aversion constant cancels under this normalization.
    Cov must be a positive-definite one-day covariance in decimal-return units.
    """
    f=np.asarray(f,float); cov=np.asarray(cov,float)
    n=len(f)
    if cov.shape!=(n,n) or not np.isfinite(cov).all() or not np.allclose(cov,cov.T,rtol=1e-8,atol=1e-12):
        raise ValueError("Invalid covariance shape/values/symmetry")
    L=np.linalg.cholesky(cov)
    rhs=np.column_stack([f,np.ones(n)])
    # triangular solves avoid explicit inverse (SciPy already needed for rank IC).
    from scipy.linalg import solve_triangular
    a,b=solve_triangular(L.T,solve_triangular(L,rhs,lower=True),lower=False).T
    p=a-b*(a.sum()/b.sum())
    if np.ptp(f)==0:
        return np.zeros(n)
    return p/np.abs(p).sum() if np.abs(p).sum()>0 else np.zeros(n)


def risk_diagnostics(panel, models, provider, lags=5, min_cs=2):
    """Optional matched-sample risk diagnostic; NOT an executable portfolio.

    provider(ts, tickers) returns a labelled pd.DataFrame one-day covariance,
    using ONLY information known at ts. Use the team's risk model adapter.
    This deliberately does not invent the team's API or silently fall back to I.
    Risk and signal-return target conventions must be documented by the caller.
    """
    records=[]
    for ts,g in panel.sort_values(KEYS).groupby("ts",sort=True):
        if len(g)<min_cs:
            continue
        tickers=g.ticker.tolist()
        C=provider(ts,tickers)
        if not isinstance(C,pd.DataFrame) or not C.index.is_unique or not C.columns.is_unique:
            raise ValueError("Risk provider must return a uniquely labelled DataFrame")
        C=C.loc[tickers,tickers].to_numpy(float)
        y=g.ret.to_numpy(float)
        for name in models:
            f=g[name].to_numpy(float)
            for method,w in (("signal_only",pseudo_weights(f)),("risk_adjusted",risk_adjusted_weights(f,C))):
                risk=np.sqrt(max(0.,float(w@C@w)))
                realized=float(w@y); expected=float(w@f)
                records.append(dict(ts=ts,model=name,method=method,predicted_risk=risk,expected_return=expected,
                                    realized_residual_score=realized,expected_per_risk=expected/risk if risk else np.nan,
                                    realized_per_risk=realized/risk if risk else np.nan))
    h=pd.DataFrame(records)
    if h.empty:
        raise ValueError("No eligible risk cross-sections")
    h["date"]=days(h.ts)
    d=h.groupby(["date","model","method"],as_index=False).mean(numeric_only=True)
    s=d.groupby(["model","method"])[["predicted_risk","expected_return","realized_residual_score","expected_per_risk","realized_per_risk"]].mean()
    s["hac_t_realized_score"]=d.sort_values("date").groupby(["model","method"]).realized_residual_score.apply(lambda z:hac_t(z,lags))
    return h,d,s


def plot_outputs(daily, corr, out):
    if daily.empty:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for col,title,scale,file in [("ic","Cumulative daily Pearson IC",1,"cumulative_ic.png"),
                                  ("rank_ic","Cumulative daily Rank IC",1,"cumulative_rank_ic.png"),
                                  ("matched_signal_return","Cumulative matched residual signal score (not a backtest)",1e4,"pseudo_pnl.png")]:
        wide=daily.pivot(index="date",columns="model",values=col).sort_index()
        fig,ax=plt.subplots(figsize=(9,3.4))
        (wide.cumsum()*scale).plot(ax=ax,lw=1.1)
        ax.axhline(0,lw=.6,color="black"); ax.set_title(title)
        ax.set_ylabel("Additive bps" if scale==1e4 else "Sum of daily IC")
        ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(out/file,dpi=150); plt.close(fig)
    wide=daily.pivot(index="date",columns="model",values="ic").sort_index()
    fig,ax=plt.subplots(figsize=(9,3.4))
    wide.rolling(20,min_periods=20).mean().plot(ax=ax,lw=1.1)
    ax.axhline(0,lw=.6,color="black"); ax.set_title("20 observed-day rolling IC")
    fig.tight_layout(); fig.savefig(out/"rolling_ic.png",dpi=150); plt.close(fig)
    for method,c in corr.items():
        n=len(c)
        fig,ax=plt.subplots(figsize=(max(4,n*.7+2),max(3,n*.65+1)))
        im=ax.imshow(c.to_numpy(float),vmin=-1,vmax=1,cmap="coolwarm")
        ax.set_xticks(range(n),c.columns,rotation=45,ha="right"); ax.set_yticks(range(n),c.index)
        for i in range(n):
            for j in range(n):
                z=c.iloc[i,j]
                ax.text(j,i,f"{z:.2f}" if np.isfinite(z) else "NA",ha="center",va="center",fontsize=8)
        fig.colorbar(im,ax=ax); ax.set_title(f"Forecast {method} correlation")
        fig.tight_layout(); fig.savefig(out/f"forecast_{method}_correlation.png",dpi=150); plt.close(fig)


class ForecastAnalytics:
    """Reusable evaluator with a strict common stock-time comparison.

    `phase='validation'` expects genuinely time-aware out-of-fold forecasts,
    not historical predictions made with final 2019–2024 coefficients.
    The evaluator cannot prove this provenance from parquet values alone.
    """
    def __init__(self, models, start=None, end=None, root=None, phase="test", lags=5,
                 min_cs=2, buckets=5, forecast_file=None):
        self.models=list(models)
        if not self.models or len(set(self.models))!=len(self.models):
            raise ValueError("Supply at least one distinct model")
        if any(not m or Path(m).name!=m or m in {".","..","ret","ts","ticker","date","model"} or m.startswith("ensemble_") for m in self.models):
            raise ValueError("Invalid or reserved model name")
        if any(m.lower() == "oracle" for m in self.models):
            raise ValueError("Oracle is a potential look-ahead upper bound; evaluate it separately, not in this ensemble tool")
        if phase not in {"validation","test"} or lags<0 or min_cs<2 or buckets<2:
            raise ValueError("Invalid phase, lags, min_cs or bucket count")
        self.phase=phase; self.lags=lags; self.min_cs=min_cs; self.buckets=buckets
        bounds=(TEST_START,TEST_END) if phase=="test" else ("2020-01-01",TEST_START)
        self.start=pd.Timestamp(start or bounds[0],tz=TZ)
        self.end=pd.Timestamp(end or bounds[1],tz=TZ)
        low=pd.Timestamp(TRAIN_START if phase=="validation" else TEST_START,tz=TZ)
        high=pd.Timestamp(TEST_START if phase=="validation" else TEST_END,tz=TZ)
        if not low<=self.start<self.end<=high:
            raise ValueError(f"Dates must stay within {phase} bounds (end exclusive)")
        # The filename differs deliberately to prevent accidental reuse of final-fit forecasts.
        self.forecast_file=forecast_file or ("validation_forecast.parquet" if phase=="validation" else "forecast.parquet")
        if Path(self.forecast_file).name!=self.forecast_file:
            raise ValueError("forecast_file must be a basename under each model directory")
        if phase=="validation" and self.forecast_file=="forecast.parquet":
            raise ValueError("Use a separate, verified out-of-fold validation file")
        self.root=find_root(root)

    def load(self):
        target_path=self.root/"data/target/1h_bar.parquet"
        effective_end=self.end
        # Exclude the final available trading date before a validation boundary
        # if the window can cross that boundary. Use the exchange calendar, not weekdays.
        if self.phase=="validation":
            try:
                import pandas_market_calendars as mcal
            except ImportError as e:
                raise ImportError("Validation requires pandas_market_calendars to purge the label boundary") from e
            schedule=mcal.get_calendar("NYSE").schedule(start_date=self.end.date()-pd.Timedelta(days=14),end_date=self.end.date()-pd.Timedelta(days=1))
            if schedule.empty:
                raise ValueError("No NYSE session before validation end")
            last=pd.Timestamp(schedule.index[-1].date(),tz=TZ)
            effective_end=last
            self.purged_validation_day=str(last.date())
        self.target,self.target_input_rows=load_panel(target_path,"ret",self.start,effective_end)
        if self.target.empty:
            raise ValueError("No valid targets in selected period")
        self.forecasts={}; self.input_rows={}
        for name in self.models:
            path=self.root/"data/forecasts"/name/self.forecast_file
            f,n=load_panel(path,"forecast",self.start,effective_end)
            if f.empty:
                raise ValueError(f"No finite forecasts: {path}")
            self.forecasts[name]=f; self.input_rows[name]=n
        common=None
        for name,f in self.forecasts.items():
            z=f.rename(columns={"forecast":name})
            common=z if common is None else common.merge(z,on=KEYS,validate="one_to_one")
        self.common_forecasts=common.sort_values(KEYS).reset_index(drop=True)
        self.common=self.common_forecasts.merge(self.target,on=KEYS,validate="one_to_one")
        return self

    def individual_summary(self):
        summaries=[]; hours=[]; daily=[]; tails=[]; cov=[]
        for name,f in self.forecasts.items():
            info=weighted_coverage(f,self.target)
            info.update(model=name,input_rows_before_value_filter=self.input_rows[name])
            cov.append(info)
            panel=f.rename(columns={"forecast":name}).merge(self.target,on=KEYS,validate="one_to_one")
            h,d,t=cross_sections(panel,[name],self.min_cs,self.buckets)
            summaries.append(complete_summary(h,d,[name],self.lags)); hours.append(h); daily.append(d)
            tails.append(quintile_summary(d,t,self.buckets))
        def concat(x): return pd.concat(x,ignore_index=True) if x else pd.DataFrame()
        return (pd.concat(summaries).join(pd.DataFrame(cov).set_index("model")),concat(hours),concat(daily),concat(tails))

    def common_sample_summary(self):
        h,d,t=cross_sections(self.common,self.models,self.min_cs,self.buckets)
        return complete_summary(h,d,self.models,self.lags),h,d,quintile_summary(d,t,self.buckets)

    def forecast_correlation(self):
        return forecast_correlations(self.common_forecasts,self.models,self.min_cs)

    def ensemble_summary(self, weights, label="ensemble_equal", leave_one_out=True, base_hourly=None):
        w=validate_weights(weights,self.models)
        # Use forecast-only intersection; never filter constituents by future target.
        f=self.common_forecasts.copy()
        f[label]=f[self.models].to_numpy(float)@w
        names=[*self.models,label]
        if label != "ensemble_equal":
            f["ensemble_equal"] = f[self.models].mean(axis=1)
            names.append("ensemble_equal")
        loo=[]
        if leave_one_out and len(self.models)>1:
            for i,m in enumerate(self.models):
                v=w.copy(); v[i]=0
                if v.sum()<=0:
                    continue
                new=f"ensemble_without_{m}"
                f[new]=f[self.models].to_numpy(float)@(v/v.sum()); names.append(new); loo.append((m,new))
        panel=f.merge(self.target,on=KEYS,validate="one_to_one")
        if base_hourly is None:
            base_hourly,_,_=cross_sections(self.common,self.models,self.min_cs,self.buckets)
        panel=panel.loc[panel.ts.isin(base_hourly.ts)]
        # A constant candidate must not discard valid cross-sections of the base models.
        hs,ds,ts=[],[],[]
        h,d,t=cross_sections(panel,self.models,self.min_cs,self.buckets)
        hs.append(h); ds.append(d); ts.append(t)
        for candidate in names[len(self.models):]:
            h,d,t=cross_sections(panel,[candidate],self.min_cs,self.buckets)
            hs.append(h); ds.append(d); ts.append(t)
        def combine(frames):
            valid=[x for x in frames if not x.empty]
            return pd.concat(valid,ignore_index=True) if valid else frames[0]
        h,d,t=combine(hs),combine(ds),combine(ts)
        s=complete_summary(h,d,names,self.lags)
        delta_rows=[]
        for m,new in loo:
            v=paired_ic(h,label,new,self.lags)
            v["delta_ic_full_minus_without"]=v.pop("delta_ic")
            delta_rows.append(dict(removed_model=m,**v))
        delta=pd.DataFrame(delta_rows,columns=["removed_model","delta_ic_full_minus_without","hac_t_delta","days","timestamps"])
        coverage=weighted_coverage(f[KEYS+[label]].rename(columns={label:"forecast"}),self.target)
        # Coverage is for all ensemble forecast keys, prior to valid-IC filtering.
        return s,h,d,quintile_summary(d,t,self.buckets),delta,coverage

    def additional_diagnostics(self, own_hourly, common_hourly):
        distributions,positions,position_days,coverage,coverage_hours=[],[],[],[],[]
        for scope in ["individual","common"]:
            for name in self.models:
                f=(self.forecasts[name] if scope=="individual" else
                   self.common_forecasts[KEYS+[name]].rename(columns={name:"forecast"}))
                h=own_hourly if scope=="individual" else common_hourly
                h=h.loc[h.model.eq(name)]
                ident=dict(scope=scope,model=name)
                distributions.append(dict(**ident,**distribution_summary(f,self.target)))
                ps,pd_=position_concentration(f,self.min_cs)
                positions.append(dict(**ident,**ps))
                position_days.append(pd_.assign(**ident))
                cs,ch=sample_coverage(f,self.target,h,self.min_cs)
                coverage.append(dict(**ident,**cs))
                coverage_hours.append(ch.assign(**ident))
        return dict(forecast_distribution=pd.DataFrame(distributions),
                    position_summary=pd.DataFrame(positions),
                    position_daily=pd.concat(position_days,ignore_index=True),
                    sample_coverage=pd.DataFrame(coverage),
                    coverage_by_hour=pd.concat(coverage_hours,ignore_index=True))

    def run(self, out=None, benchmark=None, weights_file=None, learn_rule=None,
            validation_oof_confirmed=False, risk_provider=None, plots=True):
        if learn_rule and (self.phase!="validation" or not validation_oof_confirmed):
            raise ValueError("Learning weights requires validation phase and --validation-oof-confirmed")
        if learn_rule and weights_file:
            raise ValueError("Choose either learning weights or applying frozen weights")
        if weights_file and self.phase!="test":
            raise ValueError("Frozen weights are applied only to the test phase")
        out=Path(out or self.root/"data/forecast_analytics"/self.phase)
        out.mkdir(parents=True,exist_ok=True)
        self.load()
        own,oh,od,oq=self.individual_summary()
        common,ch,cd,cq=self.common_sample_summary()
        common["common_target_coverage"]=len(self.common)/len(self.target)
        common["common_valid_ic_target_coverage"]=common.rows/len(self.target)
        corr=self.forecast_correlation()
        benchmark=benchmark or self.models[0]
        if benchmark not in self.models:
            raise ValueError("Benchmark must be one of the input models")
        weights=positive_weights(common,"equal",self.models)
        label="ensemble_equal"
        if learn_rule:
            weights=positive_weights(common,learn_rule,self.models)
            label=f"ensemble_{learn_rule}_validation"
            info=dict(rule=learn_rule,weights=weights,models=self.models,phase="validation",
                      start=str(self.start),end_exclusive=str(self.end),forecast_file=self.forecast_file,
                      purged_day=self.purged_validation_day,oof_confirmed_by_caller=True,
                      note="Validation-selected weights; no test labels used by this routine.")
            (out/"frozen_weights.json").write_text(json.dumps(info,indent=2)+"\n")
        elif weights_file:
            info=json.loads(Path(weights_file).read_text())
            if info.get("phase")!="validation" or not info.get("oof_confirmed_by_caller"):
                raise ValueError("Expected weights learned on confirmed validation forecasts")
            if not pd.Timestamp(info["end_exclusive"])<=pd.Timestamp(TEST_START,tz=TZ):
                raise ValueError("Weights contain a test-period training boundary")
            weights=info["weights"]; label="ensemble_frozen"
        validate_weights(weights,self.models)
        es,eh,ed,eq,loo,ec=self.ensemble_summary(weights,label,base_hourly=ch)
        reports={"individual_summary":own,"common_sample_summary":common,"individual_hourly":oh,
                 "individual_daily":od,"individual_quintiles":oq,"common_hourly":ch,"common_daily":cd,
                 "common_quintiles":cq,"paired_ic_vs_benchmark":paired_delta(ch,benchmark,self.lags,self.models),
                 "forecast_pearson_correlation":corr["pearson"],"forecast_spearman_correlation":corr["spearman"],
                 "daily_ic_correlation":cd.pivot(index="date",columns="model",values="ic").reindex(columns=self.models).astype(float).corr(),
                 "ensemble_summary":es,"ensemble_daily":ed,"ensemble_quintiles":eq,
                 "ensemble_ic_vs_benchmark":paired_delta(eh,benchmark,self.lags,list(es.index)),
                 "leave_one_out":loo,"ensemble_coverage":pd.DataFrame([ec])}
        reports.update(self.additional_diagnostics(oh,ch))
        # Additional time-of-day / quarter diagnostics, all descriptive.
        ch2=ch.assign(hour=pd.to_datetime(ch.ts).dt.hour)
        rows=[]
        for (name,hour),g in ch2.groupby(["model","hour"]):
            g=g.sort_values("date"); rows.append(dict(model=name,hour=hour,days=len(g),ic=g.ic.mean(),rank_ic=g.rank_ic.mean(),hac_t_ic=hac_t(g.ic,self.lags)))
        reports["ic_by_hour"]=pd.DataFrame(rows,columns=["model","hour","days","ic","rank_ic","hac_t_ic"])
        rows=[]
        for (name,q),g in cd.assign(quarter=pd.to_datetime(cd.date).dt.to_period("Q")).groupby(["model","quarter"]):
            g=g.sort_values("date"); rows.append(dict(model=name,quarter=str(q),days=len(g),ic=g.ic.mean(),rank_ic=g.rank_ic.mean(),hac_t_ic=hac_t(g.ic,self.lags)))
        reports["ic_by_quarter"]=pd.DataFrame(rows,columns=["model","quarter","days","ic","rank_ic","hac_t_ic"])
        for name,d in reports.items():
            # Preserve meaningful row labels (model/correlation), not RangeIndex.
            d.to_csv(out/f"{name}.csv",index=not isinstance(d.index,pd.RangeIndex))
        if plots:
            plot_data=ed[ed.model.isin([*self.models,label,"ensemble_equal"])]
            if plot_data.empty:
                plot_data=od
            plot_outputs(plot_data,corr,out)
        meta=dict(schema_version=2,phase=self.phase,start=str(self.start),end_exclusive=str(self.end),models=self.models,
                  forecast_file=self.forecast_file,hac_lags=self.lags,min_cs=self.min_cs,buckets=self.buckets,
                  target_input_rows=self.target_input_rows,target_valid_rows=len(self.target),
                  common_forecast_rows=len(self.common_forecasts),common_matched_rows=len(self.common),
                  common_valid_ic_timestamps=int(common.valid_timestamps.iloc[0]),benchmark=benchmark,
                  ensemble_weights=weights,ensemble_label=label,
                  purged_validation_day=getattr(self,"purged_validation_day",None),
                  risk_provider_used=risk_provider is not None and not ch.empty,
                  comparison_status="ok" if not ch.empty else "no_shared_valid_cross_sections",
                  ensemble_candidate_samples_may_differ=True,
                  caveats=["Targets are team forward residual returns; no raw portfolio PnL.",
                           "All forecasts assumed decimal return units, as required by team; provenance and timing must be verified by model authors.",
                           "Common forecast universe is the intersection of submitted forecasts, not all tradable names.",
                           "Matched-sample pseudo positions condition on target availability. Weighted coverage and position concentration are based on forecast-only weights.",
                           "Common IC uses stock-time intersection and timestamps with defined IC for every submitted model. Constant or too-small cross-sections are excluded and counted.",
                           "Ensemble candidates use those shared valid timestamps, with candidate-specific undefined ICs omitted. Paired deltas align exact timestamps before daily averaging.",
                           "Time coverage is relative to observed finite team targets, not an independently verified exchange calendar. Complete days are relative to observed target timestamps.",
                           "Forecast distributions are pooled on forecast-only keys; the matched scale ratio uses identical forecast/target keys. Position concentration averages active books by day.",
                           "Average available timestamp books by day; not a self-financing PnL or net Sharpe.",
                           "HAC lags count observed days, not exchange-calendar gaps; CIs approximate and not multiplicity-adjusted.",
                           "Leave-one-out and test-period comparisons are descriptive; never select using test results and call the same test independent.",
                           "Ensemble uses raw decimal forecasts, no standardization; weights are equal or validation-only. All submitted models must have forecasts on a key, even if a model has zero weight; this preserves comparison universe.",
                           "Risk diagnostics, if enabled, condition on matched targets and require caller-verified point-in-time one-day covariance."])
        (out/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
        print("\nINDIVIDUAL SAMPLE\n",own.reindex(columns=["mean_ic","mean_rank_ic","hac_t_ic","annualized_icir","target_coverage","weighted_return_coverage"]).round(5).to_string())
        print("\nCOMMON SAMPLE\n",common[["mean_ic","mean_rank_ic","hac_t_ic","annualized_icir","q_spread_bps","matched_pseudo_sharpe_like","oos_r2_vs_zero"]].round(5).to_string())
        print("\nENSEMBLE (descriptive comparisons)\n",es[["mean_ic","mean_rank_ic","hac_t_ic","matched_pseudo_mean_bps"]].round(5).to_string())
        print("Weights:",weights)
        if ch.empty:
            print("Warning: no shared valid IC timestamps; individual diagnostics remain available.")
        if risk_provider is not None and not ch.empty:
            rh,rd,rs=risk_diagnostics(self.common.loc[self.common.ts.isin(ch.ts)],self.models,risk_provider,self.lags,self.min_cs)
            rh.to_csv(out/"risk_hourly.csv",index=False); rd.to_csv(out/"risk_daily.csv",index=False); rs.to_csv(out/"risk_summary.csv")
            print("\nMATCHED-SAMPLE RISK DIAGNOSTICS\n",rs.round(6).to_string())
        else:
            print("Risk diagnostics skipped (no adapter or no shared valid sample).")
        print(f"\nSaved: {out.resolve()}\nNo model refit; test results must not be used for selection.")
        return reports


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models",nargs="+",required=True,help="Explicit model IDs; do not include oracle in a tradable ensemble")
    p.add_argument("--root",type=Path); p.add_argument("--out",type=Path)
    p.add_argument("--phase",choices=["test","validation"],default="test")
    p.add_argument("--start"); p.add_argument("--end",help="Exclusive date")
    p.add_argument("--forecast-file",help="Default forecast.parquet for test, validation_forecast.parquet for validation")
    p.add_argument("--lags",type=int,default=5); p.add_argument("--min-cs",type=int,default=2)
    p.add_argument("--buckets",type=int,default=5); p.add_argument("--benchmark")
    p.add_argument("--learn-weights",choices=["equal","ic","icir"],help="Validation-only heuristic, clipped positive scores")
    p.add_argument("--validation-oof-confirmed",action="store_true",help="Confirm historical forecasts were fit using only earlier information")
    p.add_argument("--weights-file",type=Path,help="Frozen validation weights JSON")
    p.add_argument("--risk-provider",help="module:function returning labelled one-day covariance DataFrame from (ts,tickers)")
    p.add_argument("--no-plots",action="store_true")
    a=p.parse_args()
    provider=None
    if a.risk_provider:
        module,sep,func=a.risk_provider.partition(":")
        if not sep: p.error("--risk-provider requires module:function")
        provider=getattr(importlib.import_module(module),func)
    analytics=ForecastAnalytics(a.models,a.start,a.end,a.root,a.phase,a.lags,a.min_cs,a.buckets,a.forecast_file)
    analytics.run(a.out,a.benchmark,a.weights_file,a.learn_weights,a.validation_oof_confirmed,provider,not a.no_plots)


if __name__=="__main__":
    main()
