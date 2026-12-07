"""Expanding, strictly historical forecasters. Refits count trading sessions."""
import time
import warnings
import hashlib
import inspect
import json
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from arch import arch_model
from statsmodels.regression.quantile_regression import QuantReg
from sklearn.linear_model import QuantileRegressor


def forecast_fingerprint(data, kind, refit=21, asymmetric=False, alpha=None):
    columns=['Date','Return'] if kind=='garch' else ['Date','Loss','VIX_Lag1','RV_21']
    payload=data[columns].to_csv(index=False,date_format='%Y-%m-%d',float_format='%.17g').encode()
    source=inspect.getsource(garch_forecasts) if kind=='garch' else inspect.getsource(quantile_regression_forecasts)+inspect.getsource(fit_quantile_coefficients)
    config=json.dumps({'kind':kind,'refit':refit,'asymmetric':asymmetric,'alpha':alpha,'min_history':504},sort_keys=True).encode()
    return hashlib.sha256(payload+source.encode()+config).hexdigest()


def fit_quantile_coefficients(X, y, quantile, max_iter=10000):
    """Fit unpenalized QR; solve its convex LP if iterative IRLS stalls on ties."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fit=QuantReg(y,X).fit(q=quantile,max_iter=max_iter,p_tol=1e-7)
    audit={'warnings':[str(w.message) for w in caught],'iterations':fit.iterations}
    stalled=fit.iterations>=max_iter or any('Convergence' in w.category.__name__ for w in caught)
    if stalled:
        exact=QuantileRegressor(quantile=quantile,alpha=0.,fit_intercept=False,solver='highs').fit(X,y)
        audit['solver']='linear_program'
        return exact.coef_,audit
    audit['solver']='statsmodels_IRLS'
    return np.asarray(fit.params),audit


def garch_forecasts(data, min_history=504, refit=21, asymmetric=False):
    start=time.perf_counter();d=data.reset_index(drop=True)
    n=len(d); ret=d.Return.to_numpy(float)
    out=pd.DataFrame({'mu':np.nan,'sigma':np.nan,'nu':np.nan,'fit_last_date':None,
                      'fit_n':np.nan},index=d.index)
    audit=[];fit=None;v=None;last_fit=-refit
    for i in range(n):
        history=ret[:i];history=history[np.isfinite(history)]
        if len(history)<min_history:continue
        if fit is None or i-last_fit>=refit:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                fit=arch_model(history,mean='Constant',vol='GARCH',p=1,o=int(asymmetric),q=1,dist='StudentsT',rescale=False).fit(disp='off',show_warning=True,options={'maxiter':1000})
            if fit.convergence_flag!=0:
                raise RuntimeError(f'GARCH nonconvergence at {d.Date.iloc[i]}: {fit.optimization_result.message}')
            p=fit.params
            v=float(fit.forecast(horizon=1,reindex=False).variance.iloc[-1,0])
            fit_date=str(pd.Timestamp(d.Date.iloc[i-1]).date());fit_n=len(history);last_fit=i
            audit.append({'date':str(pd.Timestamp(d.Date.iloc[i]).date()),'fit_last_date':fit_date,'fit_n':fit_n,
                          'convergence_flag':fit.convergence_flag,'warnings':[str(w.message) for w in caught],
                          'params':p.to_dict()})
        else:
            e=ret[i-1]-p['mu']
            v=float(p['omega']+p['alpha[1]']*e*e+p['beta[1]']*v+(p.get('gamma[1]',0)*e*e*(e<0)))
        if not np.isfinite(v) or v<=0:raise RuntimeError('Invalid causal GARCH variance')
        out.loc[i]=[p['mu'],np.sqrt(v),p['nu'],fit_date,fit_n]
    for a in (.05,.01):
        z=student_t.ppf(1-a,out.nu.to_numpy(float))*np.sqrt((out.nu.to_numpy(float)-2)/out.nu.to_numpy(float))
        out[f'base_var_{a}']=-out.mu+out.sigma*z
    return out,{'runtime_seconds':time.perf_counter()-start,'fits':audit,'refit':refit,'min_history':min_history,'asymmetric':asymmetric}


def quantile_regression_forecasts(data,alpha,refit=21,min_history=504):
    """Direct loss QR: intercept, log lagged VIX, and causal 21-day RV."""
    start=time.perf_counter();d=data.reset_index(drop=True)
    X=np.column_stack([np.ones(len(d)),np.log(d.VIX_Lag1.to_numpy(float)),d.RV_21.to_numpy(float)])
    y=d.Loss.to_numpy(float);valid=np.isfinite(X).all(axis=1)&np.isfinite(y)
    qs=np.full(len(d),np.nan);last_fit=-refit;beta=None;audit=[]
    for i in range(len(d)):
        if not np.isfinite(X[i]).all():continue
        mask=valid[:i]
        if mask.sum()<min_history:continue
        if beta is None or i-last_fit>=refit:
            beta,fit_audit=fit_quantile_coefficients(X[:i][mask],y[:i][mask],1-alpha)
            last_fit=i
            audit.append({'date':str(pd.Timestamp(d.Date.iloc[i]).date()),'fit_last_date':str(pd.Timestamp(d.Date.iloc[i-1]).date()),'fit_n':int(mask.sum()),**fit_audit,'params':beta.tolist()})
        qs[i]=X[i]@beta
    return qs,{'runtime_seconds':time.perf_counter()-start,'fits':audit,'features':['intercept','log_VIX_Lag1','RV_21']}


def replay_garch_forecasts(data, audit):
    """Rebuild published causal forecasts from archived fits, avoiding optimizer drift."""
    d=data.reset_index(drop=True);ret=d.Return.to_numpy(float)
    schedule={record['date']:record for record in audit['fits']}
    if len(schedule)!=len(audit['fits']):raise ValueError('Duplicate archived fit dates')
    out=pd.DataFrame({'mu':np.nan,'sigma':np.nan,'nu':np.nan,'fit_last_date':None,'fit_n':np.nan},index=d.index)
    p=None;v=None;asymmetric=audit.get('asymmetric',False)
    for i in range(len(d)):
        date=str(pd.Timestamp(d.Date.iloc[i]).date())
        if date in schedule:
            rec=schedule[date];history=ret[:i];history=history[np.isfinite(history)]
            fit_date=str(pd.Timestamp(d.Date.iloc[i-1]).date())
            if rec['fit_n']!=len(history) or rec['fit_last_date']!=fit_date or fit_date>=date:
                raise ValueError('Archived fit does not match historical input dates/counts')
            p=rec['params'];model=arch_model(history,mean='Constant',vol='GARCH',p=1,o=int(asymmetric),q=1,dist='StudentsT',rescale=False)
            names=model.parameter_names()+model.volatility.parameter_names()+model.distribution.parameter_names()
            fixed=model.fix(np.array([p[name] for name in names]))
            v=float(fixed.forecast(horizon=1,reindex=False).variance.iloc[-1,0]);fit_n=len(history)
        elif p is not None:
            e=ret[i-1]-p['mu'];v=float(p['omega']+p['alpha[1]']*e*e+p['beta[1]']*v+p.get('gamma[1]',0)*e*e*(e<0))
        else:continue
        out.loc[i]=[p['mu'],np.sqrt(v),p['nu'],fit_date,fit_n]
    for alpha in (.05,.01):
        nu=out.nu.to_numpy(float);z=student_t.ppf(1-alpha,nu)*np.sqrt((nu-2)/nu)
        out[f'base_var_{alpha}']=-out.mu+out.sigma*z
    return out
