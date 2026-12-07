import numpy as np
import pandas as pd
from causal_forecasts import garch_forecasts

def test_garch_prefix_and_target_loss_not_used():
    r=np.random.default_rng(8).standard_t(8,145)
    d=pd.DataFrame({'Date':pd.date_range('2017-01-01',periods=len(r)), 'Return':r})
    full, _=garch_forecasts(d,min_history=100,refit=21)
    short, _=garch_forecasts(d.iloc[:130],min_history=100,refit=21)
    np.testing.assert_allclose(full.sigma[:130],short.sigma,equal_nan=True,rtol=0,atol=0)
    alt=d.copy();alt.loc[125:,'Return']=50
    other,_=garch_forecasts(alt,min_history=100,refit=21)
    np.testing.assert_allclose(full.sigma[:126],other.sigma[:126],equal_nan=True,rtol=0,atol=0)
    assert full.loc[100,'fit_last_date'] == str(d.Date.iloc[99].date())
    assert full.sigma.iloc[100:].gt(0).all()

def test_quantile_fit_handles_ties_with_lp_fallback():
    from causal_forecasts import fit_quantile_coefficients
    X=np.ones((100,1));y=np.r_[np.zeros(90),np.full(10,10.)]
    beta,audit=fit_quantile_coefficients(X,y,.95,max_iter=1)
    np.testing.assert_allclose(beta,[10.],atol=1e-7)
    assert audit['solver']=='linear_program'

def test_archived_garch_parameters_replay_forecasts():
    from causal_forecasts import replay_garch_forecasts
    r=np.random.default_rng(18).normal(size=145)
    d=pd.DataFrame({'Date':pd.date_range('2017-01-01',periods=len(r)),'Return':r})
    original,audit=garch_forecasts(d,min_history=100)
    replay=replay_garch_forecasts(d,audit)
    for name in ['mu','sigma','nu','base_var_0.05','base_var_0.01']:
        np.testing.assert_allclose(original[name],replay[name],rtol=1e-12,atol=1e-12,equal_nan=True)
