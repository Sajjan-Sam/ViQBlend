"""Causal VIX-conditioned GARCH calibration used by the breach-feedback benchmarks.

Inputs must already be causal forecasts and forecast-origin signals. No fitting,
centering estimation, or future-information access takes place in this module.
"""
import numpy as np


def calibrate(base_var, sigma, loss, origin_percentile, alpha, eta, gamma, m,
              rho=0., initial_c=0., initial_p=0., constant_pulse=False):
    q, s, y, u = [np.asarray(a, dtype=float) for a in
                   (base_var, sigma, loss, origin_percentile)]
    if not (q.ndim == s.ndim == y.ndim == u.ndim == 1 and len(q)==len(s)==len(y)==len(u)):
        raise ValueError('Inputs must be equal-length one-dimensional arrays')
    if not all(np.isfinite(a).all() for a in (q,s,y,u)) or np.any(s <= 0):
        raise ValueError('Finite inputs and strictly positive sigma required')
    if not (np.isfinite([alpha, eta, gamma, rho, m]).all()
            and 0 < alpha < 1 and eta > 0 and 0 <= gamma <= eta and 0 <= rho <= 1
            and 0 <= m <= 1 and np.all((u>=0)&(u<=1))):
        raise ValueError('Invalid alpha, eta, gamma, rho, m or percentile')
    n=len(q)
    out={k:np.empty(n) for k in ('predicted_var','persistent_before','pulse_before',
                                'persistent_after','pulse_after','violation')}
    c,p=float(initial_c),float(initial_p)
    if not np.isfinite([c, p]).all():
        raise ValueError('Finite initial calibration states required')
    for t in range(n):
        # The target loss enters only after the forecast is recorded.
        out['persistent_before'][t],out['pulse_before'][t]=c,p
        threshold=q[t]+s[t]*(c+p)
        hit=float(y[t]>threshold)
        out['predicted_var'][t],out['violation'][t]=threshold,hit
        h=hit-alpha
        c+=eta*h
        p=rho*p+gamma*(1. if constant_pulse else u[t]-m)*h
        out['persistent_after'][t],out['pulse_after'][t]=c,p
    return out
