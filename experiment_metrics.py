"""VaR backtests and paired moving-block bootstrap; percentage-point losses."""
import numpy as np
from scipy.special import xlogy
from scipy.stats import beta, chi2


def pinball(loss, threshold, alpha):
    e=np.asarray(loss)-np.asarray(threshold)
    return np.where(e>0,(1-alpha)*e,-alpha*e)


def _ll(success, total, probability):
    return xlogy(success, probability)+xlogy(total-success,1-probability)


def coverage_metrics(loss, threshold, alpha, consecutive=True):
    y,q=np.asarray(loss,float),np.asarray(threshold,float)
    if len(y)!=len(q) or len(y)==0 or not (np.isfinite(y).all() and np.isfinite(q).all()):
        raise ValueError('Metrics require equal, nonempty, finite arrays')
    hits=(y>q).astype(int); n=len(y); k=int(hits.sum()); phat=k/n
    lo=0. if k==0 else beta.ppf(.025,k,n-k+1)
    hi=1. if k==n else beta.ppf(.975,k+1,n-k)
    uc=max(0.,2*(_ll(k,n,phat)-_ll(k,n,alpha)))
    ind=np.nan; cc=np.nan
    if consecutive and n>1:
        counts=np.array([[np.sum((hits[:-1]==i)&(hits[1:]==j)) for j in (0,1)] for i in (0,1)])
        totals=counts.sum(axis=1)
        if np.all(totals>0):
            p=counts[:,1].sum()/counts.sum()
            ll0=_ll(counts[:,1].sum(),counts.sum(),p)
            ll1=sum(_ll(counts[i,1],totals[i],counts[i,1]/totals[i]) for i in (0,1))
            stat=max(0.,2*(ll1-ll0));ind=float(chi2.sf(stat,1));cc=float(chi2.sf(uc+stat,2))
    dq=np.nan
    if consecutive and n>20:
        h=hits-alpha
        X=np.column_stack([np.ones(n-4),q[4:]]+[h[4-j:n-j] for j in range(1,5)])
        if np.linalg.matrix_rank(X)==X.shape[1]:
            fitted=X@np.linalg.lstsq(X,h[4:],rcond=None)[0]
            dq=float(chi2.sf(float(fitted@fitted/(alpha*(1-alpha))),X.shape[1]))
    return {'N':n,'violations':k,'violation_rate_pct':100*phat,'ci_low_pct':100*lo,
            'ci_high_pct':100*hi,'quantile_loss':float(pinball(y,q,alpha).mean()),
            'mean_var_pct':float(q.mean()),'mean_excess_loss_pct':float((y-q)[hits==1].mean()) if k else np.nan,
            'kupiec_p':float(chi2.sf(uc,1)),'christoffersen_ind_p':ind,'christoffersen_cc_p':cc,
            'dq_p':dq,'calibration_error_pp':100*(phat-alpha)}


def block_bootstrap(differences, block_length=20, resamples=2000, seed=20261201, session_indices=None):
    d=np.asarray(differences,float);n=len(d)
    if n==0 or not np.isfinite(d).all():raise ValueError('Nonempty finite differences required')
    b=min(block_length,n);rng=np.random.default_rng(seed)
    index=np.arange(n) if session_indices is None else np.asarray(session_indices)
    if len(index)!=n or np.any(np.diff(index)<=0):raise ValueError('Session indices must be strictly increasing and aligned')
    segments=np.split(np.arange(n),np.flatnonzero(np.diff(index)!=1)+1)
    if len(segments)>1:
        # Preserve each retained segment's original weight, including short tails.
        totals=np.zeros(resamples);eligible_blocks=0
        for segment in segments:
            local_b=min(b,len(segment));candidates=len(segment)-local_b+1
            eligible_blocks+=candidates
            starts=rng.integers(0,candidates,size=(resamples,int(np.ceil(len(segment)/local_b))))
            for i,st in enumerate(starts):
                positions=(st[:,None]+np.arange(local_b)).ravel()[:len(segment)]
                totals[i]+=d[segment[positions]].sum()
        lo,hi=np.quantile(totals/n,[.025,.975])
        return {'difference':float(d.mean()),'ci_low':float(lo),'ci_high':float(hi),
                'block_length':b,'resamples':resamples,'seed':seed,'N':n,'eligible_blocks':eligible_blocks}
    while True:
        candidates=np.arange(n-b+1)
        eligible=candidates[index[candidates+b-1]-index[candidates]==b-1]
        if len(eligible) or b==1:break
        b-=1
    starts=rng.choice(eligible,size=(resamples,int(np.ceil(n/b))))
    means=np.empty(resamples)
    # Non-circular overlapping moving blocks; preserve pairing by resampling differences.
    for i,st in enumerate(starts):means[i]=d[(st[:,None]+np.arange(b)).ravel()[:n]].mean()
    lo,hi=np.quantile(means,[.025,.975])
    return {'difference':float(d.mean()),'ci_low':float(lo),'ci_high':float(hi),
            'block_length':b,'resamples':resamples,'seed':seed,'N':n,'eligible_blocks':len(eligible)}
