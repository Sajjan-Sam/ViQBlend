"""ViQBlend, a fixed volatility-informed quantile blend for daily VaR."""

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from scipy.stats import t as student_t

from experiment_metrics import pinball
from viqblend_experts import expert_bank


def empirical_forecast(loss, mean_loss, scale, fallback, alpha, window, min_history=126):
    """Estimate the downside innovation quantile from already observed losses."""
    loss, mean_loss, scale, fallback = map(np.asarray, (loss, mean_loss, scale, fallback))
    if not 0 < alpha < 1 or not 1 <= min_history <= window:
        raise ValueError("Invalid empirical quantile settings")
    if any(a.shape != loss.shape or a.ndim != 1 or not np.isfinite(a).all()
           for a in (loss, mean_loss, scale, fallback)) or np.any(scale <= 0):
        raise ValueError("Aligned finite vectors and positive scales required")
    innovations = (loss - mean_loss) / scale
    quantiles = (pd.Series(innovations).shift(1)
                 .rolling(window, min_periods=min_history).quantile(1 - alpha).to_numpy())
    return np.where(np.isfinite(quantiles), mean_loss + scale * quantiles, fallback)


def implied_scale(loss, scale, lagged_vix, window=504, min_history=126):
    """Likelihood-weight five variance mixes using only earlier squared innovations.

    The rolling median matches VIX to GARCH units. The likelihood uses
    retrospective one-step errors of each mix in raw loss units.
    """
    loss, scale, lagged_vix = map(lambda a: np.asarray(a, float), (loss, scale, lagged_vix))
    if (not 1 <= min_history <= window
            or any(a.shape != loss.shape or a.ndim != 1 or not np.isfinite(a).all()
                   for a in (loss, scale, lagged_vix))
            or np.any(scale <= 0) or np.any(lagged_vix <= 0)):
        raise ValueError("Aligned finite vectors, positive scales and valid history required")
    concordance = (pd.Series(scale / lagged_vix).shift(1)
                   .rolling(window, min_periods=min_history).median().to_numpy())
    vix_scale = np.where(np.isfinite(concordance), concordance * lagged_vix, scale)
    fractions = np.linspace(0., 1., 5)
    variance = (1. - fractions) * scale[:, None] ** 2 + fractions * vix_scale[:, None] ** 2
    cost = 0.5 * (np.log(variance) + loss[:, None] ** 2 / variance)
    history = pd.DataFrame(cost).shift(1).rolling(window, min_periods=min_history).sum().to_numpy()
    history = np.where(np.isfinite(history), history, 0.)
    weights = np.exp(-(history - history.min(axis=1, keepdims=True)) / 10.)
    weights /= weights.sum(axis=1, keepdims=True)
    return np.sqrt((weights * variance).sum(axis=1))

def realized_loss_mix(experts, loss, alpha, scale, rate, share, prior):
    """Fixed-share aggregation on each expert's realized raw pinball loss."""
    prior = np.asarray(prior, float)
    weights = prior.copy()
    predictions = np.empty(len(loss))
    log_prior = np.log(prior)
    log_weights = log_prior.copy()
    for t, (expert_row, target) in enumerate(zip(experts, loss, strict=True)):
        predictions[t] = weights @ expert_row
        updated = log_weights - rate * pinball(target, expert_row, alpha) / scale
        if share:
            normalized = updated - logsumexp(updated)
            log_weights = np.logaddexp(np.log1p(-share) + normalized, np.log(share) + log_prior)
        else:
            log_weights = updated - updated.max()
        weights = softmax(log_weights)
    return predictions

def diversified_tail_blend(direct, asymmetric, implied, adaptive, alpha):
    """Combine four forecast paths using the same fixed rule in both markets."""
    if alpha not in (.05, .01):
        raise ValueError("The diversified blend supports 95% and 99% VaR")
    direct_weight = .4 if alpha == .05 else .1
    center = (np.asarray(asymmetric) + np.asarray(implied)) / 2
    return direct_weight * direct + (1 - direct_weight) * (.5 * center + .5 * adaptive)


def component_forecasts(history, eligible, indices, alpha, *, centre, s0, rate, share):
    """Build the four causal component paths on the supplied eligible dates."""
    target = history.Loss.to_numpy()
    vix = history.VIX_Lag1.to_numpy()
    available = np.isfinite(vix) & (vix > 0) & history.garch_sigma.notna().to_numpy()
    if not available[indices].all():
        raise ValueError("Missing lagged implied volatility on eligible dates")

    location = -history.garch_mu.to_numpy()[available]
    garch_sigma = history.garch_sigma.to_numpy()[available]
    dof = history.garch_nu.to_numpy()[available]
    scale = implied_scale(target[available] - location, garch_sigma, vix[available])
    fallback = location + scale * student_t.ppf(1 - alpha, dof) * np.sqrt((dof - 2) / dof)
    implied = empirical_forecast(target[available], location, scale, fallback, alpha, 1260)
    implied = implied[available.cumsum()[indices] - 1]

    base = eligible[f"base_var_{alpha}"].to_numpy()
    direct = eligible[f"qr_{alpha}"].to_numpy()
    direct = np.where(np.isfinite(direct), direct, base)
    asymmetric = history[f"gjr_base_var_{alpha}"].to_numpy()[indices]
    loss = eligible.Loss.to_numpy()
    experts, prior = expert_bank(base, eligible.sigma, loss, eligible.VIX_Percentile_Lag1, alpha, centre, s0)
    adaptive = realized_loss_mix(experts, loss, alpha, s0, rate, share, prior)
    components = np.column_stack([direct, asymmetric, implied, adaptive])
    if not np.isfinite(components).all():
        raise ValueError("Nonfinite ViQBlend forecast component")
    return components
