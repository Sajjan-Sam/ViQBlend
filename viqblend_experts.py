"""Forecast paths for the 39 adaptive experts used by ViQBlend."""

import numpy as np

LEARNING_RATES = (.001, .0025, .005, .01, .025, .05, .1, .2, .4, .8, 1.6)
WINDOWS = (20, 63, 126, 252, 504)


def expert_bank(base, sigma, loss, percentile, alpha, centre, s0):
    """Return expert forecasts and the prior, with equal mass across five families."""
    base, sigma, loss, percentile = (np.asarray(values, float) for values in (base, sigma, loss, percentile))
    if base.ndim != 1 or not base.size or any(values.shape != (len(base),) for values in (base, sigma, loss, percentile)):
        raise ValueError("Equal nonempty one-dimensional inputs required")
    if not all(np.isfinite(values).all() for values in (base, sigma, loss, percentile)) or np.any(sigma <= 0):
        raise ValueError("Finite inputs and positive volatility required")
    if (not np.isfinite([alpha, centre, s0]).all() or not 0 < alpha < 1 or not 0 <= centre <= 1
            or s0 <= 0 or np.any((percentile < 0) | (percentile > 1))):
        raise ValueError("Invalid alpha, warm-up constants or percentiles")

    families = [[base]]
    for family in ("standard", "pulse", "raw"):
        paths = []
        for rate in LEARNING_RATES:
            predictions = np.empty_like(base)
            state, pulse = 0., 0.
            pulse_rate = .5 * rate if family == "pulse" else 0.
            for t, (threshold, target) in enumerate(zip(base, loss, strict=True)):
                if family == "raw":
                    predictions[t] = threshold + state
                    state += rate * s0 * (float(target > predictions[t]) - alpha)
                else:
                    predictions[t] = threshold + sigma[t] * (state + pulse)
                    error = float(target > predictions[t]) - alpha
                    state += rate * error
                    pulse = pulse_rate * (percentile[t] - centre) * error
            paths.append(predictions)
        families.append(paths)

    scores = (loss - base) / sigma
    rolling = []
    for window in WINDOWS:
        predictions = base.copy()
        for t in range(1, len(base)):
            history = scores[max(0, t - window):t]
            predictions[t] += sigma[t] * np.quantile(history, 1 - alpha, method="linear")
        rolling.append(predictions)
    families.append(rolling)

    forecasts = np.column_stack([path for paths in families for path in paths])
    prior = np.concatenate([np.full(len(paths), 1 / (len(families) * len(paths))) for paths in families])
    if not np.isfinite(forecasts).all():
        raise ValueError("Nonfinite expert forecast")
    return forecasts, prior
