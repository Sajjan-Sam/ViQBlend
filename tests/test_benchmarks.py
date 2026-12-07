import numpy as np

from baseline_adapters import thresholds
from scripts.evaluate_benchmarks import caviar_path, cop_correction, reality_check, regime_intervals


def test_cop_scale_point_five_matches_existing_adapter():
    scores = np.random.default_rng(2).normal(size=35)
    adjusted = cop_correction(scores, .05, lr=.02, window=7, scale=.5)
    np.testing.assert_allclose(adjusted, thresholds("B8", scores, .05, lr=.02, window=7))


def test_caviar_forecasts_at_refit_ignore_same_day_and_later_losses():
    rng = np.random.default_rng(8)
    loss = rng.normal(size=80)
    x = np.column_stack([np.ones(80), rng.uniform(1, 2, 80)])
    date_index = np.arange(len(loss))
    q = caviar_path(loss, x, date_index, .05, min_history=24, init=8, refit=7)
    changed = loss.copy()
    changed[45:] += 100
    other = caviar_path(changed, x, date_index, .05, min_history=24, init=8, refit=7)
    np.testing.assert_allclose(q[:46], other[:46], equal_nan=True)
    assert np.isfinite(q[45])


def test_reality_check_uses_one_sided_family_maximum_and_shared_blocks():
    rng = np.random.default_rng(5)
    d = rng.normal(size=200)
    result = reality_check(np.column_stack([d + 3., -d - 3.]), 10, 199)
    assert result["family_p"] == 1 / 200
    np.testing.assert_array_equal(result["candidate_adjusted_p"], [1 / 200, 1.])


def test_regime_intervals_keep_hits_and_membership_paired():
    member = np.tile([True, False], 30)
    intervals = regime_intervals(member, member, (10, 20), 49)
    assert all(row["moving_low_pct"] == row["moving_high_pct"] == 100 for row in intervals)
