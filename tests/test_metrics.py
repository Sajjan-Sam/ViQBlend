import numpy as np
import pytest
from experiment_metrics import pinball, coverage_metrics, block_bootstrap

def test_upper_quantile_loss_and_exact_coverage():
    np.testing.assert_allclose(pinball(np.array([0.,4.]),np.array([2.,2.]),.05),[.1,1.9])
    r=coverage_metrics(np.arange(100.),np.full(100,94.),.05)
    assert r['violations']==5 and r['violation_rate_pct']==5
    assert r['ci_low_pct'] < 5 < r['ci_high_pct']
    assert r['kupiec_p'] == pytest.approx(1.)

def test_no_breaches_and_constant_paired_difference():
    r=coverage_metrics(np.zeros(100),np.ones(100),.01)
    assert r['violations']==0 and np.isnan(r['mean_excess_loss_pct'])
    assert np.isnan(r['christoffersen_ind_p'])
    r=block_bootstrap(np.full(100,.25),20,2000,42)
    assert r['difference']==pytest.approx(.25)
    assert r['ci_low']==pytest.approx(.25) and r['ci_high']==pytest.approx(.25)

def test_filtered_sessions_do_not_get_daily_dependence_tests():
    r=coverage_metrics(np.arange(100.),np.full(100,94.),.05,consecutive=False)
    assert np.isfinite(r['kupiec_p'])
    for k in ['christoffersen_ind_p','christoffersen_cc_p','dq_p']:assert np.isnan(r[k])

def test_block_bootstrap_does_not_bridge_removed_sessions():
    d=np.arange(60,dtype=float);index=np.r_[np.arange(30),np.arange(60,90)]
    r=block_bootstrap(d,10,2000,42,session_indices=index)
    assert r['eligible_blocks']==42


def test_disconnected_bootstrap_preserves_short_segment_weight():
    # The isolated first session still contributes 1/41 in every resample.
    d=np.r_[1000.,np.zeros(40)]
    index=np.r_[0,np.arange(100,140)]
    r=block_bootstrap(d,20,2000,42,session_indices=index)
    assert r['difference']==pytest.approx(1000/41)
    assert r['ci_low']==pytest.approx(1000/41)
    assert r['ci_high']==pytest.approx(1000/41)
