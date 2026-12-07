import numpy as np
import pytest
from baseline_adapters import thresholds

@pytest.mark.parametrize('method,params',[
 ('B2',{'scale':2.,'lifetime':8}),('B4',{'window':252,'mixing':.001,'expert_eta':2.72}),
 ('B5',{'lr':.05,'window':100}),('B7',{'lr':.01,'p_order':1,'bias':1}),
 ('B8',{'lr':.05,'window':100}),('TWC',{'window':100}),('RWC',{'window':100,'decay':.99})])
def test_signed_thresholds_are_causal(method,params):
    s=np.random.default_rng(5).normal(-1,1,160)
    full=thresholds(method,s,.05,**params)
    short=thresholds(method,s[:120],.05,**params)
    np.testing.assert_allclose(full[:120],short,rtol=0,atol=0)
    alt=s.copy();alt[100]=100
    changed=thresholds(method,alt,.05,**params)
    np.testing.assert_allclose(full[:101],changed[:101],rtol=0,atol=0)
    assert np.isfinite(full[100:]).all()

def test_signed_scores_not_absolute_for_window_control():
    out=thresholds('TWC',-np.ones(110),.05,window=100)
    assert out[-1]==-1

def test_spci_signed_prefix():
    s=np.random.default_rng(3).normal(size=70)
    out=thresholds('B1',s,.05,p_order=5,window=100)
    small=thresholds('B1',s[:55],.05,p_order=5,window=100)
    np.testing.assert_allclose(out[:55],small)


def test_cptc_threshold_before_current_score():
    s=np.random.default_rng(3).normal(size=150)
    probs=np.tile([.7,.2,.1],(150,1))
    full=thresholds('B6',s,.05,probabilities=probs,gamma=.01,burnin=50)
    s[100]=100
    alt=thresholds('B6',s,.05,probabilities=probs,gamma=.01,burnin=50)
    np.testing.assert_allclose(full[:101],alt[:101])

def test_pid_scorecaster_is_prefix_causal():
    s=np.random.default_rng(23).normal(size=125)
    p={'lr':.05,'window':100,'Csat':5.,'KI':1.,'scorecast':True}
    out=thresholds('B3',s,.05,**p)
    short=thresholds('B3',s[:115],.05,**p)
    np.testing.assert_allclose(out[:115],short,rtol=0,atol=0)
