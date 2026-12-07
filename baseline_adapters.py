"""Explicit matched one-sided signed-score adaptations of research baselines.

See results/reproducibility.json and docs/methods.md for provenance/deviations.
No baseline receives the target score before its threshold is issued.
"""
from pathlib import Path
import importlib.util
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'external/SAOCP'))


def load_methods(repo):
    spec=importlib.util.spec_from_file_location('_methods_'+repo,ROOT/'external'/repo/'core/methods.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.tqdm=lambda x,*a,**k:x
    return module


def thresholds(method,scores,alpha,**params):
    s=np.asarray(scores,float);n=len(s)
    if method in ('B5','B8'):
        mod=load_methods('ECI' if method=='B5' else 'COP')
        fn=mod.ECI if method=='B5' else mod.COP
        return fn(s,alpha,params['lr'],T_burnin=params.get('window',100),ahead=1,proportional_lr=True)['q']
    if method=='B7':
        from conformalopt.main import ConformalPredictor
        obj=ConformalPredictor(alpha=alpha,lr_type='fixed',quantile_tracker='linear',
                 hypers={'lr':params['lr'],'p_order_qt':params.get('p_order',1),'bias':params.get('bias',1)})
        obj.init_active_fields();out=np.empty(n)
        for i,y in enumerate(s):
            out[i]=obj.predict();obj.step(out[i],y)
        return out
    if method=='B2':
        from online_conformal.saocp import SAOCP
        from online_conformal.utils import pinball_loss
        # Preserve author experts/meta weights; change only the score ingestion.
        obj=SAOCP(model=None,train_data=None,max_scale=params.get('scale',5),coverage=1-alpha,
                  lifetime=params.get('lifetime',8),horizon=1)
        offset=params.get('offset',5.)
        out=np.empty(n)
        for i,y in enumerate(s):
            out[i]=obj.predict(1)[1]-offset
            experts=obj.experts[1]
            s_hat=obj.predict(1)[1]
            for t in [t for t,e in experts.items() if e.expired]:experts.pop(t)
            experts[obj.t]=obj.create_expert(1,s_hat)
            meta_loss=pinball_loss(y+offset,obj.predict(1)[1],obj.coverage)
            for e in experts.values():e.update(y+offset,meta_loss)
            obj.t+=1
        return out
    if method=='B4':
        gamma=np.array([.001,.002,.004,.008,.016,.032,.064,.128])
        a=np.full(len(gamma),alpha);w=np.full(len(gamma),1/len(gamma));out=np.zeros(n)
        for t,y in enumerate(s):
            hist=s[max(0,t-params.get('window',252)):t]
            if len(hist):
                out[t]=np.quantile(hist,1-np.clip(w@a,0,1),method='higher')
                # beta is the upper-tail empirical rank, observed only after prediction.
                beta=np.mean(hist>=y)
            else:beta=alpha
            e=beta-a;loss=np.where(e>=0,alpha*e,(alpha-1)*e)
            a+=gamma*(alpha-(a>beta))
            logw=np.log(w)-params.get('expert_eta',2.72)*loss
            z=np.exp(logw-logw.max());z/=z.sum()
            mix=params.get('mixing',.001);w=(1-mix)*z+mix/len(w)
        return out
    if method in ('TWC','RWC'):
        out=np.zeros(n)
        for t in range(1,n):
            h=s[max(0,t-params.get('window',252)):t]
            if method=='TWC':out[t]=np.quantile(h,1-alpha,method='higher')
            else:
                w=params.get('decay',.99)**np.arange(len(h)-1,-1,-1)
                order=np.argsort(h);cdf=np.cumsum(w[order])/w.sum()
                out[t]=h[order[min(np.searchsorted(cdf,1-alpha),len(h)-1)]]
        return out
    if method=='B1':
        from sklearn_quantile import RandomForestQuantileRegressor
        p=params.get('p_order',5);window=params.get('window',252);out=np.zeros(n)
        for t in range(1,n):
            h=s[max(0,t-window):t]
            if len(h)<max(40,p+10):out[t]=np.quantile(h,1-alpha,method='higher');continue
            X=np.lib.stride_tricks.sliding_window_view(h,p)[:-1];y=h[p:]
            obj=RandomForestQuantileRegressor(n_estimators=10,max_depth=params.get('depth',2),
                  q=[1-alpha],n_jobs=1,random_state=42,criterion='squared_error')
            obj.fit(X,y);out[t]=np.asarray(obj.predict(h[-p:].reshape(1,-1))).ravel()[0]
        return out
    if method=='B3':
        mod=load_methods('PID_source')
        import hashlib
        config='vtag_'+hashlib.sha256(s.tobytes()).hexdigest()[:20]
        return mod.quantile_integrator_log_scorecaster(s,alpha,params['lr'],pd.DataFrame(index=np.arange(n)),
                params.get('window',100),params.get('Csat',1),params.get('KI',1),True,1,
                proportional_lr=True,scorecast=params.get('scorecast',True),config_name=config)['q']
    if method=='B6':
        probabilities=np.asarray(params['probabilities']);K=probabilities.shape[1]
        burnin=params.get('burnin',100);gamma=params.get('gamma',.01)
        samples={z:[params.get('sentinel',3.)] for z in range(K)}
        levels=np.full(K,alpha);fallback=[];out=np.zeros(n)
        rng=np.random.RandomState(42)
        for t,y in enumerate(s):
            if t<burnin:
                out[t]=np.quantile(s[:t],1-alpha) if t else 0.
                for z in range(K):
                    if probabilities[t,z]>.3:samples[z].append(y)
                fallback.append(y)
                continue
            # Preserve the source's ascending probability selection order.
            selected=[];mass=0.
            for z in np.argsort(probabilities[t],kind='stable'):
                if probabilities[t,z]==0:continue
                if mass>=1-alpha:break
                h=samples[z] if len(samples[z])>=25 else fallback+[params.get('sentinel',3.)]
                selected.append(np.quantile(h,np.clip(1-levels[z],0,1)))
                mass+=probabilities[t,z]
            out[t]=max(selected)
            z=rng.choice(K,p=probabilities[t])
            levels[z]+=gamma*(alpha-float(y>out[t]))
            samples[z].append(y)
        return out
    raise ValueError('Unknown method '+method)
