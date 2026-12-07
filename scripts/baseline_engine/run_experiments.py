"""Chronological benchmark runner for the online calibrators; run from the project root.

All selection uses validation loss only. Daily exports retain warm-up/validation
for timing audits; reported comparisons use identical target-day test dates.
"""
from pathlib import Path
import argparse,json,time,hashlib,platform,subprocess,warnings
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from M1_VTAG_calibration import calibrate
from causal_forecasts import garch_forecasts,quantile_regression_forecasts,forecast_fingerprint
from baseline_adapters import thresholds
from experiment_metrics import pinball,coverage_metrics,block_bootstrap
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
ALPHAS=(.05,.01);ETAS=(.025,.05,.1,.2);KS=(0.,.25,.5,1.)
MAIN=[f'B{i}' for i in range(1,9)]+['R1','R2','R3','R4','M1']
RESUME_MODELS=MAIN+['Memory_0.5_shared','Memory_0.5_tuned','Memory_1.0_shared',
                    'Memory_1.0_tuned','Constant_pulse','TWC','RWC']


def clean_json(x):
    if isinstance(x,dict):return {str(k):clean_json(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean_json(v) for v in x]
    if isinstance(x,np.ndarray):return clean_json(x.tolist())
    if isinstance(x,np.generic):return clean_json(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x


def save_json(path,x):path.write_text(json.dumps(clean_json(x),indent=2,allow_nan=False)+'\n')


def result_fingerprint(metadata, india_settings=None):
    """Provenance for a selected run, including adapters and transferred settings."""
    sources=['run_experiments.py','M1_VTAG_calibration.py','causal_forecasts.py',
             'baseline_adapters.py','experiment_metrics.py','requirements.txt']
    paths=[ROOT/name for name in sources]
    paths+=sorted((ROOT/'external').rglob('*.py'))
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths if p.is_file()}
    market=metadata.get('market','*')
    cache_paths=sorted(set(OUT.glob(f'{market}_base*.csv'))|set(OUT.glob(f'{market}_QR_*.csv')))
    caches={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in cache_paths}
    payload={'version':1,'sources':hashes,'dataset_sha256':metadata['dataset_sha256'],
             'alphas':ALPHAS,'etas':ETAS,'ks':KS,'models':RESUME_MODELS,
             'india_settings':india_settings,'forecast_caches':caches}
    return hashlib.sha256(json.dumps(clean_json(payload),sort_keys=True).encode()).hexdigest()


def completed_result_alphas(previous, data):
    """Reject corrupt saved rows before deciding which alpha runs can be reused."""
    if previous.duplicated(['alpha','model_id','date']).any():
        raise ValueError('Saved forecasts contain duplicate model/date rows; rerun without --resume')
    expected_dates=data.Date.dt.strftime('%Y-%m-%d').tolist()
    expected_splits=data.Split.tolist();completed=set()
    for alpha,z in previous.groupby('alpha'):
        for model,rows in z.groupby('model_id'):
            if rows.date.tolist()!=expected_dates or rows.split.tolist()!=expected_splits:
                raise ValueError(f'Saved {model} forecasts have incomplete dates or incorrect splits; rerun without --resume')
        if set(RESUME_MODELS).issubset(set(z.model_id)):completed.add(float(alpha))
    return completed


def prepare(market,lookback=252,refit=21,asymmetric=False):
    d=pd.read_csv(ROOT/f'data/processed/{market}_Final.csv',parse_dates=['Date'])
    fingerprint=forecast_fingerprint(d,'garch',refit,asymmetric)
    cache=OUT/f'{market}_base_{refit}_{int(asymmetric)}.csv'
    auditpath=cache.with_suffix('.json')
    if refit==21 and not asymmetric and (OUT/f'{market}_base_forecasts.csv').exists():
        f=pd.read_csv(OUT/f'{market}_base_forecasts.csv');audit=json.loads((OUT/f'{market}_base_audit.json').read_text())
    elif cache.exists():f=pd.read_csv(cache);audit=json.loads(auditpath.read_text())
    else:
        f,audit=garch_forecasts(d,refit=refit,asymmetric=asymmetric)
        audit['input_fingerprint']=fingerprint
        f.to_csv(cache,index=False);save_json(auditpath,audit)
    if audit.get('input_fingerprint')!=fingerprint:
        raise ValueError('Unverified or stale GARCH cache; run verify_saved_outputs.py before reuse, or remove the affected forecast cache and regenerate')
    d=pd.concat([d,f],axis=1)
    if lookback!=252:
        d['VIX_Percentile_Lag1']=d.VIX.rolling(lookback,min_periods=lookback).apply(lambda x:np.mean(x<=x[-1]),raw=True).shift(1)
    # RV_21 already excludes the target return; ranking it at t is causal.
    d['RV_Percentile']=d.RV_21.rolling(lookback,min_periods=lookback).apply(lambda x:np.mean(x<=x[-1]),raw=True)
    valid=d[['sigma','VIX_Percentile_Lag1','RV_Percentile','Loss']].notna().all(axis=1)
    # Use a contiguous eligible suffix. Never make updates across omitted dates.
    bad=np.flatnonzero(~valid.to_numpy());start=int(bad[-1]+1) if len(bad) else 0
    d=d.iloc[start:].reset_index(drop=True)
    warm=d.Split.eq('Train')
    if warm.sum()<100:raise ValueError(f'{market}: only {warm.sum()} complete causal warm-up rows for lookback {lookback}; at least 100 required')
    if not d.Split.eq('Validation').any():raise ValueError('No validation observations')
    test_expected=pd.read_csv(ROOT/f'data/processed/{market}_Test.csv').Date
    if d.loc[d.Split.eq('Test'),'Date'].dt.strftime('%Y-%m-%d').tolist()!=test_expected.tolist():
        raise ValueError('Eligibility would drop target test dates')
    return d,{'dataset_sha256':hashlib.sha256((ROOT/f'data/processed/{market}_Final.csv').read_bytes()).hexdigest(),'base_runtime_seconds':audit['runtime_seconds'],'warmup_N':int(warm.sum()),
              'warmup_start':str(d.loc[warm,'Date'].min().date()),'warmup_end':str(d.loc[warm,'Date'].max().date()),
              'm':float(d.loc[warm,'VIX_Percentile_Lag1'].mean()),
              'rv_m':float(d.loc[warm,'RV_Percentile'].mean()),'lookback':lookback,'refit':refit}


def run_market(market,india_settings=None,skip_baselines=False,resume=False):
    d,meta=prepare(market);frames=[];choices={};grid=[];runtime=[];failures=[]
    meta['market']=market
    meta['result_fingerprint']=result_fingerprint(meta,india_settings)
    completed=set()
    if resume and (OUT/f'{market}_daily_forecasts.csv').exists():
        previous=pd.read_csv(OUT/f'{market}_daily_forecasts.csv')
        completed=completed_result_alphas(previous,d)
        if completed:
            stored=json.loads((OUT/f'{market}_settings.json').read_text())
            if stored['metadata'].get('dataset_sha256')!=meta['dataset_sha256']:
                raise ValueError('Saved market results do not match current dataset; rerun without --resume')
            if stored['metadata'].get('result_fingerprint')!=meta['result_fingerprint']:
                raise ValueError('Saved results have legacy or changed source/configuration provenance; rerun without --resume')
            from verify_saved_outputs import validate_saved_inputs
            validate_saved_inputs(previous,d,market)
            frames=[previous[previous.alpha.isin(completed)]]
            old=stored['selected']
            choices={k:v for k,v in old.items() if float(k) in completed}
            grid=pd.read_csv(OUT/f'{market}_validation_grid.csv').query('alpha in @completed').to_dict('records')
            runtime=pd.read_csv(OUT/f'{market}_runtimes.csv').query('alpha in @completed').to_dict('records')
    warm=d.Split.eq('Train').to_numpy();val=d.Split.eq('Validation').to_numpy()
    y=d.Loss.to_numpy(float);sigma=d.sigma.to_numpy(float);u=d.VIX_Percentile_Lag1.to_numpy(float)
    # CPTC switching-state probabilities from a pre-validation fitted local GMM.
    features=np.column_stack([np.log(d.VIX_Lag1),np.log(d.RV_21)])
    scaler=StandardScaler().fit(features[warm]);Z=scaler.transform(features)
    gmm=GaussianMixture(n_components=3,covariance_type='full',reg_covar=1e-4,n_init=5,random_state=42).fit(Z[warm])
    probs=gmm.predict_proba(Z)
    meta['cptc_state_model']={'features':['log_VIX_Lag1','log_RV_21'],'scaler_mean':scaler.mean_.tolist(),
             'scaler_scale':scaler.scale_.tolist(),'means':gmm.means_.tolist(),'weights':gmm.weights_.tolist(),'covariances':gmm.covariances_.tolist(),'trained_on':'warm-up only; frozen through validation/test'}
    for alpha in ALPHAS:
        if alpha in completed:
            print(market,alpha,'resumed completed outputs',flush=True)
            continue
        key=str(alpha);q=d[f'base_var_{alpha}'].to_numpy(float);scores=(y-q)/sigma
        limit=len(d)
        pretest_end=int(np.flatnonzero(d.Split.eq('Test').to_numpy())[0])
        # Current-day regime used only from forecast-origin percentile.
        regime=np.where(u<.3,'Low',np.where(u<=.8,'Normal','High'))
        def add(model,pred,settings,elapsed,state=None,base_time=True):
            if not np.isfinite(pred).all():raise ValueError(f'{model}: nonfinite forecasts')
            f=pd.DataFrame({'market':market,'date':d.Date.dt.strftime('%Y-%m-%d'),'model_id':model,
                  'alpha':alpha,'split':d.Split,'loss':y,'base_var':q,'sigma':sigma,'predicted_var':pred,
                  'vix_percentile':u,'regime':regime,'violation':(y>pred).astype(int)})
            if state is not None:
                for k in ('persistent_before','persistent_after','pulse_before','pulse_after'):f[k]=state[k]
            frames.append(f);choices.setdefault(key,{})[model]=settings
            runtime.append({'market':market,'alpha':alpha,'model_id':model,'selected_pass_seconds':elapsed,
                            'base_seconds':meta['base_runtime_seconds'] if base_time else 0.,
                            'runtime_seconds':elapsed+(meta['base_runtime_seconds'] if base_time else 0.)})
        def choose(model,candidates,compute,freeze=False):
            nonlocal limit
            began=time.perf_counter();best=None;bestloss=np.inf;bestp=None
            limit=pretest_end
            if freeze:
                params=india_settings[key][model]
                candidates=[params]
            for params in candidates:
                st=time.perf_counter()
                try:
                    pred,state=compute(params)
                    validation=val[:limit]
                    loss=float(pinball(y[:limit][validation],pred[validation],alpha).mean()) if np.isfinite(pred[validation]).all() else np.inf
                    grid.append({'market':market,'alpha':alpha,'model_id':model,'parameters':json.dumps(params,sort_keys=True),
                             'validation_QL':loss,'frozen_from_India':freeze})
                    if loss<bestloss:bestloss=loss;best=(pred,state,time.perf_counter()-st);bestp=params
                except Exception as e:
                    grid.append({'market':market,'alpha':alpha,'model_id':model,'parameters':json.dumps(params,sort_keys=True),'error':str(e)})
            if best is None:raise RuntimeError(f'{model}: no valid validation candidate')
            limit=len(d)
            st=time.perf_counter();pred,state=compute(bestp);elapsed=time.perf_counter()-st
            add(model,pred,bestp,elapsed,state)
            runtime[-1]['tuning_total_seconds']=time.perf_counter()-began
            print(market,alpha,model,bestp,'validation QL',bestloss,flush=True)
            return bestp
        add('R1',q,{},0.)
        def vtag(params,signal=u,centre=meta['m'],rho=0.,constant=False):
            st=calibrate(q[:limit],sigma[:limit],y[:limit],signal[:limit],alpha,params['eta'],params.get('gamma',0.),centre,rho=rho,constant_pulse=constant)
            return st['predicted_var'],st
        r2=choose('R2',[{'eta':e,'gamma':0.} for e in ETAS],vtag)
        freeze=(market=='US' and india_settings is not None)
        m1=choose('M1',[{'eta':e,'gamma':e*k} for e in ETAS for k in KS],vtag,freeze=freeze)
        choose('R3',[{'eta':e,'gamma':e*k} for e in ETAS for k in KS],lambda p:vtag(p,d.RV_Percentile.to_numpy(float),meta['rv_m']))
        for rho in (.5,1.):
            st=time.perf_counter();pred,state=vtag(m1,rho=rho)
            add(f'Memory_{rho}_shared',pred,{**m1,'rho':rho},time.perf_counter()-st,state)
            choose(f'Memory_{rho}_tuned',[{'eta':e,'gamma':e*k} for e in ETAS for k in KS],lambda p:vtag(p,rho=rho),freeze=freeze)
        choose('Constant_pulse',[{'eta':e,'gamma':e*k} for e in ETAS for k in KS],lambda p:vtag(p,constant=True),freeze=freeze)
        # R4 fits its own direct loss forecaster on full eligible historical feature rows.
        qrpath=OUT/f'{market}_QR_{alpha}.csv';auditpath=qrpath.with_suffix('.json')
        full=pd.read_csv(ROOT/f'data/processed/{market}_Final.csv',parse_dates=['Date'])
        if qrpath.exists():
            qr=pd.read_csv(qrpath);qa=json.loads(auditpath.read_text())
            if qa.get('input_fingerprint')!=forecast_fingerprint(full,'qr',alpha=alpha):
                raise ValueError('Unverified or stale QR cache; verify or regenerate before reuse')
        else:
            qp,qa=quantile_regression_forecasts(full,alpha)
            qa['input_fingerprint']=forecast_fingerprint(full,'qr',alpha=alpha)
            qr=pd.DataFrame({'date':full.Date.dt.strftime('%Y-%m-%d'),'predicted_var':qp});qr.to_csv(qrpath,index=False);save_json(auditpath,qa)
        qp=qr.set_index('date').reindex(d.Date.dt.strftime('%Y-%m-%d')).predicted_var.to_numpy()
        # Warm-up QR may be unavailable; only pre-validation/test finite is required for this independent forecaster.
        if not np.isfinite(qp[~warm]).all():raise ValueError('R4 missing validation/test forecast')
        qframe=pd.DataFrame({'market':market,'date':d.Date.dt.strftime('%Y-%m-%d'),'model_id':'R4','alpha':alpha,
                 'split':d.Split,'loss':y,'base_var':q,'sigma':sigma,'predicted_var':qp,
                 'vix_percentile':u,'regime':regime,'violation':np.where(np.isfinite(qp),(y>qp).astype(float),np.nan)})
        frames.append(qframe);choices[key]['R4']={'features':qa['features'],'refit':21}
        runtime.append({'market':market,'alpha':alpha,'model_id':'R4','runtime_seconds':qa['runtime_seconds'],'selected_pass_seconds':qa['runtime_seconds'],'base_seconds':0.})
        if skip_baselines:continue
        candidates={
          'B1':[{'p_order':p,'window':252,'depth':depth} for p in (5,10) for depth in (2,4)],
          'B2':[{'scale':scale,'lifetime':g,'offset':5.} for scale in (2.,5.,10.) for g in (4,8)],
          'B3':[{'lr':lr,'window':100,'Csat':5.,'KI':ki,'scorecast':True} for lr in (.01,.05,.1) for ki in (1.,10.)],
          'B4':[{'window':w,'mixing':mix,'expert_eta':2.72} for w in (126,252,504) for mix in (.001,.01)],
          'B5':[{'lr':lr,'window':w} for lr in (.01,.05,.1,.5) for w in (100,252)],
          'B6':[{'gamma':g,'burnin':100,'sentinel':3.} for g in (.005,.01,.025,.05)],
          'B7':[{'lr':lr,'p_order':p,'bias':1.} for lr in (.001,.01,.05,.1) for p in (1,2)],
          'B8':[{'lr':lr,'window':w} for lr in (.01,.05,.1,.5) for w in (100,252)],
          'TWC':[{'window':w} for w in (126,252,504)],
          'RWC':[{'window':252,'decay':decay} for decay in (.97,.99,.995)]}
        spci_params=candidates.pop('B1');candidates['B1']=spci_params
        for model,params in candidates.items():
            try:
                def compute(p):
                    kw={**p,'probabilities':probs[:limit]} if model=='B6' else p
                    b=thresholds(model,scores[:limit],alpha,**kw)
                    return q[:limit]+sigma[:limit]*b,None
                choose(model,params,compute)
            except Exception as e:
                failures.append({'market':market,'alpha':alpha,'model_id':model,'reason':str(e)})
                print('UNAVAILABLE',market,alpha,model,str(e),flush=True)
        pd.concat(frames,ignore_index=True).to_csv(OUT/f'{market}_daily_forecasts.csv',index=False)
        meta['result_fingerprint']=result_fingerprint(meta,india_settings)
        save_json(OUT/f'{market}_settings.json',{'metadata':meta,'selected':choices})
        pd.DataFrame(grid).to_csv(OUT/f'{market}_validation_grid.csv',index=False)
        pd.DataFrame(runtime).to_csv(OUT/f'{market}_runtimes.csv',index=False)
        save_json(OUT/f'{market}_failures.json',failures)
    pd.concat(frames,ignore_index=True).to_csv(OUT/f'{market}_daily_forecasts.csv',index=False)
    meta['result_fingerprint']=result_fingerprint(meta,india_settings)
    save_json(OUT/f'{market}_settings.json',{'metadata':meta,'selected':choices})
    pd.DataFrame(grid).to_csv(OUT/f'{market}_validation_grid.csv',index=False)
    pd.DataFrame(runtime).to_csv(OUT/f'{market}_runtimes.csv',index=False)
    save_json(OUT/f'{market}_failures.json',failures)
    return choices


def summarize():
    f=pd.concat([pd.read_csv(OUT/f'{m}_daily_forecasts.csv') for m in ('India','US')],ignore_index=True)
    f.to_csv(OUT/'daily_forecasts.csv',index=False)
    runtime=pd.concat([pd.read_csv(OUT/f'{m}_runtimes.csv') for m in ('India','US')])
    if 'tuning_total_seconds' in runtime:
        runtime['validation_grid_seconds']=runtime.tuning_total_seconds-runtime.selected_pass_seconds
    runtime.to_csv(OUT/'runtimes.csv',index=False)
    main=[];reg=[];paired=[];episodes=[];drift=[]
    for (market,alpha),g in f.groupby(['market','alpha'],sort=False):
        test=g[g.split.eq('Test')];reference=test[test.model_id.eq('R1')].set_index('date')
        reference_dates=reference.index.tolist()
        # Reference episodes: base breaches linked by <=20 target sessions; include 20 sessions after last linked breach.
        breach=np.flatnonzero(reference.violation.to_numpy());groups=[]
        for i in breach:
            if not groups or i-groups[-1][-1]>20:groups.append([i])
            else:groups[-1].append(i)
        windows=[np.arange(z[0],min(len(reference),z[-1]+21)) for z in groups]
        severity=[np.maximum(reference.loss.to_numpy()[w]-reference.predicted_var.to_numpy()[w],0).sum() for w in windows]
        largest=int(np.argmax(severity)) if len(windows) else None
        exclude=set(reference.index[windows[largest]]) if largest is not None else set()
        for model,a in test.groupby('model_id',sort=False):
            a=a.set_index('date').reindex(reference_dates)
            if a.predicted_var.isna().any():raise ValueError(f'Unmatched test dates {market} {alpha} {model}')
            for period,mask in [('Full',np.ones(len(a),bool)),('Common_2021',a.index.to_numpy()>='2021-01-01'),
                                ('Largest_stress_removed',~a.index.isin(exclude))]:
                z=a.loc[mask]
                if len(z):main.append({'market':market,'alpha':alpha,'model_id':model,'period':period,**coverage_metrics(z.loss,z.predicted_var,alpha,consecutive=period!='Largest_stress_removed')})
            for regime,z in a.groupby('regime',sort=False):
                reg.append({'market':market,'alpha':alpha,'model_id':model,'regime':regime,**coverage_metrics(z.loss,z.predicted_var,alpha,consecutive=False)})
            for ep,w in enumerate(windows):
                z=a.iloc[w]
                episodes.append({'market':market,'alpha':alpha,'model_id':model,'episode_id':ep,
                       'start':z.index.min(),'end':z.index.max(),'largest':ep==largest,'reference_breaches':len(groups[ep]),
                       'reference_excess_loss_sum':severity[ep],**coverage_metrics(z.loss,z.predicted_var,alpha)})
            if a.persistent_before.notna().all():
                eta=json.loads((OUT/f'{market}_settings.json').read_text())['selected'][str(alpha)][model]['eta']
                cstart=float(a.persistent_before.iloc[0]);cend=float(a.persistent_after.iloc[-1]);hits=a.violation.sum()
                drift.append({'market':market,'alpha':alpha,'model_id':model,'N':len(a),'eta':eta,
                     'c_start':cstart,'c_end':cend,'state_drift':cend-cstart,
                     'identity_residual':(cend-cstart)/eta-(hits-alpha*len(a)),
                     'max_abs_c':a.persistent_before.abs().max(),'max_abs_p':a.pulse_before.abs().max(),
                     'min_var_pct':a.predicted_var.min(),'max_var_pct':a.predicted_var.max(),'negative_forecasts':int(a.predicted_var.lt(0).sum())})
        ours=test[test.model_id.eq('M1')].set_index('date').reindex(reference_dates)
        for model,a in test.groupby('model_id',sort=False):
            if model=='M1':continue
            a=a.set_index('date').reindex(reference_dates)
            for period,mask in [('Full',np.ones(len(a),bool)),('Common_2021',a.index.to_numpy()>='2021-01-01'),
                                ('Largest_stress_removed',~a.index.isin(exclude))]:
                diff=pinball(ours.loss[mask],ours.predicted_var[mask],alpha)-pinball(a.loss[mask],a.predicted_var[mask],alpha)
                for block in (10,20,40):
                    if len(diff):paired.append({'market':market,'alpha':alpha,'comparator':model,'period':period,
                                          **block_bootstrap(diff,block,2000,session_indices=np.flatnonzero(mask))})
    metrics=pd.DataFrame(main).merge(runtime[['market','alpha','model_id','runtime_seconds']],on=['market','alpha','model_id'],validate='many_to_one')
    metrics.to_csv(OUT/'main_metrics.csv',index=False);pd.DataFrame(reg).to_csv(OUT/'regime_metrics.csv',index=False)
    pd.DataFrame(paired).to_csv(OUT/'paired_bootstrap.csv',index=False);pd.DataFrame(episodes).to_csv(OUT/'reference_episodes.csv',index=False)
    pd.DataFrame(drift).to_csv(OUT/'state_drift.csv',index=False)
    print(metrics.loc[metrics.period.eq('Full')&metrics.model_id.isin(['M1','R2']),['market','alpha','model_id','N','quantile_loss','violation_rate_pct']].to_string(index=False))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--market',choices=['India','US','both'],default='both')
    parser.add_argument('--summarize-only',action='store_true');parser.add_argument('--skip-baselines',action='store_true');parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    if args.summarize_only:summarize();return
    settings=None
    if args.market in ('India','both'):settings=run_market('India',skip_baselines=args.skip_baselines,resume=args.resume)
    if args.market in ('US','both'):
        if settings is None:settings=json.loads((OUT/'India_settings.json').read_text())['selected']
        run_market('US',india_settings=settings,skip_baselines=args.skip_baselines,resume=args.resume)
    if args.market=='both':summarize()
if __name__=='__main__':main()
