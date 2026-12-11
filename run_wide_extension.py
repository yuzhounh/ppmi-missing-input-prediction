"""Frozen curated-BL extension, train-only transformations and paired refits.

All participant tables/predictions/checkpoints stay under ignored data/derived.
This runner is self-contained for copying the small frozen task to a server.
"""
import argparse
import json
import time
from datetime import date, datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
from ppmi_sources import raw_data_dir

PROJECT = Path(__file__).resolve().parent
SPEC = json.loads((PROJECT/'wide_feature_spec.json').read_text(encoding='utf-8'))
CONFIG = json.loads((PROJECT/'config.json').read_text(encoding='utf-8'))
NAMES = SPEC['core'] + [r[0] for r in SPEC['additional']]
FLOWS = SPEC['flows']
DATA = PROJECT/'data/derived'
RESULTS = PROJECT/'outputs'

def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def pid(value):
    return str(value).strip().removesuffix('.0')

def month(value):
    if isinstance(value, (date, datetime)):
        return value.year*12+value.month-1
    for fmt in ('%m/%Y', '%Y-%m-%d', '%Y-%m-%d %H:%M:%S'):
        try:
            v = datetime.strptime(str(value), fmt)
            return v.year*12+v.month-1
        except ValueError:
            pass
    return None

def prepare():
    import openpyxl
    old = pd.read_csv(DATA/'analysis_restricted.csv', dtype={'pid':str})
    assert len(old)==1055 and old.y.notna().sum()==674 and old.y.sum()==69
    lookup = dict(zip(old.pid, old.baseline_month))
    records = {p:[] for p in old.pid}
    workbook = openpyxl.load_workbook(raw_data_dir() / SPEC['curated'], read_only=True, data_only=True)
    rows = workbook[SPEC['sheet']].iter_rows(values_only=True)
    header = list(next(rows)); idx = {n:header.index(n) for n in ['PATNO','EVENT_ID','visit_date']+[r[1] for r in SPEC['additional']]}
    date_mismatch = 0
    for row in rows:
        p = pid(row[idx['PATNO']])
        if p not in lookup or str(row[idx['EVENT_ID']]).strip().upper()!='BL':
            continue
        if month(row[idx['visit_date']])!=lookup[p]:
            date_mismatch += 1
            continue
        values=[]
        for name, field, low, high, kind, group in SPEC['additional']:
            try:
                x=float(row[idx[field]])
                if not np.isfinite(x) or not low<=x<=high or (kind in {'categorical','ordinal'} and not x.is_integer()): x=np.nan
            except (ValueError, TypeError): x=np.nan
            if name=='handed' and np.isfinite(x): x-=1
            values.append(x)
        records[p].append(values)
    workbook.close()
    wide = old.copy()
    conflicts=0
    for j, (name, *_) in enumerate(SPEC['additional']):
        values=[]
        for p in old.pid:
            v=[r[j] for r in records[p]]
            good = v and np.isfinite(v).all() and len(set(v))==1
            values.append(v[0] if good else np.nan)
            conflicts+=int(len(v)>1 and not good)
        wide[name]=values
    assert wide[old.columns].equals(old)
    wide.to_csv(DATA/'wide_task_restricted.csv', index=False)
    save(RESULTS/'wide_input_summary.json', {
        'spec':SPEC, 'population':{'eligible':1055,'evaluable':674,'events':69,'unknown':381},
        'identity_outcomes_folds_core':'all original columns preserved exactly',
        'date_mismatched_BL_rows':date_mismatch, 'duplicate_conflict_cells':conflicts,
        'features':len(NAMES), 'coverage':{n:{'eligible':int(wide[n].notna().sum()),'evaluable':int(wide.loc[wide.y.notna(),n].notna().sum())} for n in NAMES}})
    print('WIDE_INPUT_READY: 1055 eligible; 674 evaluable; 69 events; 29 features', flush=True)

def load():
    frame=pd.read_csv(DATA/'wide_task_restricted.csv', dtype={'pid':str})
    frame=frame[frame.y.notna()].reset_index(drop=True)
    old=pd.read_csv(DATA/'oof_predictions_restricted.csv', dtype={'pid':str})
    assert frame.pid.tolist()==old.pid.tolist() and np.array_equal(frame.y,old.y) and np.array_equal(frame.fold,old.fold)
    assert len(frame)==674 and frame.y.sum()==69 and not frame.pid.duplicated().any()
    return frame, old

def fit_predict(Xtr,ytr,Xte,flow):
    # Native all-missing training columns cannot learn a test-only distribution.
    keep=np.isfinite(Xtr).any(axis=0)
    Xtr=Xtr[:,keep].copy(); Xte=Xte[:,keep].copy()
    categories=[j for j,n in enumerate(np.array(NAMES[:len(keep)])[keep]) if n=='handed']
    if flow=='WIDE_IMPUTE':
        for j,n in enumerate(np.array(NAMES)[keep]):
            v=Xtr[np.isfinite(Xtr[:,j]),j]
            if n in {'sex','treatment','handed'}:
                codes,counts=np.unique(v,return_counts=True); fill=codes[np.argmax(counts)]
            else: fill=np.median(v)
            Xtr[:,j]=np.where(np.isfinite(Xtr[:,j]),Xtr[:,j],fill)
            Xte[:,j]=np.where(np.isfinite(Xte[:,j]),Xte[:,j],fill)
    model=HistGradientBoostingClassifier(**CONFIG['hgb'],random_state=CONFIG['seed'],categorical_features=categories or None)
    model.fit(Xtr,ytr)
    return model.predict_proba(Xte)[:,1],model,keep

def predict(frame,importance=False):
    y=frame.y.to_numpy(int); folds=frame.fold.to_numpy(int); X=frame[NAMES].to_numpy(float)
    preds={flow:np.full(len(y),np.nan) for flow in FLOWS}; imp=[]
    rng=np.random.default_rng(SPEC['permutation_seed'])
    for fold in range(5):
        tr=folds!=fold; te=~tr
        if len(np.unique(y[tr]))!=2 or len(np.unique(y[te]))!=2: raise ValueError('two-class support missing')
        for flow in FLOWS:
            A=X[:,:9] if flow=='CORE_NATIVE' else X
            p,model,keep=fit_predict(A[tr],y[tr],A[te],flow); preds[flow][te]=p
            if importance and flow=='WIDE_NATIVE':
                base=np.mean((y[te]-p)**2); test=A[te][:,keep]
                for j,n in enumerate(np.array(NAMES)[keep]):
                    deltas=[]
                    for repeat in range(SPEC['permutation_repeats']):
                        changed=test.copy(); changed[:,j]=changed[rng.permutation(len(test)),j]
                        q=model.predict_proba(changed)[:,1]; deltas.append(float(np.mean((y[te]-q)**2)-base))
                    imp.append({'fold':fold,'feature':n,'n':int(te.sum()),'mean_brier_increase':float(np.mean(deltas)),'permutation_sd':float(np.std(deltas,ddof=1))})
                for n in np.array(NAMES)[~keep]:imp.append({'fold':fold,'feature':n,'n':int(te.sum()),'mean_brier_increase':0.,'permutation_sd':0.,'training_all_missing':True})
    assert all(np.isfinite(p).all() for p in preds.values())
    return preds,imp

def metrics(y,p):
    z=logit(np.clip(p,1e-6,1-1e-6))
    def coef(D,offset):
        def objective(b):
            eta=offset+D@b
            return np.sum(np.logaddexp(0,eta)-y*eta),D.T@(expit(eta)-y)
        result=minimize(objective,np.zeros(D.shape[1]),jac=True,method='BFGS',options={'maxiter':200})
        if not result.success and np.max(np.abs(result.jac))>1e-3:return [None]*D.shape[1]
        return result.x.tolist()
    return {'brier':float(np.mean((y-p)**2)),'auroc':float(roc_auc_score(y,p)),
            'average_precision':float(average_precision_score(y,p)),
            'calibration_intercept':coef(np.ones((len(y),1)),z)[0],
            'calibration_slope':coef(np.column_stack([np.ones(len(y)),z]),0)[1]}

def statistics(y,p):
    b={k:float(np.mean((y-v)**2)) for k,v in p.items()}
    return {**b,'WIDE_minus_CORE':b['WIDE_NATIVE']-b['CORE_NATIVE'],'NATIVE_minus_IMPUTE':b['WIDE_NATIVE']-b['WIDE_IMPUTE']}

def point():
    frame,old=load(); start=time.perf_counter(); p,imp=predict(frame,True)
    if not np.allclose(p['CORE_NATIVE'],old.A_native,atol=1e-12,rtol=0):raise ValueError('Core predictions changed')
    out=frame[['pid','fold','y']].copy()
    for k,v in p.items():out[k]=v
    out.to_csv(DATA/'wide_oof_restricted.csv',index=False)
    table=pd.DataFrame(imp); table['rank']=table.groupby('fold').mean_brier_increase.rank(ascending=False,method='average')
    table.to_csv(RESULTS/'wide_permutation_by_fold.csv',index=False)
    summaries=[]
    for n,g in table.groupby('feature',sort=False):
        summaries.append({'feature':n,'brier_increase':float(np.average(g.mean_brier_increase,weights=g.n)),
          'median_rank':float(g['rank'].median()),'minimum_rank':float(g['rank'].min()),'maximum_rank':float(g['rank'].max()),
          'positive_folds':int((g.mean_brier_increase>0).sum()),'top5_folds':int((g['rank']<=5).sum())})
    pd.DataFrame(summaries).sort_values('brier_increase',ascending=False).to_csv(RESULTS/'wide_permutation_summary.csv',index=False)
    save(RESULTS/'wide_point_results.json', {'spec':SPEC,'metrics':{k:metrics(frame.y.to_numpy(int),v) for k,v in p.items()},
      'contrasts':statistics(frame.y.to_numpy(int),p),'core_cache_reproduced':True,'elapsed_seconds':time.perf_counter()-start,
      'uncertainty':'pending 500 paired participant refits; no old bootstrap combined'})
    print('WIDE_POINT_COMPLETE',flush=True)

def bootstrap(count,pilot=False):
    frame,_=load(); folder=PROJECT/'tmp' if pilot else DATA
    path=folder/('wide_bootstrap_pilot.json' if pilot else 'wide_bootstrap_checkpoint.json')
    records=[] if pilot or not path.exists() else json.loads(path.read_text())['records']
    start=time.perf_counter()
    for b in range(len(records),count):
        rng=np.random.default_rng(np.random.SeedSequence([SPEC['bootstrap_seed'],b]))
        ix=rng.integers(0,len(frame),len(frame)); sample=frame.iloc[ix].reset_index(drop=True)
        # Original fold remains attached to every resampled copy; all flows refit together.
        try:
            p,_=predict(sample); row={'replicate':b,'valid':True,**statistics(sample.y.to_numpy(int),p)}
        except ValueError as error:row={'replicate':b,'valid':False,'reason':str(error)}
        records.append(row)
        save(path,{'records':records,'spec':SPEC,'elapsed_this_run_seconds':time.perf_counter()-start})
        print(f'PAIRED_REFIT {b+1}/{count}',flush=True)
    elapsed=time.perf_counter()-start
    if pilot:
        save(PROJECT/'tmp/wide_runtime_pilot.json',{'replicates':count,'elapsed_seconds':elapsed,'conservative_500_seconds':elapsed/count*500*1.5})
    else:
        good=[r for r in records if r['valid']]
        if len(good)<count*SPEC['minimum_valid_fraction']:raise ValueError('Insufficient valid paired refits')
        summary={k:[float(v) for v in np.quantile([r[k] for r in good],[.025,.975])] for k in FLOWS+['WIDE_minus_CORE','NATIVE_minus_IMPUTE']}
        save(RESULTS/'wide_refit_results.json',{'requested':count,'valid':len(good),'ci95':summary,'scope':'same frozen cohort, identity folds and shared participant resamples; all three models refitted'})
        print('WIDE_REFITS_COMPLETE',flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--point',action='store_true')
    parser.add_argument('--pilot',type=int,default=0);parser.add_argument('--bootstrap',action='store_true');args=parser.parse_args()
    with threadpool_limits(limits=1):
        if args.prepare:prepare()
        if args.point:point()
        if args.pilot:bootstrap(args.pilot,True)
        if args.bootstrap:bootstrap(SPEC['bootstrap_replicates'])

if __name__=='__main__':main()
