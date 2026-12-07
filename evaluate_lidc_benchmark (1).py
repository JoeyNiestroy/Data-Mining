#!/usr/bin/env python3
"""Summarize LIDC benchmark and probe texture/margin from nodule-mean latents.

Uses training nodules to fit ridge; validation nodules to choose alpha;
reports on the patient-disjoint test nodules exactly once.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler


def aggregate(df, target):
    dims=[c for c in df if c.startswith('z') and c[1:].isdigit()]
    if not dims: raise ValueError('No z0,... columns')
    if 'nodule_id' not in df: raise ValueError('No nodule_id: cannot aggregate slices safely')
    # Ignore inconsistent labels and absent targets; exactly one nodule unit.
    group=df.groupby(['split','nodule_id'],sort=False)
    means=group[dims].mean()
    response=group[target].median()
    patients=group.patient_id.nunique()
    if (patients>1).any(): raise ValueError('Nodule assigned to multiple patients')
    tab=means.copy();tab['target']=response
    tab=tab[np.isfinite(tab.target) & (tab.target>=1) & (tab.target<=5)]
    return tab.reset_index(),dims


def probe(df, target):
    tab,dims=aggregate(df,target)
    if any((tab.split==s).sum()<2 for s in ['train','val','test']): return None
    train=tab[tab.split=='train'];val=tab[tab.split=='val'];test=tab[tab.split=='test']
    scaler=StandardScaler().fit(train[dims].to_numpy())
    xtrain=scaler.transform(train[dims].to_numpy());ytrain=train.target.to_numpy()
    xval=scaler.transform(val[dims].to_numpy());yval=val.target.to_numpy()
    xtest=scaler.transform(test[dims].to_numpy());ytest=test.target.to_numpy()
    candidate=[.01,.1,1,10,100,1000]
    scored=[]
    for alpha in candidate:
        clf=Ridge(alpha=alpha).fit(xtrain,ytrain)
        scored.append((mean_absolute_error(yval,clf.predict(xval)),alpha))
    best_alpha=min(scored)[1]
    # Use val to choose regularization, then refit on train + val.
    combined=np.concatenate((xtrain,xval),axis=0)
    ycombined=np.concatenate((ytrain,yval))
    clf=Ridge(alpha=best_alpha).fit(combined,ycombined)
    preds=np.clip(clf.predict(xtest),1,5)
    baseline=float(np.median(ycombined))
    return {'test_nodules':len(test), 'ridge_alpha':best_alpha,
            'ridge_test_mae':mean_absolute_error(ytest,preds),
            'median_baseline_test_mae':mean_absolute_error(ytest,np.full(len(ytest),baseline)),
            'target':target}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,default=None)
    args=p.parse_args()
    reports=[]
    for folder in sorted(args.root.iterdir()):
        if not folder.is_dir() or not (folder/'metrics.json').exists(): continue
        metrics=json.loads((folder/'metrics.json').read_text())
        entry={'run':folder.name,**metrics}
        latpath=folder/'all_latents.csv'
        if latpath.exists():
            lat=pd.read_csv(latpath)
            for target in ['texture','margin']:
                if target not in lat.columns:
                    print(f'{folder.name}: no {target} ratings; skipping probe')
                    continue
                result=probe(lat,target)
                if result:
                    entry.update({f'{target}_{k}':v for k,v in result.items() if k!='target'})
        reports.append(entry)
    if not reports: raise FileNotFoundError(f'No completed runs under {args.root}')
    df=pd.DataFrame(reports).sort_values(['latent_dim','model'])
    out=args.out or (args.root/'benchmark_comparison.csv')
    df.to_csv(out,index=False)
    print('Saved:',out)
    cols=['run','parameters','test_nodule_mse','test_nodule_ssim',
          'texture_ridge_test_mae','texture_median_baseline_test_mae',
          'margin_ridge_test_mae','margin_median_baseline_test_mae']
    print(df[[c for c in cols if c in df]].to_string(index=False))

if __name__=='__main__':main()
