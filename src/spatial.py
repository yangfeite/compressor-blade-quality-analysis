"""Compare interpolation and prediction with contiguous groups of sections withheld."""
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from data import BLADES,CODES,KEYS,TABLES,csv
from models import blade_folds
from inspection import stress_splits
from robustness import UPPER

WIDTHS = (1,3,5,7)
METHODS = ("near6","far6","blade_shift","linear_profile","shrinkage")
H = np.arange(13)


def covariance(train):
    # Input is centered and in signed tolerance coordinates. Standardize for
    # shrinkage, then give all squared errors their original tolerance weights.
    sd=train.std(axis=0)
    shrunk=LedoitWolf(assume_centered=True).fit(train/sd)
    return shrunk.covariance_*np.outer(sd,sd)


def groups(width,section):
    start=int(np.clip(section-width//2,0,13-width))
    available=H[(H<start)|(H>=start+width)]
    distance=abs(available-section)
    near=available[np.argsort(distance,kind="stable")[:6]]
    far=available[np.argsort(-distance,kind="stable")[:6]]
    return start,available,np.sort(near),np.sort(far)


def interpolate(centered,indices,target):
    """Linearly interpolate deviations from training profiles, constant extension at ends."""
    pos=np.searchsorted(indices,target)
    if pos==0:
        return centered[:,0]
    if pos==len(indices):
        return centered[:,-1]
    left,right=indices[pos-1:pos+1]
    weight=(target-left)/(right-left)
    return (1-weight)*centered[:,pos-1]+weight*centered[:,pos]


def predict(train,test,cov,width):
    estimate={m:np.empty_like(test) for m in METHODS}
    for h in H:
        start,available,near,far=groups(width,h)
        targets=np.arange(h,91,13)
        known=np.flatnonzero(np.isin(np.arange(91)%13,available))
        coef=np.linalg.solve(cov[np.ix_(known,known)],cov[np.ix_(known,targets)])
        estimate["shrinkage"][:,targets]=test[:,known]@coef
        for field in targets:
            offset=field-h
            for method,pick in (("near6",near),("far6",far)):
                cols=offset+pick
                slope=np.linalg.lstsq(train[:,cols],train[:,field],rcond=None)[0]
                estimate[method][:,field]=test[:,cols]@slope
            vals=test[:,offset+available]
            estimate["blade_shift"][:,field]=vals.mean(axis=1)
            estimate["linear_profile"][:,field]=interpolate(vals,available,h)
    return estimate


def summarize(d,keys):
    rows=[]
    for key,g in d.groupby(keys,sort=False):
        meta=dict(zip(keys,key if isinstance(key,tuple) else [key]))
        base=(g.actual-g.training_mean)/g.limit
        for method in METHODS:
            error=g.actual-g[method]
            residual=error/g.limit
            rows.append({**meta,"model":method,"targets":len(g),"blades":g.blade_id.nunique(),
                         "q2":1-(residual@residual)/(base@base),
                         "rmse_tolerance":np.sqrt(np.mean(residual**2)),
                         "p95_absolute_tolerance":np.quantile(abs(residual),.95),
                         "rmse_physical":np.sqrt(np.mean(error**2)) if g.feature.nunique()==1 else np.nan})
    return pd.DataFrame(rows)


def root_sensitivity(wide):
    # Move the closest observation one section at a time. Keep six inputs.
    chord=wide[[f"CHORD_H{i}" for i in range(1,14)]].values
    rows=[]
    for scenario,rep,fold,fit,hold in stress_splits(chord):
        windows=[("window",w,np.arange(w,w+6)) for w in range(1,8)]
        deletions=[("omit",j,np.delete(np.arange(1,8),j-2)) for j in range(2,9)]
        for task,width,cols in windows+deletions:
            a=np.c_[np.ones(len(fit)),chord[fit][:,cols]]
            b=np.c_[np.ones(len(hold)),chord[hold][:,cols]]
            y=chord[fit,0]
            estimate=b@np.linalg.lstsq(a,y,rcond=None)[0]
            rows.append(pd.DataFrame({"scenario":scenario,"repeat":rep,"fold":fold,
                "task":task,"index":width,"nearest":f"H{cols[0]+1}",
                "inputs":" ".join(f"H{i+1}" for i in cols),"blade_id":np.asarray(BLADES)[hold],
                "actual_mm":chord[hold,0],"mean_mm":y.mean(),"estimate_mm":estimate}))
    d=pd.concat(rows,ignore_index=True)
    csv(d,TABLES/"root_gap_predictions.csv")
    summary=[]
    for (scenario,task,index),g in d.groupby(["scenario","task","index"]):
        e=g.actual_mm-g.estimate_mm
        b=g.actual_mm-g.mean_mm
        q=1-(e**2).groupby(g.repeat).sum()/(b**2).groupby(g.repeat).sum()
        summary.append({"scenario":scenario,"task":task,"index":index,
                        "inputs":g.inputs.iloc[0],"nearest":g.nearest.iloc[0],
                        "q2":1-(e@e)/(b@b),"rmse_mm":np.sqrt(np.mean(e**2)),
                        "q2_min_repeat":q.min(),"q2_max_repeat":q.max(),
                        "p95_abs_error_mm":abs(e).quantile(.95)})
    csv(pd.DataFrame(summary),TABLES/"root_gap_summary.csv")


def spatial_experiment(wide):
    root_sensitivity(wide)
    x=wide.to_numpy()/UPPER
    details,design=[],[]
    for width in WIDTHS:
        for h in H:
            start,avail,near,far=groups(width,h)
            label=lambda seq:" ".join(f"H{i+1}" for i in seq)
            design.append(dict(width=width,target=h+1,hidden=label(range(start,start+width)),
                               available=label(avail),nearest=label(near),farthest=label(far),
                               shared=len(set(near)&set(far))))
    csv(pd.DataFrame(design),TABLES/"spatial_design.csv")
    for rep,fold,fit,hold in blade_folds(x):
        mu=x[fit].mean(axis=0)
        train,test=x[fit]-mu,x[hold]-mu
        cov=covariance(train)
        for width in WIDTHS:
            estimates=predict(train,test,cov,width)
            details.append(pd.DataFrame({"repeat":rep,"fold":fold,"width":width,
                "blade_id":np.repeat(np.asarray(BLADES)[hold],91),"field":np.tile(KEYS,len(hold)),
                "feature":np.tile(np.repeat(CODES,13),len(hold)),"height":np.tile(H+1,7*len(hold)),
                "limit":np.tile(UPPER,len(hold)),"actual":(x[hold]*UPPER).ravel(),
                "training_mean":np.tile(mu*UPPER,len(hold)),
                **{m:((y+mu)*UPPER).ravel() for m,y in estimates.items()}}))
    d=pd.concat(details,ignore_index=True)
    assert not d.duplicated(["repeat","blade_id","field","width"]).any()
    csv(d,TABLES/"spatial_predictions.csv")
    csv(summarize(d,["width","feature"]),TABLES/"spatial_features.csv")
    csv(summarize(d,["width","repeat"]),TABLES/"spatial_repeats.csv")
    csv(summarize(d,["width","height"]),TABLES/"spatial_heights.csv")
    regions={"all":d, "H1_H13":d[d.height.isin([1,13])], "H5_to_H9":d[d.height.between(5,9)],
             "H1_chord":d[d.field=="CHORD_H1"]}
    result=pd.concat([summarize(g,["width"]).assign(region=name) for name,g in regions.items()])
    csv(result,TABLES/"spatial_summary.csv")
    return result
