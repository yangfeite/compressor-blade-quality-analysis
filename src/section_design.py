"""Select five sections in training only. Evaluate observed peaks and reconstruction separately."""
from itertools import combinations
import numpy as np
import pandas as pd

from data import BLADES,TABLES,csv
from inspection import stress_splits, section_label
from robustness import UPPER
from spatial import covariance


SETS=np.asarray(list(combinations(range(13),5)))
EQUAL=np.flatnonzero(np.all(SETS==np.arange(0,13,3),axis=1))[0]
FIELDS=(SETS[:,None,:]+13*np.arange(7)[None,:,None]).reshape(len(SETS),35)
RADIUS=abs(SETS[:,:,None]-np.arange(13)).min(axis=1).max(axis=1)
ENDS=(SETS[:,0]==0)&(SETS[:,-1]==12)


def residual_trace(cov):
    # tr(C - C_:A C_AA^{-1} C_A:) = tr(C) - tr(C_AA^{-1} (C^2)_AA)
    # Use chunks to bound memory. Observed fields have zero conditional variance.
    square=cov@cov
    values=[]
    for block in np.array_split(FIELDS,12):
        ix=(block[:,:,None],block[:,None,:])
        gain=np.linalg.solve(cov[ix],square[ix])
        values.append(cov.trace()-np.trace(gain,axis1=1,axis2=2))
    return np.concatenate(values)


def choose(train):
    cov=covariance(train-train.mean(axis=0))
    risk=residual_trace(cov)
    peaks=abs(train).reshape(-1,7,13).max(axis=1)
    captured=peaks[:,SETS].max(axis=2).mean(axis=0)
    gap=peaks.max(axis=1).mean()-captured
    frequency=(peaks==peaks.max(axis=1,keepdims=True)).mean(axis=0)
    top=np.sort(np.argsort(-frequency,kind="stable")[:5])
    acceptable=risk<=risk[EQUAL]+1e-12
    def min_gap(mask):
        return int(np.argmin(np.where(mask,gap,np.inf)))
    choice={"equidistant":EQUAL,
            "peak_frequency":int(np.flatnonzero((SETS==top).all(axis=1))[0]),
            "optimized":int(gap.argmin()),
            "optimized_endpoints":min_gap(ENDS),
            "radius_one":min_gap(RADIUS<=1),
            "min_trace":int(risk.argmin()),
            "trace_constrained":min_gap(acceptable)}
    return choice,cov,risk,gap


def evaluate(train,test,cov,index):
    # Only 35 original readings are visible to the reconstruction model.
    known=FIELDS[index]
    hidden=np.setdiff1d(np.arange(91),known)
    mu=train.mean(axis=0)
    coef=np.linalg.solve(cov[np.ix_(known,known)],cov[np.ix_(known,hidden)])
    visible=test[:,known]
    estimated=mu[hidden]+(visible-mu[known])@coef
    observed=abs(visible).max(axis=1)
    actual=abs(test).max(axis=1)
    return dict(peak=actual,observed=observed,gap=actual-observed,hit=(actual==observed).astype(int),
                sse_hidden=np.square(estimated-test[:,hidden]).sum(axis=1),
                base_all=np.square(test-mu).sum(axis=1),
                max_abs_error=np.abs(estimated-test[:,hidden]).max(axis=1))


def summarize(d,groups):
    output=[]
    for key,g in d.groupby(groups,sort=False):
        output.append({**dict(zip(groups,key)),"n_blades":g.blade_id.nunique(),"evaluations":len(g),
                       "mean_gap":g.gap.mean(),"p90_gap":g.gap.quantile(.90),
                       "max_gap":g.gap.max(),"hit_rate":g.hit.mean(),
                       "rmse_hidden":np.sqrt(g.sse_hidden.mean()/56),
                       "q2_all":1-g.sse_hidden.sum()/g.base_all.sum(),
                       "p90_worst_field_error":g.max_abs_error.quantile(.90)})
    return pd.DataFrame(output)


def design_experiment(wide):
    x=wide.to_numpy()/UPPER
    tests,fit_log,candidates=[],[],[]
    labels=[section_label(s) for s in SETS]
    for scenario,rep,fold,fit,hold in stress_splits(x):
        choice,cov,risk,gap=choose(x[fit])
        meta=dict(scenario=scenario,repeat=rep,fold=fold)
        candidates.append(pd.DataFrame({**meta,"sections":labels,"radius":RADIUS,
                                        "trace":risk,"train_gap":gap}))
        for policy,i in choice.items():
            fit_log.append({**meta,"policy":policy,"sections":labels[i],"train_gap":gap[i],
                            "trace":risk[i],"ref_trace":risk[EQUAL],"radius":RADIUS[i]})
            tests.append(pd.DataFrame({**meta,"policy":policy,"blade_id":np.asarray(BLADES)[hold],
                                       **evaluate(x[fit],x[hold],cov,i)}))
    choice,cov,risk,gap=choose(x)
    csv(pd.DataFrame([dict(policy=policy,sections=labels[i],trace=risk[i],train_gap=gap[i])
                      for policy,i in choice.items()]),TABLES/"design_full_sample.csv")
    csv(pd.concat(candidates,ignore_index=True),TABLES/"design_candidates.csv")
    csv(pd.DataFrame(fit_log),TABLES/"design_folds.csv")
    d=pd.concat(tests,ignore_index=True)
    csv(d,TABLES/"design_predictions.csv")
    summary=summarize(d,["scenario","policy"])
    csv(summary,TABLES/"design_summary.csv")
    csv(summarize(d,["scenario","policy","repeat"]),TABLES/"design_repeats.csv")
    # Count blades instead of treating the five appearances of one blade as independent.
    avg=d[d.scenario=="repeated"].groupby(["blade_id","policy"])[["gap","sse_hidden"]].mean()
    pairs=[]
    for metric in ["gap","sse_hidden"]:
        pivot=avg[metric].unstack()
        for ref in ["equidistant","optimized","peak_frequency"]:
            for other in pivot.columns:
                difference=pivot[ref]-pivot[other]
                pairs.append({"metric":metric,"reference":ref,"policy":other,
                              "better":int((difference>1e-10).sum()),
                              "tied":int((abs(difference)<=1e-10).sum()),
                              "worse":int((difference< -1e-10).sum())})
    csv(pd.DataFrame(pairs),TABLES/"design_paired_blades.csv")
    return summary
