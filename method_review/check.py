"""Independent checks for measurement alignment, the main regression contrasts and directions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
TABLE=ROOT/"method_review/tables"


def check():
    raw=pd.read_csv(ROOT/"data/processed/blades.csv").set_index("blade_id")
    x=raw.values
    pair=pd.read_csv(TABLE/"matched_holdout.csv")
    preds=pd.read_csv(TABLE/"held_out.csv")
    alpha=pd.read_csv(TABLE/"inner_tuning.csv").query("selected and parameter=='ridge_alpha'")
    alpha=alpha.set_index(["repeat","fold","target"]).value
    modes=pd.read_csv(TABLE/"directions.csv")
    assert len(pair)==len(preds)==45500
    assert len(alpha)==175 and len(modes)==4550
    np.testing.assert_allclose(pair.actual,preds.actual)
    original=pd.read_csv(ROOT/"results/tables/cv_predictions.csv")
    errors = {method:[] for method in ("same_feature","same_section","ridge","directions")}
    for (r,f),fold in original.groupby(["repeat","fold"]):
        a=raw.loc[~raw.index.isin(fold.blade_id)].values
        b=raw.loc[fold.blade_id].values
        keys=pd.MultiIndex.from_product([fold.blade_id,raw.columns])
        def lookup(data):
            return data.loc[(data.repeat==r)&(data.fold==f)].set_index(["blade_id","field"]).loc[keys]
        m,p=lookup(pair),lookup(preds)
        np.testing.assert_allclose(m.actual,b.ravel())
        np.testing.assert_allclose(p.actual,b.ravel())
        np.testing.assert_allclose(m["mean"],np.tile(a.mean(axis=0),len(b)),atol=1e-12)
        for method in ["same_section","same_feature"]:
            prediction=np.empty_like(b)
            for j in range(x.shape[1]):
                if method=="same_feature":
                    lo=max(0,min(6,j%13-3))+j//13*13
                    cols=[i for i in range(lo,lo+7) if i!=j]
                else:
                    cols=[i for i in range(j%13,91,13) if i!=j]
                assert len(cols)==6 and j not in cols
                design=np.c_[np.ones(len(a)),a[:,cols]]
                coef=np.linalg.solve(design.T@design,design.T@a[:,j])
                prediction[:,j]=coef[0]+b[:,cols]@coef[1:]
            errors[method].append(np.max(abs(m[method]-prediction.ravel())))
        u=(a-a.mean(axis=0))/a.std(axis=0)
        v=(b-a.mean(axis=0))/a.std(axis=0)
        fitted=np.empty_like(b)
        for j in range(7):
            target=np.arange(j*13,j*13+13)
            others=np.setdiff1d(range(91),target)
            name=raw.columns[j*13].split("_")[0]
            z=u[:,others]
            coef=np.linalg.solve(z.T@z+alpha.loc[r,f,name]*np.eye(78),z.T@a[:,target])
            fitted[:,target]=a[:,target].mean(axis=0)+v[:,others]@coef
        errors["ridge"].append(np.max(abs(fitted.ravel()-p.ridge)))
        # A one-standard-deviation change can also be obtained by regressing the
        # original variables on a unit-sample-variance PC computed by eigendecomposition.
        _,vectors=np.linalg.eigh(u.T@u)
        for pc in [1,2]:
            vals=modes[(modes.repeat==r)&(modes.fold==f)&(modes.component==pc)]
            axis=vectors[:,-pc]
            t=u@axis*np.sign(axis[raw.columns.get_loc(vals.anchor.iloc[0])])
            slopes=(t/t.std(ddof=1))@(a-a.mean(axis=0))/(len(t)-1)
            stored=vals.set_index("field").loc[raw.columns].change_per_sd
            errors["directions"].append(np.max(abs(slopes-stored)))
    report={"observed_blades":len(x),"held_out_values":len(pair),"folds":25,
            "max_abs_difference":{k:float(max(v)) for k,v in errors.items()}}
    assert max(report["max_abs_difference"].values())<1e-8
    (TABLE/"audit.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(report)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        check()
