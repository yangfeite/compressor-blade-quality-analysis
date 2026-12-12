"""Recompute spatial comparisons in physical units and check section decisions."""
from itertools import combinations
import numpy as np
import pandas as pd

CHECK=lambda a,b: np.testing.assert_allclose(a,b,rtol=1e-8,atol=3e-9,equal_nan=False)


def split(wide,ref,scenario,r,f):
    test=set(ref[r,f])
    if scenario=="id_blocks":
        test=set(wide.index[(f-1)*20:f*20])
    ids=wide.index[wide.index!="Sample5"] if scenario=="without_sample5" else wide.index
    return ids[~ids.isin(test)],ids[ids.isin(test)]


def audit_spatial(root,wide,cv):
    path=root/"results/tables"
    ref={k:g.blade_id.tolist() for k,g in cv.groupby(["repeat","fold"])}
    dictionary=pd.read_csv(root/"data/processed/dictionary.csv").set_index("code")
    limits=dictionary.loc[wide.columns.str.split("_").str[0],"upper"].values
    d=pd.read_csv(path/"spatial_predictions.csv")
    assert len(d)==4*500*91
    assert not d.duplicated(["repeat","blade_id","width","field"]).any()
    matched=pd.read_csv(root/"method_review/tables/matched_holdout.csv")
    keys=["repeat","blade_id","field"]
    near=d[d.width==1].set_index(keys).near6
    CHECK(near,matched.set_index(keys).loc[near.index].same_feature)
    CHECK(d[d.width==7].near6,d[d.width==7].far6)
    # Direct OLS in physical units with an explicit intercept. Construct windows
    # independently for every target and verify each near and far prediction.
    for (r,f,w),frame in d.groupby(["repeat","fold","width"]):
        ids,held=split(wide,ref,"repeated",r,f)
        a,b=wide.loc[ids].values,wide.loc[held].values
        recorded=frame.set_index(["blade_id","field"]).loc[pd.MultiIndex.from_product([held,wide.columns])]
        CHECK(recorded.actual,b.ravel())
        for which in ["near6","far6"]:
            p=np.empty_like(b)
            for k in range(91):
                target=k%13
                first=max(0,min(13-w,target-w//2))
                options=[j for j in range(13) if not first<=j<first+w]
                order=sorted(options,key=lambda j:abs(j-target)*(1 if which=="near6" else -1))
                cols=[(k//13)*13+j for j in order[:6]]
                assert k not in cols and len(cols)==6
                coef=np.linalg.lstsq(np.c_[np.ones(len(a)),a[:,cols]],a[:,k],rcond=None)[0]
                p[:,k]=coef[0]+b[:,cols]@coef[1:]
            CHECK(p.ravel(),recorded[which])
    root_tests=pd.read_csv(path/"root_gap_predictions.csv")
    root_input=wide[[f"CHORD_H{j}" for j in range(1,14)]]
    for (scenario,r,f,task,index),g in root_tests.groupby(["scenario","repeat","fold","task","index"]):
        ids,held=split(wide,ref,scenario,r,f)
        assert set(g.blade_id)==set(held)
        cols=list(range(index,index+6)) if task=="window" else [k for k in range(1,8) if k+1!=index]
        a,b=root_input.loc[ids].values,root_input.loc[g.blade_id].values
        u=a[:,cols]-a[:,cols].mean(axis=0)
        coef=np.linalg.solve(u.T@u,u.T@a[:,0])
        CHECK(g.actual_mm,b[:,0])
        CHECK(g.estimate_mm,a[:,0].mean()+(b[:,cols]-a[:,cols].mean(axis=0))@coef)
    result={"block_targets":len(d),"near_far_predictions":2*len(d),"root_estimates":len(root_tests)}
    result.update(audit_design(path,wide,ref,limits))
    return result


def audit_design(path,wide,ref,limits):
    choices=pd.read_csv(path/"design_folds.csv")
    candidates=pd.read_csv(path/"design_candidates.csv")
    values=pd.read_csv(path/"design_predictions.csv")
    by=["scenario","repeat","fold"]
    grid={k:g for k,g in candidates.groupby(by)}
    scores={k:g for k,g in values.groupby(by+["policy"])}
    sets=list(combinations(range(13),5))
    names=[" ".join("H"+str(h+1) for h in subset) for subset in sets]
    positions=np.asarray([[j for j in range(91) if j%13 in sub] for sub in sets])
    original=pd.read_csv(path/"inspection_oof.csv")
    join=by+["policy","blade_id"]
    common=values.merge(original[original.budget==5],on=join,validate="1:1",suffixes=("","_original"))
    assert len(common)==4*(500+495+100)
    CHECK(common.gap,common.gap_original)
    CHECK(common.hit,common.peak_hit)
    for group,selected in choices.groupby(by):
        train,test=split(wide,ref,*group)
        a=wide.loc[train].values/limits
        center=a.mean(axis=0)
        sd=a.std(axis=0)
        z=(a-center)/sd
        emp=z.T@z/len(a)
        target=np.eye(91)*np.trace(emp)/91
        beta=(np.mean(np.sum(z*z,axis=1)**2)-np.sum(emp**2))/len(a)
        shrink=min(1.,beta/np.sum((emp-target)**2))
        cov=((1-shrink)*emp+shrink*target)*np.outer(sd,sd)
        precision=np.linalg.inv(cov)
        cand=grid[group].set_index("sections").loc[names]
        peaks=abs(a).reshape(-1,7,13).max(axis=1)
        true_gap=(peaks.max(axis=1)[:,None]-peaks[:,np.asarray(sets)].max(axis=2)).mean(axis=0)
        CHECK(cand.train_gap,true_gap)
        # Invert each 35 x 35 principal submatrix and trace its product with (C^2)_SS.
        square=cov@cov
        errors=[]
        for chunk in np.array_split(positions,12):
            ix=(chunk[:,:,None],chunk[:,None,:])
            errors.extend(cov.trace()-np.einsum("bij,bji->b",np.linalg.inv(cov[ix]),square[ix]))
        CHECK(cand.trace,errors)
        idx=names.index("H1 H4 H7 H10 H13")
        for m in selected.itertuples(index=False):
            j=names.index(m.sections)
            if m.policy=="min_trace":
                CHECK(errors[j],min(errors))
            if m.policy=="trace_constrained":
                valid=np.asarray(errors)<=errors[idx]+1e-12
                assert valid[j]
                CHECK(true_gap[j],true_gap[valid].min())
            if m.policy=="radius_one":
                valid=[max(min(abs(k-h) for h in sub) for k in range(13))<=1 for sub in sets]
                assert valid[j]
                CHECK(true_gap[j],true_gap[valid].min())
            seen=positions[j]
            hidden=np.setdiff1d(np.arange(91),seen)
            g=scores[group+(m.policy,)]
            assert set(g.blade_id)==set(test)
            b=wide.loc[g.blade_id].values/limits
            hh=precision[np.ix_(hidden,hidden)]
            slope=-np.linalg.solve(hh,precision[np.ix_(hidden,seen)])
            pred=center[hidden]+(b[:,seen]-center[seen])@slope.T
            CHECK((np.square(pred-b[:,hidden])).sum(axis=1),g.sse_hidden)
            CHECK(np.linalg.inv(hh).trace(),m.trace)
            CHECK(abs(b).max(axis=1)-abs(b[:,seen]).max(axis=1),g.gap)
    assert len(candidates)==55*1287 and len(values)==7*1095
    return {"design_candidates":len(candidates),"selected_design_test_cases":len(values),
            "prior_peak_gap_agreements":len(common)}
