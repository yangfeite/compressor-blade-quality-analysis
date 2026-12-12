"""Leave out all 13 measurements of one feature on previously unseen blades."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key]="1"
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import openpyxl
from sklearn.decomposition import PCA
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold, RepeatedKFold
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/"src"))
from masking import conditional_mean, projected_distribution
from data import SEED, FEATURES, KEYS, BLADES, csv

ALPHAS = np.array([.01,.1,1.,10.,100.,1000.,10000.])
RANKS = [1,2,4,8,12,16,24,32,48]
METHODS = ["mean","joint_k1","joint_k2","z90_k1","z90_k2","tol90_k1","tol90_k2",
           "shrinkage","pcr4","pcr_cv","same_section","ridge"]
LIMIT = np.repeat([f.upper for f in FEATURES],13)
OUT = HERE/"tables"


def get_raw():
    manifest = json.loads((ROOT/"data/provenance/manifest.json").read_text(encoding="utf8"))
    entry = next(i for i in manifest["files"] if i["name"].endswith(".xlsx"))
    path = ROOT/"data/raw"/entry["name"]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==entry["sha256"]
    workbook = openpyxl.load_workbook(path, read_only=True,data_only=True)
    blocks = []
    for f in FEATURES:
        rows = list(workbook[f.sheet].iter_rows(min_row=2,max_row=102,max_col=14,values_only=True))
        assert list(rows[0][1:])==[f"H{i}" for i in range(1,14)]
        values = {row[0]:row[1:] for row in rows[1:]}
        assert set(values)==set(BLADES)
        blocks.append(np.asarray([values[name] for name in BLADES],float))
    workbook.close()
    raw = np.hstack(blocks)
    assert raw.shape==(100,91) and np.isfinite(raw).all()
    return raw


def standardize(a,b):
    mu,sd = a.mean(axis=0),a.std(axis=0)
    return (a-mu)/sd,(b-mu)/sd


def pc_fit(train,test):
    a,b = standardize(train,test)
    pca = PCA(n_components=4,svd_solver="full").fit(a)
    return pca,pca.transform(a),pca.transform(b)


def tune(x,y,seed):
    losses = np.zeros(len(ALPHAS))
    pcr = np.zeros(len(RANKS))
    for fit,valid in KFold(4,shuffle=True,random_state=seed).split(x):
        a,b = standardize(x[fit],x[valid])
        means = y[fit].mean(axis=0)
        u,s,vt = np.linalg.svd(a,full_matrices=False)
        left,right = b@vt.T,u.T@(y[fit]-means)
        for j,alpha in enumerate(ALPHAS):
            prediction = means + (left*(s/(s*s+alpha)))@right
            losses[j] += np.square(y[valid]-prediction).sum()
        for j,rank in enumerate(RANKS):
            prediction = means+(left[:,:rank]/s[:rank])@right[:rank]
            pcr[j] += np.square(y[valid]-prediction).sum()
    return losses,pcr


def joint_models(train,seed):
    # All 91 dimensions may be observed for training blades only. No test data here.
    z,_ = standardize(train,train)
    models, records = {},[]
    sd = train.std(axis=0)
    shrink = LedoitWolf(assume_centered=True).fit(z)
    models["shrinkage"] = ([1.0],[np.zeros(91)],[shrink.covariance_*np.outer(sd,sd)])
    for prefix,scale in [("joint",sd),("z90",sd),("tol90",LIMIT*np.sqrt(np.mean((sd/LIMIT)**2)))]:
        a = (train-train.mean(axis=0))/scale
        pca = PCA(n_components=4 if prefix=="joint" else .90,svd_solver="full").fit(a)
        t = pca.transform(a)
        noise = np.square(a-pca.inverse_transform(t)).sum()/(len(train)*(a.shape[1]-t.shape[1]))
        for k in [1,2]:
            m = GaussianMixture(k,covariance_type="diag",n_init=10,max_iter=500,tol=1e-4,
                                reg_covar=1e-4,random_state=seed).fit(t)
            hard = np.bincount(m.predict(t),minlength=k)
            effective = m.predict_proba(t).sum(axis=0)
            records.append(dict(projection=prefix,rank=t.shape[1],k=k,converged=m.converged_,
                                min_hard_n=hard.min(),min_effective_n=effective.min(),bic=m.bic(t)))
            assert m.converged_
            models[f"{prefix}_k{k}"] = projected_distribution(m,pca.components_,pca.mean_,scale,noise)
    return models,records


def estimate(train,observed,known,hidden,joint,seed):
    # observed contains only 6 x 13 values per held-out blade. Targets are unavailable.
    x,y = train[:,known],train[:,hidden]
    z,v = standardize(x,observed)
    _,scores,held = pc_fit(x,observed)
    mean = y.mean(axis=0)
    predictions = {"mean":np.tile(mean,(len(observed),1))}
    for name,model in joint.items():
        predictions[name] = mean+conditional_mean(model,observed-x.mean(axis=0),known,hidden)
    predictions["pcr4"] = mean+held@np.linalg.lstsq(scores,y-mean,rcond=None)[0]
    # Same section and six other variables, no cross-section information.
    local = np.empty_like(predictions["mean"])
    for h in range(13):
        slopes = np.linalg.lstsq(z[:,h::13],y[:,h]-mean[h],rcond=None)[0]
        local[:,h] = mean[h]+v[:,h::13]@slopes
    predictions["same_section"] = local
    loss,pcr = tune(x,y,seed)
    alpha,rank = ALPHAS[loss.argmin()],RANKS[pcr.argmin()]
    basis = PCA(n_components=rank,svd_solver="full").fit(z)
    coefficients = np.linalg.lstsq(basis.transform(z),y-mean,rcond=None)[0]
    predictions["pcr_cv"] = mean+basis.transform(v)@coefficients
    predictions["ridge"] = Ridge(alpha=alpha,solver="svd").fit(z,y).predict(v)
    return predictions,loss,pcr


def scores(frame,by):
    result=[]
    for key,group in frame.groupby(by,sort=False):
        for model in METHODS:
            d = group[model]-group.actual
            e,b = d/group.limit,(group["mean"]-group.actual)/group.limit
            item = dict(zip(by,key if isinstance(key,tuple) else (key,)))
            item.update(model=model,q2=1-(e@e)/(b@b),n_values=len(group),
                        rmse_tolerance=np.sqrt(np.mean(e**2)))
            if "target" in by:
                item["rmse_physical"] = np.sqrt(np.mean(d**2))
            result.append(item)
    return pd.DataFrame(result)


def matched_experiment(raw,train,test):
    # Separate task. Six nearest values of the SAME feature are available here.
    # Each predicted field is hidden independently, so the other 90 can be indexed.
    z,v = standardize(raw[train],raw[test])
    a = np.empty_like(v)
    for j in range(91):
        group = np.arange(j//13*13,j//13*13+13)
        neighbors = group[np.argsort(abs(group-j),kind="stable")[1:7]]
        assert j not in neighbors and len(neighbors)==6
        m = raw[train,j].mean()
        slopes = np.linalg.lstsq(z[:,neighbors],raw[train,j]-m,rcond=None)[0]
        a[:,j] = m+v[:,neighbors]@slopes
    return a


def compare_inputs(pred,adjacent):
    rows = pred[["repeat","fold","blade_id","target","field","actual","limit","mean","same_section"]].copy()
    pair = rows.merge(pd.concat(adjacent),on=["repeat","fold","blade_id","field"],validate="1:1")
    assert len(pair)==len(rows)
    csv(pair,OUT/"matched_holdout.csv")
    summary = []
    for target,g in [("all_7",pair),*pair.groupby("target")]:
        for key in ["same_section","same_feature"]:
            se = ((g.actual-g[key])/g.limit)**2
            base = ((g.actual-g["mean"])/g.limit)**2
            by_rep = 1-se.groupby(g.repeat).sum()/base.groupby(g.repeat).sum()
            summary.append(dict(target=target,model=key,q2=1-se.sum()/base.sum(),
                                min_repeat_q2=by_rep.min(),max_repeat_q2=by_rep.max(),
                                rmse_physical=np.sqrt(np.mean((g.actual-g[key])**2))
                                              if target!="all_7" else np.nan))
    csv(pd.DataFrame(summary),OUT/"matched_inputs.csv")


def experiment():
    OUT.mkdir(parents=True,exist_ok=True)
    raw = get_raw()
    cv = pd.read_csv(ROOT/"results/tables/cv_predictions.csv")
    obs,model_fits,tuning,sp,adjacent = [],[],[],[],[]
    design = RepeatedKFold(n_splits=5,n_repeats=5,random_state=SEED)
    for i,(train,test) in enumerate(design.split(raw)):
        rep,fold = i//5+1,i%5+1
        names = np.asarray(BLADES)[test]
        assert set(cv[(cv.repeat==rep)&(cv.fold==fold)].blade_id)==set(names)
        training = raw[train]
        neighbor = matched_experiment(raw,train,test)
        adjacent.append(pd.DataFrame({"repeat":rep,"fold":fold,"blade_id":np.repeat(names,91),
                                      "field":np.tile(KEYS,len(test)),"same_feature":neighbor.ravel()}))
        joint,diagnostics = joint_models(training,SEED+100+i)
        model_fits.extend(dict(repeat=rep,fold=fold,**d) for d in diagnostics)
        for j,f in enumerate(FEATURES):
            hidden = np.arange(13*j,13*j+13)
            known = np.setdiff1d(np.arange(91),hidden)
            observed = raw[np.ix_(test,known)]
            meta = dict(repeat=rep,fold=fold,target=f.code)
            preds,losses,pcr = estimate(training,observed,known,hidden,joint,SEED+200+i)
            for parameter,choices,errors in [("ridge_alpha",ALPHAS,losses),("pcr_rank",RANKS,pcr)]:
                for a,(option,loss) in enumerate(zip(choices,errors)):
                    tuning.append(dict(**meta,parameter=parameter,value=option,
                                       inner_sse=loss,selected=(a==errors.argmin())))
            # Use the real target values only for evaluation, in their original units.
            truth = raw[np.ix_(test,hidden)]
            obs.append(pd.DataFrame({**meta,"blade_id":np.repeat(names,13),
                          "field":np.tile(np.asarray(KEYS)[hidden],len(test)),
                          "limit":f.upper,"actual":truth.ravel(),
                          **{name:prediction.ravel() for name,prediction in preds.items()}}))
        # Continuous mode descriptions in original units. Orient signs consistently
        # against H10 trailing-edge radius and H6 angle respectively.
        pc,train_pc,_ = pc_fit(training,training)
        for q,anchor in enumerate(["RTE_H10","ANGLE_H6"]):
            signed = np.sign(pc.components_[q,KEYS.index(anchor)])*pc.components_[q]
            direction = signed*np.sqrt(pc.explained_variance_[q])*training.std(axis=0)
            sp.extend(dict(repeat=rep,fold=fold,component=q+1,anchor=anchor,
                           field=key,change_per_sd=value) for key,value in zip(KEYS,direction))
    pred = pd.concat(obs,ignore_index=True)
    assert len(pred)==45500 and not pred.duplicated(["repeat","blade_id","field"]).any()
    csv(pred,OUT/"held_out.csv")
    compare_inputs(pred,adjacent)
    csv(pd.DataFrame(model_fits),OUT/"joint_fits.csv")
    csv(pd.DataFrame(tuning),OUT/"inner_tuning.csv")
    csv(scores(pred,["target"]),OUT/"by_target.csv")
    csv(scores(pred,["repeat","target"]),OUT/"by_repeat_target.csv")
    csv(scores(pred,["repeat"]),OUT/"by_repeat.csv")
    total = scores(pred.assign(task="all_7"),["task"])
    csv(total,OUT/"overall.csv")
    mode = pd.DataFrame(sp)
    csv(mode,OUT/"directions.csv")
    direction = mode.groupby(["component","anchor","field"]).change_per_sd
    summary = direction.agg(["min","median","max"]).reset_index()
    summary["same_sign_all_folds"] = summary["min"]*summary["max"]>0
    csv(summary,OUT/"direction_summary.csv")
    print(total.round(5).to_string(index=False))
    print(scores(pred,["target"]).pivot(index="target",columns="model",values="q2").round(4).to_string())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        experiment()
