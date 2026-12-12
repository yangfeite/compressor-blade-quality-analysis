"""Audit the new outputs without importing any fitting or policy-selection code."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from scipy.stats import multivariate_normal


def check(actual, expected, atol=3e-8):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=1e-9, equal_nan=False)


def precision_predict(test, distributions, hidden_sets):
    """Independently condition with precision matrices and Schur complements."""
    pred = np.empty_like(test)
    params = [(np.log(w), mu, np.linalg.inv(cov)) for w,mu,cov in distributions]
    for hidden in hidden_sets:
        known = np.setdiff1d(np.arange(test.shape[1]), hidden)
        conditional, scores = [], []
        for logw, mu, precision in params:
            hh = precision[np.ix_(hidden,hidden)]
            ho = precision[np.ix_(hidden,known)]
            oo = precision[np.ix_(known,known)]
            delta = test[:,known]-mu[known]
            coef = np.linalg.solve(hh,ho)
            conditional.append(mu[hidden]-delta@coef.T)
            marginal = oo-ho.T@coef
            scores.append(logw + .5*(np.linalg.slogdet(marginal)[1]-np.sum((delta@marginal)*delta,axis=1)))
        weights = softmax(np.stack(scores),axis=0)
        pred[:,hidden] = sum(w[:,None]*m for w,m in zip(weights,conditional))
    return pred


def check_projections(table, wide, cv, limits, config):
    frame = pd.read_csv(table/"projection_oof.csv")
    masks = pd.read_csv(table/"masked_predictions.csv")
    grouped = {k:d for k,d in frame.groupby(["repeat","fold","scaling","rule"])}
    params = {k:d.sort_values(["component","pc"]) for k,d in
              pd.read_csv(table/"projection_components.csv").groupby(["repeat","fold","scaling","rank","k"])}
    references = pd.read_csv(table/"density_baselines.csv")
    if (len(frame),len(masks)) != (4000,45500):
        raise ValueError("Incomplete held-out design")
    sections = [np.flatnonzero(wide.columns.str.endswith(f"_H{i}")) for i in range(1,14)]
    total_single = total_multi = mask_count = 0
    for (rep,fold), held in cv.groupby(["repeat","fold"]):
        ids = held.blade_id
        train = wide.loc[~wide.index.isin(ids)].values/limits
        center = train.mean(axis=0)
        train -= center
        test = wide.loc[ids].values/limits-center
        m = masks[(masks.repeat==rep)&(masks.fold==fold)].set_index(["blade_id","field"])
        m = m.loc[pd.MultiIndex.from_product([ids,wide.columns])]
        p = len(limits)
        check(m.actual,wide.loc[ids].values.ravel())
        check(m.training_mean,np.tile(center*limits,len(test)))
        # Fit local regressions again on the unscaled data with an explicit intercept.
        training = wide.loc[~wide.index.isin(ids)].values
        testing = wide.loc[ids].values
        local = np.empty_like(testing)
        for j, field in enumerate(wide.columns):
            variable, section = field.split("_H")
            cols = [wide.columns.get_loc(f"{variable}_H{i}") for i in (int(section)-1,int(section)+1) if 1<=i<=13]
            x = np.column_stack([np.ones(len(training)),training[:,cols]])
            coef = np.linalg.solve(x.T@x,x.T@training[:,j])
            local[:,j] = coef[0]+testing[:,cols]@coef[1:]
        check(m.adjacent_ols,local.ravel())
        ref = references[(references.repeat==rep)&(references.fold==fold)].set_index("blade_id").loc[ids]
        sd = train.std(axis=0)
        z = train/sd
        cov = z.T@z/len(z)
        target = np.eye(p)*np.trace(cov)/p
        beta = (np.mean(np.sum(z*z,axis=1)**2)-np.sum(cov*cov))/len(z)
        alpha = min(1.,beta/np.sum((cov-target)**2))
        check(ref.shrinkage,alpha)
        lw = (alpha*target+(1-alpha)*cov)*np.outer(sd,sd)
        check(ref.ledoit_wolf_ll91,multivariate_normal.logpdf(test,cov=lw))
        check(ref.independent_ll91,multivariate_normal.logpdf(test,cov=np.diag(sd**2)))
        masked = {"ledoit_wolf":precision_predict(test,[(1,np.zeros(p),lw)],sections)}
        for scaling, scale in [("zscore",sd), ("tolerance",np.repeat(np.sqrt(np.sum(sd**2)/p),p))]:
            _, s, v = np.linalg.svd(train/scale,full_matrices=False)
            v *= np.sign(v[np.arange(len(v)),abs(v).argmax(axis=1)])[:,None]
            cumulative = np.cumsum(s*s)/(s@s)
            for rule, rank in [("fixed4",4),("fixed9",9),("ev80",1+sum(cumulative<.8)),
                               ("ev90",1+sum(cumulative<.9))]:
                d = grouped[(rep,fold,scaling,rule)].set_index("blade_id").loc[ids]
                check(d["rank"],rank)
                tau = (s[rank:]@s[rank:])/(len(train)*(p-rank))
                check(d.noise_variance,tau)
                basis = v[:rank]
                residual = test-((test/scale)@basis.T@basis)*scale
                check(d.sse_tolerance,(residual**2).sum(axis=1))
                check(d.sse_z,((residual/sd)**2).sum(axis=1))
                check(d.h1_chord_residual_mm,residual[:,wide.columns.get_loc("CHORD_H1")]*.3)
                for role,k in [("single",1),("multi",d.multi_k.iloc[0])]:
                    if pd.isna(k):
                        if d.multi_ll91.notna().any():
                            raise ValueError("Missing mixture scored")
                        continue
                    rows = params[rep,fold,scaling,rank,int(k)]
                    dist, logs = [], []
                    for _, block in rows.groupby("component"):
                        w = block.weight.iloc[0]
                        means, var = block["mean"].values, block.variance.values
                        if k==1:
                            check(means,0)
                            check(var,s[:rank]**2/len(train)+config["reg_covar"])
                        mu = (means@basis)*scale
                        covariance = (basis.T@np.diag(var)@basis+tau*(np.eye(p)-basis.T@basis))*np.outer(scale,scale)
                        dist.append((w,mu,covariance))
                        logs.append(np.log(w)+multivariate_normal.logpdf(test,mean=mu,cov=covariance))
                    check(sum(a[0] for a in dist),1)
                    check(d[role+"_ll91"],logsumexp(logs,axis=0),atol=3e-7)
                    total_single += len(d)*(role=="single")
                    total_multi += len(d)*(role=="multi")
                    if rule in ("fixed4","fixed9","ev90"):
                        name = scaling+"_"+role+rule.removeprefix("fixed")
                        masked[name] = precision_predict(test,dist,sections)
        for model, conditional in masked.items():
            check(m[model],((conditional+center)*limits).ravel())
            mask_count += conditional.size
    return {"ll91_single_scores_reconstructed":total_single,"ll91_multi_scores_reconstructed":total_multi,
            "masked_targets_reconciled":len(masks),"neighbor_regressions_checked":len(masks),
            "conditional_values_checked_by_precision_matrix":mask_count}


def check_selection(table,wide,cv,limits):
    uses = abs(wide/limits)
    peaks = np.column_stack([uses.loc[:,uses.columns.str.endswith(f"_H{i}")].max(axis=1) for i in range(1,14)])
    maximum = peaks.max(axis=1)
    folds = pd.read_csv(table/"inspection_folds.csv")
    actual = pd.read_csv(table/"inspection_oof.csv")
    index = ["scenario","budget","policy","repeat","fold"]
    tests = {k:d for k,d in actual.groupby(index)}
    options = list(combinations(range(13),5))
    loss = np.array([maximum-peaks[:,subset].max(axis=1) for subset in options])
    cv_ids = {k:set(d.blade_id) for k,d in cv.groupby(["repeat","fold"])}
    checked = optimized = 0
    for row in folds.itertuples(index=False):
        f = tests[(row.scenario,row.budget,row.policy,row.repeat,row.fold)]
        selected = tuple(int(s[1:])-1 for s in row.sections.split())
        held = cv_ids[row.repeat,row.fold]
        if row.scenario=="without_sample5":
            held = held-{"Sample5"}
        if row.scenario=="id_blocks":
            held = set(wide.index[(row.fold-1)*20:row.fold*20])
        if len(held)!=len(f) or set(f.blade_id)!=held or len(set(selected))!=row.budget:
            raise ValueError("Inspection test split mismatch")
        j = wide.index.get_indexer(f.blade_id)
        seen = peaks[j][:,selected].max(axis=1)
        check(f.peak,maximum[j])
        check(f.observed_peak,seen)
        check(f.gap,maximum[j]-seen)
        check(f.peak_hit,maximum[j]==seen)
        checked += len(f)
        if row.budget==5 and row.policy=="optimized":
            train = ~wide.index.isin(held)
            if row.scenario=="without_sample5":
                train &= wide.index!="Sample5"
            train_loss = loss[:,train].mean(axis=1)
            check(train_loss[options.index(selected)],train_loss.min(),atol=1e-12)
            optimized += 1
    if checked!=len(actual) or optimized!=55:
        raise ValueError("Incomplete inspection experiment")
    return {"inspection_gaps_checked":checked,"five_section_training_optima_checked":optimized}


def check_extension(root,wide,cv,config):
    table = root/"results/tables"
    dictionary = pd.read_csv(root/"data/processed/dictionary.csv").set_index("code")
    limits = dictionary.loc[wide.columns.str.split("_").str[0],"upper"].to_numpy()
    details = check_projections(table,wide,cv,limits,config)
    details.update(check_selection(table,wide,cv,limits))
    sims = pd.read_csv(table/"gaussian_null_simulations.csv")
    summary = pd.read_csv(table/"gaussian_null_summary.csv").set_index("test")
    for test,row in summary.iterrows():
        tail = (sims[test]<=row.observed) if row["tail"]=="lower" else (sims[test]>=row.observed)
        check((tail.sum()+1)/(len(sims)+1),row.p_monte_carlo)
    details["null_simulation_pairs_recounted"] = len(sims)
    return details
