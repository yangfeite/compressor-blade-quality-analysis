"""Out-of-sample PCA reconstruction and proper density scores on the same 91 coordinates."""
import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA

from data import BLADES, FEATURES, KEYS, R_PRIMARY, SECTIONS, SEED, TABLES, csv
from masking import mask_fold, projected_distribution, summarize_masks
from models import blade_folds, model_grid, winner


UPPER = np.repeat([f.upper for f in FEATURES], len(SECTIONS))
ROOT_CHORD = KEYS.index("CHORD_H1")
SCALINGS = ("zscore", "tolerance")
RULES = ("fixed4", "fixed9", "ev80", "ev90")


def rank_choices(pca):
    cumulative = pca.explained_variance_ratio_.cumsum()
    return {"fixed4": R_PRIMARY, "fixed9": 9,
            "ev80": int(np.searchsorted(cumulative, .80)+1),
            "ev90": int(np.searchsorted(cumulative, .90)+1)}


def reference_densities(train, test):
    """Score independent fields and a shrinkage Gaussian in signed tolerance units."""
    sd = train.std(axis=0)
    shrink = LedoitWolf(assume_centered=True).fit(train/sd)
    independent = multivariate_normal.logpdf(test/sd, mean=np.zeros(len(sd)))
    correlated = multivariate_normal.logpdf(test/sd, cov=shrink.covariance_)
    cov = shrink.covariance_*np.outer(sd,sd)
    return independent - np.log(sd).sum(), correlated - np.log(sd).sum(), shrink.shrinkage_, cov


def residual_score(train_resid, test_resid, rank):
    # In training n=80 < p=91. The denominator includes all p-r orthogonal
    # directions, including the zero eigenvalues omitted by the thin SVD.
    n, p = train_resid.shape
    variance = np.square(train_resid).sum() / (n * (p-rank))
    logp = -.5 * ((p-rank)*np.log(2*np.pi*variance) + np.square(test_resid).sum(axis=1)/variance)
    return logp, variance


def fold_models(train, test, scaling, rep, fold, test_ids, seed):
    # The common working coordinates are d / U, retaining the signs.
    # Normalize total training variance to 91 for comparable covariance regularization.
    scales = train.std(axis=0) if scaling == "zscore" else np.full(train.shape[1], np.sqrt(np.mean(train**2)))
    pca = PCA(svd_solver="full").fit(train/scales)
    train_scores = pca.transform(train/scales)
    test_scores = pca.transform(test/scales)
    choices = rank_choices(pca)
    rows, fits, fields, distributions, parameters = [], [], [], {}, []
    # Fit only once when a fixed and a variance-based rule choose the same rank.
    for rank in sorted(set(choices.values())):
        basis = pca.components_[:rank]
        train_resid = train/scales - pca.mean_ - train_scores[:,:rank] @ basis
        test_resid = test/scales - pca.mean_ - test_scores[:,:rank] @ basis
        log_resid, noise = residual_score(train_resid, test_resid, rank)
        offset = log_resid - np.log(scales).sum()
        grid, models = model_grid(train_scores[:,:rank], [seed], ("diag",))
        fits.append(grid.assign(repeat=rep, fold=fold, scaling=scaling))
        for fitted in models:
            for j, weight in enumerate(fitted.weights_):
                for pc, (mu, variance) in enumerate(zip(fitted.means_[j], fitted.covariances_[j]),1):
                    parameters.append({"repeat":rep,"fold":fold,"scaling":scaling,"rank":rank,
                                       "k":fitted.n_components,"component":j+1,"pc":pc,
                                       "weight":weight,"mean":mu,"variance":variance})
        single, m1 = winner(grid, models, grid.k.eq(1) & grid.eligible)
        score1 = m1.score_samples(test_scores[:,:rank]) + offset
        # At larger ranks all multi-component candidates can have tiny components.
        # Preserve the raw comparison separately. Never count an unavailable fit as a win.
        raw, raw_model = winner(grid, models, grid.k.gt(1) & grid.converged)
        raw_delta = raw_model.score_samples(test_scores[:,:rank]) + offset - score1
        eligible = grid.k.gt(1) & grid.eligible
        multi_k, delta_bic, scorem = np.nan, np.nan, np.full(len(test),np.nan)
        if eligible.any():
            multi, mm = winner(grid, models, eligible)
            multi_k = int(multi.k)
            delta_bic = multi.bic-single.bic
            scorem = mm.score_samples(test_scores[:,:rank]) + offset
        for label in ("fixed4","fixed9","ev90"):
            if choices[label] == rank:
                if not eligible.any():
                    raise ValueError("A masked comparison requires an eligible mixture in every fold")
                suffix = label.removeprefix("fixed")
                distributions[scaling+"_single"+suffix] = projected_distribution(m1,basis,pca.mean_,scales,noise)
                distributions[scaling+"_multi"+suffix] = projected_distribution(mm,basis,pca.mean_,scales,noise)
        # SSE is evaluated in both physical tolerance units and training-SD units.
        error = test_resid * scales
        field_sse = (error**2).sum(axis=0)
        field_base = (test**2).sum(axis=0)
        for rule in [name for name, r in choices.items() if r == rank]:
            meta = {"repeat":rep, "fold":fold, "scaling":scaling, "rule":rule, "rank":rank}
            rows.append(pd.DataFrame({
                **meta, "blade_id":test_ids, "noise_variance":noise,
                "train_variance_retained":pca.explained_variance_ratio_[:rank].sum(),
                "multi_k":multi_k, "delta_bic":delta_bic,
                "raw_multi_k":int(raw.k), "raw_delta_bic":raw.bic-single.bic, "raw_delta_ll91":raw_delta,
                "single_ll91":score1, "multi_ll91":scorem, "delta_ll91":scorem-score1,
                "sse_tolerance":np.square(error).sum(axis=1), "base_tolerance":np.square(test).sum(axis=1),
                "sse_z":np.square(error/train.std(axis=0)).sum(axis=1),
                "base_z":np.square(test/train.std(axis=0)).sum(axis=1),
                "h1_chord_residual_mm":error[:,ROOT_CHORD]*UPPER[ROOT_CHORD],
                "h1_chord_centered_mm":test[:,ROOT_CHORD]*UPPER[ROOT_CHORD]}))
            fields.append(pd.DataFrame({**meta, "field":KEYS, "sse":field_sse, "baseline":field_base}))
    return rows, fits, fields, distributions, parameters


def projection_experiment(wide):
    x = wide.to_numpy()/UPPER
    predictions, grids, field_errors, controls, masks = [], [], [], [], []
    parameters = []
    for i, (rep, fold, train_ids, test_ids) in enumerate(blade_folds(x)):
        center = x[train_ids].mean(axis=0)
        train, test = x[train_ids]-center, x[test_ids]-center
        names = np.array(BLADES)[test_ids]
        independent, correlated, shrinkage, cov = reference_densities(train,test)
        distributions = {"ledoit_wolf":([1.0],[np.zeros(len(KEYS))],[cov])}
        controls.append(pd.DataFrame({"repeat":rep,"fold":fold,"blade_id":names,
                                      "independent_ll91":independent, "ledoit_wolf_ll91":correlated,
                                      "shrinkage":shrinkage}))
        for scaling in SCALINGS:
            rows, fits, fields, fitted, params = fold_models(train,test,scaling,rep,fold,names,SEED+100+i)
            parameters.extend(params)
            predictions.extend(rows)
            grids.extend(fits)
            field_errors.extend(fields)
            distributions.update(fitted)
        masks.append(mask_fold(train,test,center,distributions,names,rep,fold,UPPER))
    summarize_masks(masks, UPPER)
    pred = pd.concat(predictions,ignore_index=True)
    csv(pred,TABLES / "projection_oof.csv")
    # A training threshold sometimes gives the very same PCA as a fixed rank.
    # Collapse those duplicates before counting BIC choices across the extension.
    unique = pred.drop_duplicates(["repeat","fold","scaling","rank"])
    cols = ["repeat","fold","scaling","rank","multi_k","delta_bic","raw_multi_k","raw_delta_bic"]
    csv(unique[cols],TABLES / "projection_unique_fits.csv")
    csv(pd.concat(controls),TABLES / "density_baselines.csv")
    csv(pd.concat(grids),TABLES / "projection_candidates.csv")
    csv(pd.DataFrame(parameters),TABLES / "projection_components.csv")
    totals = pd.concat(field_errors).groupby(["scaling","rule","field"],sort=False)[["sse","baseline"]].sum()
    totals["retention_oof"] = 1 - totals.sse/totals.baseline
    csv(totals.reset_index(),TABLES / "projection_field_retention.csv")
    summaries = []
    for (scaling,rule), sub in pred.groupby(["scaling","rule"], sort=False):
        folds = sub.groupby(["repeat","fold"]).mean(numeric_only=True)
        summaries.append({"scaling":scaling,"rule":rule,
                          "rank_min":int(folds["rank"].min()),"rank_median":folds["rank"].median(),
                          "rank_max":int(folds["rank"].max()),
                          "retention_z":1-sub.sse_z.sum()/sub.base_z.sum(),
                          "retention_tolerance":1-sub.sse_tolerance.sum()/sub.base_tolerance.sum(),
                          "retention_chord_H1":1-(sub.h1_chord_residual_mm**2).sum()/(sub.h1_chord_centered_mm**2).sum(),
                          "comparable_folds":int(folds.delta_bic.count()),
                          "single_bic_wins":int((folds.delta_bic>=0).sum()),
                          "raw_single_bic_wins":int((folds.raw_delta_bic>=0).sum()),
                          "raw_mean_multi_minus_single":sub.raw_delta_ll91.mean(),
                          "multi_ll_wins":int((folds.delta_ll91>0).sum()),
                          "mean_single_ll91":sub.single_ll91.mean(),
                          "paired_single_ll91":sub.loc[sub.multi_ll91.notna(),"single_ll91"].mean(),
                          "paired_multi_ll91":sub.multi_ll91.mean(),
                          "mean_multi_minus_single":sub.delta_ll91.mean(),
                          "median_delta_bic":folds.delta_bic.median()})
    summary = pd.DataFrame(summaries)
    csv(summary, TABLES / "projection_summary.csv")
    return summary
