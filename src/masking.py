"""Hold out complete sections of test blades before computing conditional predictions."""
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.special import softmax

from data import KEYS, SECTIONS, TABLES, csv


def projected_distribution(model, basis, pca_mean, scales, noise):
    """Lift a diagonal score model into signed tolerance coordinates with isotropic residuals."""
    means = (model.means_ @ basis + pca_mean)*scales
    p = basis.shape[1]
    covariances = []
    for variances in model.covariances_:
        scaled_cov = noise*np.eye(p) + (basis.T*(variances-noise)) @ basis
        covariances.append(scaled_cov*np.outer(scales,scales))
    return model.weights_, means, covariances


def conditional_mean(distribution, observed, known, hidden):
    """Conditional weights use only x_known. The hidden matrix is never passed in."""
    weights, means, covariances = distribution
    log_probs, predictions = [], []
    for w, mu, cov in zip(weights,means,covariances):
        factor = cho_factor(cov[np.ix_(known,known)],lower=True)
        centered = observed-mu[known]
        transformed = cho_solve(factor,centered.T).T
        predictions.append(mu[hidden] + transformed @ cov[np.ix_(known,hidden)])
        log_det = 2*np.log(np.diag(factor[0])).sum()
        log_probs.append(np.log(w) - .5*(log_det+(centered*transformed).sum(axis=1)))
    probabilities = softmax(np.column_stack(log_probs),axis=1)
    return np.einsum("nk,knj->nj",probabilities,np.asarray(predictions))


def mask_fold(train, test, center, distributions, names, rep, fold, upper):
    """For each section use only the other 12 sections, or just neighboring values."""
    n_sections = len(SECTIONS)
    positions = np.arange(len(KEYS))
    predictions = {key:np.empty_like(test) for key in ["training_mean","adjacent_ols",*distributions]}
    predictions["training_mean"].fill(0)
    for section in range(n_sections):
        hidden = positions[positions % n_sections == section]
        known = positions[positions % n_sections != section]
        for target in hidden:
            neighbors = [j for j in (target-1, target+1) if j in known and j//n_sections==target//n_sections]
            slopes = np.linalg.lstsq(train[:,neighbors],train[:,target],rcond=None)[0]
            predictions["adjacent_ols"][:,target] = test[:,neighbors] @ slopes
        for name,distribution in distributions.items():
            predictions[name][:,hidden] = conditional_mean(distribution,test[:,known],known,hidden)
    # Use original physical units for verification and engineering interpretation.
    frame = pd.DataFrame({"repeat":rep, "fold":fold, "blade_id":np.repeat(names,len(KEYS)),
                          "field":np.tile(KEYS,len(names)), "actual":((center+test)*upper).ravel()})
    for model, pred in predictions.items():
        frame[model] = ((center+pred)*upper).ravel()
    return frame


def summarize_masks(frames, upper):
    data = pd.concat(frames,ignore_index=True)
    csv(data,TABLES / "masked_predictions.csv")
    summaries, aggregate = [], []
    limits = data.field.map(dict(zip(KEYS,upper))).to_numpy()
    baseline = data.actual-data.training_mean
    baseline_sum = (baseline**2).groupby(data.field).sum()
    for model in data.columns[5:]:
        residual = data.actual-data[model]
        mse = (residual**2).groupby(data.field).mean()
        q2 = 1 - (residual**2).groupby(data.field).sum()/baseline_sum
        summaries.append(pd.DataFrame({"field":mse.index, "model":model, "q2":q2.values,
                                        "p95_abs_error":residual.abs().groupby(data.field).quantile(.95).values,
                                        "rmse":np.sqrt(mse.values),
                                        "mae":residual.abs().groupby(data.field).mean().values}))
        root = data.field=="CHORD_H1"
        sample5 = data.loc[root & data.blade_id.eq("Sample5"),model]
        aggregate.append({"model":model,
                          "tolerance_q2":1-((residual/limits)**2).sum()/((baseline/limits)**2).sum(),
                          "median_field_q2":q2.median(),"fields_better_than_mean":int((q2>0).sum()),
                          "chord_h1_rmse_mm":np.sqrt(mse.loc["CHORD_H1"]),
                          "chord_h1_q2":q2.loc["CHORD_H1"],
                          "chord_h1_p95_abs_error_mm":residual.loc[root].abs().quantile(.95),
                          "sample5_h1_estimate_min_mm":sample5.min(),
                          "sample5_h1_estimate_max_mm":sample5.max()})
    csv(pd.concat(summaries),TABLES / "masked_by_field.csv")
    csv(pd.DataFrame(aggregate),TABLES / "masked_summary.csv")
