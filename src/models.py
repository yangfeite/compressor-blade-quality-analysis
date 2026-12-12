"""Blade-level PCA, mixture selection, repeated held-out scoring and partition stability."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import StandardScaler

from data import BLADES, CODES, KEYS, R_PRIMARY, ROOT, SEED, TABLES, csv, save_json


DIMS = (2, 3, 4, 5, 6)
SEEDS = (SEED, 1729, 27122)
COVARIANCES = ("diag", "tied", "full")
N_INIT = 10
REG = 1e-4
MIN_COMPONENT = 5


def fit_pca(x):
    scale = StandardScaler().fit(x)
    z = scale.transform(x)
    pc = PCA(svd_solver="full").fit(z)
    return scale, pc, pc.transform(z)


def pca_tables(x, pc, scores):
    # Permutation control: preserve every column marginal and remove blade-wise association.
    rng = np.random.default_rng(SEED + 1)
    standardized = StandardScaler().fit_transform(x)
    permuted_eigenvalues = []
    for _ in range(199):
        shuffled = rng.permuted(standardized, axis=0)
        permuted_eigenvalues.append(np.linalg.eigvalsh(np.cov(shuffled, rowvar=False))[::-1])
    p95 = np.quantile(permuted_eigenvalues, .95, axis=0)
    names = [f"PC{i+1}" for i in range(scores.shape[1])]
    eig = pd.DataFrame({"pc": names, "eigenvalue": pc.explained_variance_,
                        "explained": pc.explained_variance_ratio_,
                        "cumulative": np.cumsum(pc.explained_variance_ratio_),
                        "permutation_eigenvalue_p95": p95})
    csv(eig, TABLES / "pca_variance.csv")
    csv(pd.DataFrame(scores, columns=names).assign(blade_id=BLADES)[["blade_id"]+names], TABLES / "pca_scores.csv")
    # Coefficients have norm one. For population-SD scaled columns the correlation includes (n-1)/n.
    weights = pd.DataFrame(pc.components_.T, index=KEYS, columns=names)
    corr_loadings = weights.mul(np.sqrt(pc.explained_variance_*(len(x)-1)/len(x)), axis=1)
    csv(weights.rename_axis("field").reset_index(), TABLES / "pca_coefficients.csv")
    csv(corr_loadings.rename_axis("field").reset_index(), TABLES / "pca_correlation_loadings.csv")
    r80 = int(np.searchsorted(eig.cumulative, .80)+1)
    retention = pd.DataFrame({"field":KEYS,
                              "fraction_retained_primary":corr_loadings.iloc[:,:R_PRIMARY].pow(2).sum(axis=1).values,
                              "fraction_retained_r80":corr_loadings.iloc[:,:r80].pow(2).sum(axis=1).values,
                              "r_primary":R_PRIMARY, "r80":r80})
    csv(retention, TABLES / "pca_field_retention.csv")
    masses = weights.pow(2).groupby(np.repeat(CODES,13),sort=False).sum()
    csv(masses.rename_axis("feature").reset_index(), TABLES / "pca_feature_contributions.csv")
    return eig


def mixture(k, cov, seed):
    return GaussianMixture(n_components=k, covariance_type=cov, n_init=N_INIT, reg_covar=REG,
                           max_iter=500, tol=1e-4, init_params="kmeans", random_state=seed)


def model_grid(scores, seeds, covariances=COVARIANCES):
    records, models = [], []
    n, r = scores.shape
    for seed in seeds:
        for k in range(1,6):
            for cov in covariances:
                model = mixture(k, cov, seed).fit(scores)
                labels = model.predict(scores)
                hard = np.bincount(labels, minlength=k)
                effective = model.predict_proba(scores).sum(axis=0)
                cov_q = {"diag": k*r, "tied": r*(r+1)//2, "full": k*r*(r+1)//2}[cov]
                q = k-1 + k*r + cov_q
                ll = model.score_samples(scores).sum()
                bic = model.bic(scores)
                np.testing.assert_allclose(bic, -2*ll + q*np.log(n), rtol=1e-9)
                mineig = (np.min(model.covariances_) if cov == "diag"
                          else np.linalg.eigvalsh(model.covariances_).min())
                records.append({"r": r, "k": k, "cov": cov, "seed": seed, "n": n, "q": q,
                                "loglik": ll, "bic": bic, "converged": model.converged_,
                                "iterations": model.n_iter_, "min_hard_n": hard.min(),
                                "min_effective_n": effective.min(), "min_cov_eigenvalue": mineig,
                                "eligible": model.converged_ and hard.min() >= MIN_COMPONENT
                                            and effective.min() >= MIN_COMPONENT})
                models.append(model)
    return pd.DataFrame(records), models


def winner(grid, models, mask):
    pool = grid.loc[mask]
    index = pool.bic.idxmin()
    return grid.loc[index], models[index]


def posterior_summary(model, scores, x, role):
    prob = model.predict_proba(scores)
    # Only for reporting. Order components by their centers along PC1.
    order = np.argsort(model.means_[:,0])
    prob = prob[:,order]
    labels = prob.argmax(axis=1)
    table = pd.DataFrame(prob, columns=[f"P_C{i+1}" for i in range(model.n_components)])
    table.insert(0,"blade_id", BLADES)
    table["component"] = labels+1
    table["max_posterior"] = prob.max(axis=1)
    table["entropy_nats"] = -(prob*np.log(prob.clip(1e-300))).sum(axis=1)
    csv(table,TABLES / f"{role}_posteriors.csv")
    centers = []
    for i in range(model.n_components):
        weight = prob[:,i]
        mu = np.average(x, axis=0, weights=weight)
        sd = np.sqrt(np.average((x-mu)**2,axis=0,weights=weight))
        for j, field in enumerate(KEYS):
            centers.append({"component": i+1, "field": field, "posterior_weighted_mean": mu[j],
                            "posterior_weighted_sd": sd[j]})
    csv(pd.DataFrame(centers), TABLES / f"{role}_profiles.csv")
    cov = model.covariances_ if model.covariance_type == "tied" else model.covariances_[order]
    params = {"k": model.n_components, "covariance_type": model.covariance_type,
              "weights": model.weights_[order].tolist(), "means_pc": model.means_[order].tolist(),
              "covariances_pc": cov.tolist(), "assigned_n": np.bincount(labels,minlength=len(order)).tolist(),
              "mean_max_posterior": float(prob.max(axis=1).mean()),
              "mean_entropy_nats": float(table.entropy_nats.mean()),
              "n_max_posterior_below_0_8": int((prob.max(axis=1)<.8).sum())}
    save_json(params, ROOT / f"results/{role}_parameters.json")
    return labels


def blade_folds(x):
    splits = RepeatedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    for i, (train, test) in enumerate(splits.split(x)):
        yield i//5+1, i%5+1, train, test


def validation(x):
    rows, predictions, grids = [], [], []
    for i, (rep, fold, train, test) in enumerate(blade_folds(x)):
        scale, pc, train_pc = fit_pca(x[train])
        test_pc = pc.transform(scale.transform(x[test]))[:,:R_PRIMARY]
        grid, models = model_grid(train_pc[:,:R_PRIMARY], [SEED + 100 + i])
        grids.append(grid.assign(repeat=rep, fold=fold))
        single, single_model = winner(grid, models, grid.eligible & grid.k.eq(1))
        multi, multi_model = winner(grid, models, grid.eligible & grid.k.gt(1))
        selected, selected_model = winner(grid, models, grid.eligible)
        l1, lm = single_model.score_samples(test_pc), multi_model.score_samples(test_pc)
        ls = selected_model.score_samples(test_pc)
        rows.append({"repeat":rep,"fold":fold,"train_n":len(train),"test_n":len(test),
                     "train_variance_retained": pc.explained_variance_ratio_[:R_PRIMARY].sum(),
                     "k_bic": int(selected.k),"cov_bic": selected["cov"],"single_cov":single["cov"],
                     "multi_k":int(multi.k),"multi_cov":multi["cov"],"single_ll_per_blade":l1.mean(),
                     "multi_ll_per_blade":lm.mean(),"bic_selected_ll_per_blade":ls.mean(),
                     "delta_multi_minus_single":(lm-l1).mean()})
        for t, a, b, c in zip(test,l1,lm,ls):
            predictions.append({"repeat":rep,"fold":fold,"blade_id":BLADES[t],"single_ll":a,
                                "multi_ll":b,"bic_selected_ll":c,"multi_minus_single":b-a})
    csv(pd.concat(grids),TABLES / "cv_candidate_fits.csv")
    csv(pd.DataFrame(predictions),TABLES / "cv_predictions.csv")
    cv = pd.DataFrame(rows)
    csv(cv, TABLES / "cv_folds.csv")
    csv(cv.groupby("repeat")[["single_ll_per_blade","multi_ll_per_blade","bic_selected_ll_per_blade",
                              "delta_multi_minus_single"]].mean().reset_index(),TABLES / "cv_repeats.csv")
    return cv


def stability(x, alt):
    # Two independent 80% subsamples per pair, each with its own scaling and PCA.
    # Compare partitions only on the intersection. ARI is invariant to label permutations.
    rng = np.random.default_rng(SEED + 2)
    rows = []
    for i in range(50):
        draws = [np.sort(rng.choice(len(x),80,replace=False)) for _ in range(2)]
        common = np.intersect1d(*draws)
        blobs, hard, bases, counts = [], [], [], []
        for j, train in enumerate(draws):
            scale, pc, train_pc = fit_pca(x[train])
            train_pc = train_pc[:,:R_PRIMARY]
            shared_pc = pc.transform(scale.transform(x[common]))[:,:R_PRIMARY]
            seed = SEED + 1000 + 2*i + j
            gmm = mixture(int(alt.k), alt["cov"], seed).fit(train_pc)
            km = KMeans(n_clusters=int(alt.k), n_init=30, random_state=seed).fit(train_pc)
            counts.append(np.bincount(gmm.predict(train_pc),minlength=int(alt.k)).min())
            blobs.append(gmm.predict(shared_pc))
            hard.append(km.predict(shared_pc))
            bases.append(pc.components_[:R_PRIMARY])
        singular = np.linalg.svd(bases[0]@bases[1].T, compute_uv=False)
        rows.append({"pair":i+1, "sample_A":" ".join(BLADES[t] for t in draws[0]),
                     "sample_B":" ".join(BLADES[t] for t in draws[1]),"common_n":len(common),
                     "k":int(alt.k),"cov":alt["cov"],"GMM_ARI":adjusted_rand_score(*blobs),
                     "Kmeans_ARI":adjusted_rand_score(*hard),"min_GMM_hard_n":min(counts),
                     "PC1_abs_cosine":abs(np.dot(bases[0][0],bases[1][0])),
                     "PC_subspace_mean_squared_cosine":np.mean(singular**2)})
    df = pd.DataFrame(rows)
    csv(df,TABLES / "subsample_stability.csv")
    return df


def run_models(wide):
    x = wide.to_numpy()
    scale, pc, scores = fit_pca(x)
    eig = pca_tables(x, pc, scores)
    squared = scores**2
    diag = pd.DataFrame({"blade_id":BLADES,
                         "T2":(squared[:,:R_PRIMARY]/pc.explained_variance_[:R_PRIMARY]).sum(axis=1),
                         "SPE":squared[:,R_PRIMARY:].sum(axis=1)})
    diag = diag.merge(pd.read_csv(TABLES / "blade_tolerance.csv"), on="blade_id", validate="one_to_one")
    for field in ["T2","SPE","max_utilization"]:
        diag[field+"_rank_desc"] = diag[field].rank(ascending=False, method="min").astype(int)
    csv(diag,TABLES / "blade_diagnostics.csv")
    csv(pd.DataFrame({"field":KEYS, "mean":scale.mean_, "scale_population_sd":scale.scale_,
                      "pca_center_after_scaling":pc.mean_}), TABLES / "pca_scaling.csv")
    all_grids, winners = [], []
    primary = None
    for r in DIMS:
        grid, models = model_grid(scores[:,:r], SEEDS)
        grid["delta_bic_from_raw_best_at_r"] = grid.bic - grid.bic.min()
        all_grids.append(grid)
        for name, mask in [("raw",grid.converged),("selected",grid.eligible),
                           ("single",grid.eligible & grid.k.eq(1)),("alternative",grid.eligible & grid.k.gt(1))]:
            row, model = winner(grid, models, mask)
            winners.append(dict(role=name, **row.to_dict()))
        if r == R_PRIMARY:
            primary = (winner(grid, models, grid.eligible),winner(grid, models, grid.eligible & grid.k.gt(1)))
    csv(pd.concat(all_grids),TABLES / "gmm_candidate_fits.csv")
    winners = pd.DataFrame(winners)
    csv(winners, TABLES / "gmm_winners.csv")
    # Additional full-sample sensitivity at 80% cumulative variance, with diagonal covariance
    # to limit parameter count. Likelihood is compared only within this projection.
    r80 = int(np.searchsorted(eig.cumulative, .80)+1)
    extended, _ = model_grid(scores[:,:r80], SEEDS, ("diag",))
    csv(extended,TABLES / "gmm_80pct_diagonal.csv")
    (best, selected_model), (alt, alt_model) = primary
    primary_scores = scores[:,:R_PRIMARY]
    posterior_summary(selected_model, primary_scores, x, "selected")
    alt_labels = posterior_summary(alt_model, primary_scores, x, "alternative")
    km = KMeans(n_clusters=int(alt.k), n_init=30, random_state=SEED).fit(primary_scores)
    csv(pd.DataFrame({"blade_id":BLADES, "GMM_component":alt_labels+1,
                      "Kmeans_label":km.labels_+1}), TABLES / "partition_comparison.csv")
    km_summary = {"k":int(alt.k), "gmm_cov":alt["cov"],
                  "Kmeans_silhouette":silhouette_score(primary_scores,km.labels_),
                  "GMM_hard_silhouette":silhouette_score(primary_scores,alt_labels),
                  "full_data_cross_method_ARI":adjusted_rand_score(km.labels_,alt_labels)}
    save_json(km_summary, ROOT / "results/partition_comparison.json")
    cv = validation(x)
    stab = stability(x, alt)
    return eig, winners, cv, stab
