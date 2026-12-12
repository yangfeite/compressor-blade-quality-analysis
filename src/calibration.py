"""Calibrate apparent two-group separation against a covariance-matched Gaussian null."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

from data import R_PRIMARY, SEED, TABLES, csv
from models import fit_pca


ROTATIONS = 999


def two_means_index(scores):
    # Smaller ratios imply a stronger reduction of within-cluster scatter.
    km = KMeans(n_clusters=2,n_init=30,random_state=SEED).fit(scores)
    total = np.square(scores-scores.mean(axis=0)).sum()
    return km.inertia_/total


def hz_statistic(y):
    """Henze-Zirkler statistic. Columns of y have mean zero and ML covariance I."""
    n, d = y.shape
    beta2 = .5*(n*(2*d+1)/4)**(2/(d+4))
    distances = cdist(y,y,metric="sqeuclidean")
    pair = np.exp(-beta2*distances/2).mean()
    origin = np.exp(-beta2*np.square(y).sum(axis=1)/(2*(1+beta2))).mean()
    return n*(pair - 2*origin/(1+beta2)**(d/2) + (1+2*beta2)**(-d/2))


def calibrate(wide):
    _, _, pc = fit_pca(wide.to_numpy())
    scores = pc[:,:R_PRIMARY]
    n, d = scores.shape
    lengths = np.linalg.norm(scores,axis=0)
    observed = [two_means_index(scores), hz_statistic(scores*np.sqrt(n)/lengths)]
    rng = np.random.default_rng(SEED+4)
    null = []
    for _ in range(ROTATIONS):
        # Conditional on the column scatter, iid Gaussian rows have uniformly
        # oriented left singular vectors in the space perpendicular to ones.
        z = rng.standard_normal((n,d))
        q,r = np.linalg.qr(z-z.mean(axis=0))
        q *= np.sign(np.diag(r))
        rotated = q*lengths
        null.append((two_means_index(rotated),hz_statistic(q*np.sqrt(n))))
    null = np.asarray(null)
    p = (1+np.array([(null[:,0]<=observed[0]).sum(),(null[:,1]>=observed[1]).sum()]))/(ROTATIONS+1)
    # Holm adjustment for the two stated diagnostics.
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1,np.maximum.accumulate(p[order]*[2,1]))
    summary = pd.DataFrame({"test":["two_means_index","Henze_Zirkler"],"observed":observed,
                            "tail":["lower","upper"],"simulations":ROTATIONS,
                            "null_q025":np.quantile(null,.025,axis=0),"null_median":np.median(null,axis=0),
                            "null_q975":np.quantile(null,.975,axis=0),"p_monte_carlo":p,"p_holm":adjusted})
    calibration = pd.DataFrame(null,columns=["two_means_index","Henze_Zirkler"])
    calibration.insert(0,"simulated_draw",np.arange(1,ROTATIONS+1))
    csv(calibration,TABLES / "gaussian_null_simulations.csv")
    csv(summary,TABLES / "gaussian_null_summary.csv")
    return summary
