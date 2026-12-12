"""Retrospective blade-level validation of equal-budget section review policies."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import KFold

from data import BLADES, CODES, KEYS, R_PRIMARY, SECTIONS, SEED, TABLES, csv
from models import blade_folds, fit_pca
from robustness import UPPER


BUDGETS = (3,5,7)
MAIN_BUDGET = 5
OOB_DRAWS = 1000
QUANTILES = (.90, .95, .975, .99)
LIMIT_CASE = BLADES.index("Sample5")


def tail_ranks(use):
    """Rank all 91 fields at several quantiles, retaining influence and fold summaries."""
    def ranks(sample, q):
        values = np.quantile(sample,q,axis=0)
        return rankdata(-values,method="min").astype(int)

    rows = []
    for q in QUANTILES:
        leave_one = np.array([ranks(np.delete(use,i,axis=0),q) for i in range(len(use))])
        train_rank = np.array([ranks(use[train],q) for _,_,train,_ in blade_folds(use)])
        rows.append(pd.DataFrame({"field":KEYS, "quantile":q, "utilization":np.quantile(use,q,axis=0),
                                  "rank_full":ranks(use,q), "rank_without_sample5":leave_one[LIMIT_CASE],
                                  "loo_rank_min":leave_one.min(axis=0), "loo_rank_max":leave_one.max(axis=0),
                                  "train_top1_of_25":(train_rank==1).sum(axis=0),
                                  "train_top3_of_25":(train_rank<=3).sum(axis=0)}))
    csv(pd.concat(rows),TABLES / "tail_rank_sensitivity.csv")


def section_label(indices):
    return " ".join(f"H{s+1}" for s in sorted(indices))


def policies(x, peaks, options, train, budget):
    """Choose sections without inspecting any value of a held-out blade."""
    train_peaks = peaks[train]
    # Maximize the mean maximum observed utilization. The unknown full peak is a
    # constant across choices in the training objective. Ties use lexicographic order.
    value = train_peaks[:,options].max(axis=2).mean(axis=0)
    endpoints = (options[:,0]==0) & (options[:,-1]==len(SECTIONS)-1)
    keep_ends = np.where(endpoints, value, -np.inf)
    _, pc, _ = fit_pca(x[train])
    leverage = (pc.components_[:R_PRIMARY]**2).reshape(R_PRIMARY,len(CODES),-1).sum(axis=(0,1))
    peak_freq = (train_peaks == train_peaks.max(axis=1,keepdims=True)).mean(axis=0)

    def top(values):
        return np.sort(np.argsort(-values,kind="stable")[:budget])

    return {"equidistant":np.linspace(0,len(SECTIONS)-1,budget,dtype=int),
            "pca_leverage":top(leverage),
            "section_q95":top(np.quantile(train_peaks,.95,axis=0)),
            "peak_frequency":top(peak_freq),
            "optimized_endpoints":options[keep_ends.argmax()],
            "optimized":options[value.argmax()]}


def stress_splits(x):
    # Keep only the original 100 blade IDs. Scenario 2 drops the boundary
    # case from BOTH sides, keeping all other train/test assignments identical.
    for rep,fold,train,test in blade_folds(x):
        yield "repeated",rep,fold,train,test
        yield "without_sample5",rep,fold,train[train!=LIMIT_CASE],test[test!=LIMIT_CASE]
    for fold,(train,test) in enumerate(KFold(n_splits=5,shuffle=False).split(x),1):
        yield "id_blocks",1,fold,train,test


def bootstrap_policy(peaks, options):
    """Re-select five sections with replacement, then evaluate unique out-of-bag blades."""
    rng = np.random.default_rng(SEED+5)
    n = len(peaks)
    all_maxima = peaks[:,options].max(axis=2)
    endpoints = (options[:,0]==0) & (options[:,-1]==len(SECTIONS)-1)
    full_peak = peaks.max(axis=1)
    spaced = peaks[:,::3].max(axis=1)
    out = []
    for b in range(OOB_DRAWS):
        train = rng.integers(n,size=n)
        counts = np.bincount(train,minlength=n)
        oob = counts==0
        if not oob.any():
            raise ValueError("An out-of-bag sample was empty")
        # A row with zero multiplicity has no influence on which set is selected.
        scores = counts @ all_maxima
        chosen = scores.argmax()
        constrained = np.where(endpoints,scores,-np.inf).argmax()
        picked = all_maxima[oob,chosen]
        ref = spaced[oob]
        ranked = np.argsort(-np.quantile(peaks[train],.95,axis=0),kind="stable")[:MAIN_BUDGET]
        p95_max = peaks[oob][:,ranked].max(axis=1)
        frequency = (peaks[train]==full_peak[train,None]).sum(axis=0)
        frequent = np.argsort(-frequency,kind="stable")[:MAIN_BUDGET]
        freq_max = peaks[oob][:,frequent].max(axis=1)
        out.append({"draw":b+1, "oob_n":int(oob.sum()), "sections":section_label(options[chosen]),
                    "frequency_sections":section_label(frequent),
                    "endpoint_sections":section_label(options[constrained]),
                    "optimized_gap":(full_peak[oob]-picked).mean(),
                    "equidistant_gap":(full_peak[oob]-ref).mean(),
                    "gain_vs_equidistant":(picked-ref).mean(),
                    "gain_vs_section_q95":(picked-p95_max).mean(),
                    "gain_vs_peak_frequency":(picked-freq_max).mean(),
                    "gain_vs_optimized_endpoints":(picked-all_maxima[oob,constrained]).mean(),
                    "peak_hit":(full_peak[oob]==picked).mean()})
    data = pd.DataFrame(out)
    csv(data,TABLES / "inspection_oob.csv")
    comparisons = []
    for col in data.filter(like="gain_vs_"):
        a = data[col]
        ties = a.abs() <= 1e-12
        comparisons.append({"reference":col.removeprefix("gain_vs_"),
                            "gain_mean":a.mean(),"q025":a.quantile(.025),
                            "median":a.median(),"q975":a.quantile(.975),
                            "better":int((a>1e-12).sum()),"tied":int(ties.sum()),
                            "worse":int((a< -1e-12).sum())})
    csv(pd.DataFrame(comparisons),TABLES / "inspection_oob_comparison.csv")


def inspection_experiment(wide):
    x = wide.to_numpy()
    use = np.abs(x/UPPER)
    tail_ranks(use)
    peaks = use.reshape(len(x),len(CODES),len(SECTIONS)).max(axis=1)
    full = peaks.max(axis=1)
    fields = np.array(KEYS)[use.argmax(axis=1)]
    names = np.array(BLADES)
    selections, tests, descriptive = [], [], []
    for budget in BUDGETS:
        options = np.array(list(combinations(range(len(SECTIONS)),budget)))
        if budget == MAIN_BUDGET:
            bootstrap_policy(peaks,options)
        # The all-data proposal is only descriptive. Score the selection rule after each refit.
        for policy,positions in policies(x,peaks,options,np.arange(len(x)),budget).items():
            descriptive.append({"budget":budget, "policy":policy, "sections":section_label(positions)})
        for scenario,rep,fold,train,test in stress_splits(x):
            for policy,positions in policies(x,peaks,options,train,budget).items():
                captured = peaks[test][:,positions].max(axis=1)
                meta = {"scenario":scenario,"budget":budget,"policy":policy,"repeat":rep,"fold":fold}
                selections.append({**meta,"train_n":len(train),"test_n":len(test),
                                   "sections":section_label(positions),"total_possible_subsets":len(options),
                                   "test_mean_gap":(full[test]-captured).mean(),
                                   "test_peak_hit":(captured==full[test]).mean()})
                tests.append(pd.DataFrame({**meta,"blade_id":names[test],
                                           "peak_field":fields[test],"peak":full[test],
                                           "observed_peak":captured,"gap":full[test]-captured,
                                           "peak_hit":(captured==full[test]).astype(int)}))
    csv(pd.DataFrame(descriptive),TABLES / "inspection_full_sample_sets.csv")
    selection = pd.DataFrame(selections)
    csv(selection,TABLES / "inspection_folds.csv")
    pred = pd.concat(tests,ignore_index=True)
    csv(pred,TABLES / "inspection_oof.csv")
    group = ["scenario","budget","policy"]
    summary = pred.groupby(group,sort=False).agg(
        blades=("blade_id","nunique"),evaluations=("gap","size"),mean_gap=("gap","mean"),
        p90_gap=("gap",lambda a:a.quantile(.9)),max_gap=("gap","max"),peak_hit_rate=("peak_hit","mean"))
    csv(summary.reset_index(),TABLES / "inspection_summary.csv")
    by_repeat = pred.groupby(group+["repeat"],sort=False).agg(mean_gap=("gap","mean"),peak_hit_rate=("peak_hit","mean"))
    csv(by_repeat.reset_index(),TABLES / "inspection_repeats.csv")
    frequency = selection.assign(section=selection.sections.str.split()).explode("section")
    counts = frequency.groupby(group+["section"],sort=False).size().rename("selected_folds")
    csv(counts.reset_index(),TABLES / "inspection_frequency.csv")
    return summary
