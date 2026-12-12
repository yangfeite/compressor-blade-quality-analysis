"""Profile statistics, paired resampling and dimensionless tolerance-use summaries."""
import numpy as np
import pandas as pd

from data import BLADES, CODES, FEATURES, KEYS, SECTIONS, SEED, TABLES, csv


def descriptive(long, wide):
    blocks = long.groupby(["feature", "section"], sort=False)
    profiles = blocks.value.agg(n="count", mean="mean", sd="std", median="median", minimum="min", maximum="max")
    for q in [.05, .25, .75, .95]:
        profiles[f"q{int(q*100):02d}"] = blocks.value.quantile(q)
    profiles["q95_utilization"] = blocks.utilization.quantile(.95)
    profiles["max_utilization"] = blocks.utilization.max()
    profiles["min_margin"] = blocks.margin.min()
    profiles["outside"] = blocks.outside.sum()
    profiles["on_limit"] = blocks.on_limit.sum()
    profiles["unit"] = blocks.unit.first()
    profiles = profiles.reindex(pd.MultiIndex.from_product([CODES, SECTIONS], names=["feature","section"]))

    corr = wide.corr()
    csv(corr.rename_axis("field").reset_index(), TABLES / "correlation.csv")
    adjacent = []
    cross = []
    for i, f in enumerate(FEATURES):
        a = corr.iloc[13*i:13*(i+1), 13*i:13*(i+1)].values
        adjacent.append({"feature": f.code, "adjacent_min": np.diag(a,1).min(),
                         "adjacent_median": np.median(np.diag(a,1)), "adjacent_max": np.diag(a,1).max(),
                         "root_tip": a[0,-1]})
        for j in range(i):
            block = corr.iloc[13*i:13*(i+1), 13*j:13*(j+1)].values
            row, col = np.unravel_index(np.abs(block).argmax(), block.shape)
            cross.append({"feature_a": f.code, "feature_b": CODES[j], "section_a": row+1,
                          "section_b": col+1, "pearson": block[row,col],
                          "median_abs_across_169_pairs": np.median(np.abs(block))})
    csv(pd.DataFrame(adjacent), TABLES / "adjacent_correlation.csv")
    csv(pd.DataFrame(cross).sort_values("pearson", key=abs, ascending=False), TABLES / "cross_feature_correlation.csv")

    # Resample complete blade rows together for all 91 fields.
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(wide), size=(2000, len(wide)))
    # Flag local sign changes descriptively; resampling preserves the pairing of the sections.
    pairs = []
    for i, f in enumerate(FEATURES):
        for h in range(1,13):
            a, b = wide.iloc[:,13*i+h-1], wide.iloc[:,13*i+h]
            left, right = a.to_numpy()[draws], b.to_numpy()[draws]
            left -= left.mean(axis=1,keepdims=True)
            right -= right.mean(axis=1,keepdims=True)
            corrs = (left*right).sum(axis=1) / np.sqrt((left**2).sum(axis=1)*(right**2).sum(axis=1))
            lo, hi = np.quantile(corrs, [.025, .975])
            pairs.append({"feature":f.code, "from":h,"to":h+1,"pearson":a.corr(b),
                          "spearman":a.corr(b,method="spearman"),"bootstrap_low":lo,"bootstrap_high":hi})
    csv(pd.DataFrame(pairs),TABLES / "adjacent_pairs.csv")
    use = long.pivot(index="blade_id", columns="field", values="utilization").loc[BLADES, KEYS].values
    root_tip = wide.values[:,12::13] - wide.values[:,::13]
    paired_ci = np.quantile(root_tip[draws].mean(axis=1), [.025,.975], axis=0)
    csv(pd.DataFrame({"feature": CODES, "unit": [f.unit for f in FEATURES],
                      "mean_H13_minus_H1": root_tip.mean(axis=0),
                      "bootstrap_low": paired_ci[0], "bootstrap_high": paired_ci[1]}), TABLES / "root_tip_paired.csv")
    ranked = np.array([np.quantile(use[d], .95, axis=0) for d in draws])
    cutoff = np.sort(ranked, axis=1)[:,-3]
    # Include exact ties at rank 3. Frequencies may sum to more than 3 across fields.
    profiles["bootstrap_top3_frequency"] = (ranked >= cutoff[:,None]).mean(axis=0)
    profiles["q95_use_boot_low"], profiles["q95_use_boot_high"] = np.quantile(ranked,[.025,.975],axis=0)
    csv(profiles.reset_index(), TABLES / "section_profiles.csv")
    csv(profiles.reset_index().sort_values("q95_utilization", ascending=False), TABLES / "tolerance_priority.csv")
    csv(long[long.outside | long.on_limit], TABLES / "limit_records.csv")
    by_blade = long.groupby("blade_id").agg(max_utilization=("utilization","max"),
                  outside_measurements=("outside","sum"), on_limit_measurements=("on_limit","sum"))
    worst = long.loc[long.utilization == long.groupby("blade_id").utilization.transform("max")]
    by_blade["fields_at_max"] = worst.groupby("blade_id").field.agg(", ".join)
    csv(by_blade.loc[BLADES].reset_index(), TABLES / "blade_tolerance.csv")
    return profiles.reset_index()
