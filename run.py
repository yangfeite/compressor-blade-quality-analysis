"""Rebuild all numerical results and figures offline from the two verified original files."""
import argparse
from importlib.metadata import version
import os
from pathlib import Path
import platform
import sys

# Reduce differences across parallel BLAS/OpenMP implementations in numerical modeling.
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from threadpoolctl import threadpool_limits
from data import ROOT, R_PRIMARY, SEED, read_data, save_json
from descriptive import descriptive
from models import COVARIANCES, DIMS, MIN_COMPONENT, N_INIT, REG, SEEDS, run_models
from calibration import ROTATIONS, calibrate
from inspection import BUDGETS, MAIN_BUDGET, OOB_DRAWS, QUANTILES, inspection_experiment
from robustness import SCALINGS, RULES, projection_experiment
from method_review import review
from spatial import spatial_experiment, WIDTHS
from section_design import design_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numbers-only", action="store_true", help="skip chart rendering")
    parser.add_argument("--figures-only", action="store_true", help="render existing result tables")
    args = parser.parse_args()
    if args.figures_only and args.numbers_only:
        parser.error("Choose at most one of the two options")
    if not args.figures_only:
        with threadpool_limits(limits=1):
            long, wide = read_data()
            print(f"Verified {len(long)} measurements; modeling {len(wide)} blades.", flush=True)
            descriptive(long, wide)
            run_models(wide)
            print("Evaluating held-out reconstructions, densities and hidden sections.", flush=True)
            projection_experiment(wide)
            print("Evaluating equal-budget selections on held-out and out-of-bag blades.", flush=True)
            inspection_experiment(wide)
            print("Calibrating two-group separation and shape under the conditional null.", flush=True)
            calibrate(wide)
            print("Comparing continuous modes, spatial and cross-feature inputs.", flush=True)
            review.experiment()
            print("Withholding contiguous blocks and comparing five-section designs.", flush=True)
            spatial_experiment(wide)
            design_experiment(wide)
        packages = ["numpy","pandas","scipy","scikit-learn","openpyxl","matplotlib","requests","joblib","threadpoolctl"]
        save_json({"python":platform.python_version(),"platform":platform.platform(),
                   "versions":{p:version(p) for p in packages},"seed":SEED,"grid_seeds":SEEDS,
                   "primary_r":R_PRIMARY,"sensitivity_r":DIMS,"components":[1,2,3,4,5],
                   "covariance":COVARIANCES,"reg_covar":REG,"n_init":N_INIT,"max_iter":500,
                   "tol":1e-4,"min_component_hard_and_effective_n":MIN_COMPONENT,
                   "cv":"5 repeats x 5 folds; shuffled blade IDs",
                   "subsamples":"50 pairs x 2 independent draws of 80 blades",
                   "bootstrap_blades":2000,"column_permutations":199,
                   "spatial":{"block_widths":WIDTHS,"predictors":6,"root_omissions":list(range(2,9)),
                              "inner_folds":4,"inner_seed_first":SEED+200,
                              "ridge_penalties":review.ALPHAS.tolist(),"pcr_ranks":review.RANKS,
                              "section_design":"5 of 13, train-only selection, test 56 omitted fields",
                              "design_covariance":"Ledoit-Wolf after training standardization"},
                   "extension":{"scaling":SCALINGS,"rank_rules":RULES,
                       "projection_covariance":"diag","projection_seed_first":SEED+100,
                       "projection_seed_step":1,"masked_section_count":13,
                       "masked_rank_rules":["fixed4","fixed9","ev90"],
                       "calibration_draws":ROTATIONS,"calibration_seed":SEED+4,
                       "two_means_n_init":30,"quantiles":QUANTILES,"budgets":BUDGETS,
                       "main_budget":MAIN_BUDGET,"oob_draws":OOB_DRAWS,"oob_seed":SEED+5}},
                  ROOT / "results/run_config.json")
    if not args.numbers_only:
        from figures import make_figures
        make_figures()
        from spatial_figures import make_spatial_figures
        make_spatial_figures()
        from method_review.plot import draw
        draw()
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
