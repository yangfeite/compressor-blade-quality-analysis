"""Independently reconcile the original Excel cells, PCA and held-out single-Gaussian scores."""
import json
from pathlib import Path
from posixpath import join
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from src.check_extension import check_extension
from src.check_spatial import audit_spatial
from method_review import check as review_check


ROOT = Path(__file__).resolve().parent
TABLE = ROOT / "results/tables"
MAIN_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def xml_values():
    """Read the Excel XML parts independently of the openpyxl analysis reader."""
    dictionary = pd.read_csv(ROOT / "data/processed/dictionary.csv").set_index("sheet")
    cells = {}
    with ZipFile(next((ROOT / "data/raw").glob("*.xlsx"))) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        targets = {r.get("Id"): r.get("Target") for r in rels}
        strings = ["".join(s.itertext()) for s in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        for sheet in wb.find(MAIN_NS+"sheets"):
            code = dictionary.at[sheet.get("name"),"code"]
            dest = targets[sheet.get(REL_ID)]
            part = dest.lstrip("/") if dest.startswith("/") else join("xl",dest)
            data = {}
            for cell in ET.fromstring(z.read(part)).iter(MAIN_NS+"c"):
                value = cell.findtext(MAIN_NS+"v")
                if value is not None:
                    data[cell.get("r")] = strings[int(value)] if cell.get("t") == "s" else float(value)
            for row in range(3,103):
                for col in "BCDEFGHIJKLMN":
                    key = (data[f"A{row}"],code+"_"+data[f"{col}2"])
                    if key in cells:
                        raise ValueError(f"Duplicate physical key: {key}")
                    cells[key] = data[f"{col}{row}"]
    return cells


def main():
    wide = pd.read_csv(ROOT / "data/processed/blades.csv").set_index("blade_id")
    long = pd.read_csv(ROOT / "data/processed/measurements.csv").set_index(["blade_id","field"])
    raw = xml_values()
    if len(raw) != wide.size or len(raw) != len(long):
        raise ValueError("Source/long/wide counts differ")
    for (blade,field), value in raw.items():
        if wide.at[blade,field] != value or long.at[(blade,field),"value"] != value:
            raise ValueError(f"Original cell mismatch: {blade}, {field}")
    x = wide.to_numpy()
    z = (x-x.mean(axis=0))/x.std(axis=0)
    eig = np.linalg.eigvalsh(np.cov(z,rowvar=False))[::-1]
    np.testing.assert_allclose(eig,pd.read_csv(TABLE / "pca_variance.csv").eigenvalue,rtol=1e-9)
    basis = pd.read_csv(TABLE / "pca_coefficients.csv").set_index("field").loc[wide.columns].values
    scores = pd.read_csv(TABLE / "pca_scores.csv").set_index("blade_id").loc[wide.index].values
    np.testing.assert_allclose(z@basis, scores, atol=2e-9)
    retained = 1-((z-scores[:,:4]@basis[:,:4].T)**2).mean(axis=0)
    stored = pd.read_csv(TABLE / "pca_field_retention.csv").set_index("field").loc[wide.columns]
    np.testing.assert_allclose(retained, stored.fraction_retained_primary, atol=2e-9)

    # Infer the training IDs as the complement of the recorded held-out IDs.
    # Refit with numpy, including scaling. Orthogonal sign changes leave the diagonal density unchanged.
    pred = pd.read_csv(TABLE / "cv_predictions.csv")
    fold_table = pd.read_csv(TABLE / "cv_folds.csv")
    if not fold_table.single_cov.eq("diag").all():
        raise ValueError("Independent score check is defined here for diagonal single Gaussians")
    by_repeat = pred.groupby(["repeat","blade_id"]).size()
    if len(by_repeat) != 500 or not by_repeat.eq(1).all():
        raise ValueError("Every blade must appear once per repeat")
    config = json.loads((ROOT / "results/run_config.json").read_text("utf-8"))
    r = config["primary_r"]
    errors = []
    for _, frame in pred.groupby(["repeat","fold"]):
        train = wide.loc[~wide.index.isin(frame.blade_id)].values
        test = wide.loc[frame.blade_id].values
        if len(train) != 80 or len(test) != 20:
            raise ValueError("Invalid split")
        mu, sd = train.mean(axis=0), train.std(axis=0)
        a = (train - mu)/sd
        _, s, v = np.linalg.svd(a, full_matrices=False)
        yz = ((test-mu)/sd) @ v[:r].T
        var = s[:r]**2/len(train) + config["reg_covar"]
        ll = -.5*(r*np.log(2*np.pi) + np.log(var).sum() + (yz**2/var).sum(axis=1))
        errors.extend(abs(ll-frame.single_ll))
    np.testing.assert_allclose(errors,0,atol=2e-8)
    np.testing.assert_allclose(pred.multi_ll-pred.single_ll,pred.multi_minus_single,atol=2e-9)
    report = {"original_excel_values_reconciled":len(raw), "pca_eigenvalues_checked":len(eig),
              "cv_heldout_scores_independently_recomputed":len(errors),
              "max_abs_cv_single_loglik_error":float(max(errors))}
    report.update(check_extension(ROOT,wide,pred,config))
    review_check.check()
    report.update(audit_spatial(ROOT,wide,pred))
    (ROOT / "results/verification.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
