"""Read ScienceDB V2 by its identifiers and check the measured data against Table 1."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
TABLES = ROOT / "results/tables"
FIGURES = ROOT / "results/figures"
SECTIONS = list(range(1, 14))
BLADES = [f"Sample{i}" for i in range(1, 101)]
SEED = 20261210
R_PRIMARY = 4


@dataclass(frozen=True)
class Feature:
    code: str
    chinese: str
    sheet: str
    header: str
    unit: str
    lower: float
    upper: float


# Numerical limits apply at every reported section. Source: Gao et al., Table 1.
FEATURES = (
    Feature("RLE", "前缘半径偏差", "Leading-edge radius deviation", "ΔRLE/(mm)", "mm", -.13, .13),
    Feature("RTE", "后缘半径偏差", "Trailing-edge radius deviation", "ΔRTE/(mm)", "mm", -.13, .13),
    Feature("TMAX", "最大厚度偏差", "Maximum thickness deviation", "ΔRMax/(mm)", "mm", -.2, .2),
    Feature("CHORD", "弦长偏差", "Chord length deviation", "Δc/(mm)", "mm", -.3, .3),
    Feature("PP", "压力面型面极差", "Pressure profile deviation", "ePP/(mm)", "mm", 0, .2),
    Feature("SP", "吸力面型面极差", "Suction profile deviation", "eSP/(mm)", "mm", 0, .2),
    Feature("ANGLE", "安装角偏差", "Stagger angle deviation", "Δθ/(o)", "°", -.5, .5),
)
CODES = [f.code for f in FEATURES]
KEYS = [f"{code}_H{s}" for code in CODES for s in SECTIONS]


def csv(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.12g", lineterminator="\n")


def save_json(record, path):
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", "utf-8")


def read_data():
    for directory in [PROCESSED, TABLES, FIGURES]:
        directory.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "data/provenance/manifest.json").read_text("utf-8"))
    for entry in manifest["files"]:
        path = ROOT / "data/raw" / entry["name"]
        if sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Changed original file: {path.name}")
    source = next((ROOT / "data/raw").glob("*.xlsx"))
    book = openpyxl.load_workbook(source, read_only=True, data_only=False)
    records = []
    try:
        if set(book.sheetnames) != {f.sheet for f in FEATURES}:
            raise ValueError(f"Unexpected sheets: {book.sheetnames}")
        for f in FEATURES:
            rows = list(book[f.sheet].values)
            if rows[0][0] != f.header or set(rows[1][1:14]) != {f"H{i}" for i in SECTIONS}:
                raise ValueError(f"Unexpected units or section identifiers: {f.sheet}")
            ids = [row[0] for row in rows[2:102]]
            if len(ids) != len(BLADES) or set(ids) != set(BLADES):
                raise ValueError(f"Missing or duplicate sample identifiers in {f.sheet}")
            for i, row in enumerate(rows):
                for j, value in enumerate(row):
                    if (i >= 102 or j >= 14) and value is not None:
                        raise ValueError(f"Unexpected value outside the measurement block: {f.sheet}, {i+1}, {j+1}")
            for i, row in enumerate(rows[2:102], 3):
                for j, section in enumerate(rows[1][1:14], 1):
                    v = row[j]
                    if type(v) not in (float, int) or not np.isfinite(v):
                        raise ValueError(f"Non-numeric measurement: {f.sheet}, row {i}, column {j+1}")
                    # A range's physical zero is ideal, so its engineering margin is to the upper limit.
                    use = v / f.upper if f.lower == 0 else abs(v) / f.upper
                    margin = f.upper - v if f.lower == 0 else min(v - f.lower, f.upper - v)
                    records.append((row[0], int(section[1:]), f.code, v, f.unit, f.lower,
                                    f.upper, use, margin, v < f.lower or v > f.upper,
                                    v in (f.lower, f.upper), i, j + 1))
    finally:
        book.close()
    long = pd.DataFrame(records, columns=["blade_id", "section", "feature", "value", "unit", "lower",
                                          "upper", "utilization", "margin", "outside", "on_limit",
                                          "excel_row", "excel_col"])
    long["field"] = long.feature + "_H" + long.section.astype(str)
    wide = long.pivot(index="blade_id", columns="field", values="value").loc[BLADES, KEYS]
    if wide.shape != (100, 91) or wide.isna().any().any() or (wide.std() == 0).any():
        raise ValueError("Incomplete matrix or constant field")
    csv(long, PROCESSED / "measurements.csv")
    csv(wide.reset_index(), PROCESSED / "blades.csv")
    csv(pd.DataFrame([asdict(f) for f in FEATURES]), PROCESSED / "dictionary.csv")
    audit = {"blades": len(wide), "sections": len(SECTIONS), "features": len(FEATURES),
             "measurements": len(long), "missing": int(long.value.isna().sum()),
             "duplicate_keys": int(long.duplicated(["blade_id", "feature", "section"]).sum()),
             "duplicate_blade_vectors": int(wide.duplicated().sum()),
             "constant_fields": int((wide.nunique() == 1).sum()),
             "rank_centered_matrix": int(np.linalg.matrix_rank(wide.values - wide.values.mean(axis=0))),
             "all_values_match_four_decimal_grid": bool((long.value == long.value.round(4)).all()),
             "outside": int(long.outside.sum()), "on_limit": int(long.on_limit.sum()),
             "outside_blades": int(long.loc[long.outside, "blade_id"].nunique()),
             "on_limit_blades": int(long.loc[long.on_limit, "blade_id"].nunique())}
    save_json(audit, ROOT / "results/data_audit.json")
    return long, wide
