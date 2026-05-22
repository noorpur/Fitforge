from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .utils import ensure_dirs, load_config

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_SET = set(AA)
AA_MASS = {
    "A": 89.09, "C": 121.16, "D": 133.10, "E": 147.13, "F": 165.19,
    "G": 75.07, "H": 155.16, "I": 131.17, "K": 146.19, "L": 131.17,
    "M": 149.21, "N": 132.12, "P": 115.13, "Q": 146.15, "R": 174.20,
    "S": 105.09, "T": 119.12, "V": 117.15, "W": 204.23, "Y": 181.19,
}
AA_HYDRO = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}
AA_CHARGE = {aa: 0 for aa in AA}
for aa in "DE":
    AA_CHARGE[aa] = -1
for aa in "KRH":
    AA_CHARGE[aa] = 1
AROMATIC = set("FWY")
POLAR = set("STNQCY")

MUT_RE = re.compile(r"([A-Z])([0-9]+)([A-Z])")


def infer_column(df: pd.DataFrame, candidates: Iterable[str], required: bool = True) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    lowered = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in lowered:
            return lowered[c.lower()]
    if required:
        raise ValueError(f"Could not infer required column. Candidates={list(candidates)}; available={list(df.columns)}")
    return None


def parse_mutations(mutant: str) -> list[tuple[str, int, str]]:
    if pd.isna(mutant):
        return []
    return [(m.group(1), int(m.group(2)), m.group(3)) for m in MUT_RE.finditer(str(mutant))]


def mutation_features(mutant: str) -> dict[str, float]:
    muts = parse_mutations(mutant)
    if not muts:
        return {
            "n_mutations": 0, "mean_abs_d_mass": 0, "sum_d_charge": 0, "mean_abs_d_hydro": 0,
            "frac_to_gly": 0, "frac_to_pro": 0, "frac_to_aromatic": 0, "mean_position": 0,
            "max_position": 0, "has_stop_or_unknown": 1,
        }
    d_mass, d_charge, d_hydro, pos = [], [], [], []
    to_gly = to_pro = to_arom = 0
    bad = 0
    for wt, p, mt in muts:
        pos.append(p)
        if wt not in AA_SET or mt not in AA_SET:
            bad += 1
            continue
        d_mass.append(AA_MASS[mt] - AA_MASS[wt])
        d_charge.append(AA_CHARGE[mt] - AA_CHARGE[wt])
        d_hydro.append(AA_HYDRO[mt] - AA_HYDRO[wt])
        to_gly += int(mt == "G")
        to_pro += int(mt == "P")
        to_arom += int(mt in AROMATIC)
    n = max(len(muts), 1)
    return {
        "n_mutations": len(muts),
        "mean_abs_d_mass": float(np.mean(np.abs(d_mass))) if d_mass else 0.0,
        "sum_d_charge": float(np.sum(d_charge)) if d_charge else 0.0,
        "mean_abs_d_hydro": float(np.mean(np.abs(d_hydro))) if d_hydro else 0.0,
        "frac_to_gly": to_gly / n,
        "frac_to_pro": to_pro / n,
        "frac_to_aromatic": to_arom / n,
        "mean_position": float(np.mean(pos)) if pos else 0.0,
        "max_position": float(np.max(pos)) if pos else 0.0,
        "has_stop_or_unknown": int(bad > 0),
    }


def sequence_features(seq: str) -> dict[str, float]:
    if pd.isna(seq):
        seq = ""
    seq = str(seq).upper()
    valid = [aa for aa in seq if aa in AA_SET]
    n = max(len(valid), 1)
    out = {
        "seq_len": len(seq),
        "valid_aa_fraction": len(valid) / max(len(seq), 1),
        "frac_aromatic": sum(aa in AROMATIC for aa in valid) / n,
        "frac_polar": sum(aa in POLAR for aa in valid) / n,
        "frac_charged": sum(AA_CHARGE.get(aa, 0) != 0 for aa in valid) / n,
        "mean_hydrophobicity": float(np.mean([AA_HYDRO[aa] for aa in valid])) if valid else 0.0,
    }
    for aa in AA:
        out[f"aa_frac_{aa}"] = valid.count(aa) / n
    return out


def choose_assays(df: pd.DataFrame, assay_col: str, cfg: dict) -> list[str]:
    pg = cfg["protein_gym"]
    assay_id = str(pg.get("assay_id", "auto"))
    counts = df[assay_col].value_counts()
    eligible = counts[counts >= int(pg.get("min_rows_per_assay", 0))]
    if assay_id != "auto":
        assays = [a.strip() for a in assay_id.split(",")]
        missing = [a for a in assays if a not in counts.index]
        if missing:
            raise ValueError(f"Requested assay_id(s) not present: {missing}. Try data summarize-assays.")
        return assays
    if eligible.empty:
        eligible = counts
    return list(eligible.head(int(pg.get("max_assays", 3))).index)


def build_features(config_path: str, input_path: str | None = None, output_path: str | None = None) -> None:
    cfg = load_config(config_path)
    ensure_dirs(cfg)
    raw_path = Path(input_path or cfg["paths"]["dms_parquet"])
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing {raw_path}. Run: python -m fitforge_full.data download")
    print(f"[features] Reading {raw_path}")
    df = pd.read_parquet(raw_path) if raw_path.suffix == ".parquet" else pd.read_csv(raw_path)

    fcfg = cfg["features"]
    assay_col = infer_column(df, fcfg["assay_column_candidates"], required=False)
    target_col = infer_column(df, fcfg["target_column_candidates"], required=True)
    seq_col = infer_column(df, fcfg["sequence_column_candidates"], required=False)
    mut_col = infer_column(df, fcfg["mutation_column_candidates"], required=False)
    wt_col = infer_column(df, fcfg["wildtype_column_candidates"], required=False)

    if assay_col is None:
        df["assay_id"] = "single_assay"
        assay_col = "assay_id"
    assays = choose_assays(df, assay_col, cfg)
    print(f"[features] Selected assays: {assays}")
    df = df[df[assay_col].isin(assays)].copy()

    max_rows = int(cfg["protein_gym"].get("max_rows_per_assay", 0))
    if max_rows > 0:
        df = (
            df.groupby(assay_col, group_keys=False)
            .apply(lambda x: x.sample(min(len(x), max_rows), random_state=cfg["project"]["seed"]))
            .reset_index(drop=True)
        )
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna(subset=[target_col]).copy()

    feature_rows = []
    for _, row in df.iterrows():
        feats = {
            "assay_id": str(row.get(assay_col, row.get("DMS_id", row.get("dms_id", row.get("assay_id", "unknown_assay"))))),
            "fitness": float(row[target_col]),
            "mutant": str(row[mut_col]) if mut_col else "",
            "sequence": str(row[seq_col]) if seq_col else "",
            "wildtype_sequence": str(row[wt_col]) if wt_col else "",
        }
        if mut_col:
            feats.update(mutation_features(row[mut_col]))
        if seq_col:
            feats.update(sequence_features(row[seq_col]))
        feature_rows.append(feats)
    feat_df = pd.DataFrame(feature_rows)
    # Stable row identifiers for reproducibility and debugging.
    feat_df.insert(0, "variant_id", [f"v{i:08d}" for i in range(len(feat_df))])
    out = Path(output_path or cfg["paths"]["feature_table"])
    out.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_parquet(out, index=False)
    feat_df.head(200).to_csv(out.with_suffix(".preview.csv"), index=False)
    print(f"[features] Wrote {len(feat_df):,} rows and {feat_df.shape[1]} columns to {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--input", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    build_features(args.config, input_path=args.input, output_path=args.output)


if __name__ == "__main__":
    main()
