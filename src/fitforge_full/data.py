from __future__ import annotations

import argparse
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd
from tqdm import tqdm

from .utils import ensure_dirs, load_config


class TqdmDownload(tqdm):
    def update_to(self, blocks=1, block_size=1, total_size=None):
        if total_size is not None:
            self.total = total_size
        self.update(blocks * block_size - self.n)


def download_file(url: str, out_path: Path, force: bool = False) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not force:
        print(f"[data] Found existing file: {out_path}")
        return
    print(f"[data] Downloading {url}")
    with TqdmDownload(unit="B", unit_scale=True, miniters=1, desc=out_path.name) as t:
        urlretrieve(url, filename=out_path, reporthook=t.update_to)
    print(f"[data] Saved {out_path}")


def download(config_path: str, clinical: bool = False, force: bool = False) -> None:
    cfg = load_config(config_path)
    ensure_dirs(cfg)
    pg = cfg["protein_gym"]
    download_file(pg["dms_url"], Path(cfg["paths"]["dms_parquet"]), force=force)
    if clinical:
        download_file(pg["clinical_url"], Path(cfg["paths"]["clinical_parquet"]), force=force)


def inspect(config_path: str, n: int = 5) -> None:
    cfg = load_config(config_path)
    path = Path(cfg["paths"]["dms_parquet"])
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run download first.")
    df = pd.read_parquet(path)
    print("[inspect] columns:")
    print(list(df.columns))
    print("[inspect] shape:", df.shape)
    print(df.head(n).to_string(index=False))


def summarize_assays(config_path: str) -> None:
    cfg = load_config(config_path)
    path = Path(cfg["paths"]["dms_parquet"])
    df = pd.read_parquet(path)
    assay_col = next((c for c in cfg["features"]["assay_column_candidates"] if c in df.columns), None)
    target_col = next((c for c in cfg["features"]["target_column_candidates"] if c in df.columns), None)
    if assay_col is None:
        raise ValueError(f"Could not infer assay column from {list(df.columns)}")
    if target_col is None:
        raise ValueError(f"Could not infer target column from {list(df.columns)}")
    summary = (
        df.groupby(assay_col)
        .agg(n_rows=(target_col, "size"), score_mean=(target_col, "mean"), score_std=(target_col, "std"))
        .sort_values("n_rows", ascending=False)
        .reset_index()
    )
    out = Path(cfg["paths"]["assay_table"])
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out, index=False)
    print(f"[data] Wrote assay summary to {out}")
    print(summary.head(20).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("download")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--clinical", action="store_true")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("inspect")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--n", type=int, default=5)
    p = sub.add_parser("summarize-assays")
    p.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    if args.cmd == "download":
        download(args.config, clinical=args.clinical, force=args.force)
    elif args.cmd == "inspect":
        inspect(args.config, n=args.n)
    elif args.cmd == "summarize-assays":
        summarize_assays(args.config)


if __name__ == "__main__":
    main()
