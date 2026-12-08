"""Shared CLI plumbing: sys.path bootstrap, config merge, data+splits loading."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from variantshift.data import download_clinical, load_variants  # noqa: E402
from variantshift.splits import build_splits, load_splits, save_splits  # noqa: E402
from variantshift.utils import load_config, parse_overrides  # noqa: E402


def base_parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--config", nargs="+", default=["configs/base.yaml"], help="YAMLs merged left to right")
    p.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.epochs=2")
    p.add_argument("--output_dir", default="runs", help="persistent dir (a Google Drive path on Colab)")
    return p


def get_cfg(args) -> dict:
    paths = [ROOT / c if not Path(c).is_absolute() else Path(c) for c in args.config]
    cfg = load_config(*paths, overrides=parse_overrides(args.set))
    if cfg.get("seeds_override"):
        cfg["seeds"] = cfg["seeds_override"]
    return cfg


def load_data(cfg: dict):
    raw = ROOT / cfg["paths"]["raw_dir"]
    zip_path = download_clinical(raw)
    return load_variants(zip_path, max_proteins=cfg["data"].get("max_proteins"))


def splits_path(cfg: dict, out_dir: str) -> Path:
    # smoke and full runs must never share a splits file
    tag = "smoke" if cfg["data"].get("max_proteins") else "full"
    return Path(out_dir) / f"splits_{tag}_{cfg['cluster']['method']}.json"


def get_splits(cfg: dict, variants, seqs, out_dir: str, all_seeds: list[int] | None = None) -> dict:
    path = splits_path(cfg, out_dir)
    seeds = all_seeds or cfg["seeds"]
    if path.exists():
        sp = load_splits(path)
        if all(str(s) in sp["folds"] for s in seeds):
            return sp
    sp = build_splits(variants, seqs, cfg["n_folds"], seeds, cfg["cluster"]["method"], cfg["cluster"]["k"],
                      cfg["cluster"]["min_containment"], cfg["cluster"]["mmseqs_min_seq_id"])
    save_splits(sp, path)
    return sp
