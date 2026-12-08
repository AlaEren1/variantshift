"""Seeding, config loading, precision selection, structured logging, telemetry."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch (if installed) for reproducible folds and init."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass


def deep_update(base: dict, new: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(*paths: str | Path, overrides: dict | None = None) -> dict:
    """Merge YAML files left to right (later wins), then apply dict overrides."""
    cfg: dict[str, Any] = {}
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            cfg = deep_update(cfg, yaml.safe_load(f) or {})
    if overrides:
        cfg = deep_update(cfg, overrides)
    return cfg


def parse_overrides(items: list[str] | None) -> dict:
    """`a.b=3` style CLI overrides -> nested dict (values parsed as YAML scalars)."""
    out: dict = {}
    for it in items or []:
        key, _, val = it.partition("=")
        cur = out
        parts = key.split(".")
        for part in parts[:-1]:
            cur = cur.setdefault(part, {})
        cur[parts[-1]] = yaml.safe_load(val)
    return out


def pick_precision(device: str) -> str:
    """'bf16' only on GPUs with native bf16 tensor cores (compute capability >= 8: A100, L4, H100);
    'fp16' (+GradScaler) on older GPUs such as the T4 (7.5) or V100 (7.0); 'fp32' on CPU.

    Do NOT rely on torch.cuda.is_bf16_supported() alone: recent PyTorch returns True on a T4 because it
    counts *emulated* bf16, which is several times slower than fp16 there (found on a real T4 probe)."""
    import torch

    if device != "cuda" or not torch.cuda.is_available():
        return "fp32"
    major, _ = torch.cuda.get_device_capability()
    return "bf16" if major >= 8 and torch.cuda.is_bf16_supported() else "fp16"


def get_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class JsonlLogger:
    """Append-only structured log; one JSON object per line, flushed immediately
    so a Colab disconnect never loses completed epochs."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, **kw: Any) -> None:
        kw.setdefault("time", time.strftime("%Y-%m-%dT%H:%M:%S"))
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(kw, default=float) + "\n")
            f.flush()
            os.fsync(f.fileno())


def vram_stats() -> dict:
    import torch

    if not torch.cuda.is_available():
        return {"peak_vram_gb": 0.0}
    return {"peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3)}


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def config_fingerprint(obj: Any) -> str:
    """Short stable hash of the settings that define a run's *results*. Stored next to every cached
    artifact; a mismatch means someone changed the config after part of the run was cached, which would
    silently mix configurations, so callers refuse instead."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


class ConfigMismatch(RuntimeError):
    pass


def check_fingerprint(found: str | None, expected: str, where: str) -> None:
    if found is not None and found != expected:
        raise ConfigMismatch(
            f"{where}: cached with config {found}, current config is {expected}. Use a fresh output "
            f"directory (or delete this one) instead of mixing configurations.")
