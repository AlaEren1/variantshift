"""Training / prediction engine for one (seed, fold): resumable, mixed-precision, logged."""
from __future__ import annotations

import functools
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .losses import combined_loss
from .metrics import auroc, within_gene_summary
from .models import ESMVariantModel, build_windows, collate
from .splits import get_split
from .utils import JsonlLogger, check_fingerprint, config_fingerprint, get_device, pick_precision, set_seed, vram_stats


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _rng_state() -> dict:
    return {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _set_rng_state(s: dict) -> None:
    random.setstate(s["py"])
    np.random.set_state(s["np"])
    torch.set_rng_state(s["torch"])
    if s.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def make_loader(windows: list[dict], batch_windows: int, pad_id: int, shuffle: bool, seed: int,
                num_workers: int, pin: bool) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        windows, batch_size=batch_windows, shuffle=shuffle, generator=g if shuffle else None,
        collate_fn=functools.partial(collate, pad_id=pad_id), num_workers=num_workers,
        pin_memory=pin, drop_last=False, persistent_workers=False,
    )


@torch.no_grad()
def predict(model: ESMVariantModel, windows: list[dict], cfg_train: dict, device: str, precision: str) -> pd.DataFrame:
    """Return DataFrame(vid-row index -> score, llr). Row index is `v_rows` into the variants frame."""
    model.eval()
    loader = make_loader(windows, cfg_train["eval_batch_windows"], model.vocab.pad, False, 0, 0, False)
    rows, scores, llrs = [], [], []
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_dtype is not None and device == "cuda"):
            out = model(batch)
        rows.append(batch["v_rows"].cpu().numpy())
        scores.append(out["score"].float().cpu().numpy())
        llrs.append(out["llr"].float().cpu().numpy())
    return pd.DataFrame({"row": np.concatenate(rows), "score": np.concatenate(scores), "llr": np.concatenate(llrs)})


def _val_metric(variants: pd.DataFrame, pred: pd.DataFrame, cluster_of: dict) -> dict:
    d = variants.loc[pred["row"].values, ["protein", "label"]].copy()
    d["score"] = pred["score"].values
    d["cluster"] = d["protein"].map(cluster_of)
    pooled = auroc(d["label"].values, d["score"].values)
    within = within_gene_summary(d, "score", min_per_class=2)["within_auroc"]
    # selection criterion: mean of pooled and within-gene AUROC (documented in DECISION_LOG)
    return dict(val_pooled_auroc=pooled, val_within_auroc=within, val_select=float(np.nanmean([pooled, within])))


# settings that do not change results (speed/IO/test hooks) are excluded from the fingerprint
_NEUTRAL_TRAIN_KEYS = {"num_workers", "eval_batch_windows", "_debug_stop_after_epoch"}


def run_fingerprint(cfg: dict, seed: int, fold: int) -> str:
    t = {k: v for k, v in cfg["train"].items() if k not in _NEUTRAL_TRAIN_KEYS}
    return config_fingerprint({"model": cfg["model"], "train": t, "max_tokens": cfg["data"]["max_tokens"],
                               "n_folds": cfg.get("n_folds"), "cluster": cfg.get("cluster"), "seed": seed, "fold": fold})


def run_fold(cfg: dict, variants: pd.DataFrame, seqs: dict[str, str], splits: dict, seed: int, fold: int,
             out_dir: str | Path, resume: bool = True) -> dict:
    """Train on train clusters, select epoch on val clusters, predict the held-out test clusters.
    Writes preds.csv + DONE.json in out_dir; skips entirely if DONE.json exists."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = out_dir / "DONE.json"
    fp = run_fingerprint(cfg, seed, fold)
    if done.exists():
        summary = json.loads(done.read_text())
        check_fingerprint(summary.get("config_fingerprint"), fp, f"{out_dir}/DONE.json")
        return summary
    t_cfg = cfg["train"]
    device = get_device()
    precision = pick_precision(device)
    set_seed(seed * 1000 + fold)
    log = JsonlLogger(out_dir / "log.jsonl")

    model = ESMVariantModel(cfg["model"]["backbone"], cfg["model"].get("lora"), cfg["model"]["head"],
                            freeze_backbone=cfg["model"].get("freeze_backbone", False)).to(device)
    split = get_split(splits, seed, fold, t_cfg.get("val_frac", 0.1))
    max_len = cfg["data"]["max_tokens"]
    w_train = build_windows(variants, seqs, split["train"], model.vocab, max_len)
    w_val = build_windows(variants, seqs, split["val"], model.vocab, max_len)
    w_test = build_windows(variants, seqs, split["test"], model.vocab, max_len)
    cluster_of = splits["clusters"]

    params = [p for p in model.parameters() if p.requires_grad]
    lora_p = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    head_p = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
    groups = [g for g in ({"params": lora_p, "lr": t_cfg["lr_lora"]}, {"params": head_p, "lr": t_cfg["lr_head"]}) if g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=t_cfg.get("weight_decay", 0.01))
    accum = t_cfg.get("grad_accum", 1)
    steps_per_epoch = math.ceil(len(w_train) / t_cfg["batch_windows"] / accum)
    total_steps = max(1, steps_per_epoch * t_cfg["epochs"])
    warm = max(1, int(t_cfg.get("warmup_frac", 0.05) * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm)))
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(precision == "fp16"))
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)

    start_epoch, best, best_epoch = 0, -1.0, -1
    last_p, best_p = out_dir / "last.pt", out_dir / "best.pt"
    if resume and last_p.exists():
        ck = torch.load(last_p, map_location="cpu", weights_only=False)
        check_fingerprint(ck.get("config_fingerprint"), fp, f"{last_p}")
        model.load_trainable(ck["model"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start_epoch, best, best_epoch = ck["epoch"] + 1, ck["best"], ck["best_epoch"]
        _set_rng_state(ck["rng"])
        log.log(event="resumed", from_epoch=start_epoch)

    log.log(event="start", seed=seed, fold=fold, device=device, precision=precision,
            n_train_windows=len(w_train), n_trainable=model.n_trainable(),
            n_train_variants=int(sum(len(w["y"]) for w in w_train)), n_test_variants=int(sum(len(w["y"]) for w in w_test)))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    pin = device == "cuda"
    for epoch in range(start_epoch, t_cfg["epochs"]):
        model.train()
        t0 = time.time()
        loader = make_loader(w_train, t_cfg["batch_windows"], model.vocab.pad, True, seed * 10_000 + fold * 100 + epoch,
                             t_cfg.get("num_workers", 0), pin)
        losses, n_seen = [], 0
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(loader):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_dtype is not None and device == "cuda"):
                out = model(batch)
            loss = combined_loss(t_cfg["loss"], out["score"].float(), batch["y"], batch["v_prot"], t_cfg.get("rank_weight", 1.0))
            scaler.scale(loss / accum).backward()
            if (i + 1) % accum == 0 or (i + 1) == len(loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, t_cfg.get("grad_clip", 1.0))
                scaler.step(opt); scaler.update(); sched.step()
                opt.zero_grad(set_to_none=True)
            losses.append(float(loss.detach())); n_seen += len(batch["y"])
        pred_val = predict(model, w_val, t_cfg, device, precision) if w_val else None
        vm = _val_metric(variants, pred_val, cluster_of) if pred_val is not None else dict(val_select=-float(epoch))
        row = dict(event="epoch", epoch=epoch, train_loss=float(np.mean(losses)), variants_per_s=n_seen / (time.time() - t0),
                   epoch_seconds=time.time() - t0, lr=sched.get_last_lr()[0], **vm, **vram_stats())
        if vm["val_select"] > best:
            best, best_epoch = vm["val_select"], epoch
            _atomic_save({"model": model.trainable_state(), "epoch": epoch, "config_fingerprint": fp}, best_p)
            if pred_val is not None:  # val predictions of THIS model at its best epoch: used to calibrate ACMG
                vp = pred_val.copy()                       # thresholds on the model's own score scale
                vp["protein"] = variants.loc[vp["row"].values, "protein"].values
                vp["label"] = variants.loc[vp["row"].values, "label"].values
                vp["vid"] = variants.loc[vp["row"].values, "vid"].values
                vp.drop(columns="row").to_csv(out_dir / "val_preds.csv", index=False)
        _atomic_save({"model": model.trainable_state(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                      "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "best_epoch": best_epoch,
                      "rng": _rng_state(), "config_fingerprint": fp}, last_p)
        log.log(**row, best_epoch=best_epoch)
        if t_cfg.get("_debug_stop_after_epoch") == epoch:  # test hook: simulate a Colab disconnect
            raise RuntimeError(f"simulated crash after epoch {epoch}")

    if best_p.exists():
        model.load_trainable(torch.load(best_p, map_location="cpu", weights_only=False)["model"])
    pred = predict(model, w_test, t_cfg, device, precision)
    pred["protein"] = variants.loc[pred["row"].values, "protein"].values
    pred["label"] = variants.loc[pred["row"].values, "label"].values
    pred["vid"] = variants.loc[pred["row"].values, "vid"].values
    pred["seed"], pred["fold"] = seed, fold
    pred.drop(columns="row").to_csv(out_dir / "preds.csv", index=False)
    summary = dict(seed=seed, fold=fold, best_epoch=best_epoch, wall_seconds=time.time() - t_start,
                   n_test_variants=int(len(pred)), test_pooled_auroc=auroc(pred["label"].values, pred["score"].values),
                   precision=precision, device=device, config_fingerprint=fp, **vram_stats())
    if device == "cuda":
        summary["gpu"] = torch.cuda.get_device_name(0)
    done.write_text(json.dumps(summary, default=float))
    log.log(event="done", **summary)
    return summary
