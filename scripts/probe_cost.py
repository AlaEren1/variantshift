"""Measure real-settings cost BEFORE the full run: one LoRA fold for one epoch on the full data at the configured
backbone/token length, plus a zero-shot timing on a sample of mask positions. Writes only to its own output
directory (never reuse it for the full run; its DONE.json is a 1-epoch run). Prints an extrapolation, clearly
labelled as an estimate built from the measured numbers."""
import copy
import json
import time
from pathlib import Path

import numpy as np

from _common import base_parser, get_cfg, get_splits, load_data
from variantshift.baselines import zero_shot_llr
from variantshift.engine import run_fold
from variantshift.utils import get_device, pick_precision, read_jsonl, vram_stats

if __name__ == "__main__":
    p = base_parser(__doc__)
    p.add_argument("--zero_shot_positions", type=int, default=300)
    p.add_argument("--zero_shot_model", default="esm2_650M")
    args = p.parse_args()
    cfg = get_cfg(args)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    variants, seqs = load_data(cfg)
    splits = get_splits(cfg, variants, seqs, args.output_dir)
    device, precision = get_device(), pick_precision(get_device())
    import torch
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    res = dict(gpu=gpu, precision=precision, backbone=cfg["model"]["backbone"], max_tokens=cfg["data"]["max_tokens"])

    # ---- neural fold, 1 epoch
    c1 = copy.deepcopy(cfg); c1["train"]["epochs"] = 1
    t0 = time.time()
    run_fold(c1, variants, seqs, splits, seed=0, fold=0, out_dir=out / "probe_neural")
    log = [r for r in read_jsonl(out / "probe_neural" / "log.jsonl") if r.get("event") == "epoch"][0]
    done = json.loads((out / "probe_neural" / "DONE.json").read_text())
    overhead = done["wall_seconds"] - log["epoch_seconds"]  # val+test prediction, model load, checkpointing
    res["neural"] = dict(epoch_seconds=log["epoch_seconds"], fold_overhead_seconds=overhead,
                         variants_per_s=log["variants_per_s"], peak_vram_gb=log["peak_vram_gb"])
    n_seeds, n_folds, epochs = len(cfg["seeds"]), cfg["n_folds"], cfg["train"]["epochs"]
    n_lora_folds = 2 * n_seeds * n_folds + 3 * 1 * n_folds  # lora_bce + lora_rank (all seeds) + 3 ablations (seed 0)
    n_frozen_folds = n_seeds * n_folds
    fold_s = epochs * log["epoch_seconds"] + overhead
    res["estimate_neural_hours_upper"] = (n_lora_folds + n_frozen_folds) * fold_s / 3600  # frozen folds counted at LoRA cost

    # ---- zero-shot timing on a sample of mask positions
    rng = np.random.default_rng(0)
    pos = variants.drop_duplicates(["protein", "pos"])
    n_pos_total = len(pos)
    pick = pos.iloc[rng.choice(len(pos), size=min(args.zero_shot_positions, len(pos)), replace=False)]
    sub = variants.merge(pick[["protein", "pos"]], on=["protein", "pos"]).reset_index(drop=True)
    bb = cfg["baselines"]["zero_shot_models"][args.zero_shot_model]
    ctx = min(cfg["data"]["max_tokens"], cfg["baselines"]["zero_shot_context"])
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    zero_shot_llr(bb, sub, seqs, device, precision, cfg["baselines"]["zero_shot_batch"], ctx)
    zs_s = time.time() - t0
    per_pos = zs_s / len(pick)
    res["zero_shot"] = dict(model=args.zero_shot_model, context=ctx, positions_timed=int(len(pick)), seconds=zs_s,
                            seconds_per_position=per_pos, **vram_stats(), n_positions_total=int(n_pos_total),
                            estimate_hours_this_model=per_pos * n_pos_total / 3600)
    res["note"] = ("ESTIMATES extrapolate from one measured fold/epoch and a position sample; zero-shot time for other "
                   "model sizes is NOT measured here; model load time is included in the sample (so slightly pessimistic).")
    (out / "probe.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
