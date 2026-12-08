"""Train one experiment config over all (seed, fold) pairs. Resumable: finished folds are skipped,
interrupted folds continue from last.pt."""
import json
from pathlib import Path

from _common import base_parser, get_cfg, get_splits, load_data
from variantshift.engine import run_fold

if __name__ == "__main__":
    p = base_parser(__doc__)
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--folds", nargs="*", type=int, default=None)
    p.add_argument("--no_resume", action="store_true")
    args = p.parse_args()
    cfg = get_cfg(args)
    name = cfg.get("exp", "run")
    variants, seqs = load_data(cfg)
    splits = get_splits(cfg, variants, seqs, args.output_dir)
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    folds = args.folds if args.folds is not None else list(range(cfg["n_folds"]))
    for s in seeds:
        for k in folds:
            d = Path(args.output_dir) / name / f"seed{s}" / f"fold{k}"
            print(f"== {name} seed={s} fold={k} -> {d}", flush=True)
            summ = run_fold(cfg, variants, seqs, splits, s, k, d, resume=not args.no_resume)
            print(json.dumps(summ, default=float), flush=True)
    (Path(args.output_dir) / name).mkdir(parents=True, exist_ok=True)
    (Path(args.output_dir) / name / "config.json").write_text(json.dumps(cfg, indent=1, default=str))
