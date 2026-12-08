"""Run the main comparison experiments and the ablations (each is a resumable `scripts/train.py` call)."""
import subprocess
import sys
from pathlib import Path

from _common import ROOT, base_parser, get_cfg

MAIN = ["lora_bce", "lora_rank", "frozen_head"]
ABLATIONS = ["abl_genebce", "abl_bcerank", "abl_nollr"]

if __name__ == "__main__":
    p = base_parser(__doc__)
    p.add_argument("--only", nargs="*", default=None, help="subset of experiment names")
    p.add_argument("--skip_ablations", action="store_true")
    args = p.parse_args()
    cfg = get_cfg(args)
    names = args.only or cfg.get("experiments") or (MAIN if args.skip_ablations else MAIN + ABLATIONS)
    for name in names:
        cmd = [sys.executable, str(ROOT / "scripts" / "train.py"), "--config", *args.config,
               str(ROOT / "configs" / "exp" / f"{name}.yaml"), "--output_dir", args.output_dir]
        if args.set:
            cmd += ["--set", *args.set]
        print("==>", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
