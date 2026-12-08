"""Download ProteinGym clinical substitutions, validate them, and build the leakage-proof splits."""
import collections

from _common import base_parser, get_cfg, get_splits, load_data

if __name__ == "__main__":
    args = base_parser(__doc__).parse_args()
    cfg = get_cfg(args)
    variants, seqs = load_data(cfg)
    print(f"{len(variants):,} variants | {variants['protein'].nunique():,} proteins | "
          f"{variants['label'].mean():.3f} pathogenic fraction")
    sp = get_splits(cfg, variants, seqs, args.output_dir, all_seeds=cfg["seeds"])
    cl = sp["clusters"]
    n_var = variants.groupby("protein").size().to_dict()
    size, members = collections.Counter(), collections.Counter()
    for p, c in cl.items():
        size[c] += n_var.get(p, 0); members[c] += 1
    merged = sum(m for m in members.values() if m > 1)
    print(f"cluster method: {sp['cluster_method']} | {len(members):,} clusters for {len(cl):,} proteins | "
          f"{merged:,} proteins sit in multi-protein clusters | largest cluster = {max(size.values()) / len(variants):.1%} of variants")
    if sp["cluster_method"] == "kmer":
        print("NOTE: k-mer containment only removes near-duplicate proteins; it is not homology clustering.")
    if max(size.values()) / len(variants) > 1.0 / cfg["n_folds"]:
        print("WARNING: one cluster exceeds a fold's share of variants; folds cannot be balanced.")
