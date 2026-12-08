"""Homology clustering and grouped folds: the leakage barrier of this project.

A "gene-level" split on RefSeq IDs is not enough: paralogs and isoforms share sequence, so a model
can transfer pathogenic-residue knowledge across the split. We therefore cluster *sequences* and
split by cluster. The default k-mer containment graph is CPU-only and deterministic but only
links close homologs; MMseqs2 (30% identity) is the stronger option on Colab.
"""
from __future__ import annotations

import collections
import subprocess
import tempfile
from pathlib import Path

import numpy as np


class _UnionFind:
    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def kmer_clusters(seqs: dict[str, str], k: int = 5, min_containment: float = 0.5) -> dict[str, int]:
    """Connected components of the graph linking proteins whose k-mer containment
    (|shared k-mers| / min(|kmers_a|, |kmers_b|)) is >= min_containment.
    Returns protein -> cluster id (ids are contiguous from 0, ordered by first protein)."""
    ids = sorted(seqs)
    kmers = {i: {seqs[i][j : j + k] for j in range(len(seqs[i]) - k + 1)} for i in ids}
    inv: dict[str, list[str]] = collections.defaultdict(list)
    for i in ids:
        for km in kmers[i]:
            inv[km].append(i)
    uf = _UnionFind(ids)
    for i in ids:
        cnt = collections.Counter(j for km in kmers[i] for j in inv[km] if j != i)
        for j, c in cnt.items():
            denom = min(len(kmers[i]), len(kmers[j]))
            if denom and c / denom >= min_containment:
                uf.union(i, j)
    roots = {}
    out = {}
    for i in ids:
        r = uf.find(i)
        roots.setdefault(r, len(roots))
        out[i] = roots[r]
    return out


def parse_mmseqs_clusters(tsv_text: str) -> dict[str, int]:
    """Parse `mmseqs easy-cluster` *_cluster.tsv (representative<TAB>member) to protein -> id."""
    reps: dict[str, int] = {}
    out: dict[str, int] = {}
    for line in tsv_text.strip().splitlines():
        rep, member = line.split("\t")[:2]
        reps.setdefault(rep, len(reps))
        out[member] = reps[rep]
    return out


def mmseqs_clusters(seqs: dict[str, str], min_seq_id: float = 0.3, coverage: float = 0.5) -> dict[str, int]:
    """Cluster with MMseqs2 (must be on PATH). NOTE: not executed in the local (Mode B) environment;
    exercised only on Colab. The TSV parser is unit-tested."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        fa = td / "in.fasta"
        fa.write_text("".join(f">{k}\n{v}\n" for k, v in seqs.items()))
        subprocess.run(
            ["mmseqs", "easy-cluster", str(fa), str(td / "out"), str(td / "tmp"),
             "--min-seq-id", str(min_seq_id), "-c", str(coverage), "--cov-mode", "1"],
            check=True, capture_output=True,
        )
        return parse_mmseqs_clusters((td / "out_cluster.tsv").read_text())


def make_group_folds(
    cluster_of: dict[str, int], n_variants: dict[str, int], n_folds: int, seed: int
) -> dict[int, int]:
    """Assign whole clusters to folds, balancing variant counts (largest-first greedy, random
    tie-break by seed). Returns cluster id -> fold."""
    rng = np.random.default_rng(seed)
    size = collections.Counter()
    for prot, c in cluster_of.items():
        size[c] += n_variants.get(prot, 0)
    clusters = list(size)
    rng.shuffle(clusters)
    clusters.sort(key=lambda c: -size[c])  # stable: ties keep the shuffled order
    load = [0] * n_folds
    fold_of: dict[int, int] = {}
    for c in clusters:
        f = int(np.argmin(load))  # lightest fold (first on ties)
        fold_of[c] = f
        load[f] += size[c]
    return fold_of


def assert_no_cluster_overlap(cluster_of: dict[str, int], train_proteins, test_proteins) -> None:
    """Raise if any protein or any homology cluster appears on both sides of a split."""
    tr, te = set(train_proteins), set(test_proteins)
    if tr & te:
        raise AssertionError(f"{len(tr & te)} proteins on both sides")
    shared = {cluster_of[p] for p in tr} & {cluster_of[p] for p in te}
    if shared:
        raise AssertionError(f"{len(shared)} homology clusters on both sides of the split")
