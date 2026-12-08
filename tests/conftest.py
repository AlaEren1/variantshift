from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from variantshift.data import AMINO_ACIDS, download_clinical, load_variants  # noqa: E402

TINY = "facebook/esm2_t6_8M_UR50D"


@pytest.fixture(scope="session")
def real_data():
    """The real 62,727-variant benchmark (3 MB download, cached under data/raw)."""
    z = download_clinical(ROOT / "data" / "raw")
    return load_variants(z)


def make_synth(n_prot: int = 30, seed: int = 0, long_every: int = 7):
    """Synthetic benchmark with a strong gene-level prior and a weaker variant-level signal.
    Every `long_every`-th protein is long (>60 residues) so that small max_tokens forces windowing."""
    rng = np.random.default_rng(seed)
    seqs, rows = {}, []
    for i in range(n_prot):
        L = int(rng.integers(90, 130)) if i % long_every == 0 else int(rng.integers(30, 55))
        seq = "".join(rng.choice(list(AMINO_ACIDS), size=L))
        prot = f"P{i:03d}"
        seqs[prot] = seq
        prior = rng.beta(2, 2)
        n_var = int(rng.integers(8, 16))
        for pos in rng.choice(np.arange(1, L + 1), size=min(n_var, L), replace=False):
            wt = seq[pos - 1]
            mt = rng.choice([a for a in AMINO_ACIDS if a != wt])
            rows.append(dict(protein=prot, wt=wt, pos=int(pos), mt=mt, label=int(rng.random() < prior)))
    df = pd.DataFrame(rows)
    # guarantee both classes in every protein
    for prot, g in df.groupby("protein"):
        if g["label"].nunique() < 2:
            df.loc[g.index[0], "label"] = 1 - g["label"].iloc[0]
    df.insert(0, "vid", np.arange(len(df)))
    return df, seqs
