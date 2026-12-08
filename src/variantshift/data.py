"""Download, parse and window the ProteinGym clinical (ClinVar-derived) substitutions."""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

CLINICAL_URL = (
    "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/"
    "clinical_ProteinGym_substitutions.zip"
)
ZIP_NAME = "clinical_ProteinGym_substitutions.zip"
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
LABEL_MAP = {"Pathogenic": 1, "Benign": 0}
ESM_MAX_TOKENS = 1022  # ESM-2 context is 1024 including <cls> and <eos>


def download_clinical(raw_dir: str | Path, url: str = CLINICAL_URL, force: bool = False) -> Path:
    """Download the zip once (3 MB, no login). Returns the zip path."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / ZIP_NAME
    if dest.exists() and dest.stat().st_size > 1_000_000 and not force:
        return dest
    tmp = dest.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    if tmp.stat().st_size < 1_000_000:
        raise RuntimeError(f"Download looks truncated: {tmp.stat().st_size} bytes from {url}")
    tmp.replace(dest)
    return dest


def parse_mutant(m: str) -> tuple[str, int, str]:
    """'R29L' -> ('R', 29, 'L'); position is 1-indexed. Rejects multi-mutants."""
    if len(m) < 3 or not (m[0].isalpha() and m[-1].isalpha() and m[1:-1].isdigit()):
        raise ValueError(f"Unsupported mutant string: {m!r}")
    return m[0], int(m[1:-1]), m[-1]


def load_variants(zip_path: str | Path, max_proteins: int | None = None, subsample_seed: int = 0
                  ) -> tuple[pd.DataFrame, dict[str, str]]:
    """Return (variants, sequences).

    variants columns: vid (== row index), protein, wt, pos (1-indexed), mt, label (1=Pathogenic).
    Raises if any WT residue disagrees with the protein sequence, if a label is unknown,
    or if a protein is annotated with two different sequences.
    `max_proteins` (smoke tests only) keeps a seeded random subset of whole proteins; never use it
    for reported results.
    """
    frames, seqs = [], {}
    with zipfile.ZipFile(zip_path) as z:
        for name in sorted(z.namelist()):
            if not name.endswith(".csv") or ".." in name or name.startswith("/"):
                continue
            df = pd.read_csv(io.BytesIO(z.read(name)))
            frames.append(df[["protein", "protein_sequence", "mutant", "DMS_bin_score"]])
    raw = pd.concat(frames, ignore_index=True)
    unknown = set(raw["DMS_bin_score"]) - set(LABEL_MAP)
    if unknown:
        raise ValueError(f"Unknown labels: {unknown}")
    for prot, grp in raw.groupby("protein"):
        s = grp["protein_sequence"].unique()
        if len(s) != 1:
            raise ValueError(f"{prot}: multiple sequences")
        seqs[prot] = s[0]
    parsed = raw["mutant"].map(parse_mutant)
    out = pd.DataFrame(
        {
            "protein": raw["protein"],
            "wt": [p[0] for p in parsed],
            "pos": [p[1] for p in parsed],
            "mt": [p[2] for p in parsed],
            "label": raw["DMS_bin_score"].map(LABEL_MAP).astype(int),
        }
    )
    validate_variants(out, seqs)
    if max_proteins is not None and max_proteins < len(seqs):
        keep = set(np.random.default_rng(subsample_seed).choice(sorted(seqs), size=max_proteins, replace=False))
        out = out[out["protein"].isin(keep)].reset_index(drop=True)
        seqs = {p: s for p, s in seqs.items() if p in keep}
    out.insert(0, "vid", np.arange(len(out)))
    return out, seqs


def validate_variants(df: pd.DataFrame, seqs: dict[str, str]) -> None:
    """Schema + WT-residue consistency checks (also exercised by the test-suite)."""
    for c in ("protein", "wt", "pos", "mt", "label"):
        if c not in df.columns:
            raise ValueError(f"missing column {c}")
    if not set(df["label"].unique()) <= {0, 1}:
        raise ValueError("labels must be 0/1")
    bad_aa = set(df["wt"]) | set(df["mt"])
    if not bad_aa <= set(AMINO_ACIDS):
        raise ValueError(f"non-standard amino acids: {bad_aa - set(AMINO_ACIDS)}")
    for prot, pos, wt in zip(df["protein"], df["pos"], df["wt"]):
        seq = seqs[prot]
        if not (1 <= pos <= len(seq)) or seq[pos - 1] != wt:
            raise ValueError(f"{prot}: WT {wt}{pos} does not match sequence")


def make_windows(seq_len: int, positions: np.ndarray, max_len: int = ESM_MAX_TOKENS) -> list[dict]:
    """Tile a protein into <= max_len windows and assign each 1-indexed position to the
    window in which it is most central.

    Short proteins -> one window covering everything. Long proteins -> windows of max_len
    residues with stride max_len//2 (50% overlap) so every residue has context on both sides
    unless it sits at a terminus. Returns [{'start','end','idx': indices into `positions`}]
    with 0-indexed half-open [start, end).
    """
    positions = np.asarray(positions)
    if seq_len <= max_len:
        return [{"start": 0, "end": seq_len, "idx": np.arange(len(positions))}]
    stride = max_len // 2
    starts = list(range(0, seq_len - max_len + 1, stride))
    if starts[-1] + max_len < seq_len:
        starts.append(seq_len - max_len)
    centers = np.array([s + max_len / 2 for s in starts])
    p0 = positions - 1  # 0-indexed
    win_of = np.abs(p0[:, None] - centers[None, :]).argmin(axis=1)
    out = []
    for w, s in enumerate(starts):
        idx = np.where(win_of == w)[0]
        if len(idx):
            out.append({"start": s, "end": s + max_len, "idx": idx})
    return out
