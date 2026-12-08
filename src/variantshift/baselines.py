"""Baselines: zero-shot ESM-2 LLR, WT-only embedding model (gene-shortcut test), tuned GBM."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import AMINO_ACIDS, ESM_MAX_TOKENS
from .models import Vocab
from .utils import check_fingerprint

# ---------------------------------------------------------------- zero-shot (masked marginal)


@torch.no_grad()
def zero_shot_llr(backbone: str, variants: pd.DataFrame, seqs: dict[str, str], device: str, precision: str,
                  batch_size: int = 16, max_len: int = ESM_MAX_TOKENS, log_every: int = 0,
                  partial_path: str | Path | None = None, fingerprint: str = "", save_every: int = 100,
                  _debug_stop_after_batches: int | None = None) -> pd.DataFrame:
    """Masked-marginal LLR = log p(mt | masked ctx) - log p(wt | masked ctx), one forward pass per
    unique (protein, position). Positions in long proteins use a window of max_len residues centred
    on the position. Returns DataFrame(vid, llr); score convention: pathogenic = more negative llr."""
    from transformers import AutoTokenizer, EsmForMaskedLM

    tok = AutoTokenizer.from_pretrained(backbone)
    vocab = Vocab(tok)
    model = EsmForMaskedLM.from_pretrained(backbone).to(device).eval()
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)

    tasks = []  # (protein, pos, start, end)
    for prot, g in variants.groupby("protein", sort=True):
        L = len(seqs[prot])
        for pos in sorted(g["pos"].unique()):
            if L <= max_len:
                s, e = 0, L
            else:
                s = int(min(max(pos - 1 - max_len // 2, 0), L - max_len)); e = s + max_len
            tasks.append((prot, int(pos), s, e))
    tasks.sort(key=lambda t: t[3] - t[2])
    by_pos = {k: g for k, g in variants.groupby(["protein", "pos"])}
    out_vid, out_llr = [], []
    start = 0
    partial = Path(partial_path) if partial_path else None
    if partial is not None and partial.exists():  # resume after a disconnect (task order is deterministic)
        with np.load(partial, allow_pickle=False) as z:  # close the handle: Windows cannot delete/replace an open file
            check_fingerprint(str(z["fp"]), fingerprint, str(partial))
            start = int(z["n_done"]); out_vid, out_llr = [z["vid"].copy()], [z["llr"].copy()]
    n_batches = 0
    for b in range(start, len(tasks), batch_size):
        chunk = tasks[b : b + batch_size]
        T = max(e - s for _, _, s, e in chunk) + 2
        ids = torch.full((len(chunk), T), vocab.pad, dtype=torch.long)
        att = torch.zeros((len(chunk), T), dtype=torch.long)
        tpos = []
        for i, (prot, pos, s, e) in enumerate(chunk):
            seq_ids = [vocab.cls] + [vocab.aa[a] for a in seqs[prot][s:e]] + [vocab.eos]
            ids[i, : len(seq_ids)] = torch.tensor(seq_ids)
            att[i, : len(seq_ids)] = 1
            t = pos - 1 - s + 1
            ids[i, t] = vocab.mask
            tpos.append(t)
        with torch.autocast(device_type="cuda", dtype=amp, enabled=amp is not None and device == "cuda"):
            logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits
        lp = F.log_softmax(logits[torch.arange(len(chunk)), torch.tensor(tpos)].float(), dim=-1).cpu()
        for i, (prot, pos, _, _) in enumerate(chunk):
            g = by_pos[(prot, pos)]
            wt = torch.tensor([vocab.aa[a] for a in g["wt"]])
            mt = torch.tensor([vocab.aa[a] for a in g["mt"]])
            out_vid.append(g["vid"].to_numpy())
            out_llr.append((lp[i, mt] - lp[i, wt]).numpy())
        n_batches += 1
        if log_every and n_batches % log_every == 0:
            print(f"zero-shot {b}/{len(tasks)}", flush=True)
        if partial is not None and (n_batches % save_every == 0 or _debug_stop_after_batches == n_batches):
            tmp = partial.with_name(partial.name + ".tmp.npz")
            np.savez(tmp, n_done=b + len(chunk), vid=np.concatenate(out_vid), llr=np.concatenate(out_llr), fp=fingerprint)
            os.replace(tmp, partial)
        if _debug_stop_after_batches == n_batches:
            raise RuntimeError("simulated crash")
    if partial is not None and partial.exists():
        partial.unlink()
    return pd.DataFrame({"vid": np.concatenate(out_vid), "llr": np.concatenate(out_llr)}).sort_values("vid").reset_index(drop=True)


# ---------------------------------------------------------------- WT-only protein embeddings


@torch.no_grad()
def wt_embeddings(backbone: str, seqs: dict[str, str], device: str, precision: str,
                  max_len: int = ESM_MAX_TOKENS) -> dict[str, np.ndarray]:
    """Mean-pooled last hidden state of the *unmutated* protein (windows averaged for long proteins)."""
    from transformers import AutoTokenizer, EsmModel

    tok = AutoTokenizer.from_pretrained(backbone)
    vocab = Vocab(tok)
    model = EsmModel.from_pretrained(backbone).to(device).eval()
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    out = {}
    for prot, seq in seqs.items():
        starts = [0] if len(seq) <= max_len else list(range(0, len(seq) - max_len + 1, max_len // 2)) + [len(seq) - max_len]
        embs = []
        for s in sorted(set(starts)):
            e = min(len(seq), s + max_len)
            ids = torch.tensor([[vocab.cls] + [vocab.aa[a] for a in seq[s:e]] + [vocab.eos]]).to(device)
            with torch.autocast(device_type="cuda", dtype=amp, enabled=amp is not None and device == "cuda"):
                h = model(input_ids=ids).last_hidden_state[0, 1:-1].float()
            embs.append(h.mean(0).cpu().numpy())
        out[prot] = np.mean(embs, axis=0)
    return out


# ---------------------------------------------------------------- tabular features

# Kyte-Doolittle hydropathy; Zamyatnin residue volumes (A^3); side-chain charge at pH 7.
_KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9,
           F=2.8, P=-1.6, S=-0.8, T=-0.7, W=-0.9, Y=-1.3, V=4.2)
_VOL = dict(A=88.6, R=173.4, N=114.1, D=111.1, C=108.5, Q=143.8, E=138.4, G=60.1, H=153.2, I=166.7, L=166.7,
            K=168.6, M=162.9, F=189.9, P=112.7, S=89.0, T=116.1, W=227.8, Y=193.6, V=140.0)
_CHG = {a: 0.0 for a in AMINO_ACIDS} | {"K": 1.0, "R": 1.0, "D": -1.0, "E": -1.0}


def blosum62() -> dict[tuple[str, str], float]:
    from Bio.Align import substitution_matrices

    m = substitution_matrices.load("BLOSUM62")
    return {(a, b): float(m[a, b]) for a in AMINO_ACIDS for b in AMINO_ACIDS}


def build_features(variants: pd.DataFrame, seqs: dict[str, str], llr_cols: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Row-aligned (to `variants`) feature frame. Deliberately has NO protein-level feature (no length,
    no embedding), so it cannot exploit the gene prior; the gene-level shortcut is tested separately by B1."""
    bl = blosum62()
    L = variants["protein"].map({p: len(s) for p, s in seqs.items()})
    f = pd.DataFrame(index=variants.index)
    f["blosum62"] = [bl[(w, m)] for w, m in zip(variants["wt"], variants["mt"])]
    f["rel_pos"] = variants["pos"] / L
    f["d_hydro"] = [_KD[m] - _KD[w] for w, m in zip(variants["wt"], variants["mt"])]
    f["d_volume"] = [_VOL[m] - _VOL[w] for w, m in zip(variants["wt"], variants["mt"])]
    f["d_charge"] = [_CHG[m] - _CHG[w] for w, m in zip(variants["wt"], variants["mt"])]
    f["wt_idx"] = [AMINO_ACIDS.index(a) for a in variants["wt"]]
    f["mt_idx"] = [AMINO_ACIDS.index(a) for a in variants["mt"]]
    for name, df in (llr_cols or {}).items():
        f[name] = variants["vid"].map(df.set_index("vid")["llr"]).values
    return f


def _inner_group_folds(proteins: np.ndarray, cluster_of: dict, k: int, seed: int):
    cl = np.array([cluster_of[p] for p in proteins])
    uniq = np.unique(cl)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    fold_of = {c: i % k for i, c in enumerate(uniq)}
    f = np.array([fold_of[c] for c in cl])
    return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)]


SMALL_GBM_GRID = [dict(learning_rate=0.1, max_leaf_nodes=ml, l2_regularization=1.0, max_iter=it)
                  for ml in (8, 24) for it in (150, 300)]


def fit_predict_gbm(X_tr: pd.DataFrame, y_tr: np.ndarray, prot_tr: np.ndarray, X_te: pd.DataFrame,
                    cluster_of: dict, seed: int, grid: list[dict] | None = None) -> np.ndarray:
    """HistGradientBoosting with a small hyper-parameter grid chosen by inner *grouped-by-cluster* CV
    on the training rows only (never sees the test fold)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score

    grid = grid or [dict(learning_rate=lr, max_leaf_nodes=ml, l2_regularization=l2, max_iter=it)
                    for lr in (0.05, 0.1) for ml in (8, 24) for l2 in (0.0, 1.0) for it in (150, 400)]
    cat = [c in ("wt_idx", "mt_idx") for c in X_tr.columns]
    folds = _inner_group_folds(prot_tr, cluster_of, 3, seed)
    best, best_auc = None, -1
    for params in grid:
        aucs = []
        for tr, va in folds:
            m = HistGradientBoostingClassifier(**params, categorical_features=cat, random_state=seed)
            m.fit(X_tr.iloc[tr], y_tr[tr])
            aucs.append(roc_auc_score(y_tr[va], m.predict_proba(X_tr.iloc[va])[:, 1]))
        if np.mean(aucs) > best_auc:
            best, best_auc = params, float(np.mean(aucs))
    m = HistGradientBoostingClassifier(**best, categorical_features=cat, random_state=seed).fit(X_tr, y_tr)
    return m.predict_proba(X_te)[:, 1]


def fit_predict_wt_only(emb: dict[str, np.ndarray], tr_prot: np.ndarray, y_tr: np.ndarray, te_prot: np.ndarray,
                        cluster_of: dict, seed: int, n_pca: int = 32, Cs=(0.001, 0.01, 0.1, 1.0)) -> np.ndarray:
    """B1: predict the variant label from the *unmutated* protein embedding only. Any AUROC above
    0.5 on held-out clusters is a protein-level (gene-prior) shortcut, not variant-level knowledge."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    Xtr = np.stack([emb[p] for p in tr_prot]); Xte = np.stack([emb[p] for p in te_prot])
    folds = _inner_group_folds(tr_prot, cluster_of, 3, seed)
    best_C, best_auc = Cs[0], -1
    for C in Cs:
        aucs = []
        for tr, va in folds:
            m = make_pipeline(StandardScaler(), PCA(n_pca, random_state=seed), LogisticRegression(C=C, max_iter=2000))
            m.fit(Xtr[tr], y_tr[tr])
            aucs.append(roc_auc_score(y_tr[va], m.predict_proba(Xtr[va])[:, 1]))
        if np.mean(aucs) > best_auc:
            best_C, best_auc = C, float(np.mean(aucs))
    m = make_pipeline(StandardScaler(), PCA(n_pca, random_state=seed), LogisticRegression(C=best_C, max_iter=2000))
    return m.fit(Xtr, y_tr).predict_proba(Xte)[:, 1]
