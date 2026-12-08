"""ESM-2 (+LoRA) variant model: one backbone pass per protein window scores every variant in it."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import AMINO_ACIDS, make_windows

# Regex over HF EsmForMaskedLM module names: adapt attention q/k/v/out and both FFN projections of
# every encoder layer, never the LM head (we want to keep the pre-trained masked-LM likelihoods intact
# as a feature, and the head's dense layer is not part of the encoder).
LORA_TARGET_REGEX = (
    r".*esm\.encoder\.layer\.\d+\.(attention\.self\.(query|key|value)"
    r"|attention\.output\.dense|intermediate\.dense|output\.dense)"
)


class Vocab:
    """Token ids for ESM-2 amino-acid tokens, independent of tokenizer call overhead."""

    def __init__(self, tokenizer):
        self.aa = {a: tokenizer.convert_tokens_to_ids(a) for a in AMINO_ACIDS}
        self.cls = tokenizer.cls_token_id
        self.eos = tokenizer.eos_token_id
        self.pad = tokenizer.pad_token_id
        self.mask = tokenizer.mask_token_id
        self.size = len(tokenizer)
        if any(v is None or v == tokenizer.unk_token_id for v in self.aa.values()):
            raise ValueError("tokenizer is missing amino-acid tokens")


def build_windows(variants, seqs: dict[str, str], proteins: list[str], vocab: Vocab, max_len: int) -> list[dict]:
    """Tokenise each protein into windows and attach the variants that live in each window.

    Each window dict: input_ids (np.int64, with <cls>/<eos>), v_rows (row indices into `variants`),
    v_tok (token position of the mutated residue), v_wt, v_mt (token ids), y (labels).
    """
    sub = variants[variants["protein"].isin(set(proteins))]
    out = []
    for prot, g in sub.groupby("protein", sort=True):
        seq = seqs[prot]
        rows = g.index.to_numpy()
        pos = g["pos"].to_numpy()
        for w in make_windows(len(seq), pos, max_len):
            ids = [vocab.cls] + [vocab.aa[a] for a in seq[w["start"] : w["end"]]] + [vocab.eos]
            sel = w["idx"]
            out.append(
                dict(
                    protein=prot,
                    input_ids=np.asarray(ids, dtype=np.int64),
                    v_rows=rows[sel],
                    v_tok=(pos[sel] - 1 - w["start"] + 1).astype(np.int64),
                    v_wt=np.array([vocab.aa[a] for a in g["wt"].to_numpy()[sel]], dtype=np.int64),
                    v_mt=np.array([vocab.aa[a] for a in g["mt"].to_numpy()[sel]], dtype=np.int64),
                    y=g["label"].to_numpy()[sel].astype(np.float32),
                )
            )
    return out


def collate(items: list[dict], pad_id: int) -> dict[str, torch.Tensor]:
    T = max(len(it["input_ids"]) for it in items)
    ids = torch.full((len(items), T), pad_id, dtype=torch.long)
    att = torch.zeros((len(items), T), dtype=torch.long)
    for i, it in enumerate(items):
        n = len(it["input_ids"])
        ids[i, :n] = torch.from_numpy(it["input_ids"])
        att[i, :n] = 1
    cat = lambda k, dt: torch.from_numpy(np.concatenate([it[k] for it in items])).to(dt)
    v_win = torch.cat([torch.full((len(it["v_tok"]),), i, dtype=torch.long) for i, it in enumerate(items)])
    # protein index within the batch: used to form within-protein pairs
    v_prot = v_win.clone()
    return dict(
        input_ids=ids, attention_mask=att, v_win=v_win, v_prot=v_prot,
        v_tok=cat("v_tok", torch.long), v_wt=cat("v_wt", torch.long), v_mt=cat("v_mt", torch.long),
        y=cat("y", torch.float32), v_rows=cat("v_rows", torch.long),
    )


class VariantHead(nn.Module):
    """logit = MLP([LN(h_pos), E(wt), E(mt), llr]) + (-s * llr), with the MLP output layer
    zero-initialised so training starts exactly at the zero-shot LLR ranking."""

    def __init__(self, hidden: int, vocab_size: int, aa_dim: int = 32, mlp_dim: int = 256,
                 dropout: float = 0.1, use_llr: bool = True, use_hidden: bool = True):
        super().__init__()
        self.use_llr, self.use_hidden = use_llr, use_hidden
        self.ln = nn.LayerNorm(hidden)
        self.aa = nn.Embedding(vocab_size, aa_dim)
        in_dim = (hidden if use_hidden else 0) + 2 * aa_dim + (1 if use_llr else 0)
        self.mlp = nn.Sequential(nn.Linear(in_dim, mlp_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(mlp_dim, 1))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.llr_scale = nn.Parameter(torch.tensor(1.0 if use_llr else 0.0), requires_grad=use_llr)

    def forward(self, h, llr, wt, mt):
        parts = [self.aa(wt), self.aa(mt)]
        if self.use_hidden:
            parts.insert(0, self.ln(h))
        if self.use_llr:
            parts.append(llr.unsqueeze(-1))
        z = self.mlp(torch.cat(parts, dim=-1)).squeeze(-1)
        return z - self.llr_scale * llr if self.use_llr else z


class ESMVariantModel(nn.Module):
    def __init__(self, backbone_name: str, lora: dict | None, head_cfg: dict, freeze_backbone: bool = False):
        super().__init__()
        from transformers import AutoTokenizer, EsmForMaskedLM

        self.tokenizer = AutoTokenizer.from_pretrained(backbone_name)
        self.vocab = Vocab(self.tokenizer)
        base = EsmForMaskedLM.from_pretrained(backbone_name)
        base.config.output_hidden_states = True
        self.hidden = base.config.hidden_size
        self.freeze_backbone = freeze_backbone or lora is None
        if freeze_backbone or lora is None:
            for p in base.parameters():
                p.requires_grad = False
            self.backbone = base
        else:
            from peft import LoraConfig, get_peft_model

            cfg = LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora.get("dropout", 0.05),
                             target_modules=LORA_TARGET_REGEX, bias="none")
            self.backbone = get_peft_model(base, cfg)
        self.head = VariantHead(self.hidden, self.vocab.size, **head_cfg)

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        ids, att = batch["input_ids"], batch["attention_mask"]
        ctx = torch.no_grad() if self.freeze_backbone else torch.enable_grad()
        with ctx:
            out = self.backbone(input_ids=ids, attention_mask=att, output_hidden_states=True)
        w, t = batch["v_win"], batch["v_tok"]
        logp = F.log_softmax(out.logits[w, t].float(), dim=-1)
        llr = logp.gather(1, batch["v_mt"][:, None]).squeeze(1) - logp.gather(1, batch["v_wt"][:, None]).squeeze(1)
        h = out.hidden_states[-1][w, t].float()
        score = self.head(h, llr, batch["v_wt"], batch["v_mt"])
        return {"score": score, "llr": llr}

    def trainable_state(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.state_dict().items()
                if k in {n for n, p in self.named_parameters() if p.requires_grad}}

    def load_trainable(self, state: dict[str, torch.Tensor]) -> None:
        """Load a `trainable_state()` dict; fails loudly if keys do not match exactly, because
        `strict=False` alone would silently leave weights untrained after a resume."""
        want = {n for n, p in self.named_parameters() if p.requires_grad}
        if set(state) != want:
            raise KeyError(f"checkpoint/model trainable-key mismatch: "
                           f"missing={sorted(want - set(state))[:3]} unexpected={sorted(set(state) - want)[:3]}")
        self.load_state_dict(state, strict=False)

    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
