"""Representation-based UHead, Factoscope and MLP scores for the DARC input bank."""

from __future__ import annotations


import torch
import torch.nn as nn
import torch.nn.functional as F

from models.heads.base import UncertaintyHeadBase


# --------------------------------------------------------------------------- #
# Shared claim CLS-transformer encoder used by several transformer baselines.
# --------------------------------------------------------------------------- #
class _ClaimCLSEncoder(nn.Module):
    """Project tokens, mark the claim span, prepend CLS, run a Transformer, read CLS.

    This is the canonical LUH-style claim encoder shared by uhead / luh_light /
    lookback_lens / factoscope so their capacities stay comparable.
    """

    def __init__(self, feature_dim, head_dim, n_layers, n_heads, dropout, max_seq_len, use_entity=True):
        super().__init__()
        self.max_seq_len = int(max_seq_len)
        self.use_entity = use_entity
        self.proj = nn.Sequential(
            nn.Linear(feature_dim, head_dim),
            nn.LayerNorm(head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        if use_entity:
            self.entity_embedding = nn.Embedding(2, head_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, head_dim))
        self.position_embeddings = nn.Embedding(self.max_seq_len, head_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=head_dim,
            nhead=n_heads,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

    def encode_trace(self, features_i, valid_mask_i, claim_mask):
        """Return (n_claims, head_dim) CLS states + projected tokens for one trace."""
        device = features_i.device
        x = self.proj(features_i)  # (L, d_h)
        L = x.shape[0]
        seq_len = min(L, self.max_seq_len)
        x = x[:seq_len]
        cm = claim_mask
        if cm.shape[1] > seq_len:
            cm = cm[:, :seq_len]
        elif cm.shape[1] < seq_len:
            cm = F.pad(cm, (0, seq_len - cm.shape[1]), value=0.0)
        n_claims = cm.shape[0]

        base = x.unsqueeze(0).expand(n_claims, -1, -1)  # (C, L, d_h)
        if self.use_entity:
            base = base + self.entity_embedding(cm.long())
        cls = self.cls_token.expand(n_claims, -1, -1)
        seq_in = torch.cat([cls, base], dim=1)
        in_len = min(seq_in.shape[1], self.max_seq_len)
        seq_in = seq_in[:, :in_len, :]
        pos_ids = torch.arange(in_len, device=device).unsqueeze(0).expand(n_claims, -1)
        seq_in = seq_in + self.position_embeddings(pos_ids)

        src_pad = valid_mask_i[:seq_len] == 0
        cls_pad = torch.zeros(n_claims, 1, dtype=torch.bool, device=device)
        pad_mask = torch.cat([cls_pad, src_pad.unsqueeze(0).expand(n_claims, -1)], dim=1)[:, :in_len]
        out = self.transformer(seq_in, src_key_padding_mask=pad_mask)
        return out[:, 0, :], x  # CLS states, projected tokens


class _ClaimCLSBaseline(UncertaintyHeadBase):
    """Base for transformer-CLS claim baselines (uhead / luh_light)."""

    supports_claim_inputs = True
    emits_trace_logit = False
    _use_entity = True

    def __init__(
        self, feature_dim, num_classes=1, head_dim=256, n_layers=2, n_heads=8, dropout=0.1, max_seq_len=512, **kwargs
    ):
        super().__init__(feature_dim, num_classes)
        self.enc = _ClaimCLSEncoder(
            feature_dim, head_dim, n_layers, n_heads, dropout, max_seq_len, use_entity=self._use_entity
        )
        self.classifier = nn.Sequential(
            nn.Linear(head_dim, head_dim),
            nn.LayerNorm(head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_dim, num_classes),
        )
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.enc.cls_token, std=0.02)

    def forward_claims(self, features, attention_mask, claim_masks, claim_types=None):
        results = []
        for i in range(features.shape[0]):
            cm = claim_masks[i].to(features.device).float()
            if cm.numel() == 0 or cm.shape[0] == 0:
                results.append(torch.zeros(0, self.num_classes, device=features.device))
                continue
            cls_states, _ = self.enc.encode_trace(features[i], attention_mask[i].float(), cm)
            results.append(self.classifier(cls_states))
        return results


class UHead(_ClaimCLSBaseline):
    """LUH uncertainty head (Shelmanov et al. 2025): 2-layer transformer + entity marker."""

    _use_entity = True


class FactoscopeHead(UncertaintyHeadBase):
    """Factoscope (He et al. 2024): local-vs-global scope contrast on claim CLS."""

    supports_claim_inputs = True

    def __init__(
        self, feature_dim, num_classes=1, head_dim=256, n_layers=2, n_heads=8, dropout=0.1, max_seq_len=512, **kwargs
    ):
        super().__init__(feature_dim, num_classes)
        self.enc = _ClaimCLSEncoder(feature_dim, head_dim, n_layers, n_heads, dropout, max_seq_len, use_entity=True)
        self.classifier = nn.Sequential(
            nn.Linear(head_dim * 3, head_dim),
            nn.LayerNorm(head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_dim, num_classes),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.enc.cls_token, std=0.02)

    def forward_claims(self, features, attention_mask, claim_masks, claim_types=None):
        results = []
        for i in range(features.shape[0]):
            cm = claim_masks[i].to(features.device).float()
            if cm.numel() == 0 or cm.shape[0] == 0:
                results.append(torch.zeros(0, self.num_classes, device=features.device))
                continue
            cls_states, x = self.enc.encode_trace(features[i], attention_mask[i].float(), cm)
            n = cls_states.shape[0]
            global_vec = self.masked_mean(x.unsqueeze(0), attention_mask[i][: x.shape[0]].unsqueeze(0))
            global_vec = global_vec.expand(n, -1)
            gap = torch.abs(cls_states - global_vec)
            results.append(self.classifier(torch.cat([cls_states, global_vec, gap], dim=-1)))
        return results


class _ClaimPoolMLP(UncertaintyHeadBase):
    """Base for heads that operate on claim-mean-pooled raw features."""

    supports_claim_inputs = True

    def build_scorer(self):
        raise NotImplementedError

    def forward_claims(self, features, attention_mask, claim_masks, claim_types=None):
        results = []
        for i in range(features.shape[0]):
            cm = claim_masks[i].to(features.device).float()
            if cm.numel() == 0 or cm.shape[0] == 0:
                results.append(torch.zeros(0, self.num_classes, device=features.device))
                continue
            proto = self.claim_prototype(features[i], cm, attention_mask[i].float())  # (C, D)
            results.append(self.scorer(proto))
        return results


class MLPHead(_ClaimPoolMLP):
    """2-hidden-layer MLP on claim-mean features."""

    def __init__(self, feature_dim, num_classes=1, head_dim=256, dropout=0.1, **kwargs):
        super().__init__(feature_dim, num_classes)
        self.scorer = nn.Sequential(
            nn.Linear(feature_dim, head_dim),
            nn.LayerNorm(head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_dim, head_dim // 2),
            nn.GELU(),
            nn.Linear(head_dim // 2, num_classes),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
