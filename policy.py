"""Elementwise policies for selecting user-profile dimensions."""
from __future__ import annotations

import torch
import torch.nn as nn


class _ElementwisePolicy(nn.Module):
    def __init__(self, n_dims: int, logit_clip: float):
        super().__init__()
        self.n_dims = n_dims
        self.logit_clip = float(logit_clip)

    def set_logit_clip(self, value: float) -> None:
        self.logit_clip = float(value)

    def _normalise_inputs(self, user_emb_raw, dim_emb_raw, valid_mask):
        if user_emb_raw.dim() == 1:
            user_emb_raw = user_emb_raw.unsqueeze(0)
        if dim_emb_raw.dim() == 2:
            dim_emb_raw = dim_emb_raw.unsqueeze(0)
        batch_size = user_emb_raw.shape[0]
        if valid_mask is None:
            valid = torch.ones(
                batch_size, self.n_dims, device=user_emb_raw.device
            )
        else:
            valid = valid_mask.float()
            if valid.dim() == 1:
                valid = valid.unsqueeze(0).expand(batch_size, -1)
        return user_emb_raw.float(), dim_emb_raw.float(), valid.contiguous()

    def _finish_logits(self, raw: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if self.logit_clip > 0:
            raw = torch.tanh(raw / self.logit_clip) * self.logit_clip
        return torch.where(valid > 0.5, raw, torch.full_like(raw, -1e9))

    def forward(self, user_emb_raw, dim_emb_raw, valid_mask=None):
        user, dims, valid = self._normalise_inputs(
            user_emb_raw, dim_emb_raw, valid_mask
        )
        return {"logits": self._encode(user, dims, valid), "valid": valid}

    @torch.no_grad()
    def sample(
        self, user_emb_raw, dim_emb_raw, valid_mask=None, n_samples: int = 1
    ):
        out = self.forward(user_emb_raw, dim_emb_raw, valid_mask)
        if out["logits"].shape[0] != 1:
            raise ValueError("sample expects a single user")
        valid = out["valid"][0]
        probs = torch.sigmoid(out["logits"][0].float())
        probs = probs.unsqueeze(0).expand(n_samples, -1)
        masks = torch.bernoulli(probs) * valid.unsqueeze(0)
        log_probs = self._mask_log_probs(probs, masks, valid)
        return masks, log_probs

    def log_prob(self, user_emb_raw, dim_emb_raw, masks, valid_mask=None):
        out = self.forward(user_emb_raw, dim_emb_raw, valid_mask)
        if out["logits"].shape[0] != 1:
            raise ValueError("log_prob expects a single user")
        if masks.dim() == 1:
            masks = masks.unsqueeze(0)
        valid = out["valid"][0]
        probs = torch.sigmoid(out["logits"][0].float()).unsqueeze(0)
        probs = probs.expand(masks.shape[0], -1)
        return self._mask_log_probs(probs, masks.float(), valid)

    @staticmethod
    def _mask_log_probs(probs, masks, valid):
        probs = probs.clamp(1e-7, 1 - 1e-7)
        terms = masks * torch.log(probs) + (1 - masks) * torch.log(1 - probs)
        return (terms * valid.unsqueeze(0)).sum(dim=-1)

    @torch.no_grad()
    def top_n_by_likelihood(
        self, user_emb_raw, dim_emb_raw, valid_mask, n: int = 16
    ):
        out = self.forward(user_emb_raw, dim_emb_raw, valid_mask)
        probs = torch.sigmoid(out["logits"][0].float()).clamp(1e-7, 1 - 1e-7)
        valid = out["valid"][0]
        indices = (valid > 0.5).nonzero(as_tuple=True)[0]
        count = int(indices.numel())
        if count == 0:
            return (
                torch.zeros(n, self.n_dims, device=probs.device),
                torch.zeros(n, device=probs.device),
            )
        combinations = 1 << count
        bits = (
            (
                torch.arange(combinations, device=probs.device).unsqueeze(-1)
                >> torch.arange(count, device=probs.device)
            )
            & 1
        ).float()
        selected_probs = probs[indices]
        scores = (
            bits * torch.log(selected_probs)
            + (1 - bits) * torch.log(1 - selected_probs)
        ).sum(dim=-1)
        keep = min(n, combinations)
        top_scores, top_indices = scores.topk(keep)
        masks = torch.zeros(keep, self.n_dims, device=probs.device)
        masks[:, indices] = bits[top_indices]
        if keep < n:
            masks = torch.cat([masks, masks[:1].expand(n - keep, -1)], dim=0)
            top_scores = torch.cat(
                [top_scores, top_scores[:1].expand(n - keep)], dim=0
            )
        return masks, top_scores


class ElementwiseMLPPolicy(_ElementwisePolicy):
    """Elementwise user/dimension fusion followed by a shared per-dimension MLP."""

    def __init__(
        self,
        qwen_hidden_size: int,
        n_dims: int = 15,
        d_model: int = 256,
        d_ff: int = 1024,
        dropout: float = 0.1,
        logit_clip: float = 3.0,
        **_: object,
    ):
        super().__init__(n_dims, logit_clip)
        self.user_proj = nn.Linear(qwen_hidden_size, d_model)
        self.dim_proj = nn.Linear(qwen_hidden_size, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        nn.init.constant_(self.mlp[-1].bias, 1.0)

    def _encode(self, user, dims, valid):
        tokens = self.user_proj(user).unsqueeze(1) * self.dim_proj(dims)
        raw = self.mlp(self.input_norm(tokens)).squeeze(-1)
        return self._finish_logits(raw, valid)


class ElementwiseTransformerPolicy(_ElementwisePolicy):
    """Elementwise fusion followed by cross-dimension self-attention."""

    def __init__(
        self,
        qwen_hidden_size: int,
        n_dims: int = 15,
        d_model: int = 256,
        num_layers: int = 3,
        num_heads: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1,
        logit_clip: float = 3.0,
        **_: object,
    ):
        super().__init__(n_dims, logit_clip)
        self.user_proj = nn.Linear(qwen_hidden_size, d_model)
        self.dim_proj = nn.Linear(qwen_hidden_size, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        nn.init.constant_(self.head.bias, 1.0)

    def _encode(self, user, dims, valid):
        tokens = self.user_proj(user).unsqueeze(1) * self.dim_proj(dims)
        tokens = self.input_norm(tokens)
        encoded = self.encoder(tokens, src_key_padding_mask=valid < 0.5)
        raw = self.head(self.out_norm(encoded)).squeeze(-1)
        return self._finish_logits(raw, valid)
