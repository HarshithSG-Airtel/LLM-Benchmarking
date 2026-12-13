"""MindTwin: a small, randomly-initialized causal transformer that learns to
mirror the running Qwen's next-token distributions and latent state.

Random init by design (no pretrained weights) — we watch it learn Qwen's
behavior from the tapped live stream.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RotaryEmbedding:
    def __init__(self, head_dim, max_seq=16384, base=10000.0):
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.inv_freq = inv_freq
        self.max_seq = max_seq

    @torch.no_grad()
    def cos_sin(self, positions, device):
        # positions: (B, T)
        inv_freq = self.inv_freq.to(device)  # (hd/2,)
        freqs = positions.float().unsqueeze(-1) * inv_freq  # (B,T,hd/2)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos(), emb.sin()


def _rotate(x, cos, sin):
    # x: (B, H, T, hd)
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    # standard RoPE: rotate_half(x) = [-x2, x1]; x*cos + rotate_half(x)*sin.
    # (Previous version computed x*cos - [x2, x1]*sin, which is not a rotation: the second half
    # got the wrong sign, so attention depended on the SUM of positions. Old checkpoints were
    # trained with that bug and are not compatible.)
    rot = torch.cat([-x2, x1], dim=-1)
    return x * cos.unsqueeze(1) + rot * sin.unsqueeze(1)


class Block(nn.Module):
    def __init__(self, d, n_heads, ffn_mult=4):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        f = d * ffn_mult
        self.gate = nn.Linear(d, f)
        self.up = nn.Linear(d, f)
        self.down = nn.Linear(f, d)

    def forward(self, h, attn_mask, cos, sin, positions):
        residual = h
        x = self.ln1(h)
        b, t, d = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        h_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        h_out = h_out.transpose(1, 2).reshape(b, t, d)
        x = residual + self.out(h_out)
        y = self.ln2(x)
        return x + self.down(F.silu(self.gate(y)) * self.up(y))


class MindTwin(nn.Module):
    INTENT_LABELS = ["answer", "tool", "clarify", "refuse"]

    def __init__(self, vocab_size, d_model=512, n_layers=12, n_heads=8, max_seq=16384):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList(Block(d_model, n_heads) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d_model)
        self.head = self.embed  # weight-tied output
        self.h_intent = nn.Linear(d_model, len(self.INTENT_LABELS))
        self.h_conf = nn.Linear(d_model, 1)
        self.h_effort = nn.Linear(d_model, 1)
        for h in (self.h_conf, self.h_effort):  # tame readouts at init
            nn.init.uniform_(h.weight, -0.01, 0.01)
            nn.init.zeros_(h.bias)
        self.rope = RotaryEmbedding(d_model // n_heads, max_seq=max_seq)

    def forward(self, ids, seqlens, return_readouts=True):
        # ids: (B, T); seqlens: (B,) real lengths (left-padded)
        b, t = ids.shape
        device = ids.device
        positions = (torch.arange(t, device=device)[None, :] - (t - seqlens)[:, None]).clamp(min=0)
        cos, sin = self.rope.cos_sin(positions, device)

        # additive causal + left-pad mask
        causal = torch.tril(torch.ones(t, t, dtype=torch.bool, device=device))
        valid = torch.arange(t, device=device)[None, :] < seqlens[:, None]  # (B,T)
        mask = causal[None, :, :].expand(b, t, t) & valid[:, None, :]
        mask = torch.where(mask, 0.0, float("-inf")).unsqueeze(1)

        h = self.embed(ids)
        for blk in self.blocks:
            h = blk(h, mask, cos, sin, positions)
        h = self.ln_f(h)
        logits = F.linear(h, self.head.weight)
        readouts = None
        if return_readouts:
            last = h[torch.arange(b), seqlens - 1]
            readouts = {
                "intent": self.h_intent(last),
                "conf": self.h_conf(last).squeeze(-1),
                "effort": self.h_effort(last).squeeze(-1),
            }
        return logits, readouts

    def num_params(self):
        return sum(p.numel() for p in self.parameters())
