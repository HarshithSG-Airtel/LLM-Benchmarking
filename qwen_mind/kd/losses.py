"""Top-k + tail forward KL, computed chunk-wise from hidden states (never materializes the
full (T, 248k) logits matrix, which is what makes a 0.8B student fit next to the teacher)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def pack_topk(targets: list[dict], device) -> tuple[torch.Tensor, torch.Tensor]:
    """(n, k) teacher ids / logprobs; duplicate ids are merged (probabilities summed)."""
    rows = []
    for t in targets:
        acc: dict[int, float] = {}
        for tid, lp in t["topk"]:
            acc[tid] = acc.get(tid, 0.0) + math.exp(lp)
        rows.append([(tid, math.log(min(p, 1.0))) for tid, p in acc.items()])
    k = max(1, max(len(r) for r in rows))
    ids = torch.full((len(rows), k), -1, dtype=torch.long)
    lps = torch.full((len(rows), k), float("-inf"))
    for i, r in enumerate(rows):
        for j, (tid, lp) in enumerate(r):
            ids[i, j], lps[i, j] = tid, lp
    return ids.to(device), lps.to(device)


def topk_tail_kl(logits: torch.Tensor, tk_ids: torch.Tensor, tk_lps: torch.Tensor):
    """Per-position forward KL(teacher || student) over teacher top-k ids + 1 tail bucket.

    logits: (n, V) student logits (any dtype; computed in fp32)
    tk_ids/tk_lps: (n, k) teacher ids (-1 = pad) and RAW logprobs (no renormalisation)
    returns (kl (n,), teacher_entropy (n,))  -- kl has grad, entropy does not
    """
    logits = logits.float()
    pad = tk_ids < 0
    safe = tk_ids.clamp(min=0)
    lse_all = torch.logsumexp(logits, -1)
    g = logits.gather(1, safe)
    log_ps = (g - lse_all[:, None]).masked_fill(pad, 0.0)
    lse_t = torch.logsumexp(g.masked_fill(pad, float("-inf")), -1)
    log_ps_tail = torch.log1p(-torch.exp((lse_t - lse_all).clamp(max=-1e-6)))
    p_t = torch.exp(tk_lps).masked_fill(pad, 0.0)
    m_tail = (1.0 - p_t.sum(-1)).clamp(min=0.0)
    xent = -(p_t * log_ps).sum(-1) - m_tail * log_ps_tail
    with torch.no_grad():
        ent = -(p_t * tk_lps.masked_fill(pad, 0.0)).sum(-1) - torch.xlogy(m_tail, m_tail)
    return xent - ent, ent


def chunked_kd_loss(hidden: torch.Tensor, lm_head, target_ids: torch.Tensor, tk_ids: torch.Tensor,
                    tk_lps: torch.Tensor, w_kl: float = 1.0, w_ce: float = 0.5, chunk: int = 512):
    """hidden: (n, d) student hidden states at the positions that predict target_ids (n,).
    Each chunk's logits are freed after use (activation recompute via checkpoint)."""
    from torch.utils.checkpoint import checkpoint

    def part(h, tid, ids, lps):
        lg = lm_head(h)
        kl, ent = topk_tail_kl(lg, ids, lps)
        ce = F.cross_entropy(lg.float(), tid, reduction="none")
        agree = (lg.argmax(-1) == tid).float()
        return kl.sum(), ce.sum(), ent.sum(), agree.sum()

    n = hidden.shape[0]
    tot_kl = tot_ce = hidden.new_zeros((), dtype=torch.float32)
    ent = agree = 0.0
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        kl, ce, en, ag = checkpoint(part, hidden[s:e], target_ids[s:e], tk_ids[s:e], tk_lps[s:e],
                                    use_reentrant=False)
        tot_kl, tot_ce = tot_kl + kl, tot_ce + ce
        ent += float(en)
        agree += float(ag)
    kl, ce = tot_kl / n, tot_ce / n
    return w_kl * kl + w_ce * ce, {"kl": float(kl.detach()), "ce": float(ce.detach()), "teacher_entropy": ent / n,
                                   "top1_agree": agree / n, "n": n}
