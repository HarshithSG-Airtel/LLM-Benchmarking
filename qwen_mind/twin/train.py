"""Trainer for MindTwin.

Modes:
  --online            tail the tap's JSONL and learn incrementally as OpenCode traffic arrives
  --offline --data F  replay one file / the data dir and train N steps

Each tapped exchange becomes one sequence:
  context = chat-templated prompt
  targets = Qwen's per-token top-k logprobs + sampled ids
Losses: KL vs Qwen's distributions, CE vs sampled token, intent, confidence, effort.
"""
import argparse
import contextlib
import glob
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from store import replay
from tap import config
from .model import MindTwin

LOG_PATH = config.LOG_DIR / "train.log"


def log(msg, also_print=True):
    line = time.strftime("%H:%M:%S ") + msg
    if also_print:
        print(line, flush=True)
    with open(LOG_PATH, "a") as fh:
        fh.write(line + "\n")


def select_device(prefer="auto"):
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer == "cuda" or (prefer == "auto" and torch.cuda.is_available()):
        free, _ = torch.cuda.mem_get_info()
        if free > 5 * 1024**3:
            return torch.device("cuda")
        log("[init] cuda low on memory, falling back to cpu")
    return torch.device("cpu")


def build_model(vocab, device):
    model = MindTwin(
        vocab, d_model=config.TWIN_D_MODEL, n_layers=config.TWIN_N_LAYERS,
        n_heads=config.TWIN_N_HEADS, max_seq=config.TWIN_MAX_SEQ,
    )
    log(f"[init] MindTwin params={model.num_params() / 1e6:.1f}M d={config.TWIN_D_MODEL} "
        f"L={config.TWIN_N_LAYERS} heads={config.TWIN_N_HEADS}")
    return model.to(device)


def _topk_tensors(targets, device):
    """Pack per-position top-k sets into (n, kmax) id/logprob tensors.

    Distinct token strings can map to the same id after re-encoding; their probabilities are
    SUMMED (one id, one probability) instead of appearing twice (which double-counted mass).
    """
    import math
    rows = []
    for t in targets:
        acc = {}
        for tid, lp in t["topk"]:
            acc[tid] = acc.get(tid, 0.0) + math.exp(lp)
        rows.append([(tid, math.log(min(p, 1.0))) for tid, p in acc.items()])
    kmax = max(1, max(len(r) for r in rows))
    ids = torch.full((len(targets), kmax), -1, dtype=torch.long, device=device)
    lps = torch.full((len(targets), kmax), float("-inf"), dtype=torch.float32, device=device)
    for i, r in enumerate(rows):
        for j, (tid, lp) in enumerate(r):
            ids[i, j] = tid
            lps[i, j] = lp
    return ids, lps


def sequence_loss(model, seq, device, use_amp):
    input_ids = torch.tensor(seq["input_ids"], dtype=torch.long, device=device)
    targets = seq["targets"]
    tgt_ids = torch.tensor([t["id"] for t in targets], dtype=torch.long, device=device)
    n = len(targets)
    full = torch.cat([input_ids, tgt_ids]).unsqueeze(0)  # (1, T)
    seqlens = torch.tensor([full.shape[1]], dtype=torch.long, device=device)

    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else contextlib.nullcontext()
    with ctx:
        logits, readouts = model(full, seqlens)
    # positions L-1 .. L+n-2 predict targets 0..n-1
    L = input_ids.numel()
    pos_logits = logits[0, L - 1: L - 1 + n].float()          # (n, V)

    tk_ids, tk_lps = _topk_tensors(targets, device)
    pad = tk_ids == -1
    safe_ids = tk_ids.clamp(min=0)

    # Forward KL(teacher || student) over the teacher's top-k ids + one "everything else" bucket.
    # Teacher probs are the RAW exp(logprob) (sum = 1 - m_out), plus the tail mass m_out.
    # (Old code: KL went through .item() -> no gradient at all, and the target summed to 1 + m_out.)
    kl_sum = pos_logits.new_zeros(())
    xent_sum = pos_logits.new_zeros(())
    ent_sum = 0.0
    ce = F.cross_entropy(pos_logits, tgt_ids)

    CHUNK = 128
    top1_correct = top1_total = 0
    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        sl = slice(s, e)
        pl = pos_logits[sl]                                   # (c, V)
        logp = F.log_softmax(pl, dim=-1)
        lse_all = torch.logsumexp(pl, dim=-1)                 # (c,)
        p_t = torch.exp(tk_lps[sl]).masked_fill(pad[sl], 0.0)            # teacher top-k probs
        m_out = (1.0 - p_t.sum(dim=-1)).clamp(min=0.0)                    # teacher tail mass
        log_ps = logp.gather(1, safe_ids[sl]).masked_fill(pad[sl], 0.0)  # student log-probs on top-k
        lse_t = torch.logsumexp(pl.gather(1, safe_ids[sl]).masked_fill(pad[sl], float("-inf")), dim=-1)
        log_ps_other = torch.log1p(-torch.exp((lse_t - lse_all).clamp(max=-1e-6)))
        xent = -(p_t * log_ps).sum(-1) - m_out * log_ps_other              # H(teacher, student)
        with torch.no_grad():
            lp_t = tk_lps[sl].masked_fill(pad[sl], 0.0)
            ent = -(p_t * lp_t).sum(-1) - torch.where(m_out > 0, m_out * torch.log(m_out.clamp(min=1e-12)),
                                                      torch.zeros_like(m_out))
        xent_sum = xent_sum + xent.sum()
        ent_sum += float(ent.sum())
        kl_sum = kl_sum + (xent - ent).sum()                 # KL = H(t,s) - H(t), >= 0, has grad

        with torch.no_grad():
            pred = pl.argmax(dim=-1)
            top1_correct += int((pred == tgt_ids[sl]).sum())
            top1_total += int(e - s)

    kl = kl_sum / n
    with torch.no_grad():
        agree = top1_correct / max(1, top1_total)

    intent_logits = readouts["intent"][0]
    intent = F.cross_entropy(intent_logits, torch.tensor(seq["intent_idx"], device=device))
    conf = F.mse_loss(readouts["conf"][0], torch.tensor(seq["conf"], device=device))
    effort = F.mse_loss(readouts["effort"][0], torch.tensor(seq["effort"], device=device))

    total = (config.W_KL * kl + config.W_CE * ce + config.W_INTENT * intent
             + config.W_CONF * conf + config.W_EFFORT * effort)
    stats = {"kl": float(kl.detach()), "teacher_entropy": ent_sum / n, "ce": ce.item(), "intent": intent.item(),
             "conf": conf.item(), "effort": effort.item(), "agree": agree,
             "n_ctx": L, "n_tgt": n}
    return total, stats


class Trainer:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.use_amp = device.type == "cuda"
        self.step = 0
        self.n_seq = 0
        self.tokenizer = replay.load_tokenizer()
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
        model.INTENT_IDX = {lab: i for i, lab in enumerate(MindTwin.INTENT_LABELS)}

    def _annotate(self, seq):
        seq["intent_idx"] = MindTwin.INTENT_LABELS.index(seq["intent"])
        if seq["conf"] is None:
            seq["conf"] = 0.5
        return seq

    def train_step(self, seq):
        seq = self._annotate(seq)
        self.model.train()
        self.optimizer.zero_grad()
        total, stats = sequence_loss(self.model, seq, self.device, self.use_amp)
        total.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        self.step += 1
        self.n_seq += 1
        return stats

    # ---- checkpoints ----
    def save(self, path=None):
        path = path or config.CKPT_DIR / "latest.pt"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save({
            "step": self.step, "n_seq": self.n_seq,
            "state_dict": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "d_model": config.TWIN_D_MODEL, "n_layers": config.TWIN_N_LAYERS,
            "n_heads": config.TWIN_N_HEADS, "vocab": self.model.vocab_size,
            "rope_fixed": True,
        }, tmp)
        os.replace(tmp, path)   # atomic: a crash mid-write never destroys the only checkpoint

    def load(self, path=None):
        path = path or config.CKPT_DIR / "latest.pt"
        if not Path(path).exists():
            return False
        ck = torch.load(path, map_location="cpu")
        if not ck.get("rope_fixed"):
            raise SystemExit(f"{path} was trained with the old (wrong) RoPE; move it aside and retrain")
        self.model.load_state_dict(ck["state_dict"])
        self.optimizer.load_state_dict(ck["optimizer"])
        self.step = ck["step"]
        self.n_seq = ck["n_seq"]
        log(f"[ckpt] resumed step={self.step} n_seq={self.n_seq} from {path}")
        return True


def _fmt_stats(stats):
    return (f"kl={stats['kl']:.3f} ce={stats['ce']:.3f} intent={stats['intent']:.3f} "
            f"conf={stats['conf']:.4f} effort={stats['effort']:.4f} "
            f"top1_agree={stats['agree'] * 100:.1f}% ctx={stats['n_ctx']} tgt={stats['n_tgt']}")


def run_offline(trainer, data_path, steps, max_ctx, max_targets, seed=0):
    """Epochs over ALL usable records, reshuffled each epoch (old code re-read the same first
    32 records forever)."""
    import random
    records = replay.load_records(data_path)
    seqs, meta = replay.build_sequences(records, trainer.tokenizer, max_ctx=max_ctx,
                                        max_targets=max_targets, limit=None)
    if not seqs:
        log(f"[offline] no usable sequences in {data_path} (skipped={meta['skipped']})")
        return
    log(f"[offline] {len(seqs)} sequences aligned={meta['aligned']} skipped={meta['skipped']}")
    rng = random.Random(seed)
    epoch = 0
    while trainer.step < steps:
        order = list(range(len(seqs)))
        rng.shuffle(order)
        for i in order:
            if trainer.step >= steps:
                break
            t0 = time.time()
            stats = trainer.train_step(seqs[i])
            log(f"[step {trainer.step}] ep={epoch} {_fmt_stats(stats)} {time.time() - t0:.1f}s")
            if trainer.step % 200 == 0:
                trainer.save()
        epoch += 1
    trainer.save()
    log(f"[offline] done at step {trainer.step} ({epoch} epochs over {len(seqs)} sequences)")


def _taped_files():
    today = time.strftime("%Y-%m-%d")
    yesterday = time.strftime("%Y-%m-%d", time.localtime(time.time() - 86400))
    return [config.DATA_DIR / f"tap_{d}.jsonl" for d in (yesterday, today)]


def run_online(trainer, poll_s=2.0, step_min_interval=10.0, max_ctx=4096, max_targets=4096):
    # Fresh start (no offsets.json): begin every existing tap file at byte 0
    # so the whole archive is trained once. (Starting at the current stat
    # size instead — the old behavior — silently skipped every record
    # captured before the restart.)
    offsets = {str(p): 0 for p in _taped_files() if p.exists()}
    offset_state = config.CKPT_DIR / "offsets.json"
    if offset_state.exists():
        try:
            offsets.update(json.loads(offset_state.read_text()))
        except Exception:
            pass
    buf = []
    last_step = 0.0
    last_save = time.time()

    def drain():
        nonlocal buf
        skipped = 0
        for p in _taped_files():
            if not p.exists():
                continue
            key = str(p)
            size = p.stat().st_size
            start = offsets.get(key, 0)
            if size < start:  # rotated/truncated
                start = 0
            if size == start:
                offsets[key] = size
                continue
            with open(p, "rb") as fh:
                fh.seek(start)
                raw = fh.read()
            # Consume COMPLETE lines only. A trailing chunk without its
            # final newline is a record the tap is still writing — leave it
            # and let the next poll re-read it, instead of the old behavior
            # (read to stat-size, JSONDecodeError on the partial line,
            # offset jumps past it -> record lost forever).
            # Binary read: offsets are BYTES (the files carry multibyte
            # UTF-8; a char-count offset would drift).
            if raw.endswith(b"\n"):
                stable = raw
            else:
                stable = raw[: raw.rfind(b"\n") + 1]
            new_off = start
            # stable ends with b"\n" (or is empty), so split() yields one
            # trailing empty element — drop it. Counting it as len(b"")+1
            # added a phantom byte per drain, landing the stored offset 1
            # byte PAST the true tail of the last complete line; the next
            # drain then started mid-record (first record of each append
            # batch lost its '{') and, once size < start, rolled back to 0
            # and re-drained the entire file (duplicate training).
            for line in stable.split(b"\n")[:-1]:
                s = line.strip()
                if s:
                    try:
                        buf.append(json.loads(s.decode("utf-8")))
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        skipped += 1  # complete-but-corrupt line: skip it
                new_off += len(line) + 1
            # new_off is now EXACTLY the end of the last complete line
            # (start + len(stable)): never past the file size, never
            # mid-record. A no-append drain is a pure no-op.
            offsets[key] = new_off
        if skipped:
            log(f"[online] skipped {skipped} unparseable line(s)")
        offset_state.parent.mkdir(parents=True, exist_ok=True)
        offset_state.write_text(json.dumps(offsets))

    log("[online] tailing tap logs; new exchanges will train incrementally")
    while True:
        drain()
        now = time.time()
        if buf and now - last_step >= step_min_interval:
            seqs, meta = replay.build_sequences(
                buf, trainer.tokenizer, max_ctx=max_ctx, max_targets=max_targets)
            buf = []
            for seq in seqs:
                t0 = time.time()
                stats = trainer.train_step(seq)
                dt = time.time() - t0
                log(f"[step {trainer.step}] {_fmt_stats(stats)} {dt:.1f}s "
                    f"(aligned={meta['aligned']}/{len(seqs)})")
                last_step = time.time()
                if time.time() - last_save > 300 or trainer.step % 25 == 0:
                    trainer.save()
                    last_save = time.time()
        time.sleep(poll_s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--online", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--data", default=str(config.DATA_DIR))
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--max-ctx", type=int, default=4096)
    ap.add_argument("--max-targets", type=int, default=2048,
                    help="max generated tokens trained per exchange (must stay "
                         "well under --max-ctx; the context budget is the remainder)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--fresh", action="store_true", help="ignore existing checkpoint")
    args = ap.parse_args()

    config.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device)
    log(f"[init] device={device}")
    tokenizer = replay.load_tokenizer()
    model = build_model(replay.model_vocab_size(tokenizer), device)
    trainer = Trainer(model, device)
    if not args.fresh:
        trainer.load()

    if args.online:
        try:
            run_online(trainer, max_ctx=args.max_ctx, max_targets=args.max_targets)
        except KeyboardInterrupt:
            trainer.save()
            log("[online] stopped, checkpoint saved")
    else:
        run_offline(trainer, args.data, args.steps, args.max_ctx, args.max_targets)


if __name__ == "__main__":
    main()
