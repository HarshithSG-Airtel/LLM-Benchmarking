"""Held-out scorecard for MindTwin — INFERENCE ONLY (no_grad), CPU by default.

Scores the trained checkpoint on tap traffic the online trainer has NOT
consumed yet (the held-out tail), using the EXACT training loss and the
trainer's own top-1-agreement definition so the numbers are directly
comparable to the training log.

Held-out definition
-------------------
MindTwin trains *online* over the whole tap archive (byte 0 -> frontier), so
"the rest of the file" is not held out — the trainer consumes it. The clean
held-out split is the byte frontier in `twin/ckpt/offsets.json`: the stored
offset is EXACTLY the end of the last complete line the online trainer has
drained, so records that START at/after that offset are traffic the trainer
has not yet consumed. `--since-offset` scores exactly those records.
`--offset BYTES` overrides the frontier; no flag scores the whole file
(archive / in-sample baseline for comparison).

Caveat (also in docs/twin_methodology.md § Evaluation): `latest.pt` is saved
periodically and lags the offset, so the FRESHEST records in the tail are the
most strictly held-out relative to the saved weights; earlier tail records may
partially overlap the checkpoint's training data. The in-sample (train-log)
vs held-out KL gap is the useful signal, read with that caveat.

The KL / CE / top-1 math below is a VERBATIM port of
`twin/train.py::sequence_loss` (same chunking, same stable other-bucket KL,
same sampled-token top-1) — keep the two in sync. `--selftest` runs the real
`sequence_loss` on one record and reports any drift.

Usage:
  python -m twin.evaluate --since-offset          # held-out tail (the point)
  python -m twin.evaluate                         # whole file (archive)
  python -m twin.evaluate --offset 123456 --records 10
  python -m twin.evaluate --json                  # machine-readable
"""
import argparse
import contextlib
import csv
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

from store import replay
from tap import config
from .model import MindTwin
from .train import _topk_tensors, sequence_loss, select_device

OBVIOUS_LN_P = -0.69          # spec threshold: Qwen top-1 p >= 0.5 (ln 0.5 ~= -0.6931)
CHUNK = 128                   # must match train.py::sequence_loss chunking
CSV_FIELDS = [
    "run_time", "ckpt_step", "source", "since_offset", "n_records",
    "n_positions", "top1_agree", "top1_agree_obvious", "top1_agree_branchy",
    "kl", "ce", "baseline_top1_qwen", "baseline_top1_twin",
    "intent_acc", "conf_corr", "conf_mae", "effort_corr",
]


# --------------------------------------------------------------------------- #
# checkpoint / records
# --------------------------------------------------------------------------- #
def load_checkpoint(path, device):
    """Load the checkpoint exactly like twin/query.py::load (ckpt-driven shapes)."""
    ck = torch.load(path, map_location="cpu")
    model = MindTwin(
        ck["vocab"], d_model=ck["d_model"], n_layers=ck["n_layers"],
        n_heads=ck["n_heads"], max_seq=config.TWIN_MAX_SEQ,
    ).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def read_offset_for(path):
    """Stored byte offset for `path` from offsets.json, or None."""
    of = config.CKPT_DIR / "offsets.json"
    if not of.exists():
        return None
    try:
        d = json.loads(of.read_text())
    except Exception:
        return None
    v = d.get(str(path))
    return int(v) if v is not None else None


def read_records_from(path, start, limit):
    """Read COMPLETE lines from `start` (mirrors the online trainer's drain).

    A trailing chunk without its final newline (the record the tap is still
    writing) is left for next time — never scored on a half record.
    """
    size = path.stat().st_size
    if start is None or start < 0:
        start = 0
    if start > size:
        return []
    with open(path, "rb") as fh:
        fh.seek(start)
        raw = fh.read()
    if raw and not raw.endswith(b"\n"):
        raw = raw[: raw.rfind(b"\n") + 1]
    recs = []
    for line in raw.split(b"\n")[:-1]:
        s = line.strip()
        if not s:
            continue
        try:
            recs.append(json.loads(s.decode("utf-8")))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if limit and len(recs) >= limit:
            break
    return recs


def annotate(seq):
    """EXACT copy of twin/train.py Trainer._annotate (keeps loss parity)."""
    seq["intent_idx"] = MindTwin.INTENT_LABELS.index(seq["intent"])
    if seq["conf"] is None:
        seq["conf"] = 0.5
    return seq


# --------------------------------------------------------------------------- #
# scoring (verbatim port of twin/train.py::sequence_loss, no_grad, + extras)
# --------------------------------------------------------------------------- #
def _qwen_top1(targets, device):
    """Qwen top-1 per position = argmax over the captured top-20 by max lp.

    (This is the spec's 'Qwen top-1'; it differs from the trainer's agreement
    target, which is the SAMPLED token. Both are reported.)"""
    ids = torch.zeros(len(targets), dtype=torch.long, device=device)
    lps = torch.full((len(targets),), float("-inf"), dtype=torch.float32, device=device)
    for i, t in enumerate(targets):
        best = max(t["topk"], key=lambda e: e[1])
        ids[i] = best[0]
        lps[i] = best[1]
    return ids, lps


@torch.no_grad()
def score_sequence(model, seq, device, baseline_token, use_amp):
    """One forward pass; returns per-record metrics.

    kl / ce / agree are the EXACT train.py::sequence_loss quantities
    (copied verbatim); the rest are the scorecard's extra position metrics.
    """
    input_ids = torch.tensor(seq["input_ids"], dtype=torch.long, device=device)
    targets = seq["targets"]
    tgt_ids = torch.tensor([t["id"] for t in targets], dtype=torch.long, device=device)
    n = len(targets)
    full = torch.cat([input_ids, tgt_ids]).unsqueeze(0)          # (1, T)
    seqlens = torch.tensor([full.shape[1]], dtype=torch.long, device=device)

    # NOTE: train.py writes `torch.nullcontext()` here, but that attribute does
    # not exist in this torch build (the online trainer only ever takes the CUDA
    # autocast branch, so it never hits the CPU path). contextlib.nullcontext()
    # is the identical no-op context manager.
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else contextlib.nullcontext()
    with ctx:
        logits, readouts = model(full, seqlens)
    L = input_ids.numel()
    pos_logits = logits[0, L - 1: L - 1 + n].float()            # (n, V)

    # ---- verbatim from train.py::sequence_loss ---------------------------- #
    tk_ids, tk_lps = _topk_tensors(targets, device)
    pad = tk_ids == -1
    safe_ids = tk_ids.clamp(min=0)

    kl_total = 0.0
    ce = F.cross_entropy(pos_logits, tgt_ids)
    top1_correct = top1_total = 0

    # ---- extra per-position metrics --------------------------------------- #
    q_ids, q_lps = _qwen_top1(targets, device)
    obv_num = brn_num = obv_den = brn_den = 0
    topk_num = topk_den = 0
    base_qwen = base_twin = 0

    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        sl = slice(s, e)
        pl = pos_logits[sl]                                     # (c, V)
        logp = F.log_softmax(pl, dim=-1)
        lse_all = torch.logsumexp(pl, dim=-1)                    # (c,)
        mass = torch.exp(tk_lps[sl]).sum(dim=-1)                 # (c,)
        m_out = (1.0 - mass).clamp(min=0.0, max=1.0 - 1e-6)
        q = torch.exp(tk_lps[sl]) / (1.0 - m_out).clamp(min=1e-9).unsqueeze(-1)
        q = q.masked_fill(pad[sl], 0.0)
        gathered = logp.gather(1, safe_ids[sl])
        neg_kl_topk = -(q * gathered).sum(dim=-1)
        lse_t = torch.logsumexp(
            pl.gather(1, safe_ids[sl]).masked_fill(pad[sl], float("-inf")), dim=-1)
        log_p_other = torch.log1p(-torch.exp((lse_t - lse_all).clamp(max=-1e-9)))
        neg_kl_other = m_out * (-log_p_other)
        kl_total = kl_total + (neg_kl_topk + neg_kl_other).sum().item()

        pred = pl.argmax(dim=-1)
        top1_correct += int((pred == tgt_ids[sl]).sum())
        top1_total += int(e - s)

        obv = q_lps[sl] >= OBVIOUS_LN_P
        obv_num += int(((pred == tgt_ids[sl]) & obv).sum())
        obv_den += int(obv.sum())
        brn_num += int(((pred == tgt_ids[sl]) & (~obv)).sum())
        brn_den += int((~obv).sum())
        topk_num += int((pred == q_ids[sl]).sum())
        topk_den += int(e - s)
        base_qwen += int((q_ids[sl] == baseline_token).sum())
        base_twin += int((pred == baseline_token).sum())

    kl = kl_total / n
    agree = top1_correct / max(1, top1_total)

    intent_pred_idx = int(readouts["intent"][0].argmax().item())
    intent_correct = (intent_pred_idx == seq["intent_idx"])
    conf_pred = float(readouts["conf"][0].item())
    effort_pred = float(readouts["effort"][0].item())

    return {
        "n": n,
        "kl_total": float(kl_total),      # sum over positions (for weighting)
        "ce": float(ce),                  # mean over positions
        "agree_num": int(top1_correct), "agree_den": int(top1_total),
        "obv_num": int(obv_num), "obv_den": int(obv_den),
        "brn_num": int(brn_num), "brn_den": int(brn_den),
        "topk_num": int(topk_num), "topk_den": int(topk_den),
        "base_qwen": int(base_qwen), "base_twin": int(base_twin),
        "intent_idx": intent_pred_idx, "intent_correct": bool(intent_correct),
        "intent_pred": MindTwin.INTENT_LABELS[intent_pred_idx],
        "intent_label": seq["intent"],
        "conf_pred": conf_pred, "effort_pred": effort_pred,
        "conf_label": float(seq["conf"]), "effort_label": float(seq["effort"]),
    }


# --------------------------------------------------------------------------- #
# aggregation helpers
# --------------------------------------------------------------------------- #
def _div(a, b):
    return a / b if b else None


def pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 1e-12 or vy <= 1e-12:
        return None
    return cov / math.sqrt(vx * vy)


def aggregate(per, n_records):
    """Combine per-record dicts into the scorecard totals (position-weighted)."""
    n_pos = sum(p["n"] for p in per)
    kl = sum(p["kl_total"] for p in per) / max(1, n_pos)
    ce = sum(p["ce"] * p["n"] for p in per) / max(1, n_pos)
    top1_agree = _div(sum(p["agree_num"] for p in per), sum(p["agree_den"] for p in per))
    obv = _div(sum(p["obv_num"] for p in per), sum(p["obv_den"] for p in per))
    brn = _div(sum(p["brn_num"] for p in per), sum(p["brn_den"] for p in per))
    topk = _div(sum(p["topk_num"] for p in per), sum(p["topk_den"] for p in per))
    base_qwen = _div(sum(p["base_qwen"] for p in per), n_pos)
    base_twin = _div(sum(p["base_twin"] for p in per), n_pos)
    intent_acc = _div(sum(1 for p in per if p["intent_correct"]), n_records)
    conf_corr = pearson([p["conf_pred"] for p in per], [p["conf_label"] for p in per])
    conf_mae = (sum(abs(p["conf_pred"] - p["conf_label"]) for p in per) / n_records
                if n_records else None)
    effort_corr = pearson([p["effort_pred"] for p in per], [p["effort_label"] for p in per])
    return {
        "n_records": n_records,
        "n_positions": int(n_pos),
        "top1_agree": top1_agree,
        "top1_agree_obvious": obv,
        "top1_agree_branchy": brn,
        "top1_agree_vs_topk": topk,
        "kl": kl,
        "ce": ce,
        "baseline_top1_qwen": base_qwen,
        "baseline_top1_twin": base_twin,
        "intent_acc": intent_acc,
        "conf_corr": conf_corr,
        "conf_mae": conf_mae,
        "effort_corr": effort_corr,
    }


def write_csv(row, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(CSV_FIELDS)
        w.writerow(row)


def _fmt(x, pct=False, nd=4):
    if x is None:
        return "n/a"
    return f"{x * 100:.{nd}f}%" if pct else f"{x:.{nd}f}"


# --------------------------------------------------------------------------- #
# orchestration
# --------------------------------------------------------------------------- #
def run(args):
    t_start = time.time()
    device = select_device(args.device)
    if device.type == "cuda":
        print("\n" + "!" * 72)
        print("  WARNING: scoring on CUDA. This GPU is SHARED with vLLM (live")
        print("  traffic) and the online trainer. CPU is the default for a")
        print("  reason. A heavy eval here will contend with live serving.")
        print("!" * 72 + "\n", flush=True)

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        print(f"no checkpoint at {ckpt_path} — train first (python -m twin.train ...).")
        return 1
    model, ck = load_checkpoint(ckpt_path, device)
    ckpt_step = ck.get("step")
    ckpt_mtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ckpt_path.stat().st_mtime))
    use_amp = device.type == "cuda"
    tk = replay.load_tokenizer()

    data = Path(args.data)
    if not data.exists():
        print(f"data file not found: {data}")
        return 1

    # ---- pick the held-out frontier --------------------------------------- #
    if args.offset is not None:
        start, mode = args.offset, "offset"
        since_offset = args.offset
    elif args.since_offset:
        start = read_offset_for(data)
        if start is None:
            print(f"no offset for {data.name} in {config.CKPT_DIR / 'offsets.json'}; "
                  f"falling back to whole-file scoring.")
            start, mode, since_offset = 0, "whole", "whole"
        else:
            mode, since_offset = "since-offset", start
    else:
        start, mode, since_offset = 0, "whole", "whole"

    tail = read_records_from(data, start, limit=None)
    fallback = None
    if mode in ("since-offset", "offset") and len(tail) < 5:
        all_recs = read_records_from(data, 0, limit=None)
        tail = all_recs[-args.records:]
        fallback = (f"held-out tail had only {len(tail)} record(s) (<5); fell back to the "
                    f"last {args.records} whole records of the file — these MAY be "
                    f"partially in-sample (the trainer may have trained on them).")
    recs = tail[:args.records]
    if not recs:
        print(f"nothing to score: no complete records at/after offset {start} "
              f"in {data.name} (file may not have grown past the frontier yet).")
        return 0

    # ---- build sequences (reuse the real store/replay code) --------------- #
    built, skipped = [], 0
    all_target_ids = []
    for rec in recs:
        seq = replay.seq_from_record(rec, tk, max_ctx=args.max_ctx, max_targets=args.max_targets)
        if seq is None:
            skipped += 1
            continue
        annotate(seq)
        built.append((rec, seq))
        all_target_ids.extend(t["id"] for t in seq["targets"])
    if not built:
        print(f"no usable sequences ({skipped} skipped) — records may be 0-token / "
              f"error / abort, or tokenization failed.")
        return 0

    # baseline token = most-frequent sampled target token in the scored set
    from collections import Counter
    counts = Counter(all_target_ids)
    baseline_token, baseline_freq = counts.most_common(1)[0]

    # ---- score (one forward pass per record) ------------------------------ #
    per, slow = [], []
    for i, (rec, seq) in enumerate(built):
        t0 = time.time()
        p = score_sequence(model, seq, device, baseline_token, use_amp)
        p["ts"] = rec.get("ts")
        p["dt"] = time.time() - t0
        per.append(p)
        if p["dt"] > 60:
            slow.append((rec.get("ts"), p["n"], p["dt"]))
        if args.per_record:
            print(f"  [{i + 1}/{len(built)}] {str(p['ts'])[11:23]}  "
                  f"agree={_div(p['agree_num'], p['agree_den']):.3f} "
                  f"kl={p['kl_total'] / p['n']:.3f} intent={p['intent_pred']:<7s}"
                  f"({p['intent_label']}) {p['dt']:.1f}s", flush=True)
        # big tensors (logits/pos_logits) were local to score_sequence and are
        # released on return; only python scalars persist in `per`.

    ag = aggregate(per, len(per))

    # ---- report ----------------------------------------------------------- #
    run_time = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    vs_base = (ag["top1_agree"] - ag["baseline_top1_qwen"]) \
        if (ag["top1_agree"] is not None and ag["baseline_top1_qwen"] is not None) else None
    # honest note: how many scored records predate the checkpoint save
    ck_epoch = ckpt_path.stat().st_mtime
    pre_ckpt = sum(1 for r, _ in built if _parse_ts(r.get("ts")) is not None
                   and _parse_ts(r.get("ts")) <= ck_epoch)

    if args.json:
        out = {
            "run_time": run_time, "device": str(device), "ckpt_step": ckpt_step,
            "ckpt_mtime": ckpt_mtime, "source": data.name, "mode": mode,
            "since_offset": since_offset, "n_records": ag["n_records"],
            "n_skipped": skipped, "n_positions": ag["n_positions"],
            "fallback": fallback, "baseline_token": baseline_token,
            "baseline_token_freq": baseline_freq,
            "vs_baseline": vs_base, "records_before_ckpt_save": pre_ckpt,
            "metrics": ag,
            "per_record": per if args.per_record else None,
        }
        print(json.dumps(out, indent=2))
        row = _csv_row(run_time, ckpt_step, data.name, since_offset, ag)
        write_csv(row, config.DATA_DIR / "eval_scores.csv")
        return 0

    print("=" * 76)
    print("MindTwin held-out scorecard")
    print("=" * 76)
    print(f"device        : {device}   (inference only, no_grad)")
    print(f"checkpoint    : step {ckpt_step}  saved {ckpt_mtime}  "
          f"({ckpt_path.name}, {ckpt_path.stat().st_size / 1e9:.2f} GB)")
    print(f"source        : {data.name}   mode={mode}")
    if mode != "whole":
        print(f"held-out tail : records at/after byte offset {since_offset} "
              f"(= the tap traffic the online trainer has NOT consumed yet)")
    print(f"records       : {ag['n_records']} scored, {skipped} skipped"
          f"{'  ' + str(fallback) if fallback else ''}")
    if built:
        print(f"window span   : {str(built[0][0].get('ts'))[11:23]} -> "
              f"{str(built[-1][0].get('ts'))[11:23]}  (ts)")
    if pre_ckpt and mode == "since-offset":
        print(f"NOTE          : {pre_ckpt}/{ag['n_records']} scored records were "
              f"captured BEFORE the checkpoint save ({ckpt_mtime}) — they may be "
              f"partially in-sample at the weight level (reader-level held-out, "
              f"not strictly unseen).")
    print("-" * 76)
    print(f"n_positions   : {ag['n_positions']:,}")
    print(f"top1_agree    : {_fmt(ag['top1_agree'], pct=True)}   "
          f"(twin full-vocab argmax == Qwen SAMPLED token  [== train-log def])")
    print(f"  obvious     : {_fmt(ag['top1_agree_obvious'], pct=True)}   "
          f"(Qwen top-1 p >= 0.5,  n={sum(p['obv_den'] for p in per):,} positions)")
    print(f"  branchy     : {_fmt(ag['top1_agree_branchy'], pct=True)}   "
          f"(Qwen top-1 p <  0.5,  n={sum(p['brn_den'] for p in per):,} positions)")
    print(f"  vs top-1    : {_fmt(ag['top1_agree_vs_topk'], pct=True)}   "
          f"(== Qwen top-20 argmax — secondary)")
    print(f"KL            : {ag['kl']:.3f} nats   (twin || Qwen top-20, stable other-bucket)")
    print(f"CE            : {ag['ce']:.3f} nats   (vs sampled token)")
    base_tok_text = _token_text(tk, baseline_token)
    print(f"baseline_top1 : mode token {baseline_token} {base_tok_text} "
          f"(freq {baseline_freq}/{ag['n_positions']:,} = {_fmt(baseline_freq / max(1, ag['n_positions']), pct=True)})")
    print(f"  Qwen top-1  : {_fmt(ag['baseline_top1_qwen'], pct=True)} of positions == mode")
    print(f"  twin top-1  : {_fmt(ag['baseline_top1_twin'], pct=True)} of positions == mode")
    print(f"vs baseline   : twin top1_agree {_fmt(ag['top1_agree'], pct=True)} "
          f"- baseline_top1_qwen {_fmt(ag['baseline_top1_qwen'], pct=True)} "
          f"= {_fmt(vs_base, pct=True)}")
    print("-" * 76)
    print(f"intent_acc    : {_fmt(ag['intent_acc'], pct=True)}   "
          f"(twin label == replay.py heuristic label)")
    print(f"conf          : corr={_fmt(ag['conf_corr'])}  mae={_fmt(ag['conf_mae'])}   "
          f"(twin conf vs mean exp(lp) label)")
    print(f"effort        : corr={_fmt(ag['effort_corr'])}   "
          f"(twin effort vs log1p(reasoning tokens) label)")
    print("-" * 76)
    if slow:
        print(f"SLOW RECORDS  : {len(slow)} record(s) > 60s "
              f"(positions capped at max_targets={args.max_targets}):")
        for ts, nn, dt in slow:
            print(f"   {str(ts)[11:23]}  n={nn}  {dt:.1f}s")
    print(f"wall time     : {(time.time() - t_start) / 60.0:.1f} min "
          f"({ag['n_records']} records, {device})")

    row = _csv_row(run_time, ckpt_step, data.name, since_offset, ag)
    csv_path = config.DATA_DIR / "eval_scores.csv"
    write_csv(row, csv_path)
    print(f"logged        : {csv_path}")
    return 0


def _csv_row(run_time, ckpt_step, source, since_offset, ag):
    def f(x, nd=4):
        return "" if x is None else f"{x:.{nd}f}"
    return [
        run_time, ckpt_step if ckpt_step is not None else "", source,
        since_offset, ag["n_records"], ag["n_positions"],
        f(ag["top1_agree"]), f(ag["top1_agree_obvious"]), f(ag["top1_agree_branchy"]),
        f(ag["kl"], 4), f(ag["ce"], 4),
        f(ag["baseline_top1_qwen"]), f(ag["baseline_top1_twin"]),
        f(ag["intent_acc"]), f(ag["conf_corr"]), f(ag["conf_mae"]),
        f(ag["effort_corr"]),
    ]


def _parse_ts(ts):
    """UTC epoch seconds for a record ts like '2026-11-16T11:01:01+0000'."""
    if not ts:
        return None
    try:
        return datetime.strptime(ts[:19], "%Y-%m-%dT%H:%M:%S") \
            .replace(tzinfo=timezone.utc).timestamp()
    except Exception:
        return None


def _token_text(tk, tok_id):
    try:
        return repr(tk.decode([int(tok_id)]))
    except Exception:
        return ""


def selftest(args):
    """Run the real train.py::sequence_loss on one record; compare to the port."""
    device = select_device(args.device)
    ckpt_path = Path(args.ckpt)
    model, ck = load_checkpoint(ckpt_path, device)
    use_amp = device.type == "cuda"
    tk = replay.load_tokenizer()
    data = Path(args.data)
    recs = read_records_from(data, 0, limit=10)
    seq = None
    for r in recs:
        s = replay.seq_from_record(r, tk, max_ctx=args.max_ctx, max_targets=args.max_targets)
        if s is not None:
            seq = annotate(s)
            break
    if seq is None:
        print("no usable record for selftest")
        return 1
    import copy
    # train.py::sequence_loss calls torch.nullcontext() on the CPU path, which
    # does not exist in this torch build (the online trainer only ever runs the
    # CUDA autocast branch). Patch it in for the reference call, then restore.
    _had = hasattr(torch, "nullcontext")
    if not _had:
        torch.nullcontext = contextlib.nullcontext
    try:
        with torch.no_grad():
            _, ref = sequence_loss(model, copy.deepcopy(seq), device, use_amp)
    finally:
        if not _had:
            delattr(torch, "nullcontext")
    mine = score_sequence(model, seq, device, baseline_token=0, use_amp=use_amp)
    mine_kl = mine["kl_total"] / mine["n"]
    diffs = {
        "kl": abs(mine_kl - ref["kl"]),
        "ce": abs(mine["ce"] - ref["ce"]),
        "agree": abs(_div(mine["agree_num"], mine["agree_den"]) - ref["agree"]),
    }
    print(f"selftest on {len(seq['targets'])} target positions (device={device}):")
    for k, d in diffs.items():
        print(f"  {k:6s}: |port - train.py| = {d:.3e}  "
              f"{'OK' if d < 1e-3 else 'DRIFT!'}")
    ok = all(d < 1e-3 for d in diffs.values())
    print("PASS: port matches twin/train.py::sequence_loss" if ok
          else "FAIL: port diverges from twin/train.py::sequence_loss — do not use")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(
        description="MindTwin held-out scorecard (inference only, CPU by default).")
    ap.add_argument("--data", default=None,
                    help="tap JSONL to score (default: today's data/tap_YYYY-MM-DD.jsonl)")
    ap.add_argument("--since-offset", action="store_true",
                    help="score only records at/after the offsets.json frontier "
                         "(the traffic the online trainer has not consumed yet)")
    ap.add_argument("--offset", type=int, default=None,
                    help="explicit byte offset to start at (overrides --since-offset)")
    ap.add_argument("--records", type=int, default=25,
                    help="max records to score (default 25)")
    ap.add_argument("--max-targets", type=int, default=2048,
                    help="windowing: max targets per record (trainer default 2048)")
    ap.add_argument("--max-ctx", type=int, default=4096,
                    help="windowing: context budget (trainer default 4096)")
    ap.add_argument("--ckpt", default=str(config.CKPT_DIR / "latest.pt"),
                    help="checkpoint path (default twin/ckpt/latest.pt)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"],
                    help="CPU by default (the GPU is shared with vLLM + the trainer)")
    ap.add_argument("--per-record", action="store_true",
                    help="print a per-record line as it scores")
    ap.add_argument("--json", action="store_true", help="emit a single JSON object")
    ap.add_argument("--selftest", action="store_true",
                    help="verify the loss port against train.py::sequence_loss, then exit")
    args = ap.parse_args()

    if args.data is None:
        args.data = str(config.DATA_DIR / f"tap_{time.strftime('%Y-%m-%d')}.jsonl")

    if args.selftest:
        raise SystemExit(selftest(args))
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
