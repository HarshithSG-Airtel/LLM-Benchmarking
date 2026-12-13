"""Scorecard + model comparison.

Field score = mean of the field's benchmark headline scores (all in [0,1]).
Composite   = weight-averaged field scores over the fields that were run; `coverage` says how
              much of the total weight that is. Compare composites only at equal coverage.
Benchmarks whose status is not "ok" (INVALID: >2% errors, or FAILED) are shown but excluded.
"""
from __future__ import annotations

import math
from pathlib import Path

from llmbench.config import load_fields
from llmbench.paths import REPO, RESULTS
from llmbench.stats import paired_delta_ci
from llmbench.store import Run, find_run, iter_runs


def _fmt(v, pct=True, nd=1):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    return f"{100 * v:.{nd}f}" if pct else f"{v:.{nd}f}"


def heads(run: Run) -> dict[str, dict]:
    return {m["bench"]: m for m in run.metrics() if m.get("primary")}


def field_scores(run: Run) -> dict:
    cfg = load_fields()
    fields = cfg["fields"]
    h = heads(run)
    fs = {}
    for f, spec in fields.items():
        vals = [h[b]["value"] for b in spec["benches"] if b in h and h[b].get("status") == "ok"
                and h[b].get("value") is not None]
        fs[f] = sum(vals) / len(vals) if vals else None

    def composite(keys):
        tot = sum(fields[k]["weight"] for k in keys)
        got = [(fields[k]["weight"], fs[k]) for k in keys if fs[k] is not None]
        w = sum(x for x, _ in got)
        return (sum(x * v for x, v in got) / w if w else None), (w / tot if tot else 0)

    comp, cov = composite(list(fields))
    code, ccov = composite(cfg["coding_fields"])
    return {"fields": fs, "composite": comp, "coverage": cov, "coding": code, "coding_coverage": ccov}


def latest_runs(suite: str) -> list[Run]:
    best: dict[str, Run] = {}
    for r in iter_runs():
        m = r.meta()
        if m.get("suite") == suite and r.metrics():
            best[m["model_key"]] = r          # iter_runs is time-sorted -> last wins
    return list(best.values())


def write_report(suite: str = "core", baseline: str | None = None) -> str:
    runs = latest_runs(suite)
    if not runs:
        return f"no runs for suite {suite!r}"
    fields = load_fields()["fields"]
    benches = [b for spec in fields.values() for b in spec["benches"]]
    lines = [f"# llmbench scorecard: suite `{suite}`", "",
             "Scores are 0-100. Composite/coding = weighted means over fields that ran (coverage shown). "
             "Benchmarks with status != ok are excluded from field scores.", ""]
    hdr = ["model", "composite", "coverage", "coding", *[fields[f]["label"] for f in fields]]
    lines += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    rows_x = []
    for r in sorted(runs, key=lambda r: -(field_scores(r)["composite"] or 0)):
        fs = field_scores(r)
        cells = [r.meta()["model_key"], _fmt(fs["composite"]), f"{100 * fs['coverage']:.0f}%", _fmt(fs["coding"]),
                 *[_fmt(fs["fields"][f]) for f in fields]]
        lines.append("| " + " | ".join(cells) + " |")
        rows_x.append((r, fs))
    lines += ["", "## Benchmarks (headline metric, 95% CI, truncation, errors)", ""]
    hdr2 = ["model", *benches, "perf: out tok/s"]
    lines += ["| " + " | ".join(hdr2) + " |", "|" + "---|" * len(hdr2)]
    for r, _ in rows_x:
        h = heads(r)
        cells = [r.meta()["model_key"]]
        for b in benches:
            m = h.get(b)
            if not m:
                cells.append("–")
            elif m.get("status") != "ok":
                cells.append(f"**{m.get('status')}**")
            else:
                ci = (f" [{_fmt(m['ci_low'])}–{_fmt(m['ci_high'])}]" if m.get("ci_low") is not None else "")
                warn = f" ⚠trunc {m['truncated_pct']}%" if (m.get("truncated_pct") or 0) >= 5 else ""
                cells.append(f"{_fmt(m['value'])}{ci}{warn}")
        p = h.get("perf")
        cells.append(_fmt(p["value"], pct=False, nd=0) if p and p.get("value") is not None else "–")
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Runs: " + ", ".join(f"`{r.id}`" for r, _ in rows_x)]
    md = "\n".join(lines) + "\n"
    out_md = RESULTS / f"scorecard_{suite}.md"
    out_md.write_text(md)
    xlsx = _write_xlsx(suite, rows_x, fields, benches)
    extra = ""
    if baseline:
        base = find_run(baseline)
        extra = "\n".join("\n" + compare(base.id, r.id) for r, _ in rows_x if r.id != base.id)
    return md + f"\nwrote {out_md} and {xlsx}\n" + extra


def _write_xlsx(suite, rows_x, fields, benches) -> Path:
    from openpyxl import Workbook, load_workbook
    from openpyxl.styles import Font
    wb = Workbook()
    ws = wb.active
    ws.title = "Scorecard"
    ws.append(["model", "composite", "coverage", "coding", *[fields[f]["label"] for f in fields], "run_id"])
    for r, fs in rows_x:
        ws.append([r.meta()["model_key"], _num(fs["composite"]), round(fs["coverage"], 2), _num(fs["coding"]),
                   *[_num(fs["fields"][f]) for f in fields], r.id])
    ws2 = wb.create_sheet("Metrics")
    cols = ["model", "bench", "field", "metric", "value", "ci_low", "ci_high", "n", "n_errors",
            "truncated_pct", "status", "mean_completion_tokens", "wall_min"]
    ws2.append(cols)
    for r, _ in rows_x:
        for m in r.metrics():
            ws2.append([r.meta()["model_key"]] + [m.get(c) if not isinstance(m.get(c), (list, dict)) else str(m.get(c))
                                                 for c in cols[1:]])
    for s in (ws, ws2):
        for c in s[1]:
            c.font = Font(bold=True)
    # legacy numbers from the old, manually filled workbook (pre-Dec-2026 harness; known bugs)
    old = REPO / "LLM Benchmarks.xlsx"
    if old.exists():
        ws3 = wb.create_sheet("Legacy (old harness)")
        ws3.append(["Copied from LLM Benchmarks.xlsx. Only MMLU-Pro and BFCL non-agentic rows were judged "
                    "plausible; GPQA/HELMET/MM-Telco/TTFT values there were affected by scoring bugs."])
        src = load_workbook(old, data_only=True)
        for name in ("MMLU-Pro", "BFCL-V4"):
            if name in src.sheetnames:
                ws3.append([])
                ws3.append([f"== {name} =="])
                for row in src[name].iter_rows(values_only=True):
                    ws3.append(list(row))
    out = RESULTS / f"scorecard_{suite}.xlsx"
    wb.save(out)
    return out


def _num(v):
    return None if v is None else round(100 * v, 2)


def compare(base_spec: str, new_spec: str) -> str:
    a, b = find_run(base_spec), find_run(new_spec)
    ha, hb = heads(a), heads(b)
    lines = [f"## {b.meta().get('model_key')}  vs  baseline {a.meta().get('model_key')}",
             f"(`{b.id}` vs `{a.id}`)", "",
             "| bench | baseline | new | Δ (pts) | 95% CI (paired) | verdict |", "|---|---|---|---|---|---|"]
    for bench in sorted(set(ha) & set(hb)):
        ma, mb = ha[bench], hb[bench]
        if ma.get("value") is None or mb.get("value") is None:
            lines.append(f"| {bench} | {ma.get('status')} | {mb.get('status')} | – | – | not comparable |")
            continue
        if bench == "perf":
            d = mb["value"] - ma["value"]
            lines.append(f"| perf (out tok/s) | {ma['value']:.0f} | {mb['value']:.0f} | {d:+.0f} | – | "
                         f"{'faster' if d > 0 else 'slower' if d < 0 else 'same'} |")
            continue
        sa = {k: float(v["score"]) for k, v in a.load_samples(bench).items()}
        sb = {k: float(v["score"]) for k, v in b.load_samples(bench).items()}
        pd = paired_delta_ci(sa, sb)
        d = mb["value"] - ma["value"]
        if pd:
            _, lo, hi, n = pd
            verdict = "▲ better" if lo > 0 else "▼ worse" if hi < 0 else "≈ no significant change"
            ci = f"[{100 * lo:+.1f}, {100 * hi:+.1f}] (n={n})"
        else:
            shared = len(set(sa) & set(sb))
            verdict, ci = (f"too few shared samples for a CI (n={shared})", "–")
        bad = " ⚠status" if ma.get("status") != "ok" or mb.get("status") != "ok" else ""
        lines.append(f"| {bench} | {_fmt(ma['value'])} | {_fmt(mb['value'])} | {100 * d:+.1f} | {ci} | {verdict}{bad} |")
    fa, fb = field_scores(a), field_scores(b)
    lines += ["", "| field | baseline | new | Δ |", "|---|---|---|---|"]
    for f, v in fa["fields"].items():
        w = fb["fields"][f]
        if v is not None or w is not None:
            dd = f"{100 * (w - v):+.1f}" if v is not None and w is not None else "–"
            lines.append(f"| {f} | {_fmt(v)} | {_fmt(w)} | {dd} |")
    same_cov = abs(fa["coverage"] - fb["coverage"]) < 1e-9
    lines.append(f"| **composite** | {_fmt(fa['composite'])} | {_fmt(fb['composite'])} | "
                 f"{(f'{100 * (fb['composite'] - fa['composite']):+.1f}') if same_cov and fa['composite'] is not None and fb['composite'] is not None else 'coverage differs'} |")
    return "\n".join(lines)
