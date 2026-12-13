"""llmbench CLI.

  llmbench doctor  [--model KEY]                 check server, data, sandbox, disk
  llmbench fetch   [NAME ...]                    (re)download datasets into the cache
  llmbench run     --model KEY [--suite core] [--only a,b] [--resume RUN_ID] [--base-url URL]
  llmbench list                                  list runs
  llmbench report  [--suite core]                results/scorecard.{md,xlsx} (latest run per model)
  llmbench compare BASE NEW                      gains/losses with paired 95% CIs
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
import time
import traceback

from llmbench import __version__
from llmbench.config import load_model, load_suite
from llmbench.store import Run, git_sha, iter_runs, new_run_id


def _env_local() -> None:
    """Pick up VLLM_API_KEY etc. from .env.local (gitignored) without printing them."""
    import os
    from llmbench.paths import REPO
    p = REPO / ".env.local"
    if p.exists():
        for line in p.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip().removeprefix("export ").strip(), v.strip().strip("'\""))


# ----------------------------------------------------------------------------- run
async def _run(args) -> int:
    from llmbench.client import Client
    from llmbench.runners import REGISTRY

    model = load_model(args.model, args.base_url)
    suite = load_suite(args.suite)
    only = [b.strip() for b in args.only.split(",")] if args.only else None
    benches = [b for b in suite if not only or b in only]
    unknown = [b for b in benches if b not in REGISTRY]
    if unknown:
        raise SystemExit(f"unknown benches {unknown}")

    run = Run(args.resume) if args.resume else Run(new_run_id(model.key, args.suite))
    client = Client(model)
    try:
        info = await client.health()
    except Exception as e:
        print(f"[llmbench] server check failed: {e}", file=sys.stderr)
        return 2
    if not args.resume:
        run.update_meta(run_id=run.id, model_key=model.key, served_name=model.served_name,
                        base_url=model.base_url, suite=args.suite, suite_cfg=suite, git=git_sha(),
                        llmbench=__version__, started=time.strftime("%F %T"), server=info,
                        model_cfg={k: v for k, v in model.__dict__.items() if k != "api_key"})
    print(f"[llmbench] run {run.id}\n  model={model.served_name} ({info.get('root')}) suite={args.suite} "
          f"benches={benches}", flush=True)

    failed = []
    for name in benches:
        bench = REGISTRY[name](suite.get(name) or {})
        timeout = float((suite.get(name) or {}).get("timeout_min", 24 * 60)) * 60
        print(f"\n=== {name} ({bench.field}) ===", flush=True)
        try:
            await client.health()     # server still up and still the same model?
            rows = await asyncio.wait_for(bench.run(client, run, model), timeout=timeout)
            run.put_metrics(name, rows)
            head = rows[0]
            print(f"  -> {head['metric']}={head['value']:.4f} status={head.get('status')} "
                  f"n={head.get('n')} errors={head.get('n_errors')} truncated%={head.get('truncated_pct')}",
                  flush=True)
            if head.get("status") != "ok":
                failed.append(name)
        except Exception as e:
            failed.append(name)
            run.put_metrics(name, [{"bench": name, "field": bench.field, "metric": bench.primary,
                                    "primary": True, "value": None, "status": "FAILED",
                                    "error": f"{type(e).__name__}: {e}"}])
            print(f"  !! {name} FAILED: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
    await client.aclose()
    run.update_meta(finished=time.strftime("%F %T"), failed=failed)
    print(f"\n[llmbench] done: {run.dir}\n  failed/invalid: {failed or 'none'}")
    return 1 if failed else 0


# ----------------------------------------------------------------------------- doctor
def _doctor(args) -> int:
    from llmbench.paths import CACHE, DATA, RESULTS
    from llmbench.sandbox import _has_unshare
    ok = True

    def line(flag, msg):
        nonlocal ok
        ok &= flag
        print(f"  [{'ok' if flag else '!!'}] {msg}")

    print("llmbench doctor")
    for p in (RESULTS.parent, CACHE.parent):
        du = shutil.disk_usage(p)
        line(du.free > 5e9, f"{p}: {du.free / 1e9:.0f} GB free")
    line(CACHE.exists(), f"cache {CACHE} exists (run scripts/restore_cache.sh after a reboot)")
    for name in ["livecodebench", "mmlu_pro", "aime_2025", "ifeval", "gpqa"]:
        line((DATA / name).exists(), f"dataset {name}")
    line((CACHE / "pylib" / "langdetect").exists(), "IFEval deps in cache pylib")
    line(_has_unshare(), "sandbox network isolation (unshare -rn)")
    if args.model:
        from llmbench.client import Client
        m = load_model(args.model, args.base_url)

        async def chk():
            c = Client(m)
            try:
                info = await c.health()
                r = await c.chat([{"role": "user", "content": "Reply with the word OK."}], max_tokens=2048)
                return info, r
            finally:
                await c.aclose()
        try:
            info, r = asyncio.run(chk())
            line(True, f"server {m.base_url} serves {m.served_name} (root={info.get('root')}, "
                       f"max_model_len={info.get('max_model_len')})")
            line(not r.error and bool(r.content), f"chat ok: content={r.content[:40]!r} "
                                                   f"reasoning_chars={r.reasoning_chars} finish={r.finish_reason}")
            if info.get("max_model_len") and info["max_model_len"] < m.context_len:
                line(False, f"models.yaml context_len {m.context_len} > server max_model_len {info['max_model_len']}")
        except Exception as e:
            line(False, f"server: {e}")
    return 0 if ok else 1


# ----------------------------------------------------------------------------- misc
def _list(_args) -> int:
    for r in iter_runs():
        m = r.meta()
        mets = r.metrics()
        bad = [x["bench"] for x in mets if x.get("primary") and x.get("status") != "ok"]
        print(f"{r.id:60s} {m.get('served_name', ''):32s} benches={len([x for x in mets if x.get('primary')])}"
              f"{'  NOT-OK: ' + ','.join(bad) if bad else ''}")
    return 0


def main(argv=None) -> int:
    _env_local()
    ap = argparse.ArgumentParser(prog="llmbench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run"); p.add_argument("--model", required=True); p.add_argument("--suite", default="core")
    p.add_argument("--only"); p.add_argument("--resume"); p.add_argument("--base-url")
    p = sub.add_parser("doctor"); p.add_argument("--model"); p.add_argument("--base-url")
    p = sub.add_parser("fetch"); p.add_argument("names", nargs="*")
    sub.add_parser("list")
    p = sub.add_parser("report"); p.add_argument("--suite", default="core"); p.add_argument("--baseline")
    p = sub.add_parser("compare"); p.add_argument("base"); p.add_argument("new")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return asyncio.run(_run(a))
    if a.cmd == "doctor":
        return _doctor(a)
    if a.cmd == "fetch":
        from llmbench.fetch import fetch_all
        fetch_all(a.names or None)
        return 0
    if a.cmd == "list":
        return _list(a)
    if a.cmd == "report":
        from llmbench.report import write_report
        print(write_report(a.suite, a.baseline))
        return 0
    if a.cmd == "compare":
        from llmbench.report import compare
        print(compare(a.base, a.new))
        return 0
    return 1
