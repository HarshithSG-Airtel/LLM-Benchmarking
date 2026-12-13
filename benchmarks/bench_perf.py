#!/usr/bin/env python3
"""
TTFT / Throughput performance benchmarking for vLLM-served models.

Outputs results to eval_results/TTFT/Throughput Profiling/{model}/i{in}_o{out}/

Usage:
    python benchmarks/bench_perf.py --model Ornith-1.0-35B \\
        --api-url http://host:4100/v1 --api-key <key> \\
        --input-len 512 --output-len 512 --num-prompts 100 \\
        --request-rates 1,2,4,8,16,32,64,128,256,512
"""

import argparse
import json
import math
import os
import random
import string
import threading
import time
from datetime import datetime
from queue import Queue


def generate_prompt(length: int) -> str:
    """Generate a random string of approximately `length` characters."""
    words = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog",
             "hello", "world", "test", "benchmark", "performance", "speed"]
    return " ".join(random.choices(words, k=length // 5))


def send_request(api_url: str, api_key: str, model: str, prompt: str,
                 output_len: int, request_id: str) -> dict:
    """Send one streaming request, return metrics dict."""
    url = f"{api_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": output_len,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,
    }

    result = {
        "success": False,
        "ttft_ms": 0.0,
        "tpot_ms": 0.0,
        "itl_ms": [],
        "total_latency_ms": 0.0,
        "output_tokens": 0,
        "prompt_tokens": 0,
        "error": "",
    }

    t0 = time.perf_counter()
    last_ts = t0
    first = True
    n_tokens = 0

    try:
        import requests
        with requests.post(url, json=payload, headers=headers,
                          stream=True, timeout=300) as resp:
            if resp.status_code != 200:
                result["error"] = f"HTTP {resp.status_code}"
                return result

            buffer = b""
            for chunk in resp.iter_content(chunk_size=8192):
                if not chunk:
                    continue
                buffer += chunk

                while b"\n\n" in buffer:
                    msg, buffer = buffer.split(b"\n\n", 1)
                    s = msg.decode("utf-8", errors="replace").strip()
                    if not s or s.startswith(":"):
                        continue
                    if not s.startswith("data: "):
                        continue
                    data_str = s[6:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    choices = data.get("choices", [])
                    if choices:
                        text = choices[0].get("delta", {}).get("content", "")
                        ts = time.perf_counter()
                        if first:
                            first = False
                            result["ttft_ms"] = (ts - t0) * 1000
                        else:
                            result["itl_ms"].append((ts - last_ts) * 1000)
                        last_ts = ts
                        n_tokens += 1

                    usage = data.get("usage", {})
                    if usage:
                        n_tokens = usage.get("completion_tokens", n_tokens)
                        result["prompt_tokens"] = usage.get("prompt_tokens", 0)

    except Exception as e:
        result["error"] = str(e)

    result["total_latency_ms"] = (time.perf_counter() - t0) * 1000
    result["output_tokens"] = n_tokens
    result["success"] = not first and not result["error"]
    if n_tokens > 1 and result["itl_ms"]:
        result["tpot_ms"] = sum(result["itl_ms"]) / len(result["itl_ms"])
    return result


def worker(task_queue: Queue, model: str, api_url: str, api_key: str,
           output_len: int, results: list, idx: int):
    """Worker thread: pop a prompt, send request, store result."""
    prompt = task_queue.get()
    r = send_request(api_url, api_key, model, prompt, output_len, f"bench-{idx}")
    results[idx] = r
    task_queue.task_done()


def run_scenario(model: str, api_url: str, api_key: str,
                 input_len: int, output_len: int, num_prompts: int,
                 request_rate: float) -> dict:
    """Run one scenario with threaded concurrent requests."""
    prompts = [generate_prompt(input_len) for _ in range(num_prompts)]

    task_queue = Queue()
    for p in prompts:
        task_queue.put(p)

    results = [None] * num_prompts

    threads = []
    interval = 1.0 / request_rate if request_rate != float("inf") else 0

    t_start = time.perf_counter()

    for i in range(num_prompts):
        if i > 0 and interval > 0:
            time.sleep(interval)
        t = threading.Thread(target=worker, args=(task_queue, model, api_url, api_key,
                                                   output_len, results, i))
        t.start()
        threads.append(t)

    for t in threads:
        t.join(timeout=300)

    t_end = time.perf_counter()

    ok = [r for r in results if r is not None and r["success"]]
    failed = num_prompts - len(ok)

    if not ok:
        return {
            "model": model, "input_len": input_len, "output_len": output_len,
            "num_prompts": num_prompts, "request_rate": request_rate if request_rate != float("inf") else "inf",
            "completed": 0, "failed": failed,
            "total_input": 0, "total_output": 0,
            "output_throughput": 0, "request_throughput": 0,
            "total_token_throughput": 0,
            "mean_ttft_ms": 0, "median_ttft_ms": 0,
            "mean_tpot_ms": 0, "median_tpot_ms": 0,
            "mean_itl_ms": 0, "median_itl_ms": 0,
            "mean_e2el_ms": 0, "median_e2el_ms": 0,
        }

    ttfts = [r["ttft_ms"] for r in ok]
    tpots = [r["tpot_ms"] for r in ok if r["tpot_ms"] > 0]
    itls = [itl for r in ok for itl in r["itl_ms"]]
    e2els = [r["total_latency_ms"] for r in ok]
    out_toks = [r["output_tokens"] for r in ok]
    in_toks = [r.get("prompt_tokens", input_len) for r in ok]

    total_out = sum(out_toks)
    total_in = sum(in_toks)
    dur = (sum(e2els) / 1000.0) / max(len(ok), 1)
    if dur < 0.001:
        dur = 0.001

    def m(lst):
        return sum(lst) / len(lst) if lst else 0

    def med(lst):
        if not lst:
            return 0
        s = sorted(lst)
        n = len(s)
        return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2

    return {
        "model": model, "input_len": input_len, "output_len": output_len,
        "num_prompts": num_prompts, "request_rate": request_rate if request_rate != float("inf") else "inf",
        "completed": len(ok), "failed": failed,
        "total_input": total_in, "total_output": total_out,
        "output_throughput": total_out / dur, "request_throughput": len(ok) / dur,
        "total_token_throughput": (total_in + total_out) / dur,
        "mean_ttft_ms": m(ttfts), "median_ttft_ms": med(ttfts),
        "mean_tpot_ms": m(tpots), "median_tpot_ms": med(tpots),
        "mean_itl_ms": m(itls), "median_itl_ms": med(itls),
        "mean_e2el_ms": m(e2els), "median_e2el_ms": med(e2els),
    }


def main():
    p = argparse.ArgumentParser(description="TTFT/Throughput Performance Benchmark")
    p.add_argument("--model", required=True, help="Model name")
    p.add_argument("--api-url", required=True, help="vLLM API URL")
    p.add_argument("--api-key", required=True, help="API key")
    p.add_argument("--input-len", type=int, default=512, help="Input token length")
    p.add_argument("--output-len", type=int, default=512, help="Output token length")
    p.add_argument("--num-prompts", type=int, default=100,
                   help="Minimum number of requests per scenario (high rates auto-scale up)")
    p.add_argument("--sustain-seconds", type=float, default=2.0,
                   help="Seconds each request rate is sustained; a scenario uses "
                        "max(num-prompts, ceil(rate*sustain-seconds)) requests")
    p.add_argument("--request-rates", default="1,2,4,8,16,32,64,128,256,512",
                   help="Comma-separated request rates in req/s")
    p.add_argument("--output-dir", default="eval_results/", help="Base output directory")
    p.add_argument("--timestamp", type=str, default=None, help="timestamp for output directory (optional, uses datetime.now() if not provided)")
    args = p.parse_args()

    rates = [float(x) for x in args.request_rates.split(",")]
    input_lens = [args.input_len]
    output_lens = [args.output_len]
    # Model names may contain '/' (HF org prefix) or other path-hostile chars;
    # sanitize for filesystem use (API calls keep the raw name).
    safe_model = args.model.replace("/", "_").replace(":", "_").replace(" ", "_")

    # Standard output directory: eval_results/TTFT/Throughput Profiling/{run_name}/
    # When --timestamp is provided (orchestrated runs) it is the full BENCH_NAME
    # (TIMESTAMP_command_MODEL) and already contains the model -> use it as-is.
    # Standalone runs keep the traditional {model}_{timestamp}.
    if args.timestamp:
        run_name = args.timestamp
    else:
        run_name = f"{safe_model}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    benchmark_dir = os.path.join(args.output_dir, "TTFT", "Throughput Profiling", run_name)
    os.makedirs(benchmark_dir, exist_ok=True)

    # Collect all results for metadata
    all_metrics_list = []
    console_logs = []
    t_start_total = time.time()

    print(f"\n=== TTFT/Throughput Performance Profile ===")
    print(f"  Model:          {args.model}")
    print(f"  API URL:        {args.api_url}")
    print(f"  Input lengths:  {input_lens}")
    print(f"  Output lengths: {output_lens}")
    print(f"  Request rates:  {rates} req/s")
    print(f"  Num prompts:    {args.num_prompts} min/scenario "
          f"(auto-scales to ceil(rate * {args.sustain_seconds}s) for high rates)")
    print(f"  Output dir:     {benchmark_dir}")
    console_logs.append(f"Model: {args.model}")
    console_logs.append(f"API URL: {args.api_url}")
    console_logs.append(f"Input lengths: {input_lens}")
    console_logs.append(f"Output lengths: {output_lens}")
    console_logs.append(f"Request rates: {rates} req/s")
    console_logs.append(f"Num prompts: {args.num_prompts} min/scenario "
                        f"(sustain {args.sustain_seconds}s)")
    print()

    scenario_count = 0
    total_scenarios = len(input_lens) * len(output_lens) * len(rates)
    for il in input_lens:
        for ol in output_lens:
            for rate in rates:
                scenario_count += 1
                label = f"{safe_model}_i{il}_o{ol}_r{rate}"
                sdir = os.path.join(benchmark_dir, f"i{il}_o{ol}")
                os.makedirs(sdir, exist_ok=True)
                n_prompts = max(args.num_prompts, math.ceil(rate * args.sustain_seconds))

                print(f"\n{'=' * 60}")
                print(f"  [{scenario_count}/{total_scenarios}] {label}")
                print(f"  Requests: {n_prompts} | Rate: {rate} req/s")
                print(f"{'=' * 60}")
                console_logs.append(f"--- {label} ---")

                try:
                    t_start = time.perf_counter()
                    metrics = run_scenario(args.model, args.api_url, args.api_key,
                                           il, ol, n_prompts, rate)
                    elapsed = time.perf_counter() - t_start

                    metrics["label"] = label
                    metrics["scenario_dir"] = sdir

                    # Save JSON
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    jpath = os.path.join(sdir, f"{label}_{ts}.json")
                    with open(jpath, "w") as f:
                        json.dump({k: v for k, v in metrics.items() if k != "itl_ms"}, f, indent=2)

                    all_metrics_list.append(metrics)

                    print(f"\n  >> Rate {rate} req/s | TTFT: {metrics['mean_ttft_ms']:.1f}ms "
                          f"| Median: {metrics['median_ttft_ms']:.1f}ms")
                    print(f"     Throughput: {metrics['output_throughput']:.1f} tok/s "
                          f"| Requests: {metrics['request_throughput']:.2f} req/s")
                    if metrics["mean_tpot_ms"] > 0:
                        print(f"     TPOT: {metrics['mean_tpot_ms']:.2f}ms")
                    if metrics["mean_itl_ms"] > 0:
                        print(f"     ITL: {metrics['mean_itl_ms']:.2f}ms")
                    print(f"     E2E Latency: {metrics['mean_e2el_ms']:.1f}ms "
                          f"(median: {metrics['median_e2el_ms']:.1f}ms)")
                    print(f"     Completed: {metrics['completed']}/{n_prompts} "
                          f"({metrics['failed']} failed) in {elapsed:.1f}s")
                    console_logs.append(f"Rate {rate}: TTFT={metrics['mean_ttft_ms']:.1f}ms "
                                        f"Throughput={metrics['output_throughput']:.1f} tok/s "
                                        f"Completed={metrics['completed']}/{n_prompts}")

                except Exception as e:
                    print(f"\n  ERROR at rate {rate} req/s: {e}")
                    import traceback
                    traceback.print_exc()
                    console_logs.append(f"Rate {rate}: ERROR - {e}")

    # Summary table
    print(f"\n{'=' * 60}")
    print(f"  SUMMARY TABLE — Mean TTFT (ms)")
    print(f"{'=' * 60}")

    header = f"{'Rate':<10}"
    for ol in output_lens:
        header += f"  i{input_lens[0]}->o{ol:<5}"
    print(header)
    print("-" * len(header))

    for rate in rates:
        row = f"{rate:<10.1f}"
        for ol in output_lens:
            m = next((r for r in all_metrics_list
                      if r.get("request_rate") == rate
                      and r.get("output_len") == ol
                      and r.get("input_len") == input_lens[0]
                      and r.get("completed", 0) > 0), None)
            row += f" {m['mean_ttft_ms']:>8.1f}" if m else " {'ERR':>8}"
        print(row)

    # Create metadata
    from shared_utils import create_metadata
    params = {
        "model": args.model,
        "api_url": args.api_url,
        "input_len": str(args.input_len),
        "output_len": str(args.output_len),
        "num_prompts": str(args.num_prompts),
        "sustain_seconds": str(args.sustain_seconds),
        "prompt_sizing": "max(num_prompts, ceil(rate * sustain_seconds)) per scenario",
        "request_rates": args.request_rates,
        "timestamp": args.timestamp,
    }

    # Aggregate metrics for metadata
    agg_metrics = {}
    for rate in rates:
        m = next((r for r in all_metrics_list
                  if r.get("request_rate") == rate
                  and r.get("completed", 0) > 0), None)
        if m:
            agg_metrics[f"rate_{rate}"] = {
                "mean_ttft_ms": m["mean_ttft_ms"],
                "output_throughput": m["output_throughput"],
                "completed": m["completed"],
            }

    create_metadata(benchmark_dir, "TTFT/Throughput Profiling", params,
                    results=agg_metrics,
                    console_logs=console_logs,
                    extra={
                        "input_lens": str(input_lens),
                        "output_lens": str(output_lens),
                        "note": "Custom TTFT benchmark (not NVIDIA GenAI-Perf)",
                    })

    # Calculate and display total elapsed time
    elapsed_total = time.time() - t_start_total
    minutes, seconds = divmod(int(elapsed_total), 60)
    print(f"\nTotal time: {minutes}m {seconds}s")
    print(f"\nResults saved to: {benchmark_dir}/")
    print(f"Metadata: {os.path.join(benchmark_dir, 'benchmark_metadata.txt')}")
    print("Done.")


if __name__ == "__main__":
    main()