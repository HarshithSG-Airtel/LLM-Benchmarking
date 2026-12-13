#!/usr/bin/env python3
"""Fail a BFCL run when too many result entries are inference errors.

BFCL records API failures (e.g. a dead vLLM server) as result entries containing
"Error during inference: ..." instead of aborting, so a dead server can produce a
run that looks 100% complete but is full of garbage. This guard scans a BFCL run
model directory and exits non-zero when the error share exceeds a threshold,
stopping the Makefile chain before the damage spreads.
"""

import argparse
import glob
import json
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True,
                        help="BFCL result dir for one model, e.g. eval_results/BFCL_V4/<run>/<model>")
    parser.add_argument("--max-error-rate", type=float, default=0.05,
                        help="Fail when more than this fraction of entries are inference errors (default 0.05)")
    args = parser.parse_args()

    files = sorted(glob.glob(args.model_dir + "/**/*_result.json", recursive=True))
    total = errors = 0
    first_error = None
    for path in files:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                total += 1
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                result = str(entry.get("result", ""))
                if result.startswith("Error during inference"):
                    errors += 1
                    if first_error is None:
                        first_error = result

    if total == 0:
        print("BFCL error guard: no result entries found under", args.model_dir)
        return 0

    rate = errors / total
    print(f"BFCL error guard: {errors}/{total} entries are inference errors ({rate:.1%})")
    if rate > args.max_error_rate:
        print("BFCL error guard FAILED: vLLM most likely died mid-run, or the server "
              "is rejecting requests (e.g. tool calling without "
              "--enable-auto-tool-choice --tool-call-parser). "
              "Check the vLLM server before continuing.", file=sys.stderr)
        if first_error:
            print(f"Sample error: {first_error[:400]}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
