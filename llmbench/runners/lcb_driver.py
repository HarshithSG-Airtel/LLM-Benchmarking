# Executed INSIDE the sandbox (python -I). Reads a JSON job from stdin, runs the model's code
# against all tests (stop at first failure), prints one result line prefixed by a marker.
# Mirrors LiveCodeBench's grader semantics: stdin/stdout programs compared line-by-line with a
# numeric-token fallback; functional (LeetCode) problems call Solution().<func>(*args).
import io, json, signal, sys
from decimal import Decimal, InvalidOperation

MARK = "@@LLMBENCH_RESULT@@"
PRELUDE = ("import sys, math, heapq, bisect, itertools, functools, collections, string, re, random\n"
           "from typing import *\nfrom collections import *\nfrom itertools import *\n"
           "from functools import *\nfrom heapq import *\nfrom bisect import *\nfrom math import *\n")
sys.setrecursionlimit(1 << 16)


class _TO(Exception):
    pass


def _alarm(*_):
    raise _TO()


signal.signal(signal.SIGALRM, _alarm)
REAL_OUT = sys.stdout
job = json.loads(sys.stdin.read())
tests, per_test = job["tests"], float(job.get("per_test_s", 6))


def done(status, passed, detail=""):
    REAL_OUT.write(MARK + json.dumps({"status": status, "passed": passed, "total": len(tests),
                                      "detail": str(detail)[:500]}) + "\n")
    REAL_OUT.flush()
    sys.exit(0)


def same_stdout(got: str, exp: str) -> bool:
    g = [l.strip() for l in got.strip().splitlines()]
    e = [l.strip() for l in exp.strip().splitlines()]
    if g == e:
        return True
    gt, et = " ".join(g).split(), " ".join(e).split()
    if len(gt) != len(et):
        return False
    for a, b in zip(gt, et):
        if a == b:
            continue
        try:
            if abs(Decimal(a) - Decimal(b)) > Decimal("1e-6") * max(Decimal(1), abs(Decimal(b))):
                return False
        except InvalidOperation:
            return False
    return True


src = PRELUDE + job["code"]
try:
    code = compile(src, "solution.py", "exec")
except SyntaxError as e:
    done("compile_error", 0, e)

if job["mode"] == "functional":
    g = {"__name__": "solution"}
    signal.setitimer(signal.ITIMER_REAL, per_test)
    try:
        exec(code, g)
        signal.setitimer(signal.ITIMER_REAL, 0)
        fn = getattr(g["Solution"](), job["func_name"])
    except _TO:
        done("timeout", 0, "import")
    except BaseException as e:
        signal.setitimer(signal.ITIMER_REAL, 0)
        done("runtime_error", 0, repr(e))
    for k, t in enumerate(tests):
        try:
            args = [json.loads(line) for line in t["input"].split("\n") if line.strip()]
            exp = json.loads(t["output"])
        except Exception as e:
            done("bad_test", k, repr(e))
        signal.setitimer(signal.ITIMER_REAL, per_test)
        try:
            res = fn(*args)
            signal.setitimer(signal.ITIMER_REAL, 0)
        except _TO:
            done("timeout", k)
        except BaseException as e:
            signal.setitimer(signal.ITIMER_REAL, 0)
            done("runtime_error", k, repr(e))
        try:
            res = json.loads(json.dumps(res))     # tuples -> lists, like the reference
        except Exception:
            pass
        if res != exp:
            done("wrong_answer", k, f"got {str(res)[:200]}")
    done("pass", len(tests))
else:
    for k, t in enumerate(tests):
        inp = io.TextIOWrapper(io.BytesIO(t["input"].encode()), encoding="utf-8")
        out_b = io.BytesIO()
        out = io.TextIOWrapper(out_b, encoding="utf-8", write_through=True)
        sys.stdin, sys.stdout = inp, out
        signal.setitimer(signal.ITIMER_REAL, per_test)
        status = None
        try:
            exec(code, {"__name__": "__main__"})
        except SystemExit:
            pass
        except _TO:
            status = "timeout"
        except BaseException as e:
            status = ("runtime_error", repr(e))
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            try:
                out.flush()
            except Exception:
                pass
            sys.stdin, sys.stdout = sys.__stdin__, REAL_OUT
        if status == "timeout":
            done("timeout", k)
        if status:
            done(status[0], k, status[1])
        if not same_stdout(out_b.getvalue().decode("utf-8", "replace"), t["output"]):
            done("wrong_answer", k)
    done("pass", len(tests))
