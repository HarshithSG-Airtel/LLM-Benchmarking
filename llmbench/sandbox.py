"""Run untrusted model-written Python in a subprocess.

Isolation (no Docker, no sudo): `unshare -rn` (no network, unprivileged user namespace) when
available, rlimits on memory / CPU / processes / file size, a throwaway cwd, a scrubbed env,
`python -I` (ignores user site + PYTHON* env). Good enough for benchmark code; not a security
boundary against a determined adversary.
"""
from __future__ import annotations

import os
import resource
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass

_UNSHARE = None


def _has_unshare() -> bool:
    global _UNSHARE
    if _UNSHARE is None:
        try:
            _UNSHARE = shutil.which("unshare") is not None and subprocess.run(
                ["unshare", "-rn", "true"], capture_output=True, timeout=10).returncode == 0
        except Exception:
            _UNSHARE = False
    return _UNSHARE


@dataclass
class ExecResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool


def run_python(code: str, stdin: str = "", timeout_s: float = 30, mem_mb: int = 4096,
               python: str = sys.executable) -> ExecResult:
    def limits():
        os.setsid()
        b = mem_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (b, b))
        cpu = int(timeout_s) + 5
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20))
        resource.setrlimit(resource.RLIMIT_NPROC, (512, 512))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    with tempfile.TemporaryDirectory(prefix="llmbench-sbx-") as d:
        path = os.path.join(d, "prog.py")
        with open(path, "w") as f:
            f.write(code)
        cmd = [python, "-I", path]
        if _has_unshare():
            cmd = ["unshare", "-rn"] + cmd
        env = {"PATH": "/usr/bin:/bin", "HOME": d, "TMPDIR": d, "LANG": "C.UTF-8",
               "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        try:
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 cwd=d, env=env, preexec_fn=limits, text=True, errors="replace")
        except OSError as e:
            return ExecResult(-1, "", f"spawn failed: {e}", False)
        try:
            out, err = p.communicate(stdin, timeout=timeout_s)
            return ExecResult(p.returncode, out, err[-4000:], False)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, 9)
            except ProcessLookupError:
                pass
            out, err = p.communicate()
            return ExecResult(-9, out or "", (err or "")[-4000:], True)
