"""Async OpenAI-compatible chat client for vLLM.

Rules (each one fixes a bug class found in the old harness):
* Answers are read from `message.content` only. The vLLM reasoning parser puts thinking in
  `reasoning`/`reasoning_content`; we never score that (old GPQA/MM-Telco fell back to it).
* `finish_reason == "length"` is recorded as `truncated`, so truncation is visible in reports.
* Request failures are returned as `error` (bounded retries) and the caller counts them as
  wrong AND reports them; nothing is silently dropped from the denominator.
"""
from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Iterable, TypeVar

import httpx

from llmbench.config import ModelCfg

T = TypeVar("T")
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


@dataclass
class Completion:
    content: str = ""
    reasoning_chars: int = 0
    tool_calls: list = field(default_factory=list)
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    error: str | None = None

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"

    def to_json(self) -> dict:
        return {"content": self.content, "reasoning_chars": self.reasoning_chars,
                "tool_calls": self.tool_calls, "finish_reason": self.finish_reason,
                "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
                "latency_s": round(self.latency_s, 3), "error": self.error}


class Client:
    def __init__(self, model: ModelCfg, max_retries: int = 3):
        self.m = model
        self.max_retries = max_retries
        headers = {"Content-Type": "application/json"}
        if model.api_key:
            headers["Authorization"] = f"Bearer {model.api_key}"
        self._http = httpx.AsyncClient(base_url=model.base_url, headers=headers,
                                       timeout=httpx.Timeout(model.timeout_s, connect=30.0),
                                       limits=httpx.Limits(max_connections=model.concurrency * 2))
        self.sem = asyncio.Semaphore(model.concurrency)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def chat(self, messages: list[dict], max_tokens: int | None = None, **over: Any) -> Completion:
        body = self.m.request_body(messages, max_tokens=max_tokens, **over)
        last_err = None
        for attempt in range(self.max_retries + 1):
            async with self.sem:
                t0 = time.monotonic()
                try:
                    r = await self._http.post("/chat/completions", json=body)
                except (httpx.TransportError, httpx.TimeoutException) as e:
                    last_err = f"{type(e).__name__}: {e}"
                else:
                    if r.status_code == 200:
                        return _parse(r.json(), time.monotonic() - t0)
                    last_err = f"HTTP {r.status_code}: {r.text[:300]}"
                    if r.status_code not in RETRY_STATUS:
                        break  # 400 etc.: deterministic, retrying won't help
            await asyncio.sleep(min(60, 2 ** attempt + random.random()))
        return Completion(error=last_err)

    async def health(self) -> dict:
        """Confirm the server is up AND is serving the model we think it is."""
        r = await self._http.get("/models", timeout=30)
        r.raise_for_status()
        data = r.json().get("data", [])
        ids = [d.get("id") for d in data]
        if self.m.served_name not in ids:
            raise RuntimeError(f"server at {self.m.base_url} serves {ids}, not {self.m.served_name!r}")
        entry = next(d for d in data if d.get("id") == self.m.served_name)
        return {"served": ids, "root": entry.get("root"), "max_model_len": entry.get("max_model_len")}

    async def tokenize_len(self, text: str) -> int:
        """Exact token count via vLLM's /tokenize (base URL without /v1)."""
        root = self.m.base_url.rsplit("/v1", 1)[0]
        r = await self._http.post(f"{root}/tokenize", json={"model": self.m.served_name, "prompt": text})
        r.raise_for_status()
        return int(r.json()["count"])


def _parse(d: dict, latency: float) -> Completion:
    ch = (d.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    usage = d.get("usage") or {}
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    return Completion(
        content=(msg.get("content") or "").strip(),
        reasoning_chars=len(reasoning),
        tool_calls=msg.get("tool_calls") or [],
        finish_reason=ch.get("finish_reason"),
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
        latency_s=latency,
    )


async def gather_progress(coros: Iterable[Awaitable[T]], label: str, every: int = 25) -> list[T]:
    """Run coroutines concurrently (client semaphore bounds parallelism), print progress."""
    coros = list(coros)
    n = len(coros)
    done = 0
    t0 = time.monotonic()

    async def wrap(i: int, c: Awaitable[T]) -> tuple[int, T]:
        nonlocal done
        res = await c
        done += 1
        if done % every == 0 or done == n:
            el = time.monotonic() - t0
            print(f"  [{label}] {done}/{n}  {el/60:.1f} min", flush=True)
        return i, res

    out: list[Any] = [None] * n
    for i, res in await asyncio.gather(*(wrap(i, c) for i, c in enumerate(coros))):
        out[i] = res
    return out


Scorer = Callable[[Completion], dict]
