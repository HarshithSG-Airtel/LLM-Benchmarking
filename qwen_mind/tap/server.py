"""The thought-tap: transparent OpenAI-compatible proxy between OpenCode and vLLM.

- Forwards every request verbatim (SSE streaming passthrough).
- Injects logprobs/top_logprobs so Qwen's token distributions are captured.
- Logs each exchange (prompt, completion, reasoning trace, per-token logprobs)
  to daily JSONL files under qwen_mind/data/.
- Fail-open: any tap-side error falls back to plain forwarding.

Run: python -m tap.server   (or see run.sh for supervised start)
"""
import asyncio
import json
import time

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from . import config
from .logger import TapLogger

app = FastAPI(title="qwen_mind tap")
logger = TapLogger()
_STARTED = time.time()

# hop-by-hop headers we must never forward
_HOP_HEADERS = {
    "host", "content-length", "connection", "keep-alive", "proxy-authenticate",
    "proxy-authorization", "te", "trailer", "transfer-encoding", "upgrade",
}


async def _upstream_request(path, method, body, headers, stream, raw=None):
    url = config.UPSTREAM.rstrip("/") + path
    fwd = {k: v for k, v in headers.items() if k.lower() not in _HOP_HEADERS}
    if "authorization" not in {k.lower() for k in fwd}:
        fwd["Authorization"] = "Bearer EMPTY"
    client = httpx.AsyncClient(timeout=httpx.Timeout(connect=10, read=None, write=10, pool=10))
    content = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = client.build_request(method, url, content=content, headers=fwd)
    try:
        resp = await client.send(req, stream=stream)
    except httpx.TransportError as e:
        # upstream down: answer like a gateway instead of a 500 traceback from the tap
        await client.aclose()
        err = json.dumps({"error": {"message": f"qwen_mind tap: upstream {config.UPSTREAM} unreachable: {e}",
                                    "type": "upstream_unavailable"}}).encode()
        return _DummyClient(), httpx.Response(502, content=err, headers={"content-type": "application/json"})
    return client, resp


class _DummyClient:
    async def aclose(self):
        pass


def _session_id(headers: dict) -> str:
    for k, v in headers.items():
        if "session" in k.lower():
            return str(v)
    return None


def _extract_stream_chunk(obj, state):
    """Update accumulated response state from one SSE data chunk."""
    choices = obj.get("choices") or [{}]
    ch = choices[0]
    delta = ch.get("delta") or {}
    rc = delta.get("reasoning_content") or delta.get("reasoning")
    content = delta.get("content")
    thinking = isinstance(rc, str) and rc != ""
    if thinking:
        state["reasoning_content"] += rc
    if isinstance(content, str):
        state["text"] += content
    tc = delta.get("tool_calls")
    if tc:
        calls = state.setdefault("tool_calls", [])
        for frag in tc:
            idx = frag.get("index", 0)
            while len(calls) <= idx:
                calls.append({"id": None, "type": "function", "function": {"name": None, "arguments": ""}})
            entry = calls[idx]
            if frag.get("id"):
                entry["id"] = frag["id"]
            fn = frag.get("function") or {}
            if fn.get("name"):
                entry["function"]["name"] = fn["name"]
            if fn.get("arguments"):
                entry["function"]["arguments"] += fn["arguments"]
    lp = ch.get("logprobs") or {}
    for tok in lp.get("content") or []:
        state.setdefault("tokens", []).append({
            "t": tok.get("token"),
            "lp": tok.get("logprob"),
            "k": [[x.get("token"), x.get("logprob")] for x in tok.get("top_logprobs") or []],
            "reasoning": thinking,
        })
    if ch.get("finish_reason"):
        state["finish_reason"] = ch["finish_reason"]
    if obj.get("usage"):
        state["usage"] = obj["usage"]


def _finish_record(state, req_body, headers, t0, ttft, error=None, aborted=False):
    end = time.time()
    comp = None
    if state.get("usage"):
        comp = state["usage"].get("completion_tokens")
    if comp is None:
        comp = len(state.get("tokens") or []) or None
    tok_s = round(comp / (end - t0), 2) if comp and end > t0 else None
    return {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "session": _session_id(headers),
        "model": req_body.get("model"),
        "stream": bool(req_body.get("stream")),
        "aborted": aborted,
        "error": error,
        "request": {
            "messages": req_body.get("messages"),
            "tools": req_body.get("tools"),
            "params": {k: v for k, v in req_body.items()
                       if k in ("temperature", "top_p", "max_tokens", "n", "stop", "presence_penalty",
                                "frequency_penalty", "seed", "stream", "stream_options",
                                "reasoning_effort", "enable_thinking", "chat_template_kwargs")},
        },
        "response": {
            "text": state.get("text", ""),
            "reasoning_content": state.get("reasoning_content", ""),
            "tool_calls": state.get("tool_calls"),
            "finish_reason": state.get("finish_reason"),
            "usage": state.get("usage"),
            "tokens": state.get("tokens", []),
            "prompt_token_ids": state.get("prompt_token_ids"),
        },
        "timing": {
            "ttft_s": round(ttft - t0, 4) if ttft else None,
            "e2e_s": round(end - t0, 4),
            "completion_tokens": comp,
            "tok_s": tok_s,
        },
    }


@app.get("/v1/models")
async def models(req: Request):
    client, resp = await _upstream_request("/models", "GET", None, dict(req.headers), stream=False)
    body = await resp.aread()
    await client.aclose()
    if resp.status_code != 200:
        return Response(content=body, status_code=resp.status_code, media_type=resp.headers.get("content-type", "application/json"))
    return JSONResponse(content=json.loads(body))


def _strip_logprobs(obj):
    """Remove logprobs the TAP injected, so the client gets what it asked for."""
    for ch in obj.get("choices") or []:
        ch.pop("logprobs", None)
        ch.pop("token_ids", None)
    for k in ("prompt_token_ids", "prompt_logprobs", "prompt_text"):
        obj.pop(k, None)
    return obj


async def _log(rec):
    # json.dumps + write of ~1 MB records must not block the event loop (other streams stall)
    try:
        await asyncio.to_thread(logger.write, rec)
    except Exception:
        import traceback
        print("TAP LOG FAIL:\n" + traceback.format_exc(), flush=True)


@app.post("/v1/chat/completions")
async def chat_completions(req: Request):
    t0 = time.time()
    raw_req = await req.body()
    headers = dict(req.headers)
    try:
        body = json.loads(raw_req)
        assert isinstance(body, dict)
    except Exception:
        # fail-open: forward the client's bytes untouched (old code forwarded `{}`), capture nothing
        client, resp = await _upstream_request("/chat/completions", "POST", None, headers, stream=False,
                                               raw=raw_req)
        data = await resp.aread()
        await client.aclose()
        return Response(content=data, status_code=resp.status_code,
                        media_type=resp.headers.get("content-type", "application/json"))
    original_body = dict(body)
    injected = body.get("logprobs") is None and body.get("top_logprobs") is None
    if injected:
        body["logprobs"] = True
        body["top_logprobs"] = config.TOP_LOGPROBS_K
        # exact token ids for replay (no lossy re-tokenization of token strings)
        body["return_tokens_as_token_ids"] = True
        body["return_token_ids"] = True      # + prompt_token_ids: the exact context Qwen saw

    stream = bool(body.get("stream"))
    client, resp = await _upstream_request("/chat/completions", "POST", body, headers, stream=stream)

    if resp.status_code == 400 and injected:
        await resp.aclose()
        await client.aclose()
        body, injected = original_body, False
        client, resp = await _upstream_request("/chat/completions", "POST", body, headers, stream=stream)

    # non-200: forward as-is, log error
    if resp.status_code != 200:
        err_body = await resp.aread()
        await client.aclose()
        await _log(_finish_record({}, body, headers, t0, None, error=err_body[:2000].decode("utf-8", "replace")))
        return Response(content=err_body, status_code=resp.status_code,
                        media_type=resp.headers.get("content-type", "application/json"))

    if not stream:
        raw = await resp.aread()
        await client.aclose()
        state = {"text": "", "reasoning_content": "", "tokens": []}
        try:
            obj = json.loads(raw)
            ch = (obj.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            state["text"] = msg.get("content") or ""
            state["reasoning_content"] = msg.get("reasoning_content") or msg.get("reasoning") or ""
            state["tool_calls"] = msg.get("tool_calls")
            state["finish_reason"] = ch.get("finish_reason")
            state["usage"] = obj.get("usage")
            state["prompt_token_ids"] = obj.get("prompt_token_ids")
            lp = ch.get("logprobs") or {}
            for tok in lp.get("content") or []:
                state.setdefault("tokens", []).append({
                    "t": tok.get("token"), "lp": tok.get("logprob"),
                    "k": [[x.get("token"), x.get("logprob")] for x in tok.get("top_logprobs") or []],
                    "reasoning": True if state["reasoning_content"] else False,
                })
        except Exception:
            state = {}
        await _log(_finish_record(state, body, headers, t0, t0))
        if injected:
            try:
                raw = json.dumps(_strip_logprobs(json.loads(raw))).encode()
            except Exception:
                pass
        return Response(content=raw, media_type=resp.headers.get("content-type", "application/json"))

    async def gen():
        state = {"text": "", "reasoning_content": "", "tokens": []}
        ttft = None
        aborted = False
        try:
            async for line in resp.aiter_lines():
                if ttft is None and line.startswith("data:"):
                    ttft = time.time()
                out = line + "\n"
                if line.startswith("data:"):
                    payload = line[5:].strip()
                    if payload and payload != "[DONE]":
                        try:
                            chunk = json.loads(payload)
                            if chunk.get("prompt_token_ids") and not state.get("prompt_token_ids"):
                                state["prompt_token_ids"] = chunk["prompt_token_ids"]
                            _extract_stream_chunk(chunk, state)
                            if injected:
                                out = "data: " + json.dumps(_strip_logprobs(chunk)) + "\n"
                        except Exception:
                            pass
                yield out
        except (asyncio.CancelledError, Exception):
            aborted = True
            raise
        finally:
            try:
                await resp.aclose()
            except Exception:
                pass
            try:
                await client.aclose()
            except Exception:
                pass
            rec = None
            try:
                rec = _finish_record(state, body, headers, t0, ttft, aborted=aborted)
            except Exception:
                pass
            if rec is not None:
                # schedule the write; don't await inside a possibly-cancelled generator
                asyncio.get_running_loop().create_task(_log(rec))

    return StreamingResponse(
        gen(),
        media_type=resp.headers.get("content-type", "text/event-stream"),
        headers={"X-Handled-By": "qwen_mind-tap"},
    )


@app.get("/healthz")
async def healthz():
    upstream_ok = False
    try:
        async with httpx.AsyncClient(timeout=5) as c:
            r = await c.get(config.UPSTREAM.rstrip("/") + "/models")
            upstream_ok = r.status_code == 200
    except Exception:
        pass
    return {
        "ok": True,
        "uptime_s": round(time.time() - _STARTED, 1),
        "requests_logged": logger.request_count,
        "upstream": config.UPSTREAM,
        "upstream_ok": upstream_ok,
    }


def main():
    import uvicorn
    uvicorn.run(app, host=config.TAP_HOST, port=config.TAP_PORT, log_level="warning")


if __name__ == "__main__":
    main()
