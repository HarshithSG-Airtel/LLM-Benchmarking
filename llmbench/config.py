"""Model / suite / field configuration (YAML in llmbench/config/)."""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from llmbench.paths import CONFIG


def _load(name: str) -> dict:
    with open(CONFIG / name) as f:
        return yaml.safe_load(f) or {}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


@dataclass
class ModelCfg:
    key: str                      # short id used in results / reports
    served_name: str              # the `model` field sent to vLLM
    base_url: str
    api_key: str | None
    thinking: bool
    max_tokens: int
    context_len: int
    concurrency: int
    timeout_s: float
    sampling: dict = field(default_factory=dict)
    extra_body: dict = field(default_factory=dict)   # e.g. chat_template_kwargs
    tool_mode: str = "fc"         # fc | prompt  (BFCL)
    notes: str = ""

    def request_body(self, messages: list[dict], max_tokens: int | None = None, **over: Any) -> dict:
        body = {"model": self.served_name, "messages": messages,
                "max_tokens": max_tokens or self.max_tokens, **self.sampling, **self.extra_body}
        body.update(over)
        return body


def load_model(key: str, base_url: str | None = None) -> ModelCfg:
    cfg = _load("models.yaml")
    defaults = cfg.get("defaults", {})
    models = cfg.get("models", {})
    if key not in models:
        # Ad-hoc model: allow `--model <served-name>` without a YAML entry, using defaults.
        entry = {"served_name": key}
    else:
        entry = models[key]
    m = _merge(defaults, entry)
    api_key = os.environ.get(m.get("api_key_env", "VLLM_API_KEY")) or None
    return ModelCfg(
        key=key, served_name=m["served_name"], base_url=(base_url or m["base_url"]).rstrip("/"),
        api_key=api_key, thinking=bool(m.get("thinking", False)), max_tokens=int(m["max_tokens"]),
        context_len=int(m.get("context_len", 32768)), concurrency=int(m.get("concurrency", 32)),
        timeout_s=float(m.get("timeout_s", 3600)), sampling=m.get("sampling", {}) or {},
        extra_body=m.get("extra_body", {}) or {}, tool_mode=m.get("tool_mode", "fc"),
        notes=m.get("notes", ""),
    )


def load_suite(name: str) -> dict[str, dict]:
    suites = _load("suites.yaml")
    if name not in suites:
        raise SystemExit(f"unknown suite {name!r}; choose from {sorted(suites)}")
    return suites[name]


def load_fields() -> dict:
    return _load("fields.yaml")


def list_models() -> dict:
    return _load("models.yaml").get("models", {})


def config_path(name: str) -> Path:
    return CONFIG / name
