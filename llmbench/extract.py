"""Answer extraction. Always LAST match, strict formats first.

(The old harness took the FIRST `(X)` it saw, so a letter restated mid-reasoning won (GPQA),
and matched lowercase patterns against upper-cased text so the article "A" won (MM-Telco).)
"""
from __future__ import annotations

import re

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)


def strip_think(text: str) -> str:
    """Remove <think>…</think> blocks. If a model emitted an unclosed </think> (template quirk),
    drop everything before it. vLLM's reasoning parser normally does this server-side."""
    if not text:
        return ""
    text = _THINK_BLOCK.sub("", text)
    if "</think>" in text.lower():
        text = re.split(r"</think>", text, flags=re.I)[-1]
    return text.strip()


def mcq_letter(text: str, letters: str = "ABCD") -> str | None:
    """Extract one choice letter. Priority: `ANSWER: X` > `\\boxed{X}` > `answer is (X)`.
    Returns None when nothing explicit is found (scored wrong, never guessed)."""
    t = strip_think(text)
    cls = f"[{letters}]"
    pats = [
        rf"(?i:answer)\s*[:：]\s*\**\s*\(?({cls})\)?(?![A-Za-z])",
        rf"\\boxed\{{\s*\\?(?:text\{{)?\(?({cls})\)?\}}?\s*\}}",
        rf"(?i:answer\s+is)\s*[:：]?\s*\**\s*\(?({cls})\)?(?![A-Za-z])",
    ]
    for p in pats:
        m = re.findall(p, t)
        if m:
            return m[-1]
    return None


def mcq_letters_multi(text: str, letters: str = "ABCDEF") -> set[str] | None:
    """`ANSWER: B, D` -> {'B','D'}. Only reads the final ANSWER line (no stray letters from words)."""
    t = strip_think(text)
    m = re.findall(r"(?i:answer)\s*[:：]\s*([^\n]+)", t)
    if not m:
        return None
    line = m[-1]
    found = re.findall(rf"(?<![A-Za-z])\(?([{letters}])\)?(?![A-Za-z])", line)
    return set(found) or None


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} (balanced braces)."""
    t = strip_think(text)
    i = t.rfind("\\boxed")
    if i < 0:
        return None
    j = t.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(t)):
        if t[k] == "{":
            depth += 1
        elif t[k] == "}":
            depth -= 1
            if depth == 0:
                return t[j + 1:k].strip()
    return None


def int_answer(text: str) -> int | None:
    """AIME-style integer: last \\boxed{}, else last `ANSWER: n`."""
    b = last_boxed(text)
    cand = b
    if cand is None:
        m = re.findall(r"(?i:answer)\s*[:：]\s*\$?(-?[\d,]+)", strip_think(text))
        cand = m[-1] if m else None
    if cand is None:
        return None
    cand = re.sub(r"\\(text|mathrm)\{([^}]*)\}", r"\2", cand)
    cand = cand.replace(",", "").replace("$", "").strip()
    m = re.fullmatch(r"-?\d+", cand) or re.fullmatch(r"-?\d+(?:\.0+)?", cand)
    if not m:
        return None
    return int(float(cand))


_CODE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[^\n]*\n(.*?)```", re.S)


def code_block(text: str, lang: str = "python") -> str | None:
    """Last fenced block tagged `lang` (or untagged); None if no fenced code."""
    t = strip_think(text)
    blocks = _CODE.findall(t)
    if not blocks:
        return None
    tagged = [b for l, b in blocks if l.lower() in (lang, "py" if lang == "python" else lang)]
    if tagged:
        return tagged[-1]
    untagged = [b for l, b in blocks if not l]
    return untagged[-1] if untagged else blocks[-1][1]
