"""One structured-output image call to Claude, with a cost ledger and a hard spending cap.

Sign-in: `ant auth login` or ANTHROPIC_API_KEY (https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart).
Claude Opus 5.6 / Sonnet 5.6 / Haiku 5.5 prices below are the first-party API list prices, 2026-12.
"""

import base64
import io
import json
import os
import threading
import time
from pathlib import Path

import anthropic
from PIL import Image

PRICE = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-6": (2.0, 10.0), "claude-opus-5-6": (4.0, 20.0)}  # $ per MTok in / out
LEDGER = Path(os.environ.get("CLAUDE_LEDGER", "logs/claude_ledger.jsonl"))
CAP_USD = float(os.environ.get("CLAUDE_CAP_USD", "10"))
_lock = threading.Lock()
_client = None


def spent():
    return sum(json.loads(x)["usd"] for x in LEDGER.read_text().splitlines()) if LEDGER.exists() else 0.0


def image_block(img):
    """PIL image, array or path -> JPEG block. Pictures must already be within 2576 px so that coordinates stay pixels."""
    if not isinstance(img, Image.Image):
        img = Image.open(img) if isinstance(img, (str, Path)) else Image.fromarray(img)
    assert max(img.size) <= 2576
    b = io.BytesIO()
    img.convert("RGB").save(b, "JPEG", quality=90)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(b.getvalue()).decode()}}


def ask(content, schema, model="claude-haiku-5-5", effort="low", system=None, purpose="", max_tokens=16000):
    """-> (parsed JSON or None, info). None when the model declined, ran out of tokens or broke the schema."""
    global _client
    with _lock:
        if _client is None:
            _client = anthropic.Anthropic(max_retries=4, timeout=300)
        if spent() > CAP_USD:
            raise RuntimeError(f"spending cap reached: ${CAP_USD}")
    kw = dict(model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": content}],
              output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}})
    if system:
        kw["system"] = system
    t = time.time()
    if model.startswith("claude-haiku"):
        r = _client.messages.create(**kw)
    else:  # a declined request is re-run on the fallback model inside the same call
        r = _client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kw)
    sec = time.time() - t
    pi, po = PRICE[model]
    u = r.usage
    tin = u.input_tokens + (u.cache_creation_input_tokens or 0) + (u.cache_read_input_tokens or 0)
    if model.startswith("claude-haiku") and tin > 100_000:
        pi, po = 0.5, 2.5
    info = {"model": model, "effort": effort, "purpose": purpose, "in": tin, "out": u.output_tokens, "sec": round(sec, 2),
            "usd": round((tin * pi + u.output_tokens * po) / 1e6, 6), "stop": r.stop_reason, "served_by": r.model}
    with _lock:
        LEDGER.parent.mkdir(exist_ok=True)
        with open(LEDGER, "a") as f:
            f.write(json.dumps(info) + "\n")
    if r.stop_reason != "end_turn":
        return None, info
    try:
        return json.loads(next(b.text for b in reversed(r.content) if b.type == "text")), info
    except (StopIteration, json.JSONDecodeError):
        return None, info
