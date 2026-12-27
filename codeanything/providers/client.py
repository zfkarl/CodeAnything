from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import requests
from PIL import Image


@dataclass
class ProviderResponse:
    """Normalized LLM response for a chat completion."""

    model: str
    text: str
    thinking: str = ""
    stop_reason: Optional[str] = None
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    latency_s: float = 0.0
    attempts: int = 1
    cache_task_id: str = ""
    raw_usage: Dict[str, Any] = field(default_factory=dict)


def make_cache_task_id(seed: str) -> str:
    return hashlib.md5(seed.encode("utf-8")).hexdigest()


def encode_image_block(
    image_path: str | Path,
    max_side: int = 2048,
    fmt: str = "JPEG",
    jpeg_quality: int = 90,
) -> Dict[str, Any]:
    """Encode a local image as a normalized base64 image block."""
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        if fmt.upper() == "PNG":
            im.save(buf, format="PNG")
            media_type = "image/png"
        else:
            im.save(buf, format="JPEG", quality=jpeg_quality)
            media_type = "image/jpeg"
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": media_type,
            "data": base64.b64encode(buf.getvalue()).decode("ascii"),
        },
    }


def _to_openai_messages(system: Optional[str], messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if system:
        out.append({"role": "system", "content": system})
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        parts: List[Dict[str, Any]] = []
        for blk in content:
            btype = blk.get("type")
            if btype == "text":
                parts.append({"type": "text", "text": blk.get("text", "")})
            elif btype == "image":
                src = blk.get("source", {})
                mt = src.get("media_type", "image/jpeg")
                data = src.get("data", "")
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mt};base64,{data}", "detail": "high"},
                    }
                )
            elif btype == "image_url":
                parts.append(blk)
        out.append({"role": role, "content": parts})
    return out


class OpenAICompatClient:
    """Streaming Chat Completions client for the two API models and local vLLM."""

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_s: int = 300,
        max_retries: int = 4,
    ):
        self.model = model
        self.local = "qwen3.5" in model.lower()
        self.api_key = api_key if api_key is not None else os.getenv("CA_API_KEY", "")
        if not self.local and not self.api_key:
            raise ValueError("Set CA_API_KEY for your provider")
        if not base_url:
            raise ValueError("Set CA_BASE_URL for the selected provider")
        raw_base = base_url.rstrip("/")
        if self.api_key and not raw_base.startswith("https://"):
            raise ValueError("Use HTTPS for API requests with credentials")
        self.url = raw_base if raw_base.endswith("/chat/completions") else f"{raw_base}/chat/completions"
        self.timeout_s = int(timeout_s)
        self.max_retries = int(max_retries)

    def complete(
        self,
        messages: Sequence[Dict[str, Any]],
        system: Optional[str] = None,
        cache_task_id: Optional[str] = None,
        effort: Optional[str] = "medium",
        max_tokens: int = 16384,
        temperature: Optional[float] = None,
        cache_system: bool = True,
        cache_last_user_turn: bool = False,
        timeout_s: Optional[int] = None,
        thinking: bool = True,
        **kwargs: Any,
    ) -> ProviderResponse:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": _to_openai_messages(system, messages),
            "max_completion_tokens": int(max_tokens),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if temperature is not None:
            body["temperature"] = float(temperature)
        if effort and thinking and str(effort).lower() not in ("none", "off", "no_think"):
            body["reasoning_effort"] = str(effort)
        if self.local:
            body.pop("max_completion_tokens", None)
            body.pop("reasoning_effort", None)
            body.update(
                max_tokens=min(max(int(max_tokens), 6144), 12288),
                top_p=0.95,
                top_k=20,
                temperature=0.6 if temperature is None else float(temperature),
                presence_penalty=float(
                    os.getenv("CA_PRESENCE_PENALTY", "0" if self.model.lower().endswith("-sft") else "1.5")
                ),
                chat_template_kwargs={"enable_thinking": True},
            )
        elif "qwen4" in self.model.lower():
            body.pop("max_completion_tokens", None)
            body.update(max_tokens=int(max_tokens), enable_thinking=bool(thinking))
        req_timeout = int(timeout_s or self.timeout_s)

        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            t0 = time.time()
            try:
                resp = requests.post(
                    self.url, headers=headers, json=body, stream=True, timeout=(30, req_timeout)
                )
                resp.encoding = "utf-8"
                if resp.status_code >= 400:
                    raise RuntimeError(f"HTTP {resp.status_code}")
                text_parts: List[str] = []
                think_parts: List[str] = []
                stop_reason = None
                usage: Dict[str, Any] = {}
                for raw in resp.iter_lines(decode_unicode=True):
                    if not raw or not raw.startswith("data:"):
                        continue
                    payload = raw[5:].strip()
                    if payload == "[DONE]":
                        break
                    chunk = json.loads(payload)
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    for ch in chunk.get("choices") or []:
                        delta = ch.get("delta") or {}
                        if delta.get("reasoning_content") or isinstance(delta.get("reasoning"), str):
                            think_parts.append(delta.get("reasoning_content") or delta["reasoning"])
                        if delta.get("content"):
                            text_parts.append(delta["content"])
                        if ch.get("finish_reason"):
                            stop_reason = ch["finish_reason"]
                pt_det = usage.get("prompt_tokens_details") or {}
                ct_det = usage.get("completion_tokens_details") or {}
                return ProviderResponse(
                    model=self.model,
                    text="".join(text_parts),
                    thinking="".join(think_parts),
                    stop_reason=stop_reason,
                    input_tokens=int(usage.get("prompt_tokens", 0) or 0),
                    output_tokens=int(usage.get("completion_tokens", 0) or 0),
                    thinking_tokens=int(ct_det.get("reasoning_tokens", 0) or 0),
                    cache_read_input_tokens=int(pt_det.get("cached_tokens", 0) or 0),
                    latency_s=round(time.time() - t0, 3),
                    attempts=attempt,
                    cache_task_id=cache_task_id or "",
                    raw_usage=usage,
                )
            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(min(20.0, 2.0**attempt))
        raise RuntimeError(
            f"Model request failed after {self.max_retries} attempts ({type(last_err).__name__})"
        ) from None

    create_message = complete
