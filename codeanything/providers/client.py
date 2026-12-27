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
from urllib.parse import urlsplit

import requests
from PIL import Image


@dataclass
class ProviderResponse:
    """Normalized response from a streaming model endpoint."""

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


def _responses_input(messages):
    """Preserve conversation history and the original image data URLs."""
    items = _to_openai_messages(None, messages)
    for item in items:
        parts = item["content"]
        if isinstance(parts, str):
            continue
        if item["role"] == "assistant":
            item["content"] = "".join(p["text"] for p in parts if p["type"] == "text")
            continue
        item["content"] = [
            {"type": "input_text", "text": p["text"]}
            if p["type"] == "text"
            else {"type": "input_image", "image_url": p["image_url"]["url"]}
            for p in parts
        ]
    return items


def _read_stream(lines, responses):
    text, thinking = [], []
    stop, usage = None, {}
    for raw in lines:
        if not raw or not raw.startswith("data:"):
            continue
        payload = raw[5:].strip()
        if payload == "[DONE]":
            break
        chunk = json.loads(payload)
        event = chunk.get("type")
        if chunk.get("error") or event in ("error", "response.failed"):
            raise RuntimeError("Provider stream failed")
        if responses:
            if event == "response.output_text.delta":
                text.append(chunk["delta"])
            elif event == "response.reasoning_summary_text.delta":
                thinking.append(chunk["delta"])
            elif event in ("response.completed", "response.done", "response.incomplete"):
                final = chunk.get("response") or chunk
                if final.get("error") or final.get("status") == "failed":
                    raise RuntimeError("Provider response failed")
                stop = final.get("status") or event.split(".")[-1]
                usage = final.get("usage") or {}
                if not text:
                    text = [
                        p["text"]
                        for item in final.get("output", [])
                        for p in (item.get("content") or [])
                        if p.get("type") == "output_text"
                    ]
                break
        else:
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                reason = delta.get("reasoning_content") or delta.get("reasoning")
                if isinstance(reason, str):
                    thinking.append(reason)
                if delta.get("content"):
                    text.append(delta["content"])
                stop = choice.get("finish_reason") or stop
    answer = "".join(text)
    if not answer.strip() or (responses and not stop):
        raise RuntimeError("Empty or interrupted provider stream")
    return answer, "".join(thinking), stop, usage


class OpenAICompatClient:
    """Streaming Chat Completions or Responses client. Local vLLM uses Chat Completions."""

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
        parsed = urlsplit(raw_base)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Use a provider URL without credentials, query parameters or fragments")
        if self.api_key and parsed.scheme != "https":
            raise ValueError("Use HTTPS for API requests with credentials")
        self.responses = parsed.path.endswith("/responses")
        if self.local and self.responses:
            raise ValueError("Use a Chat Completions endpoint for local vLLM")
        self.url = (
            raw_base
            if self.responses or parsed.path.endswith("/chat/completions")
            else f"{raw_base}/chat/completions"
        )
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
        body = {"model": self.model, "stream": True}
        use_effort = effort and thinking and str(effort).lower() not in ("none", "off", "no_think")
        if self.responses:
            body.update(input=_responses_input(messages), max_output_tokens=int(max_tokens), store=False)
            if system:
                body["instructions"] = system
            if use_effort:
                body["reasoning"] = {"effort": str(effort)}
        else:
            body.update(
                messages=_to_openai_messages(system, messages),
                max_completion_tokens=int(max_tokens),
                stream_options={"include_usage": True},
            )
            if use_effort:
                body["reasoning_effort"] = str(effort)
        if temperature is not None and not (self.responses and use_effort):
            body["temperature"] = float(temperature)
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
        elif not self.responses and "qwen4" in self.model.lower():
            body.pop("max_completion_tokens", None)
            body.update(max_tokens=int(max_tokens), enable_thinking=bool(thinking))
        req_timeout = int(timeout_s or self.timeout_s)

        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            t0 = time.time()
            try:
                with requests.post(
                    self.url,
                    headers=headers,
                    json=body,
                    stream=True,
                    timeout=(30, req_timeout),
                    allow_redirects=False,
                ) as resp:
                    resp.encoding = "utf-8"
                    if not 200 <= resp.status_code < 300:
                        raise RuntimeError(f"HTTP {resp.status_code}")
                    answer, reasoning, stop_reason, usage = _read_stream(
                        resp.iter_lines(decode_unicode=True), self.responses
                    )
                inp, out = (
                    ("input_tokens", "output_tokens")
                    if self.responses
                    else ("prompt_tokens", "completion_tokens")
                )
                pt_det = usage.get(inp + "_details") or {}
                ct_det = usage.get(out + "_details") or {}
                return ProviderResponse(
                    model=self.model,
                    text=answer,
                    thinking=reasoning,
                    stop_reason=stop_reason,
                    input_tokens=int(usage.get(inp, 0) or 0),
                    output_tokens=int(usage.get(out, 0) or 0),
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
