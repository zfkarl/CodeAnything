from __future__ import annotations

import base64
import hashlib
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional


class TrajectoryRecorderClient:
    """Drop-in wrapper around any Code Anything LLM client that records all calls per task."""

    def __init__(self, inner_client: Any, image_dir: Path):
        self._inner = inner_client
        self.model = getattr(inner_client, "model", "unknown")
        self.image_dir = Path(image_dir)
        self.image_dir.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._img_lock = threading.Lock()

    @contextmanager
    def capture_task(self, task_id: str, domain: str, source: str):
        calls: List[Dict[str, Any]] = []
        self._local.calls = calls
        self._local.meta = {"task_id": task_id, "domain": domain, "source": source}
        try:
            yield calls
        finally:
            self._local.calls = None
            self._local.meta = None

    def _save_b64_image(self, data_b64: str, media_type: str = "image/png") -> str:
        raw = base64.b64decode(data_b64)
        h = hashlib.sha256(raw).hexdigest()[:20]
        ext = "jpg" if "jpeg" in media_type or "jpg" in media_type else "png"
        fname = f"{h}.{ext}"
        dst = self.image_dir / fname
        if not dst.is_file():
            with self._img_lock:
                if not dst.is_file():
                    tmp = dst.with_suffix(f".{threading.get_ident()}.tmp")
                    tmp.write_bytes(raw)
                    tmp.replace(dst)
        return f"images/{fname}"

    def _normalize_messages(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if isinstance(content, str):
                out.append({"role": role, "content": content})
            elif isinstance(content, list):
                blocks: List[Dict[str, Any]] = []
                for b in content:
                    if not isinstance(b, dict):
                        continue
                    bt = b.get("type")
                    if bt in ("text", "input_text", "output_text"):
                        blocks.append({"type": "text", "text": str(b.get("text", ""))})
                    elif bt == "image":
                        src = b.get("source") or {}
                        if src.get("type") == "base64" and src.get("data"):
                            rel = self._save_b64_image(src["data"], src.get("media_type", "image/png"))
                            blocks.append({"type": "image", "image_path": rel})
                    elif bt == "image_url":
                        url = str((b.get("image_url") or {}).get("url") or "")
                        if url.startswith("data:") and ";base64," in url:
                            hdr, b64 = url.split(";base64,", 1)
                            mtype = hdr.replace("data:", "")
                            rel = self._save_b64_image(b64, mtype)
                            blocks.append({"type": "image", "image_path": rel})
                out.append({"role": role, "content": blocks})
        return out

    @staticmethod
    def _infer_role(system: Optional[str], cache_task_id: Optional[str]) -> str:
        sys_l = (system or "").lower()
        cid_l = (cache_task_id or "").lower()
        if "fix crashes in python verification scripts" in sys_l:
            return "contract_repair"
        if (
            "dual executable contract" in sys_l
            or "contract compiler" in sys_l
            or ("det_code" in sys_l and "perc_checks" in sys_l)
            or "-contract-" in cid_l
        ):
            return "contract"
        if "hypothesis 1" in sys_l or "arbiter" in sys_l or "-arb-" in cid_l:
            return "visual_arbiter"
        if "verifier" in sys_l and "verify_contract.py" in sys_l:
            return "verifier_audit"
        if (
            "blind visual" in sys_l
            or "perceptual" in sys_l
            or "semantic checklist" in sys_l
            or "gate2" in cid_l
            or "auditor" in sys_l
        ):
            return "gate2"
        return "solver"

    def complete(self, messages: List[Dict[str, Any]], system: Optional[str] = None, **kwargs: Any) -> Any:
        resp = self._inner.complete(messages=messages, system=system, **kwargs)
        calls = getattr(self._local, "calls", None)
        if calls is not None:
            role = self._infer_role(system, kwargs.get("cache_task_id"))
            calls.append(
                {
                    "call_idx": len(calls),
                    "role": role,
                    "effort": kwargs.get("effort"),
                    "system": system or "",
                    "messages": self._normalize_messages(messages),
                    "assistant_thinking": getattr(resp, "thinking", "") or "",
                    "assistant_text": getattr(resp, "text", "") or "",
                    "input_tokens": int(getattr(resp, "input_tokens", 0) or 0),
                    "output_tokens": int(getattr(resp, "output_tokens", 0) or 0),
                    "thinking_tokens": int(getattr(resp, "thinking_tokens", 0) or 0),
                    "latency_s": float(getattr(resp, "latency_s", 0.0) or 0.0),
                    "stop_reason": getattr(resp, "stop_reason", None),
                }
            )
        return resp


def record_rollout(
    task_id: str,
    domain: str,
    source: str,
    calls: List[Dict[str, Any]],
    solve_dict: Dict[str, Any],
    eval_dict: Dict[str, Any],
    score: float,
) -> Dict[str, Any]:
    """Keep solver calls through the last committed turn for policy updates."""
    solver_calls = [c for c in calls if c["role"] == "solver"]

    # Determine best committed turn from solve trace so we never train on rolled-back turns
    trace = solve_dict.get("trace") or []
    best_turn = len(solver_calls)
    committed_turns = [
        int(t.get("turn", 0))
        for t in trace
        if t.get("committed")
        or str(t.get("action") or "").lower() in ("commit", "accept")
        or str(t.get("decision") or "").upper() in ("COMMIT", "ACCEPT")
    ]
    if committed_turns:
        best_turn = min(max(committed_turns), len(solver_calls))
    if best_turn <= 0:
        best_turn = len(solver_calls)

    used_solver = solver_calls[:best_turn]
    solver_conv: List[Dict[str, Any]] = []
    if used_solver:
        sys_txt = used_solver[0]["system"]
        if sys_txt:
            solver_conv.append({"role": "system", "content": sys_txt})
        # Reconstruct exact alternating user / assistant turns with preserved thinking
        last_msgs = used_solver[-1]["messages"]
        asst_idx = 0
        for m in last_msgs:
            if m["role"] == "assistant" and asst_idx < len(used_solver) - 1:
                c = used_solver[asst_idx]
                solver_conv.append(
                    {
                        "role": "assistant",
                        "reasoning_content": c["assistant_thinking"],
                        "content": c["assistant_text"],
                    }
                )
                asst_idx += 1
            else:
                solver_conv.append(m)
        # Append final winning assistant turn
        final_c = used_solver[-1]
        solver_conv.append(
            {
                "role": "assistant",
                "reasoning_content": final_c["assistant_thinking"],
                "content": final_c["assistant_text"],
            }
        )

    # Collect image list in order for multimodal SFT trainers
    def _extract_images(conv: List[Dict[str, Any]]) -> List[str]:
        imgs: List[str] = []
        for m in conv:
            c = m.get("content")
            if isinstance(c, list):
                for b in c:
                    if isinstance(b, dict) and b.get("type") == "image" and b.get("image_path"):
                        imgs.append(b["image_path"])
        return imgs

    turn_meta: List[Dict[str, Any]] = []
    for ti, sc_call in enumerate(used_solver):
        tr_item = trace[ti] if ti < len(trace) and isinstance(trace[ti], dict) else {}
        turn_meta.append(
            {
                "turn": ti + 1,
                "exit_code": tr_item.get("exit_code"),
                "decision": tr_item.get("decision") or tr_item.get("action"),
                "thinking_chars": len((sc_call.get("assistant_thinking") or "").strip()),
                "text_chars": len((sc_call.get("assistant_text") or "").strip()),
            }
        )

    solver_ex = None
    if solver_conv:
        solver_ex = {
            "id": f"{task_id}__solver",
            "task_id": task_id,
            "domain": domain,
            "source": source,
            "role_type": "solver_multiturn" if len(used_solver) > 1 else "solver_singleturn",
            "score": round(float(score), 4),
            "n_turns": len(used_solver),
            "total_turns_raw": len(solver_calls),
            "trimmed_rollback": best_turn < len(solver_calls),
            "has_thinking": all(bool(c["assistant_thinking"].strip()) for c in used_solver),
            "turn_meta": turn_meta,
            "images": _extract_images(solver_conv),
            "messages": solver_conv,
            "eval_summary": {
                **{k: v for k, v in (eval_dict or {}).items() if isinstance(v, (int, float, bool, str))},
                **(
                    {"low_level_breakdown": eval_dict["low_level_breakdown"]}
                    if isinstance((eval_dict or {}).get("low_level_breakdown"), dict)
                    else {}
                ),
            },
        }

    return {
        "task_id": task_id,
        "domain": domain,
        "source": source,
        "score": round(float(score), 4),
        "solver_example": solver_ex,
        "raw_call_count": len(calls),
    }
