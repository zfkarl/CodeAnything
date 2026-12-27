from __future__ import annotations

import abc
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from codeanything.core.types import ExecResult, ProbePolicy, ProjectionBundle, Task
from codeanything.runtime.base import BaseRuntime, WorkspaceSnapshot


def collect_image_views(
    ws: WorkspaceSnapshot,
    prefer_names: Optional[List[str]] = None,
    limit: int = 3,
) -> List[Tuple[str, Path]]:
    """Locate up to `limit` PNG/JPG artifacts in `ws.work_dir`."""
    found: List[Tuple[str, Path]] = []
    seen = set()
    for name in prefer_names or []:
        if not name:
            continue
        p = (ws.work_dir / name).resolve()
        try:
            p.relative_to(ws.work_dir.resolve())
        except Exception:
            continue
        if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg"):
            rel = str(p.relative_to(ws.work_dir))
            if rel not in seen:
                seen.add(rel)
                found.append((rel, p))
                if len(found) >= limit:
                    return found
    for rel in ws.list_work_files():
        p = ws.work_dir / rel
        if p.suffix.lower() in (".png", ".jpg", ".jpeg") and rel not in seen:
            seen.add(rel)
            found.append((rel, p))
            if len(found) >= limit:
                return found
    return found


class RepresentationAdapter(abc.ABC):
    """Base plugin interface for Code-as-Universal-Representation modalities."""

    name: str = "generic"
    description: str = "Fallback universal adapter for arbitrary code, files, and analytical tasks."
    priority: int = 100  # Lower runs earlier during auto-resolution
    gate2_mode: str = (
        "semantic_artifact"  # "none" | "visual" | "visual_blind_consensus" | "semantic_artifact"
    )
    accept_q_threshold: float = 0.90
    include_code_in_visual_gate2: bool = False
    primitive_tags: Tuple[str, ...] = ("universal",)

    def matches(self, task: Task) -> bool:
        return False

    def probe_policy(self, task: Task) -> ProbePolicy:
        return ProbePolicy()

    def lift_file(self, path: Path, rel_name: str) -> Optional[str]:
        """Return a concise manifest snippet describing an input file, or None to use default."""
        return None

    def solver_guidance(self, task: Task) -> str:
        """Concise modality-native engineering hygiene appended to the thin core solver prompt."""
        return ""

    def contract_guidance(self, task: Task) -> str:
        """Concise modality-native verification guidance appended to the thin core compiler prompt."""
        return ""

    def initial_turn_instruction(self, task: Task, contract_brief: str) -> str:
        """Instruction appended to Turn-1 user prompt."""
        pol = self.probe_policy(task)
        if not pol.explore_before_freeze:
            if pol.blind_turn1_contract:
                return (
                    "Produce your cleanest, self-contained, independently verified Python solution on Turn 1. "
                    "After execution, an independent pre-compiled Dual Contract will audit your deliverable and return localized diagnostics if any invariant fails. "
                    "Keep prose brief and output ONE complete ```python ... ``` script now."
                )
            return contract_brief
        return (
            "STAGE 1 (READ-ONLY DISCOVERY PROBE):\n"
            "Inspect any unseen schemas, file contents, or APIs in a concise read-only Python probe first "
            "(or directly produce the required deliverable if every detail is already clear)."
        )

    def probe_followup_instruction(
        self, task: Task, turn: int, t_max: int, probe_turns_used: int, is_error: bool = False
    ) -> str:
        """Guidance returned to the solver after a Stage-1 probe or pre-deliverable error."""
        deliv = f"`{task.expected_artifact}`" if task.expected_artifact else "`answer.json`"
        pol = self.probe_policy(task)
        if is_error:
            if turn >= t_max - 1:
                return f"URGENT FINAL TURN NEXT ({turn}/{t_max}): Fix the error above and ensure {deliv} executes cleanly (rc=0) NOW!"
            if pol.hard_deadline_turn and turn >= pol.hard_deadline_turn:
                return f"HARD DEADLINE ({turn}/{t_max}): Fix the error above and produce/execute your complete self-contained {deliv} on the NEXT turn!"
            return "Fix the error above (wrap independent probe calls in `try/except` so one failure never aborts the batch) and continue."
        if turn >= t_max - 1:
            return f"URGENT FINAL TURN NEXT ({turn}/{t_max}): Do NOT run another probe-only script! Write and execute your complete {deliv} NOW!"
        if pol.hard_deadline_turn and turn >= pol.hard_deadline_turn:
            return (
                f"HARD PROBE DEADLINE (turn {turn}/{t_max}): Do NOT run another probe-only script! "
                f"On the NEXT turn you MUST write and execute your complete self-contained {deliv} so remaining turns can run verification & surgical repair!"
            )
        return (
            f"Probe {probe_turns_used} recorded ({turn}/{t_max}). "
            f"Run one more concise probe only if critical structure is still unseen; otherwise produce and verify {deliv} now."
        )

    def gate2_guidance(self, task: Task) -> str:
        """Concise modality-native checklist criteria appended to the thin core Gate-2 prompt."""
        return ""

    def project(
        self,
        task: Task,
        ws_cand: WorkspaceSnapshot,
        ex: ExecResult,
        runtime: BaseRuntime,
        contract_views: List[str],
        effective_code: str,
        probe_obs: str,
    ) -> ProjectionBundle:
        """Project candidate workspace into views, structured diffs, and metrics for Gate 2."""
        prefer = list(contract_views) + ([task.expected_artifact] if task.expected_artifact else [])
        views = collect_image_views(ws_cand, prefer_names=prefer, limit=2)
        ans_path = ws_cand.work_dir / "answer.json"
        ans_raw = (
            ans_path.read_text(encoding="utf-8", errors="replace")[:4000] if ans_path.is_file() else ""
        )
        return ProjectionBundle(
            views=views,
            source_code=(effective_code or "")[:20000],
            answer_raw=ans_raw,
        )


class GenericAdapter(RepresentationAdapter):
    """Universal zero-configuration fallback adapter for any unseen modality or task."""

    name = "generic"
    description = "Universal fallback adapter handling arbitrary scripts, files, and reasoning tasks."
    priority = 999
    gate2_mode = "semantic_artifact"
    primitive_tags = ("universal", "file", "ast", "numeric")

    def matches(self, task: Task) -> bool:
        return True

    def contract_guidance(self, task: Task) -> str:
        return (
            '- Verify deliverable integrity, objective specification constraints, and `scope="keep"` preservation of any input/prior state.\n'
            "- If the task renders or edits a visual artifact, save a diagnostic PNG to `_verify_view_1.png` and include 1–2 neutral `perc_checks`."
        )


class AdapterRegistry:
    """Priority-ordered registry of pluggable `RepresentationAdapter` instances."""

    def __init__(self) -> None:
        self._adapters: Dict[str, RepresentationAdapter] = {}

    def register(self, adapter: RepresentationAdapter) -> RepresentationAdapter:
        self._adapters[adapter.name] = adapter
        return adapter

    def get(self, name: str) -> Optional[RepresentationAdapter]:
        return self._adapters.get(name)

    def list_adapters(self) -> List[RepresentationAdapter]:
        return sorted(self._adapters.values(), key=lambda a: (a.priority, a.name))

    def resolve(self, task: Task) -> RepresentationAdapter:
        if task.adapter_hint and task.adapter_hint in self._adapters:
            return self._adapters[task.adapter_hint]
        for adapter in self.list_adapters():
            if adapter.name != "generic" and adapter.matches(task):
                return adapter
        return self._adapters.get("generic", GenericAdapter())

    def lift_manifest(self, ws: WorkspaceSnapshot) -> str:
        """Build a compact, modality-aware manifest of `../input/` and existing `.` files."""
        lines = [
            "Workspace layout: read-only inputs live in `../input/`, write all outputs in current directory `.`."
        ]
        in_files = ws.list_input_files()
        if not in_files:
            lines.append("Input files: (none — generate from scratch in `.`)")
        else:
            lines.append("Input files in `../input/`:")
            ordered = self.list_adapters()
            for rel in in_files[:24]:
                p = ws.input_dir / rel
                sz = p.stat().st_size
                extra = ""
                for adp in ordered:
                    try:
                        snip = adp.lift_file(p, rel)
                    except Exception:
                        snip = None
                    if snip:
                        extra = " " + snip
                        break
                if not extra and p.suffix.lower() in (
                    ".txt",
                    ".md",
                    ".py",
                    ".json",
                    ".yaml",
                    ".yml",
                    ".tex",
                    ".svg",
                    ".html",
                ):
                    try:
                        preview = p.read_text(encoding="utf-8", errors="replace")[:220].replace("\n", " ")
                        extra = f" [text preview: {preview!r}]"
                    except Exception:
                        pass
                lines.append(f"  - ../input/{rel} ({sz} bytes){extra}")
        work_files = [f for f in ws.list_work_files() if not f.startswith("_")]
        if work_files:
            lines.append("Existing files in current workspace `.` (from prior state):")
            for rel in work_files[:16]:
                wp = ws.work_dir / rel
                lines.append(f"  - ./{rel} ({wp.stat().st_size} bytes)")
        return "\n".join(lines)
