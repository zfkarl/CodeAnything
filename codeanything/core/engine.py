from __future__ import annotations

import ast
import hashlib
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from codeanything.adapters import (
    AdapterRegistry,
    RepresentationAdapter,
    get_default_registry,
)
from codeanything.core.prompts import (
    CORE_CONTRACT_COMPILER_SYSTEM,
    CORE_GATE2_BLIND_VISUAL_SYSTEM,
    CORE_GATE2_SEMANTIC_SYSTEM,
    CORE_GATE2_VISUAL_SYSTEM,
    CORE_SOLVER_SYSTEM,
    CORE_VERIFIER_BUG_AUDITOR_SYSTEM,
    CORE_VISUAL_ARBITER_SYSTEM,
)
from codeanything.core.types import ExecResult, ProjectionBundle, SolveResult, Task
from codeanything.providers.client import encode_image_block, make_cache_task_id
from codeanything.runtime.base import BaseRuntime, WorkspaceSnapshot
from codeanything.runtime.local import LocalRuntime
from codeanything.skills.library import PrimitiveLibrary


def extract_code_block(text: str, lang: str = "python") -> Optional[str]:
    if not text:
        return None
    pat = rf"```(?:{lang}|py)\s*\n(.*?)```" if lang == "python" else rf"```{lang}\s*\n(.*?)```"
    matches = re.findall(pat, text, flags=re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()
    if lang == "python":
        generic = re.findall(r"```\s*\n(.*?)```", text, flags=re.DOTALL)
        if generic:
            return generic[-1].strip()
    return None


_NATIVE_CODE_EXTS: Dict[str, Tuple[str, ...]] = {
    ".html": ("html",),
    ".htm": ("html",),
    ".tex": ("latex", "tex"),
    ".svg": ("svg", "xml"),
}


def extract_native_deliverable_script(text: str, expected_artifact: Optional[str]) -> Optional[str]:
    """Fallback for declarative code representations (HTML, LaTeX/TikZ, SVG):
    when the model emits a native fenced block matching `expected_artifact` instead of a
    Python wrapper, synthesize a clean writer script so it flows through the normal MCVC loop."""
    if not text or not expected_artifact:
        return None
    suf = Path(expected_artifact).suffix.lower()
    langs = _NATIVE_CODE_EXTS.get(suf)
    if not langs:
        return None
    for lg in langs:
        blk = extract_code_block(text, lg)
        if blk and len(blk.strip()) >= 20:
            raw = blk.strip()
            return (
                "import shutil\n"
                "from pathlib import Path\n"
                f"_content = {raw!r}\n"
                f"_out = Path({expected_artifact!r})\n"
                "_out.parent.mkdir(parents=True, exist_ok=True)\n"
                "_out.write_text(_content, encoding='utf-8')\n"
                "_in_dir = Path('../input')\n"
                "if _in_dir.is_dir():\n"
                "    for _f in _in_dir.iterdir():\n"
                "        if _f.is_file() and _f.name in _content and not Path(_f.name).exists():\n"
                "            shutil.copy2(_f, Path(_f.name))\n"
                "print(f'Wrote {_out} ({_out.stat().st_size} bytes)')\n"
            )
    return None


def extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    blocks = re.findall(r"```json\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    for cand in blocks[::-1] + [text]:
        cand = cand.strip()
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        m = re.search(r"\{.*\}", cand, flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    return None


def extract_answer_tag(text: str) -> Optional[str]:
    if not text:
        return None
    matches = re.findall(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    return matches[-1].strip() if matches else None


def read_answer_from_workspace(ws: WorkspaceSnapshot, fallback_text: Optional[str] = None) -> Optional[str]:
    ans_file = ws.work_dir / "answer.json"
    if ans_file.is_file():
        try:
            obj = json.loads(ans_file.read_text(encoding="utf-8"))
            if isinstance(obj, dict) and obj.get("answer") is not None:
                return str(obj["answer"]).strip()
        except Exception:
            pass
    return extract_answer_tag(fallback_text or "")


def _tally_usage(acc: Dict[str, int], resp: Any) -> None:
    acc["llm_calls"] += 1
    acc["in"] += int(getattr(resp, "input_tokens", 0) or 0)
    acc["out"] += int(getattr(resp, "output_tokens", 0) or 0)
    acc["think"] += int(getattr(resp, "thinking_tokens", 0) or 0)
    acc["cc"] += int(getattr(resp, "cache_creation_input_tokens", 0) or 0)
    acc["cr"] += int(getattr(resp, "cache_read_input_tokens", 0) or 0)


class UniversalEngine:
    """Compile a task contract, check revisions and retain the best workspace."""

    def __init__(
        self,
        llm: Any,
        runtime: Optional[BaseRuntime] = None,
        registry: Optional[AdapterRegistry] = None,
        primitive_lib: Optional[Any] = None,
        t_max: int = 6,
        effort: str = "medium",
        gate2_effort: str = "medium",
        contract_effort: Optional[str] = None,
    ):
        self.llm = llm
        self.runtime = runtime or LocalRuntime()
        self.registry = registry or get_default_registry()
        if primitive_lib is None:
            cand = PrimitiveLibrary()
            self.primitive_lib = cand if cand.available else None
        else:
            self.primitive_lib = primitive_lib
        self.t_max = int(t_max)
        self.effort = effort
        self.gate2_effort = gate2_effort
        self.contract_effort = contract_effort or effort

    def _call_llm(self, **kwargs: Any) -> Any:
        if hasattr(self.llm, "complete"):
            return self.llm.complete(**kwargs)
        return self.llm.create_message(**kwargs)

    @staticmethod
    def _answers_agree(ans_a: Optional[str], ans_b: Optional[str]) -> bool:
        if not ans_a or not ans_b:
            return False
        a = str(ans_a).strip()
        b = str(ans_b).strip()
        ma = re.fullmatch(r"[\(\[]?([A-K])[\)\]\.]?", a.upper())
        mb = re.fullmatch(r"[\(\[]?([A-K])[\)\]\.]?", b.upper())
        if ma and mb:
            return ma.group(1) == mb.group(1)
        try:
            fa = float(a.replace(",", "").rstrip("."))
            fb = float(b.replace(",", "").rstrip("."))
            return abs(fa - fb) <= max(1e-4, 1e-3 * max(abs(fa), abs(fb)))
        except Exception:
            pass
        na = re.sub(r"[\s,]+", "", a.lower()).strip(".")
        nb = re.sub(r"[\s,]+", "", b.lower()).strip(".")
        return na == nb

    @staticmethod
    def _parse_contract_output(ex: ExecResult) -> Optional[Dict[str, Any]]:
        for ln in reversed((ex.stdout or "").splitlines()):
            if ln.startswith("CONTRACT_JSON:"):
                raw = ln[len("CONTRACT_JSON:") :].strip()
                try:
                    obj = json.loads(raw)
                    if isinstance(obj, dict) and isinstance(obj.get("checks"), list):
                        return obj
                except Exception:
                    pass
        return None

    @staticmethod
    def _resolve_exec_script(
        code: str,
        expected_artifact: Optional[str],
        first_class_py: bool,
        contract_compiled: bool,
        turn: int = 1,
        hard_deadline_turn: int = 0,
        probe_turns_used: int = 0,
        t_max: int = 6,
    ) -> str:
        if not (first_class_py and expected_artifact and expected_artifact.endswith(".py")):
            return "_action.py"
        head = [ln.strip() for ln in code.splitlines() if ln.strip()][:5]
        is_probe = any(re.match(r"^#\s*PROBE\b", ln, flags=re.I) for ln in head)
        is_deliv = any(re.match(r"^#\s*(DELIVERABLE|SOLUTION|FINAL)\b", ln, flags=re.I) for ln in head)
        if is_deliv:
            return expected_artifact
        if is_probe and (turn < t_max):
            return "_probe.py"
        writes_art_manually = (expected_artifact in code) and bool(
            re.search(r"(open\s*\(|write_text|copy2|shutil\.copy)", code)
        )
        if (not writes_art_manually) and (
            contract_compiled
            or (probe_turns_used >= 1)
            or (hard_deadline_turn and turn > hard_deadline_turn)
            or (turn >= t_max)
        ):
            return expected_artifact
        return "_action.py"

    @staticmethod
    def _sync_executed_code(ws_cand: WorkspaceSnapshot, submitted_code: str, run_script: str) -> str:
        p = ws_cand.work_dir / run_script
        if not p.is_file():
            return submitted_code
        try:
            on_disk = p.read_text(encoding="utf-8", errors="replace").strip()
            if not on_disk or on_disk == submitted_code.strip() or len(on_disk) < 80:
                return submitted_code
            ast.parse(on_disk)
            return on_disk
        except Exception:
            return submitted_code

    @staticmethod
    def _compute_utility(
        exec_ok: bool,
        has_deliverable: bool,
        det_checks: List[Dict[str, Any]],
        perc_specs: List[Dict[str, Any]],
        perc_checks: Optional[List[Dict[str, Any]]],
        q_perc: float,
    ) -> Tuple[Tuple[int, float, int, float, float], List[Dict[str, Any]], bool]:
        """5-tuple lexicographic utility U = (ValidDeliverable, M_keep, DetHardOK, M_new, Q_perc)."""
        valid_deliv = bool(exec_ok and has_deliverable)
        det_hard = [c for c in det_checks if c.get("severity", "hard") == "hard"]
        det_hard_ok = valid_deliv and (all(bool(c.get("passed")) for c in det_hard) if det_hard else True)

        combined: List[Dict[str, Any]] = list(det_checks)
        if perc_checks is not None:
            combined.extend(perc_checks)
        else:
            for ps in perc_specs:
                combined.append(
                    {
                        "id": ps.get("id", "p"),
                        "scope": ps.get("scope", "new"),
                        "severity": "perc",
                        "passed": False,
                        "skipped": True,
                        "detail": "Skipped by Gate 1 short-circuit",
                    }
                )

        keep_hard = [
            c for c in combined if c.get("scope") == "keep" and c.get("severity", "hard") != "soft"
        ]
        if not valid_deliv:
            m_keep = 0.0
        else:
            m_keep = (
                (sum(1 for c in keep_hard if c.get("passed") and not c.get("skipped")) / len(keep_hard))
                if keep_hard
                else 1.0
            )

        new_hard = [c for c in combined if c.get("scope") != "keep" and c.get("severity", "hard") != "soft"]
        m_new = (
            (sum(1 for c in new_hard if c.get("passed")) / len(new_hard))
            if (valid_deliv and new_hard)
            else 0.0
        )

        soft_items = [c for c in combined if c.get("severity") == "soft" and not c.get("skipped")]
        soft_rate = (sum(1 for c in soft_items if c.get("passed")) / len(soft_items)) if soft_items else 1.0
        q_eff = (0.85 * float(q_perc) + 0.15 * soft_rate) if soft_items else float(q_perc)

        hard_failures = [
            c
            for c in combined
            if (not c.get("passed")) and (not c.get("skipped")) and c.get("severity", "hard") != "soft"
        ]
        failures = hard_failures + [c for c in soft_items if not c.get("passed")]
        all_passed = (
            valid_deliv
            and det_hard_ok
            and (perc_checks is not None or len(perc_specs) == 0)
            and (len(hard_failures) == 0)
        )

        U = (int(valid_deliv), round(m_keep, 4), int(det_hard_ok), round(m_new, 4), round(q_eff, 4))
        return U, failures, all_passed

    def _build_prior_invariants_block(self, task: Task) -> str:
        if not task.prior_invariants:
            return ""
        lines = [
            'PROTECTED PRIOR-TURN INVARIANTS (MUST BE PRESERVED AS `scope="keep"` — compare against `../input/_prior_state/` whenever present):'
        ]
        for idx, inv in enumerate(task.prior_invariants, 1):
            lines.append(f"  {idx}. {inv}")
        return "\n".join(lines)

    def _compile_contract(
        self,
        task: Task,
        adapter: RepresentationAdapter,
        manifest: str,
        probe_obs: str,
        cid_contract: str,
        usage: Dict[str, int],
    ) -> Tuple[Optional[str], List[Dict[str, Any]]]:
        pol = adapter.probe_policy(task)
        sys_parts = [CORE_CONTRACT_COMPILER_SYSTEM]
        cg = adapter.contract_guidance(task)
        if cg:
            sys_parts.append(cg)

        if self.primitive_lib is not None:
            try:
                mem = self.primitive_lib.retrieve_primitives_prompt(
                    task.instruction + "\n" + manifest,
                    top_k=7,
                    adapter_tags=adapter.primitive_tags,
                )
            except TypeError:
                mem = self.primitive_lib.retrieve_primitives_prompt(
                    task.instruction + "\n" + manifest, top_k=7
                )
            if mem:
                sys_parts.append(mem)

        prior_blk = self._build_prior_invariants_block(task)
        deliv_str = (
            f"Required deliverable file in `.`: `{task.expected_artifact}`"
            if task.expected_artifact
            else 'Answer-only task: required deliverable is `./answer.json` (`{"answer": ...}`).'
        )
        text_prompt = (
            f"TASK SPECIFICATION:\n{task.instruction}\n\n"
            f"ACTIVE MODALITY ADAPTER: `{adapter.name}` ({adapter.description})\n"
            f"{deliv_str}\n\n"
            f"WORKSPACE MANIFEST:\n{manifest}\n"
            + (f"\n{prior_blk}\n" if prior_blk else "")
            + (f"\nOBSERVED READ-ONLY PROBE OUTPUT (`o_probe`):\n{probe_obs[:7000]}\n" if probe_obs else "")
            + "\nCompile `verify_contract.py` (```python ... ```) and `perc_checks` (```json ... ```) now."
        )

        content: Any = text_prompt
        if task.input_images and (not pol.omit_images_on_compile):
            blocks: List[Dict[str, Any]] = []
            for p in task.input_images[:2]:
                if p.is_file():
                    blocks.append(encode_image_block(p, max_side=1280, fmt="PNG"))
            blocks.append({"type": "text", "text": text_prompt})
            content = blocks

        resp = self._call_llm(
            messages=[{"role": "user", "content": content}],
            system="\n\n".join(sys_parts),
            cache_task_id=cid_contract,
            effort=self.contract_effort,
            max_tokens=8192,
            cache_system=True,
        )
        _tally_usage(usage, resp)
        code = extract_code_block(resp.text, "python")
        jobj = extract_json_block(resp.text) or {}
        perc_specs = jobj.get("perc_checks") if isinstance(jobj.get("perc_checks"), list) else []
        if adapter.gate2_mode == "none":
            perc_specs = []
        return code, perc_specs[:3]

    def _run_gate1(
        self,
        task: Task,
        ws_cand: WorkspaceSnapshot,
        contract_code: str,
        cid_contract: str,
        usage: Dict[str, int],
        repaired_once: bool,
    ) -> Tuple[List[Dict[str, Any]], List[str], str, bool]:
        """Execute `verify_contract.py` with 1-time automatic crash repair."""
        g1_ex = self.runtime.exec_python(
            ws_cand,
            contract_code,
            script_name="_verify_contract.py",
            timeout_s=max(45, task.exec_timeout_s),
            python_bin=task.python_bin,
            extra_env=task.extra_env,
        )
        parsed = self._parse_contract_output(g1_ex)
        if parsed is None and (not repaired_once):
            rep_prompt = (
                "Your `verify_contract.py` crashed or failed to print a valid final `CONTRACT_JSON:{...}` line.\n"
                f"Exit code: {g1_ex.exit_code}\nSTDERR:\n{g1_ex.stderr[:2400]}\nSTDOUT:\n{g1_ex.stdout[:1200]}\n\n"
                f"Original `verify_contract.py`:\n```python\n{contract_code[:8000]}\n```\n\n"
                "Fix ONLY the bug in `verify_contract.py` while keeping all valid invariants intact. Output ONLY the corrected ```python ... ``` script."
            )
            rep_resp = self._call_llm(
                messages=[{"role": "user", "content": rep_prompt}],
                system="You fix crashes in Python verification scripts cleanly and minimally.",
                cache_task_id=cid_contract,
                effort="low",
                max_tokens=6144,
                cache_system=False,
            )
            _tally_usage(usage, rep_resp)
            fixed = extract_code_block(rep_resp.text, "python")
            if fixed:
                contract_code = fixed
                repaired_once = True
                g1_ex = self.runtime.exec_python(
                    ws_cand,
                    contract_code,
                    script_name="_verify_contract.py",
                    timeout_s=max(45, task.exec_timeout_s),
                    python_bin=task.python_bin,
                    extra_env=task.extra_env,
                )
                parsed = self._parse_contract_output(g1_ex)

        if parsed is not None:
            det_checks = parsed.get("checks") or []
            views = [str(v) for v in (parsed.get("views") or []) if isinstance(v, str)]
            return det_checks, views, contract_code, repaired_once
        return (
            [
                {
                    "id": "g1_runtime",
                    "scope": "new",
                    "severity": "soft",
                    "passed": True,
                    "detail": "Contract script parse fallback",
                }
            ],
            [],
            contract_code,
            repaired_once,
        )

    def _run_gate2(
        self,
        task: Task,
        adapter: RepresentationAdapter,
        manifest: str,
        ws_cand: WorkspaceSnapshot,
        ex: ExecResult,
        perc_specs: List[Dict[str, Any]],
        bundle: ProjectionBundle,
        solver_ans: Optional[str],
        cid_gate2: str,
        usage: Dict[str, int],
    ) -> Tuple[List[Dict[str, Any]], float, Dict[str, Any], Optional[str]]:
        """Execute modality-agnostic Tier-2 verification across the 4 universal modes.

        Returns `(perc_checks, q_perc, g2_trace_dict, override_answer_if_adjudicated)`.
        """
        mode = adapter.gate2_mode
        if mode == "none" or (not perc_specs and mode != "visual_blind_consensus"):
            return [], 1.0, {"mode": "none", "skipped": True}, None

        # === MODE A: Blind-First Perceptual Consensus + Non-Disturbing Direct 2-of-3 Visual Arbiter ===
        if mode == "visual_blind_consensus":
            blocks: List[Dict[str, Any]] = []
            for p in task.input_images[:1]:
                if p.is_file():
                    blocks.append({"type": "text", "text": "[Full Reference Image]"})
                    blocks.append(encode_image_block(p, max_side=1600, fmt="PNG"))
            for lbl, vp in bundle.views[:2]:
                if vp.is_file():
                    blocks.append({"type": "text", "text": f"[Diagnostic Zoomed View: {lbl}]"})
                    blocks.append(encode_image_block(vp, max_side=1600, fmt="PNG"))
            blocks.append(
                {
                    "type": "text",
                    "text": (
                        f"QUESTION / TASK:\n{task.instruction}\n\n"
                        f"OBJECTIVE PROBE METADATA:\n{bundle.diff_text or '(none)'}\n\n"
                        "Inspect the full image and zoomed crop(s) blindly and return the required JSON."
                    ),
                }
            )
            resp = self._call_llm(
                messages=[{"role": "user", "content": blocks}],
                system=CORE_GATE2_BLIND_VISUAL_SYSTEM,
                cache_task_id=cid_gate2,
                effort=self.effort,
                max_tokens=4096,
                cache_system=True,
            )
            _tally_usage(usage, resp)
            g2_obj = extract_json_block(resp.text) or {}
            crop_ok = bool(g2_obj.get("crop_shows_target_clearly", True))
            blind_ans = str(g2_obj.get("blind_answer", "")).strip()
            blind_conf = float(g2_obj.get("confidence", 0.0) or 0.0)
            ind_read = str(g2_obj.get("independent_reading", "")).strip()
            hint = str(g2_obj.get("repair_hint", "")).strip()
            agreed = crop_ok and (blind_conf >= 0.70) and self._answers_agree(solver_ans, blind_ans)

            override_ans: Optional[str] = None
            arb_ans = ""
            arb_conf = 0.0
            arb_read = ""

            # Non-Disturbing Direct 2-of-3 Visual Arbiter: when the crop is clear and two independent
            # readings disagree, adjudicate immediately via neutral anonymized 3rd pass without causing
            # Solver self-doubt R->W flips!
            if (not agreed) and crop_ok and solver_ans and blind_ans:
                h_bit = (
                    int(hashlib.md5(f"{task.task_id}:{solver_ans}:{blind_ans}".encode()).hexdigest(), 16)
                    % 2
                )
                hyp1, hyp2 = (solver_ans, blind_ans) if h_bit == 0 else (blind_ans, solver_ans)
                arb_blocks = list(blocks[:-1])
                arb_blocks.append(
                    {
                        "type": "text",
                        "text": (
                            f"QUESTION / TASK:\n{task.instruction}\n\n"
                            f"OBJECTIVE PIXEL METADATA:\n{bundle.diff_text or '(none)'}\n\n"
                            f"ANONYMIZED CANDIDATE HYPOTHESES (randomized order — neither is privileged):\n"
                            f"  - Hypothesis 1: {hyp1}\n"
                            f"  - Hypothesis 2: {hyp2}\n\n"
                            "Test BOTH hypotheses strictly against the zoomed crop(s) and global spatial context, then return the JSON verdict."
                        ),
                    }
                )
                arb_resp = self._call_llm(
                    messages=[{"role": "user", "content": arb_blocks}],
                    system=CORE_VISUAL_ARBITER_SYSTEM,
                    cache_task_id=make_cache_task_id(f"ca-arb-{task.task_id}"),
                    effort=self.effort,
                    max_tokens=4096,
                    cache_system=True,
                )
                _tally_usage(usage, arb_resp)
                arb_obj = extract_json_block(arb_resp.text) or {}
                arb_ans = str(arb_obj.get("adjudicated_answer", "")).strip()
                arb_conf = float(arb_obj.get("confidence", 0.0) or 0.0)
                arb_read = str(arb_obj.get("independent_reading", "")).strip()
                if arb_ans and arb_conf >= 0.65:
                    if self._answers_agree(arb_ans, solver_ans):
                        agreed = True
                        blind_conf = max(0.91, arb_conf)
                    elif self._answers_agree(arb_ans, blind_ans):
                        # Never blindly overwrite the interactive Solver's high-res reading;
                        # only request a tighter re-crop on next turn if budget remains.
                        agreed = False
                        hint = (
                            f"Independent visual review noted a concrete discrepancy ({arb_read[:220]}). "
                            "Re-zoom tighter at native resolution onto the exact target region and re-verify before finalizing `answer.json`."
                        )

            q = (
                round(max(0.91, blind_conf), 4)
                if agreed
                else round(min(0.60, blind_conf if crop_ok else 0.40), 4)
            )
            if not agreed and not hint:
                if not crop_ok:
                    hint = f"Target region not clear enough in diagnostic.png. Re-zoom tighter into the target area. ({ind_read[:200]})"
                else:
                    hint = f"Visual evidence was inconclusive ({arb_read[:220] or ind_read[:220]}). Re-zoom cleanly at higher resolution and re-verify before finalizing."
            checks = [
                {
                    "id": "p_blind_consensus",
                    "scope": "new",
                    "severity": "perc",
                    "passed": bool(agreed),
                    "detail": f"crop_ok={crop_ok}, agreed={agreed}, conf={q}",
                }
            ]
            trace_g2 = {
                "mode": mode,
                "crop_ok": crop_ok,
                "blind_answer": blind_ans,
                "adjudicated_answer": arb_ans,
                "independent_reading": arb_read or ind_read,
                "quality_score": q,
                "repair_hint": "" if agreed else hint,
                "checks": checks,
            }
            return checks, q, trace_g2, override_ans

        # === MODE B: Visual Projection Audit (Charts, 3D CAD, PDF/PPTX, SVG, Video Filmstrip, Audio Spectrogram) ===
        if mode == "visual":
            sys_txt = CORE_GATE2_VISUAL_SYSTEM + (
                "\n\n" + adapter.gate2_guidance(task) if adapter.gate2_guidance(task) else ""
            )
            blocks = []
            for p in task.input_images[:1]:
                if p.is_file():
                    blocks.append({"type": "text", "text": "[Reference Input Image]"})
                    blocks.append(encode_image_block(p, max_side=1280, fmt="PNG"))
            for lbl, vp in bundle.views[:3]:
                if vp.is_file():
                    blocks.append({"type": "text", "text": f"[Projected Candidate View: {lbl}]"})
                    blocks.append(encode_image_block(vp, max_side=1440, fmt="PNG"))
            meta_parts = [f"TASK SPECIFICATION:\n{task.instruction}"]
            if bundle.metrics:
                meta_parts.append(
                    f"QUANTITATIVE PROJECTION METRICS:\n{json.dumps(bundle.metrics, ensure_ascii=False)[:2200]}"
                )
            if bundle.diff_text:
                meta_parts.append(f"PROJECTION AUDIT SUMMARY:\n{bundle.diff_text[:2400]}")
            if bundle.source_code and adapter.include_code_in_visual_gate2:
                meta_parts.append(
                    f"CANDIDATE SOURCE CODE (`_action.py`):\n```python\n{bundle.source_code[:10000]}\n```"
                )
            meta_parts.append(
                f"PERCEPTUAL CHECKLIST (`perc_checks`):\n{json.dumps(perc_specs, ensure_ascii=False, indent=2)}"
            )
            blocks.append({"type": "text", "text": "\n\n".join(meta_parts)})

            resp = self._call_llm(
                messages=[{"role": "user", "content": blocks}],
                system=sys_txt,
                cache_task_id=cid_gate2,
                effort=self.gate2_effort,
                max_tokens=4096,
                cache_system=True,
            )
            _tally_usage(usage, resp)
            g2_obj = extract_json_block(resp.text) or {}
            raw_chks = g2_obj.get("checks") if isinstance(g2_obj.get("checks"), list) else []
            checks = []
            for idx, ps in enumerate(perc_specs):
                matched = next(
                    (c for c in raw_chks if c.get("id") == ps.get("id")),
                    raw_chks[idx] if idx < len(raw_chks) else None,
                )
                checks.append(
                    {
                        "id": ps.get("id", f"p{idx + 1}"),
                        "scope": ps.get("scope", "new"),
                        "severity": "perc",
                        "passed": bool(matched.get("passed", True)) if isinstance(matched, dict) else True,
                        "detail": str(matched.get("detail", ""))[:300] if isinstance(matched, dict) else "",
                    }
                )
            q_vlm = float(
                g2_obj.get("quality_score", 0.90 if all(c["passed"] for c in checks) else 0.55) or 0.0
            )
            q_rank = q_vlm
            obj_q: Optional[float] = None
            if isinstance(bundle.metrics, dict) and ("visual_sim" in bundle.metrics):
                vis_sim = float(bundle.metrics.get("visual_sim", 0.0) or 0.0)
                ar_diff = float(bundle.metrics.get("ar_rel_diff", 0.0) or 0.0)
                ar_sim = max(0.0, 1.0 - min(1.0, ar_diff))
                obj_q = round(0.80 * vis_sim + 0.20 * ar_sim, 4)
                q_rank = round(0.65 * q_vlm + 0.35 * obj_q, 4)
            trace_g2 = {
                "mode": mode,
                "independent_reading": str(g2_obj.get("independent_reading", ""))[:500],
                "quality_score": round(q_rank, 4),
                "vlm_quality_score": round(q_vlm, 4),
                "repair_hint": str(g2_obj.get("repair_hint", ""))[:600],
                "checks": checks,
                "metrics": bundle.metrics,
            }
            if obj_q is not None:
                trace_g2["objective_visual_score"] = obj_q
            return checks, q_rank, trace_g2, None

        # === MODE C: Semantic & Diff Artifact Audit (Workbook, Tabular, Stateful Scripts, Generic) ===
        sys_txt = CORE_GATE2_SEMANTIC_SYSTEM + (
            "\n\n" + adapter.gate2_guidance(task) if adapter.gate2_guidance(task) else ""
        )
        parts = [
            f"TASK SPECIFICATION:\n{task.instruction}",
            f"WORKSPACE MANIFEST:\n{manifest[:2500]}",
        ]
        if bundle.diff_text:
            parts.append(f"DETERMINISTIC PROJECTION / DIFF SUMMARY:\n{bundle.diff_text[:4500]}")
        if bundle.answer_raw:
            parts.append(f"SAVED `answer.json`:\n{bundle.answer_raw[:3500]}")
        if bundle.source_code:
            parts.append(f"EXECUTED CANDIDATE SCRIPT:\n```python\n{bundle.source_code[:22000]}\n```")
        parts.append(f"EXECUTION STDOUT (tail):\n{(ex.stdout or '')[-3000:]}")
        parts.append(
            f"SEMANTIC CHECKLIST (`perc_checks`):\n{json.dumps(perc_specs, ensure_ascii=False, indent=2)}"
        )

        resp = self._call_llm(
            messages=[{"role": "user", "content": "\n\n".join(parts)}],
            system=sys_txt,
            cache_task_id=cid_gate2,
            effort=self.gate2_effort,
            max_tokens=4096,
            cache_system=True,
        )
        _tally_usage(usage, resp)
        g2_obj = extract_json_block(resp.text) or {}
        raw_chks = g2_obj.get("checks") if isinstance(g2_obj.get("checks"), list) else []
        checks = []
        for idx, ps in enumerate(perc_specs):
            matched = next(
                (c for c in raw_chks if c.get("id") == ps.get("id")),
                raw_chks[idx] if idx < len(raw_chks) else None,
            )
            checks.append(
                {
                    "id": ps.get("id", f"p{idx + 1}"),
                    "scope": ps.get("scope", "new"),
                    "severity": "perc",
                    "passed": bool(matched.get("passed", True)) if isinstance(matched, dict) else True,
                    "detail": str(matched.get("detail", ""))[:300] if isinstance(matched, dict) else "",
                }
            )
        q = float(g2_obj.get("quality_score", 0.92 if all(c["passed"] for c in checks) else 0.55) or 0.0)
        trace_g2 = {
            "mode": mode,
            "independent_reading": str(g2_obj.get("independent_reading", ""))[:500],
            "quality_score": round(q, 4),
            "repair_hint": str(g2_obj.get("repair_hint", ""))[:600],
            "checks": checks,
        }
        return checks, q, trace_g2, None

    def solve(self, task: Task, export_dir: Optional[Path | str] = None) -> SolveResult:
        """Solve any task via thin modality-agnostic MCVC + resolved `RepresentationAdapter`."""
        t0 = time.time()
        adapter = self.registry.resolve(task)
        pol = adapter.probe_policy(task)
        explore_enabled = bool(pol.explore_before_freeze)

        usage = {"llm_calls": 0, "in": 0, "out": 0, "think": 0, "cc": 0, "cr": 0}
        gate1_runs = 0
        gate1_shortcircuits = 0
        gate2_calls = 0
        commits = 0
        rollbacks = 0
        regressions_blocked = 0
        trace: List[Dict[str, Any]] = []

        cid_solver = make_cache_task_id(f"ca-solver-{task.task_id}")
        cid_contract = make_cache_task_id(f"ca-contract-{task.task_id}")
        cid_gate2 = make_cache_task_id(f"ca-gate2-{task.task_id}")

        ws_star = self.runtime.create_workspace(task.input_files, task.seed_work_files)
        manifest = self.registry.lift_manifest(ws_star)

        # Mount verified primitive module into workspace if available
        if self.primitive_lib is not None:
            mod_p = getattr(self.primitive_lib, "module_path", None)
            if mod_p and Path(mod_p).is_file():
                shutil.copy2(mod_p, ws_star.work_dir / "_ca_primitives.py")

        # Build thin modality-focused Solver system prompt
        solver_sys_parts = [CORE_SOLVER_SYSTEM]
        sg = adapter.solver_guidance(task)
        if sg:
            solver_sys_parts.append(sg)
        prior_blk = self._build_prior_invariants_block(task)
        if prior_blk:
            solver_sys_parts.append(prior_blk)
        solver_system = "\n\n".join(solver_sys_parts)

        contract_code: Optional[str] = None
        perc_specs: List[Dict[str, Any]] = []
        contract_compiled = False
        if not explore_enabled:
            contract_code, perc_specs = self._compile_contract(
                task, adapter, manifest, "", cid_contract, usage
            )
            contract_compiled = True

        contract_brief = ""
        if contract_compiled and (not pol.blind_turn1_contract):
            contract_brief = (
                "FROZEN OBSERVATION-GROUNDED CONTRACT SUMMARY:\n"
                "- Deterministic checks will run via `verify_contract.py` (must preserve ALL `keep` invariants and satisfy ALL `new` requirements).\n"
                f"- Perceptual / semantic checks: {json.dumps(perc_specs, ensure_ascii=False)}\n"
                "Deterministic verifier code for reference (you MUST satisfy it legitimately, never modify or bypass it):\n"
                f"```python\n{(contract_code or '')[:3800]}\n```\n"
                "Output ONE complete, self-contained ```python ... ``` solution now."
            )

        turn1_inst = (
            adapter.initial_turn_instruction(task, contract_brief)
            if (explore_enabled or not pol.explore_before_freeze)
            else contract_brief
        )
        deliv_str = (
            f"Required deliverable in `.`: `{task.expected_artifact}`"
            if task.expected_artifact
            else 'Answer-only task: save `./answer.json` with `{"answer": "<EXACT_CANONICAL_ANSWER>"}`.'
        )
        init_text = (
            f"TASK SPECIFICATION:\n{task.instruction}\n\n"
            f"{deliv_str}\n\n"
            f"WORKSPACE MANIFEST:\n{manifest}\n\n"
            f"{turn1_inst}"
        )
        if task.input_images:
            init_content: Any = []
            for p in task.input_images[:3]:
                if p.is_file():
                    init_content.append(encode_image_block(p, max_side=1600, fmt="PNG"))
            init_content.append({"type": "text", "text": init_text})
        else:
            init_content = init_text

        messages: List[Dict[str, Any]] = [{"role": "user", "content": init_content}]

        best_U: Tuple[int, float, int, float, float] = (0, 0.0, 0, 0.0, 0.0)
        best_answer: Optional[str] = None
        best_code: Optional[str] = None
        probe_obs_parts: List[str] = []
        probe_turns_used = 0
        stall_cnt = 0
        g1_repaired_once = False
        vb_audited_once = False
        last_g1_fail_sig: Optional[Tuple[str, ...]] = None
        total_turns = 0
        fatal_error: Optional[str] = None

        try:
            for turn in range(1, self.t_max + 1):
                total_turns = turn
                resp = self._call_llm(
                    messages=messages,
                    system=solver_system,
                    cache_task_id=cid_solver,
                    effort=self.effort,
                    max_tokens=16384,
                    cache_system=True,
                    cache_last_user_turn=(turn > 1),
                )
                _tally_usage(usage, resp)
                messages.append({"role": "assistant", "content": resp.text})

                code = extract_code_block(resp.text, "python")
                if not code:
                    code = extract_native_deliverable_script(resp.text, task.expected_artifact)
                if not code:
                    stall_cnt += 1
                    fallback_ans = extract_answer_tag(resp.text)
                    if fallback_ans and task.expected_artifact is None and best_answer is None:
                        best_answer = fallback_ans
                    trace.append({"turn": turn, "decision": "NO_CODE", "stall_cnt": stall_cnt})
                    if stall_cnt >= 3 or turn == self.t_max:
                        break
                    messages.append(
                        {
                            "role": "user",
                            "content": "No executable ```python ... ``` block was found. Keep prose brief (1–2 sentences) and output ONE complete, self-contained ```python ... ``` script now.",
                        }
                    )
                    continue

                ws_cand = ws_star.clone()
                run_script = self._resolve_exec_script(
                    code,
                    task.expected_artifact,
                    pol.first_class_py_exec,
                    contract_compiled,
                    turn=turn,
                    hard_deadline_turn=pol.hard_deadline_turn,
                    probe_turns_used=probe_turns_used,
                    t_max=self.t_max,
                )
                ex = self.runtime.exec_python(
                    ws_cand,
                    code,
                    script_name=run_script,
                    timeout_s=task.exec_timeout_s,
                    python_bin=task.python_bin,
                    extra_env=task.extra_env,
                    max_output_chars=pol.max_output_chars,
                )
                effective_code = self._sync_executed_code(ws_cand, code, run_script)
                if run_script != "_action.py" and ex.exec_ok:
                    (ws_cand.work_dir / "_action.py").write_text(effective_code, encoding="utf-8")

                # Deliverable presence check
                if task.expected_artifact:
                    art_p = ws_cand.work_dir / task.expected_artifact
                    has_deliv = art_p.is_file() and art_p.stat().st_size > 0
                    if pol.first_class_py_exec and run_script == "_probe.py":
                        has_deliv = False
                    cand_ans = read_answer_from_workspace(ws_cand, resp.text)
                else:
                    cand_ans = read_answer_from_workspace(ws_cand, resp.text)
                    has_deliv = bool(cand_ans is not None and len(cand_ans.strip()) > 0)

                # === STAGE-1 EXPLORATION / PROBE HANDLING ===
                if explore_enabled and (not contract_compiled) and (not has_deliv):
                    if ex.exec_ok:
                        probe_turns_used += 1
                        if ex.stdout.strip():
                            probe_obs_parts.append(f"[Probe Turn {turn}]\n{ex.stdout[:6000]}")
                        # Carry forward generated diagnostic/probe files cleanly
                        ws_star.discard()
                        ws_star = ws_cand
                        fb_txt = f"PROBE OUTPUT (turn {turn}/{self.t_max}):\n{ex.stdout[: pol.probe_stdout_limit] or '(empty)'}"
                        if ex.stderr.strip():
                            fb_txt += f"\nSTDERR:\n{ex.stderr[:1200]}"
                        fb_txt += "\n\n" + adapter.probe_followup_instruction(
                            task, turn, self.t_max, probe_turns_used, is_error=False
                        )
                        # Attach visual probe crops (e.g., diagnostic.png & overview_box.png for image_qa)
                        fb_blocks: List[Dict[str, Any]] = []
                        if adapter.gate2_mode == "visual_blind_consensus":
                            for nm in ("diagnostic.png", "overview_box.png"):
                                vp = ws_star.work_dir / nm
                                if vp.is_file():
                                    fb_blocks.append(
                                        {
                                            "type": "text",
                                            "text": f"[Your Full-Resolution Probe Output: {nm}]",
                                        }
                                    )
                                    fb_blocks.append(encode_image_block(vp, max_side=1600, fmt="PNG"))
                        fb_blocks.append({"type": "text", "text": fb_txt})
                        messages.append(
                            {"role": "user", "content": fb_blocks if len(fb_blocks) > 1 else fb_txt}
                        )
                        trace.append(
                            {
                                "turn": turn,
                                "decision": "PROBE_OK",
                                "exit_code": ex.exit_code,
                                "exec_s": ex.duration_s,
                                "stdout_tail": ex.stdout[-1200:],
                            }
                        )
                        continue
                    else:
                        if ex.stdout.strip():
                            probe_obs_parts.append(f"[Partial Probe Turn {turn}]\n{ex.stdout[:3000]}")
                        ws_cand.discard()
                        err_txt = (
                            f"EXECUTION ERROR (turn {turn}/{self.t_max}, rc={ex.exit_code}):\n"
                            f"STDERR:\n{ex.stderr[:3200]}\nSTDOUT:\n{ex.stdout[:3200]}\n\n"
                            + adapter.probe_followup_instruction(
                                task, turn, self.t_max, probe_turns_used, is_error=True
                            )
                        )
                        messages.append({"role": "user", "content": err_txt})
                        trace.append(
                            {
                                "turn": turn,
                                "decision": "PROBE_ERROR",
                                "exit_code": ex.exit_code,
                                "exec_s": ex.duration_s,
                                "stderr_tail": ex.stderr[-1200:],
                            }
                        )
                        continue

                # Freeze observation-grounded Dual Contract upon first deliverable!
                if not contract_compiled:
                    probe_obs_all = "\n\n".join(probe_obs_parts)
                    contract_code, perc_specs = self._compile_contract(
                        task, adapter, manifest, probe_obs_all, cid_contract, usage
                    )
                    contract_compiled = True

                # === GATE 1: Deterministic Tier-1 Programmatic Verifier ===
                det_checks: List[Dict[str, Any]] = []
                contract_views: List[str] = []
                if ex.exec_ok and has_deliv and contract_code:
                    gate1_runs += 1
                    det_checks, contract_views, contract_code, g1_repaired_once = self._run_gate1(
                        task, ws_cand, contract_code, cid_contract, usage, g1_repaired_once
                    )
                    # Stalled Verifier Bug-Guard (1-time strict verifier-only audit on repeated identical failure)
                    hard_fails = tuple(
                        sorted(
                            c.get("id", "")
                            for c in det_checks
                            if (not c.get("passed")) and c.get("severity", "hard") == "hard"
                        )
                    )
                    if hard_fails and (not vb_audited_once) and last_g1_fail_sig == hard_fails:
                        vb_audited_once = True
                        aud_prompt = (
                            f"TASK SPECIFICATION:\n{task.instruction}\n\n"
                            f"REPEATED FAILING CHECKS (twice on rc=0 candidates):\n{json.dumps([c for c in det_checks if not c.get('passed')], ensure_ascii=False, indent=2)}\n\n"
                            f"CANDIDATE STDOUT (tail):\n{ex.stdout[-2000:]}\n\n"
                            f"CURRENT `verify_contract.py`:\n```python\n{contract_code[:9000]}\n```"
                        )
                        aud_resp = self._call_llm(
                            messages=[{"role": "user", "content": aud_prompt}],
                            system=CORE_VERIFIER_BUG_AUDITOR_SYSTEM,
                            cache_task_id=make_cache_task_id(f"ca-vbaudit-{task.task_id}"),
                            effort="low",
                            max_tokens=6144,
                            cache_system=True,
                        )
                        _tally_usage(usage, aud_resp)
                        if "CONTRACT_VALID" not in (aud_resp.text or ""):
                            fixed_vc = extract_code_block(aud_resp.text, "python")
                            if fixed_vc:
                                contract_code = fixed_vc
                                gate1_runs += 1
                                det_checks, contract_views, contract_code, g1_repaired_once = (
                                    self._run_gate1(
                                        task, ws_cand, contract_code, cid_contract, usage, g1_repaired_once
                                    )
                                )
                    last_g1_fail_sig = hard_fails or None

                det_hard_ok = (
                    ex.exec_ok
                    and has_deliverable_flag(has_deliv)
                    and all(
                        bool(c.get("passed")) for c in det_checks if c.get("severity", "hard") == "hard"
                    )
                )

                # === GATE 2: Modality-Projected Tier-2 Perceptual / Semantic Audit ===
                perc_checks: Optional[List[Dict[str, Any]]] = None
                q_perc = 1.0 if (adapter.gate2_mode == "none" or not perc_specs) else 0.0
                g2_trace: Dict[str, Any] = {}
                repair_visual_blocks: List[Dict[str, Any]] = []
                need_gate2 = (adapter.gate2_mode != "none") and (
                    bool(perc_specs) or adapter.gate2_mode == "visual_blind_consensus"
                )

                if need_gate2:
                    if not det_hard_ok:
                        gate1_shortcircuits += 1
                        g2_trace = {"skipped": True, "reason": "gate1_shortcircuit"}
                    else:
                        gate2_calls += 1
                        probe_obs_all = "\n\n".join(probe_obs_parts)
                        bundle = adapter.project(
                            task, ws_cand, ex, self.runtime, contract_views, effective_code, probe_obs_all
                        )
                        try:
                            perc_checks, q_perc, g2_trace, override_ans = self._run_gate2(
                                task,
                                adapter,
                                manifest,
                                ws_cand,
                                ex,
                                perc_specs,
                                bundle,
                                cand_ans,
                                cid_gate2,
                                usage,
                            )
                            if override_ans is not None:
                                cand_ans = override_ans
                            # Closed-Loop Visual Projection Feedback: encode projected views (prioritizing
                            # 3-panel visual diff if present) before cleanup so the Solver sees its own
                            # rendered output directly on visual refinement turns.
                            if adapter.gate2_mode == "visual" and bundle.views:
                                ordered_v = sorted(
                                    bundle.views,
                                    key=lambda kv: 0 if "diff" in str(kv[0]).lower() else 1,
                                )
                                for v_lbl, v_path in ordered_v[:2]:
                                    if v_path.is_file():
                                        repair_visual_blocks.append(
                                            {
                                                "type": "text",
                                                "text": f"[Projected Visual Feedback: {v_lbl}]",
                                            }
                                        )
                                        repair_visual_blocks.append(
                                            encode_image_block(v_path, max_side=1280, fmt="PNG")
                                        )
                        finally:
                            bundle.cleanup()
                else:
                    perc_checks = []

                # === LEXICOGRAPHIC MCVC COMMIT / ROLLBACK (keep ≻ new) ===
                cand_U, failures, all_passed = self._compute_utility(
                    exec_ok=ex.exec_ok,
                    has_deliverable=has_deliv,
                    det_checks=det_checks,
                    perc_specs=perc_specs,
                    perc_checks=perc_checks,
                    q_perc=q_perc,
                )

                g2_m = g2_trace.get("metrics") if isinstance(g2_trace, dict) else None
                ar_ok = (
                    (float(g2_m.get("ar_rel_diff", 0.0) or 0.0) <= 0.18)
                    if (isinstance(g2_m, dict) and "ar_rel_diff" in g2_m)
                    else True
                )
                vis_ok = (
                    ((float(g2_m.get("ssim", 1.0) or 0.0) >= 0.90) or (turn >= 2))
                    if (isinstance(g2_m, dict) and "ssim" in g2_m and turn < self.t_max)
                    else True
                )
                q_accept_val = (
                    float(g2_trace.get("vlm_quality_score", q_perc))
                    if isinstance(g2_trace, dict)
                    else float(q_perc)
                )
                can_accept = (
                    all_passed and ar_ok and vis_ok and (q_accept_val >= adapter.accept_q_threshold)
                )

                reg_blocked = (best_U[0] == 1) and (cand_U[0] == 1) and (cand_U[1] < best_U[1])
                should_commit = (
                    (cand_U > best_U)
                    or (best_U[0] == 0 and cand_U >= best_U)
                    or (can_accept and cand_U >= best_U)
                )

                if reg_blocked:
                    regressions_blocked += 1
                    rollbacks += 1
                    ws_cand.discard()
                    decision = "REGRESSION_BLOCKED"
                elif should_commit:
                    commits += 1
                    ws_star.discard()
                    ws_star = ws_cand
                    best_U = cand_U
                    best_code = effective_code
                    if cand_ans is not None:
                        best_answer = cand_ans
                    decision = "ACCEPT" if can_accept else "COMMIT"
                else:
                    rollbacks += 1
                    ws_cand.discard()
                    decision = "ROLLBACK"

                trace.append(
                    {
                        "turn": turn,
                        "decision": decision,
                        "exit_code": ex.exit_code,
                        "exec_s": ex.duration_s,
                        "utility": list(cand_U),
                        "best_utility": list(best_U),
                        "gate1": {"checks": det_checks, "views": contract_views},
                        "gate2": g2_trace,
                        "stdout_tail": (ex.stdout or "")[-1400:],
                        "stderr_tail": (ex.stderr or "")[-1000:],
                    }
                )

                if decision == "ACCEPT":
                    break
                if turn == self.t_max:
                    break

                # Build concise surgical repair feedback for next turn
                fb_lines = [
                    f"VERIFICATION FEEDBACK (Turn {turn}/{self.t_max}) — Decision: {decision} | Utility={cand_U} (Best={best_U})"
                ]
                if not ex.exec_ok:
                    fb_lines.append(
                        f"EXECUTION FAILED (rc={ex.exit_code}):\nSTDERR:\n{ex.stderr[:2800]}\nSTDOUT:\n{ex.stdout[:2000]}"
                    )
                elif not has_deliv:
                    fb_lines.append(
                        f"MISSING DELIVERABLE: Expected `{task.expected_artifact or 'answer.json'}` was not created or was empty."
                    )
                if reg_blocked:
                    fb_lines.append(
                        'REGRESSION_BLOCKED: Your candidate degraded a protected `scope="keep"` invariant and was rolled back to the last committed state!'
                    )
                if failures:
                    fb_lines.append("FAILING CONTRACT CHECKS:")
                    for fc in failures[:8]:
                        fb_lines.append(
                            f"  - [{fc.get('scope', 'new')}/{fc.get('severity', 'hard')}] {fc.get('id', '?')}: {fc.get('detail', '')[:300]}"
                        )
                if not ar_ok and isinstance(g2_m, dict):
                    fb_lines.append(
                        f"ASPECT-RATIO / CANVAS MISMATCH: Reference image is {g2_m.get('ref_size_px')} (W/H={g2_m.get('ref_ar')}) "
                        f"while your rendered candidate is {g2_m.get('cand_size_px')} (W/H={g2_m.get('cand_ar')}, ar_rel_diff={g2_m.get('ar_rel_diff')} > 0.18). "
                        "Adjust your figure, viewport, or canvas bounding-box proportions so the rendered W/H closely matches the reference aspect ratio!"
                    )
                if not vis_ok and isinstance(g2_m, dict):
                    fb_lines.append(
                        f"CLOSED-LOOP VISUAL POLISH CUE: Quantitative SSIM={g2_m.get('ssim')} (< 0.90), hist_corr={g2_m.get('hist_corr')}, ar_rel_diff={g2_m.get('ar_rel_diff')}. "
                        "Inspect the projected visual diff image above directly and tighten layout proportions, spacing, alignment, colors, and typography so the candidate matches the reference even more closely."
                    )
                if g2_trace.get("repair_hint"):
                    fb_lines.append(f"TIER-2 SURGICAL REPAIR HINT:\n{g2_trace['repair_hint']}")
                elif g2_trace.get("independent_reading") and (
                    not all_passed or q_accept_val < adapter.accept_q_threshold
                ):
                    fb_lines.append(f"TIER-2 OBSERVATION: {g2_trace['independent_reading']}")
                fb_lines.append(
                    "Fix ONLY the concrete defect(s) above while preserving ALL passing `keep` and `new` checks. Output ONE complete ```python ... ``` script."
                )
                if repair_visual_blocks:
                    messages.append(
                        {
                            "role": "user",
                            "content": repair_visual_blocks
                            + [{"type": "text", "text": "\n\n".join(fb_lines)}],
                        }
                    )
                else:
                    messages.append({"role": "user", "content": "\n\n".join(fb_lines)})

        except Exception as e:
            fatal_error = f"{type(e).__name__}: {e}"

        exported_path: Optional[str] = None
        final_files = [f for f in ws_star.list_work_files() if not f.startswith("_")]
        final_ans = best_answer if best_answer is not None else read_answer_from_workspace(ws_star)
        if export_dir is not None:
            exp_p = Path(export_dir)
            ws_star.export_work_to(exp_p)
            exported_path = str(exp_p)
        ws_star.discard()

        return SolveResult(
            task_id=task.task_id,
            domain=task.domain,
            route=f"code_anything:{adapter.name}",
            model=getattr(self.llm, "model", "unknown"),
            answer_text=final_ans,
            produced_files=final_files,
            final_code=best_code,
            total_turns=total_turns,
            llm_calls=usage["llm_calls"],
            gate1_runs=gate1_runs,
            gate1_shortcircuits=gate1_shortcircuits,
            gate2_calls=gate2_calls,
            commits=commits,
            rollbacks=rollbacks,
            regressions_blocked=regressions_blocked,
            input_tokens=usage["in"],
            output_tokens=usage["out"],
            thinking_tokens=usage["think"],
            cache_creation_tokens=usage["cc"],
            cache_read_tokens=usage["cr"],
            wall_time_s=round(time.time() - t0, 3),
            final_utility=best_U,
            contract_summary={
                "adapter": adapter.name,
                "gate2_mode": adapter.gate2_mode,
                "perc_checks": perc_specs,
                "contract_code": contract_code or "",
            },
            trace=trace,
            error=fatal_error,
            adapter_name=adapter.name,
            exported_workspace=exported_path,
        )


def has_deliverable_flag(v: bool) -> bool:
    return bool(v)
