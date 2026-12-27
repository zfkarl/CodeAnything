from __future__ import annotations

from typing import List

from codeanything.adapters.base import RepresentationAdapter
from codeanything.core.types import ExecResult, ProbePolicy, ProjectionBundle, Task
from codeanything.runtime.base import BaseRuntime, WorkspaceSnapshot


class StatefulScriptAdapter(RepresentationAdapter):
    """Handles multi-step stateful executable script deliverables (e.g., `solution.py`)
    with first-class `# PROBE`/`# DELIVERABLE` execution, 12k-char batched probe budget,
    replay-safe Tier-1 Gate 1, and deep Tier-2 Semantic & Side-Effect Auditing."""

    name = "stateful_script"
    description = "Stateful multi-step executable scripts (.py) with isolated replay and semantic side-effect auditing."
    priority = 15
    gate2_mode = "semantic_artifact"
    accept_q_threshold = 0.90
    primitive_tags = ("ast", "python", "script", "replay", "isolated", "self_contained", "execution")

    def matches(self, task: Task) -> bool:
        return bool(task.expected_artifact and task.expected_artifact.lower().endswith(".py"))

    def probe_policy(self, task: Task) -> ProbePolicy:
        return ProbePolicy(
            explore_before_freeze=True,
            max_probe_turns=3,
            hard_deadline_turn=3,
            blind_turn1_contract=False,
            first_class_py_exec=True,
            max_output_chars=16000,
            probe_stdout_limit=12000,
        )

    def solver_guidance(self, task: Task) -> str:
        art = task.expected_artifact or "solution.py"
        return (
            "Modality Hygiene (Stateful Executable Scripts):\n"
            f"- Tag read-only discovery scripts with `# PROBE` on line 1 (runs cleanly without touching `{art}`). Batch API docs/signatures/`page_limit` bounds, credentials, and sample records into 1–2 compact probes (wrapping each sub-probe in `try/except`, printing compact single-line summaries rather than huge indented JSON!).\n"
            f"- Put `# DELIVERABLE` on line 1 when ready to save and execute `{art}` directly (NO self-copy boilerplate needed!). Paginate ALL list endpoints, handle edge cases carefully, use bare canonical numbers when submitting numeric answers, and print a clear post-action verification summary."
        )

    def contract_guidance(self, task: Task) -> str:
        art = task.expected_artifact or "solution.py"
        return (
            "Modality Contract Rules (Stateful Executable Scripts):\n"
            "- Keep Tier-1 strictly REPLAY-SAFE! Check ONLY:\n"
            f"  (1) `cap.ast_check_script({art!r}, required_symbols=...)` (valid syntax & observed API/completion hooks grounded strictly in `o_probe`),\n"
            f"  (2) `cap.replay_script_isolated({art!r}, timeout_s=45, preserve_input=True)` (clean fresh-state `rc=0` execution!), and\n"
            "  (3) simple deterministic source/stdout checks (pagination loop present, bare canonical number format if numeric answer requested).\n"
            "- STRICTLY FORBID manually instantiating internal database/world/ORM objects or custom DB snapshot hooks inside `verify_contract.py` (Tier-2 Semantic Audit thoroughly audits all multi-step logic, filtering, pagination, and `scope='keep'` side effects!).\n"
            "- Always emit 2–3 focused `perc_checks` for Tier-2 Semantic & Side-Effect Audit."
        )

    def initial_turn_instruction(self, task: Task, contract_brief: str) -> str:
        art = task.expected_artifact or "solution.py"
        return (
            "STAGE 1 (BUDGET-AWARE BATCHED DISCOVERY — 1–2 COMPACT PROBE TURNS, HARD CAP 3):\n"
            f"- Tag read-only exploration scripts with `# PROBE` on line 1 (runs cleanly without touching `{art}`).\n"
            f"- When ready to submit & execute your complete solution, put `# DELIVERABLE` on line 1 — the runtime automatically saves your script as `{art}` and executes it directly.\n"
            "- On Turn 1, write ONE comprehensive batched `# PROBE` script (wrapping each sub-probe in `try/except`, printing compact single-line parameter/field summaries!) to discover relevant apps/APIs, exact endpoint parameter names & `page_limit` bounds (including mutation endpoints!), credentials/profiles, and initial record schemas.\n"
            f"- Submit `# DELIVERABLE` as soon as you know the exact read/write schemas & data (ideally Turn 2–3, HARD DEADLINE Turn 4!) so multiple turns remain for isolated replay and Tier-2 semantic verification & surgical repair.\n"
            "- Keep prose brief (1–2 sentences) and output ONE complete ```python ... ``` `# PROBE` script now."
        )

    def probe_followup_instruction(
        self, task: Task, turn: int, t_max: int, probe_turns_used: int, is_error: bool = False
    ) -> str:
        art = task.expected_artifact or "solution.py"
        if is_error:
            if turn >= 3:
                return f"HARD DEADLINE ({turn}/{t_max}): Fix the error above and put `# DELIVERABLE` on line 1 to write and cleanly execute (rc=0) your complete self-contained `{art}` on the NEXT turn!"
            return super().probe_followup_instruction(task, turn, t_max, probe_turns_used, is_error=True)
        if turn >= 3:
            return (
                f"HARD PROBE DEADLINE (turn {turn}/{t_max}): Do NOT run another `# PROBE` script! "
                f"On the NEXT turn you MUST put `# DELIVERABLE` on line 1 to write and execute your complete self-contained `{art}` "
                "(printing a concise post-action verification summary) so remaining turns can run isolated replay and Tier-2 semantic verification & repair!"
            )
        if turn == 2:
            return (
                f"Probe {probe_turns_used} recorded ({turn}/{t_max}). "
                f"If you already have all read/write endpoint parameter names and record schemas, put `# DELIVERABLE` on line 1 NOW to save & execute `{art}` on Turn 3! "
                "(Only if a critical nested record field or mutation endpoint signature is still unseen, run ONE final compact `# PROBE` on Turn 3 — Turn 4 is the absolute deadline for `# DELIVERABLE`!)"
            )
        return (
            f"Probe {probe_turns_used} recorded ({turn}/{t_max}). "
            "Batch ALL remaining record/mutation-endpoint inspections (compact prints + `try/except`) into ONE `# PROBE` script on Turn 2, "
            "OR put `# DELIVERABLE` on line 1 now if everything is already confirmed!"
        )

    def gate2_guidance(self, task: Task) -> str:
        return (
            "Stateful Script Semantic & Side-Effect Audit Focus:\n"
            "- Cross-check EVERY single requirement, sub-task, filter condition, date/time window, sorting/tie-break rule, pagination loop, and completion/answer hook in `TASK SPECIFICATION` line-by-line against BOTH the script AND its STDOUT!\n"
            "- Catch concrete subtle defects: missed sub-tasks (e.g., completing 8 of 9 requested actions), uncalled completion/answer hooks, decorative currency symbols when bare numeric value expected, incomplete API pagination (`page_index=0` only), wrong filtering/date/sorting/contact matching, silent no-ops (0 records matched without exhausting alternate pages/endpoints), or unintended `scope='keep'` mutations to unrelated records/users.\n"
            "- Accept cleanly (`quality_score >= 0.92`) ONLY when every requested sub-task is verified complete in STDOUT and documented APIs are called cleanly without unintended side effects."
        )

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
        art = task.expected_artifact or "solution.py"
        art_file = ws_cand.work_dir / art
        code = (
            art_file.read_text(encoding="utf-8", errors="replace")[:32000]
            if art_file.is_file()
            else (effective_code or "")[:32000]
        )
        return ProjectionBundle(diff_text=probe_obs[:5000], source_code=code)
