from __future__ import annotations

from pathlib import Path
from typing import List

from codeanything.adapters.base import RepresentationAdapter
from codeanything.adapters.tabular import TabularAdapter
from codeanything.core.types import ExecResult, ProbePolicy, ProjectionBundle, Task
from codeanything.runtime.base import BaseRuntime, WorkspaceSnapshot


class MathOptAdapter(RepresentationAdapter):
    """Handles mathematical modeling, LP/MILP optimization, and exact numerical reasoning."""

    name = "math_opt"
    description = "Mathematical modeling, LP/MILP optimization, and exact analytical computation."
    priority = 30
    gate2_mode = "none"
    accept_q_threshold = 0.90
    primitive_tags = ("json", "answer", "numeric", "math", "opt", "ast")

    def matches(self, task: Task) -> bool:
        if task.input_images or task.expected_artifact is not None:
            return False
        in_exts = {Path(k).suffix.lower() for k in task.input_files.keys()}
        return not bool(in_exts & TabularAdapter.TABULAR_EXTS)

    def probe_policy(self, task: Task) -> ProbePolicy:
        return ProbePolicy(explore_before_freeze=False, blind_turn1_contract=False)

    def solver_guidance(self, task: Task) -> str:
        return (
            "Modality Hygiene (Mathematical Modeling & Optimization):\n"
            "- Carefully formalize every decision variable, unit, sign (`<=` vs `>=`), and constraint before coding.\n"
            "- **CRITICAL INTEGRALITY RULE**: Whenever decision variables count discrete items, **servings/units of foods or products**, vehicles, people, batches, facilities, shifts, or routes (unless fractional/continuous quantities like liters/kg/hours/dollars/percentages are explicitly allowed), ALWAYS formulate as an **integer/binary MILP** (`scipy.optimize.milp` with `integrality=1` or `pulp.LpInteger`/`pulp.LpBinary`), NEVER a continuous LP relaxation!\n"
            '- Cross-verify every constraint residual, domain integrality, and objective value independently in Python, and save `answer.json` with `{"answer": "<EXACT_CANONICAL_ANSWER>", "evidence": {...}}`.'
        )

    def contract_guidance(self, task: Task) -> str:
        return (
            "Modality Contract Rules (Mathematical Modeling & Optimization):\n"
            "- Audit **Domain Discreteness / Integrality** strictly! Whenever decision variables represent indivisible discrete items, **servings or units of foods/products**, batches, vehicles, people, facilities, shifts, routes, or tasks (unless the prompt explicitly permits continuous/fractional quantities like liters/kg/hours/dollars/percentages), enforce **integer/binary decision variables (`MILP`)** (`scipy.optimize.milp` or `pulp.LpInteger`/`LpBinary`) — NEVER accept a continuous LP relaxation (`lp_opt or mi_opt`) when counting discrete units/servings!\n"
            "- In `verify_contract.py`, independently formulate and solve the problem from scratch from the specification text, and assert as HARD checks BOTH (a) feasibility + domain integrality of every decision variable, and (b) close agreement (`rtol <= 1e-3`) between `answer.json` (`answer`) and your independently solved MILP/exact optimum.\n"
            '- Return `{"perc_checks": []}` (exact deterministic mathematical verification handles Tier-1 cleanly without needing Tier-2 visual/semantic judging).'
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
        ans_path = ws_cand.work_dir / "answer.json"
        ans_raw = (
            ans_path.read_text(encoding="utf-8", errors="replace")[:4000] if ans_path.is_file() else ""
        )
        return ProjectionBundle(source_code=(effective_code or "")[:16000], answer_raw=ans_raw)
