from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from codeanything.adapters.base import RepresentationAdapter
from codeanything.core.types import ExecResult, ProbePolicy, ProjectionBundle, Task
from codeanything.runtime.base import BaseRuntime, WorkspaceSnapshot


class TabularAdapter(RepresentationAdapter):
    """Handles CSV/TSV/JSON/Parquet statistical analysis and structured analytical Q&A."""

    name = "tabular"
    description = "Tabular & statistical data analysis over CSV/TSV/JSON/Parquet datasets."
    priority = 25
    gate2_mode = "semantic_artifact"
    accept_q_threshold = 0.90
    primitive_tags = ("json", "answer", "numeric", "data", "table", "ast")

    TABULAR_EXTS = {".csv", ".tsv", ".json", ".parquet"}

    def matches(self, task: Task) -> bool:
        if task.input_images or task.expected_artifact is not None:
            return False
        in_exts = {Path(k).suffix.lower() for k in task.input_files.keys()}
        return bool(in_exts & self.TABULAR_EXTS)

    def probe_policy(self, task: Task) -> ProbePolicy:
        return ProbePolicy(
            explore_before_freeze=True,
            max_probe_turns=1,
            hard_deadline_turn=1,
            blind_turn1_contract=False,
        )

    def lift_file(self, path: Path, rel_name: str) -> Optional[str]:
        if path.suffix.lower() != ".csv":
            return None
        try:
            lines_csv = path.read_text(encoding="utf-8", errors="replace").splitlines()
            head = lines_csv[:6]
            return (
                f"[csv rows={max(0, len(lines_csv) - 1)} preview: "
                + " | ".join(h[:140] for h in head)
                + "]"
            )
        except Exception:
            return None

    def solver_guidance(self, task: Task) -> str:
        return (
            "Modality Hygiene (Tabular & Statistical Analysis):\n"
            "- Inspect actual `dtypes`, per-column vs listwise null counts, string-null sentinels (`'?'`, `'NA'`, `''`), and date formats (`dayfirst` check!) before computing final metrics. Avoid unnecessary listwise deletion of unrelated columns when computing single-column stats.\n"
            "- Use standard **sample statistics (`ddof=1`, pandas default)** unless 'population' std/variance is explicitly stated.\n"
            "- Follow exact requested output syntax cleanly: balanced delimiters (never double-nest empty brackets like `@key[[]]`—use `@key[]` when empty unless literal `[]` is requested), standard Python `str(dict)` spacing (`{'a': 1}`), and no extra quotes around numeric scalars unless explicitly specified."
        )

    def contract_guidance(self, task: Task) -> str:
        return (
            "Modality Contract Rules (Tabular & Statistical Analysis):\n"
            "- Verify ONLY indisputable objective invariants explicitly stated in the prompt (exact requested keys/tokens, balanced brackets, exact decimal rounding when stated, non-NaN numeric sanity, independent recomputation of unambiguous metrics grounded strictly in observed schema/manifest).\n"
            '- NEVER invent unrequested prefixes (e.g., `@@`) or demand per-row arrays when the prompt asks for a scalar or feature name! Use sample statistics (`ddof=1`) unless population is explicitly specified. Mark ambiguous tie-breaking or alternative grouping conventions as `severity="soft"`.\n'
            "- Emit 1–2 neutral `perc_checks` for Tier-2 methodological & format audit."
        )

    def gate2_guidance(self, task: Task) -> str:
        return (
            "Tabular Semantic Audit Focus:\n"
            "- Check concrete analytical/format bugs ONLY: exact requested output keys & balanced brackets, exact decimal rounding, complete date parsing (`dayfirst`), proper sentinel (`'?'`/`'NA'`) & null handling, `ddof=1` (unless population stated), and consistency between computed STDOUT and `answer.json`.\n"
            "- STRICT ZERO-NITPICK RULE: If `answer.json` already contains accurately computed values matching the prompt's methodology and required format, ALWAYS accept (`quality_score >= 0.92`)—never reject for script style, stdout formatting, or arbitrary tie-breaking among equal-count items!"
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
        act_path = ws_cand.work_dir / "_action.py"
        code = (
            act_path.read_text(encoding="utf-8", errors="replace")[:24000]
            if act_path.is_file()
            else (effective_code or "")[:24000]
        )
        ans_path = ws_cand.work_dir / "answer.json"
        ans_raw = (
            ans_path.read_text(encoding="utf-8", errors="replace")[:4000] if ans_path.is_file() else ""
        )
        return ProjectionBundle(source_code=code, answer_raw=ans_raw, diff_text=probe_obs[:2400])
