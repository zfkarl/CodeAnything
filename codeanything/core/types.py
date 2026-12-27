from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class Task:
    """Universal modality-agnostic task specification."""

    task_id: str
    instruction: str
    domain: str = "open_world"
    input_files: Dict[str, Path] = field(default_factory=dict)
    seed_work_files: Dict[str, Path] = field(default_factory=dict)
    input_images: List[Path] = field(default_factory=list)
    expected_artifact: Optional[str] = None
    adapter_hint: Optional[str] = None
    python_bin: Optional[str] = None
    exec_timeout_s: int = 45
    extra_env: Dict[str, str] = field(default_factory=dict)
    prior_invariants: List[str] = field(default_factory=list)  # For Continuous Multi-Turn Editing
    meta: Dict[str, Any] = field(default_factory=dict)  # Never sent to LLM


@dataclass
class ExecResult:
    """Outcome of one isolated sandbox execution."""

    exec_ok: bool
    exit_code: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool = False
    produced_files: List[str] = field(default_factory=list)


@dataclass
class ProbePolicy:
    """Declarative exploration & contract-freezing policy exposed by each RepresentationAdapter."""

    explore_before_freeze: bool = False
    max_probe_turns: int = 0
    hard_deadline_turn: int = 0
    blind_turn1_contract: bool = False
    omit_images_on_compile: bool = False
    first_class_py_exec: bool = False
    max_output_chars: int = 16000
    probe_stdout_limit: int = 12000


@dataclass
class ProjectionBundle:
    """Modality-agnostic projection of a candidate artifact for Tier-2 verification & trace replay.

    Every modality — images, 3D meshes, spreadsheets, PDF/PPTX decks, SVG diagrams,
    MP4/GIF animations, WAV audio, or stateful scripts — projects into this single structure.
    """

    views: List[Tuple[str, Path]] = field(default_factory=list)
    diff_text: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)
    source_code: str = ""
    answer_raw: str = ""
    temp_paths: List[Path] = field(default_factory=list)

    def cleanup(self) -> None:
        for p in self.temp_paths:
            try:
                if p.exists():
                    p.unlink(missing_ok=True)
            except Exception:
                pass


@dataclass
class SolveResult:
    """Solution, diagnostics and execution statistics for one task."""

    task_id: str
    domain: str
    route: str
    model: str
    answer_text: Optional[str]
    produced_files: List[str]
    final_code: Optional[str]
    total_turns: int
    llm_calls: int
    gate1_runs: int
    gate1_shortcircuits: int
    gate2_calls: int
    commits: int
    rollbacks: int
    regressions_blocked: int
    input_tokens: int
    output_tokens: int
    thinking_tokens: int
    cache_creation_tokens: int
    cache_read_tokens: int
    wall_time_s: float
    final_utility: Tuple[Any, ...]
    contract_summary: Optional[Dict[str, Any]] = None
    trace: List[Dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None
    adapter_name: str = "generic"
    exported_workspace: Optional[str] = None
