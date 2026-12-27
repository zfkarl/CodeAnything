from __future__ import annotations

import abc
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Callable, Dict, List, Optional

from codeanything.core.types import ExecResult


def default_sanitize_output(text: str) -> str:
    """Lightweight built-in secret/path hygiene for open-source safety."""
    if not text:
        return ""
    # Redact common credential formats before returning subprocess output to the model.
    text = re.sub(r"(?i)(?<!\w)(?:sk-|hf_|github_pat_|gh[pousr]_)[\w-]{16,}", "[REDACTED_KEY]", text)
    text = re.sub(r"(?i)\bBearer\s+[\w./+\-=]{8,}", "Bearer [REDACTED]", text)
    text = text.replace(str(Path.home()) + "/", "~/")
    return text


class WorkspaceSnapshot:
    """Isolated transactional workspace directory under `/tmp` (or `CA_SANDBOX_ROOT`)."""

    def __init__(self, root_dir: Path):
        self.root_dir = Path(root_dir)
        self.input_dir = self.root_dir / "input"
        self.work_dir = self.root_dir / "work"
        self.input_dir.mkdir(parents=True, exist_ok=True)
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def list_work_files(self, include_hidden: bool = False) -> List[str]:
        files: List[str] = []
        for p in sorted(self.work_dir.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                rel = str(p.relative_to(self.work_dir))
                if not include_hidden and (rel.startswith(".") or "/." in rel):
                    continue
                files.append(rel)
        return files

    def list_input_files(self) -> List[str]:
        files: List[str] = []
        for p in sorted(self.input_dir.rglob("*")):
            if p.is_file():
                files.append(str(p.relative_to(self.input_dir)))
        return files

    def clone(self) -> "WorkspaceSnapshot":
        base = Path(os.environ.get("CA_SANDBOX_ROOT", "/tmp"))
        new_root = base / f"ca_sbx_{uuid.uuid4().hex[:12]}"
        shutil.copytree(self.root_dir, new_root, symlinks=False)
        return WorkspaceSnapshot(new_root)

    def discard(self) -> None:
        base = str(Path(os.environ.get("CA_SANDBOX_ROOT", "/tmp")).resolve())
        try:
            resolved = str(self.root_dir.resolve())
        except Exception:
            resolved = str(self.root_dir)
        if self.root_dir.exists() and resolved.startswith(base) and "ca_sbx_" in self.root_dir.name:
            shutil.rmtree(self.root_dir, ignore_errors=True)

    def export_work_to(self, dest_dir: Path) -> None:
        dest_dir = Path(dest_dir)
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        shutil.copytree(self.work_dir, dest_dir, symlinks=False)


class BaseRuntime(abc.ABC):
    """Pluggable execution runtime interface (Local Subprocess, Docker, Remote Sandbox)."""

    def __init__(
        self,
        default_timeout_s: int = 60,
        sanitizer: Optional[Callable[[str], str]] = None,
    ):
        self.default_timeout_s = int(default_timeout_s)
        self.sanitizer = sanitizer or default_sanitize_output

    def create_workspace(
        self,
        input_files: Optional[Dict[str, Path]] = None,
        seed_work_files: Optional[Dict[str, Path]] = None,
    ) -> WorkspaceSnapshot:
        base = Path(os.environ.get("CA_SANDBOX_ROOT", "/tmp"))
        root = base / f"ca_sbx_{uuid.uuid4().hex[:12]}"
        ws = WorkspaceSnapshot(root)
        for rel_name, src_path in (input_files or {}).items():
            dst = ws.input_dir / rel_name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, dst)
        for rel_name, src_path in (seed_work_files or {}).items():
            dst = ws.work_dir / rel_name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, dst)
        return ws

    @abc.abstractmethod
    def exec_python(
        self,
        ws: WorkspaceSnapshot,
        code: str,
        script_name: str = "_action.py",
        timeout_s: Optional[int] = None,
        python_bin: Optional[str] = None,
        extra_env: Optional[Dict[str, str]] = None,
        max_output_chars: int = 16000,
    ) -> ExecResult:
        raise NotImplementedError
