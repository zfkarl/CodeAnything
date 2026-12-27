from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Optional

from codeanything.core.types import ExecResult
from codeanything.runtime.base import BaseRuntime, WorkspaceSnapshot


class LocalRuntime(BaseRuntime):
    """Run local Python subprocesses with snapshots and timeouts. Use an isolated host."""

    def __init__(
        self,
        python_bin: Optional[str] = None,
        default_timeout_s: int = 60,
        sanitizer: Optional[Callable[[str], str]] = None,
    ):
        super().__init__(default_timeout_s=default_timeout_s, sanitizer=sanitizer)
        self.python_bin = python_bin or sys.executable

    def _clean_env(
        self,
        ws: WorkspaceSnapshot,
        python_bin: Optional[str] = None,
        extra_env: Optional[Dict[str, str]] = None,
    ) -> Dict[str, str]:
        py_dir = str(Path(python_bin or self.python_bin).parent)
        path_dirs = [py_dir, "/usr/local/bin", "/usr/bin", "/bin"]
        env = {
            "PATH": ":".join(path_dirs),
            "HOME": str(ws.root_dir),
            "TMPDIR": str(ws.root_dir),
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": str(ws.root_dir / ".mpl"),
            "PYTHONIOENCODING": "utf-8",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "TBB_NUM_THREADS": "1",
            "RAYON_NUM_THREADS": "1",
            "INPUT_DIR": "../input",
            "WORK_DIR": ".",
        }
        expat_so = Path(py_dir).parent / "lib/libexpat.so.1"
        if expat_so.is_file():
            env["LD_PRELOAD"] = str(expat_so)
        if extra_env:
            env.update(extra_env)
        (ws.root_dir / ".mpl").mkdir(exist_ok=True)
        return env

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
        script_path = ws.work_dir / script_name
        script_path.write_text(code, encoding="utf-8")

        py = python_bin or self.python_bin
        t_lim = int(timeout_s or self.default_timeout_s)
        t0 = time.time()
        timed_out = False
        rc = -1
        out = ""
        err = ""
        proc = subprocess.Popen(
            [py, "-u", script_name],
            cwd=str(ws.work_dir),
            env=self._clean_env(ws, python_bin=py, extra_env=extra_env),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            out, err = proc.communicate(timeout=t_lim)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            rc = -1
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except Exception:
                proc.kill()
            try:
                out, err = proc.communicate(timeout=5)
            except Exception:
                out, err = "", ""
            err = (err or "") + f"\n[TIMEOUT after {t_lim}s]"
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except Exception:
                pass
            try:
                proc.wait(timeout=3)
            except Exception:
                pass

        dur = round(time.time() - t0, 3)
        out_clean = self.sanitizer(out.replace(str(ws.root_dir), "."))
        err_clean = self.sanitizer(err.replace(str(ws.root_dir), "."))
        if len(out_clean) > max_output_chars:
            out_clean = (
                out_clean[: max_output_chars // 2]
                + "\n...[truncated]...\n"
                + out_clean[-max_output_chars // 2 :]
            )
        if len(err_clean) > max_output_chars:
            err_clean = (
                err_clean[: max_output_chars // 2]
                + "\n...[truncated]...\n"
                + err_clean[-max_output_chars // 2 :]
            )

        produced = [f for f in ws.list_work_files() if not f.startswith("_")]
        return ExecResult(
            exec_ok=(rc == 0 and not timed_out),
            exit_code=rc,
            stdout=out_clean,
            stderr=err_clean,
            duration_s=dur,
            timed_out=timed_out,
            produced_files=produced,
        )
