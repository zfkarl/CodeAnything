from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from codeanything.core.types import SolveResult
from codeanything.core.types import Task as UnifiedTask

DATA_ROOT = Path(os.environ.get("CA_DATA", Path(__file__).resolve().parents[1] / "data")).resolve()
SAB_PARQUET = DATA_ROOT / "scienceagentbench_hf/data/verified-00000-of-00001.parquet"
SAB_BENCH_ROOT = DATA_ROOT / "scienceagentbench_artifacts/extracted/benchmark"
SAB_EVAL_DIR = SAB_BENCH_ROOT / "eval_programs"
SAB_DS_DIR = SAB_BENCH_ROOT / "datasets"
PYTHON = sys.executable

# Excluded only because their eval script requires GPU torch (71, 72)
_EXCLUDED_IDS = {71, 72}


def _parse_dataset_folder(tree_str: str) -> str:
    if not tree_str:
        return ""
    first_ln = tree_str.splitlines()[0].strip()
    return first_ln.replace("|--", "").strip().strip("/")


def load_scienceagentbench(n: int = 36) -> List[UnifiedTask]:
    df = pd.read_parquet(SAB_PARQUET)
    tasks: List[UnifiedTask] = []

    for _, row in df.iterrows():
        iid = int(row["instance_id"])
        if iid in _EXCLUDED_IDS:
            continue
        ev_name = str(row["eval_script_name"] or "")
        ev_p = SAB_EVAL_DIR / ev_name
        if not ev_p.is_file():
            continue
        ev_txt = ev_p.read_text(encoding="utf-8", errors="replace")
        if any(k in ev_txt for k in ("gpt4_visual_judge", "openai", "score_figure")):
            continue

        dname = _parse_dataset_folder(str(row["dataset_folder_tree"] or ""))
        dp = SAB_DS_DIR / dname
        if not dname or not dp.is_dir():
            continue

        out_fname = str(row["output_fname"] or "").strip().lstrip("./")
        dom_know = str(row.get("domain_knowledge") or "").strip()
        ds_tree = str(row.get("dataset_folder_tree") or "").strip()
        ds_prev = str(row.get("dataset_preview") or "").strip()[:1800]
        task_inst = str(row["task_inst"] or "").strip()

        # Large datasets are exposed to programs through the dataset environment variable.
        all_files = [p for p in dp.rglob("*") if p.is_file()]
        total_mb = sum(p.stat().st_size for p in all_files) / 1e6
        in_files: Dict[str, Path] = {}
        if total_mb <= 15.0 and len(all_files) <= 40:
            for fp in all_files:
                rel = str(fp.relative_to(dp))
                in_files[f"benchmark/datasets/{dname}/{rel}"] = fp
            ds_location = f"`../input/benchmark/datasets/{dname}` (also available via `os.environ['SAB_DATASET_DIR']`)"
        else:
            ds_location = "`os.environ['SAB_DATASET_DIR']` (directory containing all dataset files)"

        inst = (
            f"Scientific Discovery Task ({row['domain']} — Instance #{iid}):\n"
            f"{task_inst}\n\n"
            + (f"Domain Knowledge:\n{dom_know}\n\n" if dom_know else "")
            + f"Dataset Location: {ds_location}\n"
            f"Dataset Folder Structure:\n{ds_tree}\n"
            + (f"\nDataset Preview:\n{ds_prev}\n" if ds_prev else "")
            + f"\nRequired Output Deliverable: Save your final prediction/result file to `./{out_fname}` "
            f"(creating parent directory `{Path(out_fname).parent}` in `.` as needed). "
            "Write clean, self-contained Python using standard scientific libraries (`numpy`, `pandas`, `scipy`, `sklearn`, `rdkit`, `xgboost`, `lightgbm`, `statsmodels`, `Bio`, `geopandas`, `rasterio`)."
        )

        tasks.append(
            UnifiedTask(
                task_id=f"sab_{iid:03d}",
                domain="scienceagentbench",
                instruction=inst,
                input_files=in_files,
                expected_artifact=out_fname,
                exec_timeout_s=180,
                extra_env={"SAB_DATASET_DIR": str(dp)},
                meta={
                    "instance_id": iid,
                    "sab_domain": str(row["domain"]),
                    "eval_script_name": ev_name,
                    "output_fname": out_fname,
                    "dataset_folder": dname,
                },
            )
        )
        if len(tasks) >= n:
            break
    return tasks


def eval_scienceagentbench(task: UnifiedTask, result: SolveResult, ws_dir: Path) -> Dict[str, Any]:
    out_fname = str(task.meta["output_fname"]).lstrip("./")
    ev_name = str(task.meta["eval_script_name"])
    ev_p = SAB_EVAL_DIR / ev_name

    cand_p = ws_dir / out_fname
    if not cand_p.is_file():
        # Graceful fallback if agent placed file at workspace root with same basename
        alt = ws_dir / Path(out_fname).name
        if alt.is_file():
            cand_p = alt
        else:
            return {
                "primary_score": 0.0,
                "passed": False,
                "sab_domain": task.meta["sab_domain"],
                "err": f"missing:{out_fname}",
            }
    if cand_p.stat().st_size == 0:
        return {
            "primary_score": 0.0,
            "passed": False,
            "sab_domain": task.meta["sab_domain"],
            "err": f"empty:{out_fname}",
        }

    with tempfile.TemporaryDirectory(prefix="ca_sab_eval_") as td:
        td_p = Path(td)

        (td_p / "benchmark").symlink_to(SAB_BENCH_ROOT)
        # Copy candidate deliverable to exact expected relative path (and pred_results/)
        dst_p = td_p / out_fname
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cand_p, dst_p)

        # Run official eval_script cleanly
        try:
            pr = subprocess.run(
                [PYTHON, str(ev_p)],
                cwd=str(td_p),
                capture_output=True,
                text=True,
                timeout=90,
            )
        except subprocess.TimeoutExpired:
            return {
                "primary_score": 0.0,
                "passed": False,
                "sab_domain": task.meta["sab_domain"],
                "err": "eval_timeout",
            }

        out_lines = [ln.strip() for ln in (pr.stdout or "").splitlines() if ln.strip()]
        passed = False
        raw_out = out_lines[-1] if out_lines else ""
        if pr.returncode == 0 and raw_out:
            try:
                val = ast.literal_eval(raw_out)
                if isinstance(val, tuple) and len(val) >= 1:
                    passed = bool(int(val[0]) == 1)
                elif isinstance(val, (int, bool)):
                    passed = bool(int(val) == 1)
            except Exception:
                m = re.match(r"^\(\s*(1|True)\b", raw_out)
                passed = bool(m)

        return {
            "primary_score": 1.0 if passed else 0.0,
            "passed": passed,
            "sab_domain": task.meta["sab_domain"],
            "eval_rc": pr.returncode,
            "eval_out": raw_out[:200],
            "eval_err": (pr.stderr or "")[-220:] if pr.returncode != 0 else "",
        }
