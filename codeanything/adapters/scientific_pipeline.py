from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from codeanything.adapters.base import RepresentationAdapter
from codeanything.core.types import ExecResult, ProbePolicy, ProjectionBundle, Task
from codeanything.runtime.base import BaseRuntime, WorkspaceSnapshot


class ScientificPipelineAdapter(RepresentationAdapter):
    """Handles scientific data processing, bioinformatics/cheminformatics/geospatial pipelines,
    and predictive modeling tasks that ingest input datasets and write structured prediction or
    result deliverables (`.csv`, `.tsv`, `.json`, `.txt`, `.npy`, `.pkl`, `.tif`)."""

    name = "scientific_pipeline"
    description = "Scientific data pipelines & predictive modeling with schema probing, CV hygiene, and deliverable auditing."
    priority = 35
    gate2_mode = "semantic_artifact"
    accept_q_threshold = 0.90
    primitive_tags = ("data", "table", "numeric", "file", "json", "ast", "universal")

    OUT_EXTS = {".csv", ".tsv", ".json", ".txt", ".npy", ".pkl", ".tif", ".tiff"}
    STRUCTURED_IN_EXTS = {
        ".csv",
        ".tsv",
        ".parquet",
        ".fasta",
        ".fa",
        ".sdf",
        ".mol",
        ".pdb",
        ".h5",
        ".hdf5",
        ".npy",
        ".npz",
        ".tif",
        ".tiff",
        ".nc",
        ".geojson",
        ".shp",
    }

    def matches(self, task: Task) -> bool:
        if not task.expected_artifact:
            return False
        suf = Path(task.expected_artifact).suffix.lower()
        if suf not in self.OUT_EXTS:
            return False
        real_inputs = [k for k in task.input_files.keys() if not k.startswith("_prior_state/")]
        if suf in (".csv", ".tsv", ".npy", ".pkl", ".tif", ".tiff"):
            return bool(real_inputs or task.extra_env)
        has_structured_in = any(Path(k).suffix.lower() in self.STRUCTURED_IN_EXTS for k in real_inputs)
        return bool(has_structured_in or task.extra_env)

    def probe_policy(self, task: Task) -> ProbePolicy:
        return ProbePolicy(
            explore_before_freeze=True,
            max_probe_turns=1,
            hard_deadline_turn=1,
            blind_turn1_contract=False,
            max_output_chars=14000,
            probe_stdout_limit=10000,
        )

    def initial_turn_instruction(self, task: Task, contract_brief: str) -> str:
        out_art = task.expected_artifact or "output.csv"
        return (
            "STAGE 1 (READ-ONLY DATASET & ENVIRONMENT DISCOVERY PROBE — TURN 1 ONLY):\n"
            "- Write ONE concise read-only Python probe script to inspect:\n"
            "  1) Exact file tree under `../input/` and any referenced dataset directory (or `os.environ`),\n"
            "  2) Exact shapes, column headers, dtypes, missing/NaN counts, first 3 rows of train/test/reference files, and target distribution / class balance,\n"
            "  3) Available domain packages (`sklearn`, `xgboost`, `lightgbm`, `scipy`, `rdkit`, `Bio`, `geopandas`, `rasterio`, `statsmodels`).\n"
            f"- Do NOT write `{out_art}` yet on Turn 1 unless the task is purely deterministic with every schema detail already verified; otherwise produce your fully validated `{out_art}` on Turn 2.\n"
            "- Keep prose brief (1–2 sentences) and output ONE complete ```python ... ``` probe script now."
        )

    def solver_guidance(self, task: Task) -> str:
        out_art = task.expected_artifact or "output.csv"
        return (
            "Modality Hygiene (Scientific Data Pipelines & Predictive Modeling):\n"
            f"- Always ensure parent directories exist (`Path({out_art!r}).parent.mkdir(parents=True, exist_ok=True)`) before writing the deliverable.\n"
            "- Match the exact requested filename, column names, delimiter, row count, and test-set ID ordering strictly from the observed dataset schema (`o_probe`). Never shuffle or drop test rows, and never emit NaN/Inf values.\n"
            "- Apply rigorous scientific/ML methodology with zero data leakage: fit all scalers, imputers, and encoders strictly on training folds; cleanly featurize domain representations (e.g., RDKit Morgan fingerprints + physicochemical descriptors for SMILES molecules, sequence/k-mer/physicochemical features for biological sequences, proper spatial/CRS handling for geospatial rasters/vectors, proper feature scaling & missing-value imputation for tabular features).\n"
            "- For predictive modeling tasks, NEVER submit an unvalidated naive baseline: run a fast local k-fold cross-validation comparing 2–3 strong domain-appropriate models (e.g., LightGBM / XGBoost / HistGradientBoosting / RandomForest / ExtraTrees / Ridge / LogisticRegression / SVR / MLP) within timeout, log exact CV metrics (AUROC/F1/Accuracy/RMSE/MAE/R2/Pearson) in STDOUT, refit the best validated pipeline on full training data, and print output shape, columns, NaN count, summary stats, and head(5) before exiting."
        )

    def contract_guidance(self, task: Task) -> str:
        out_art = task.expected_artifact or "output.csv"
        return (
            "Modality Contract Rules (Scientific Data Pipelines & Predictive Modeling):\n"
            f"- Verify `{out_art}` exists at the exact requested relative path and is non-empty.\n"
            "- Ground ALL schema assertions strictly in observed `o_probe` facts: exact expected columns/headers, exact row count matching the test/target dataset, exact ID alignment if an ID column exists, zero NaN/Inf values, valid numeric/class value ranges, and non-degenerate variance (predictions not trivially constant unless mathematically constant).\n"
            "- Do NOT re-train heavy ML models inside `verify_contract.py` (keep Tier-1 fast, deterministic, and strictly read-only on `{out_art}` + input files!).\n"
            "- Emit 2–3 concrete semantic `perc_checks` auditing scientific methodology, feature representation quality, zero train/test leakage, cross-validation metric strength, and exact format fidelity."
        )

    def gate2_guidance(self, task: Task) -> str:
        return (
            "Scientific Pipeline & Modeling Semantic Audit Focus:\n"
            "- Audit BOTH the executed code, observed dataset schema, STDOUT cross-validation scores, AND the generated deliverable preview.\n"
            "- Catch concrete scientific or engineering defects:\n"
            "  1) Wrong target column, misaligned/shuffled test IDs, missing header/index mismatch, or probabilities vs hard class labels mismatch,\n"
            "  2) Weak or degenerate modeling (e.g., dropping SMILES/molecular/sequence columns instead of featurizing them, naive constant/near-random CV score when stronger features/GBDT/RF models clearly apply, or train/test data leakage),\n"
            "  3) Missing required statistical/preprocessing steps specified in the prompt or domain knowledge (e.g., log transform, stratification, exact filtering/grouping, CRS alignment, or requested output format).\n"
            "- Accept cleanly (`quality_score >= 0.92`) when the scientific methodology is sound, CV performance is strong and leak-free, and the output deliverable matches every schema & format requirement."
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
        art = task.expected_artifact or ""
        snippet = f"""
import json
from pathlib import Path

p = Path({art!r})
info = {{"path": {art!r}, "exists": p.is_file(), "size_bytes": p.stat().st_size if p.is_file() else 0}}
if p.is_file() and p.stat().st_size > 0:
    suf = p.suffix.lower()
    if suf in (".csv", ".tsv"):
        try:
            import pandas as pd
            import numpy as np
            sep = "\\t" if suf == ".tsv" else ","
            df = pd.read_csv(p, sep=sep)
            info["shape"] = list(df.shape)
            info["columns"] = [str(c) for c in df.columns[:30]]
            info["nan_total"] = int(df.isna().sum().sum())
            num = df.select_dtypes(include=[np.number])
            if not num.empty:
                info["inf_total"] = int(np.isinf(num.to_numpy(dtype=float)).sum())
                info["numeric_summary"] = {{
                    str(c): {{
                        "min": round(float(num[c].min()), 5),
                        "mean": round(float(num[c].mean()), 5),
                        "std": round(float(num[c].std()), 5) if len(num) > 1 else 0.0,
                        "max": round(float(num[c].max()), 5),
                        "nunique": int(num[c].nunique()),
                    }}
                    for c in list(num.columns)[:8]
                }}
            info["head_csv"] = df.head(8).to_csv(index=False)[:1400]
        except Exception as e:
            info["parse_err"] = repr(e)
            info["raw_head"] = p.read_text(encoding="utf-8", errors="replace")[:1400]
    elif suf in (".txt", ".json"):
        txt = p.read_text(encoding="utf-8", errors="replace")
        info["line_count"] = len(txt.splitlines())
        info["raw_head"] = txt[:1600]
    elif suf == ".npy":
        try:
            import numpy as np
            arr = np.load(p, allow_pickle=False)
            info["shape"] = list(arr.shape)
            info["dtype"] = str(arr.dtype)
            info["nan_total"] = int(np.isnan(arr).sum()) if np.issubdtype(arr.dtype, np.floating) else 0
        except Exception as e:
            info["parse_err"] = repr(e)
print("SCI_AUDIT_JSON:" + json.dumps(info, ensure_ascii=False))
"""
        dx = runtime.exec_python(
            ws_cand,
            snippet,
            script_name="_ca_sci_audit.py",
            timeout_s=30,
            python_bin=task.python_bin,
            extra_env=task.extra_env,
        )
        audit_str = ""
        metrics: Dict = {}
        for ln in reversed((dx.stdout or "").splitlines()):
            if ln.startswith("SCI_AUDIT_JSON:"):
                audit_str = ln[len("SCI_AUDIT_JSON:") :][:3200]
                try:
                    metrics = json.loads(audit_str)
                except Exception:
                    pass
                break
        diff_parts = []
        if audit_str:
            diff_parts.append("DELIVERABLE AUDIT:\n" + audit_str)
        if probe_obs:
            diff_parts.append("OBSERVED DATASET PROBE (`o_probe`):\n" + probe_obs[:2400])
        act_path = ws_cand.work_dir / "_action.py"
        code = (
            act_path.read_text(encoding="utf-8", errors="replace")[:26000]
            if act_path.is_file()
            else (effective_code or "")[:26000]
        )
        return ProjectionBundle(
            diff_text="\n\n".join(diff_parts),
            metrics=metrics,
            source_code=code,
        )
