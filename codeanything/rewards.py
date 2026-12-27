from __future__ import annotations

import dataclasses
import json
import subprocess
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from codeanything import benchmarks as B
from codeanything.benchmarks import PYTHON
from codeanything.core.types import SolveResult
from codeanything.core.types import Task as UnifiedTask


def _find_in_ws(work_dir: Path, rel: str) -> Path:
    p1 = work_dir / rel
    if p1.is_file():
        return p1
    p2 = work_dir / "work" / rel
    if p2.is_file():
        return p2
    return p1


def eval_cad_geom(task: UnifiedTask, res: SolveResult, work_dir: Path) -> Dict[str, Any]:
    gold = task.meta.get("gold_geom") or {}
    step_p = _find_in_ws(work_dir, "output.step")
    if not step_p.is_file() or step_p.stat().st_size < 100:
        return {"primary_score": 0.0, "err": "missing_output_step"}
    code = (
        "import json, cadquery as cq\n"
        f"s = cq.importers.importStep({str(step_p)!r})\n"
        "val = s.val()\n"
        "bb = val.BoundingBox()\n"
        "dims = sorted([float(bb.xlen), float(bb.ylen), float(bb.zlen)])\n"
        "n_sol = len(val.Solids()) if hasattr(val, 'Solids') else 1\n"
        "print(json.dumps({'volume': float(val.Volume()), 'area': float(val.Area()), 'dims_sorted': dims, 'n_solids': n_sol}))\n"
    )
    try:
        proc = subprocess.run([PYTHON, "-c", code], capture_output=True, text=True, timeout=30)
        if proc.returncode != 0:
            return {"primary_score": 0.0, "err": proc.stderr[-300:]}
        cand = json.loads([l for l in proc.stdout.splitlines() if l.strip().startswith("{")][-1])
    except Exception as exc:
        return {"primary_score": 0.0, "err": repr(exc)}

    if cand["volume"] <= 1e-9 or cand["n_solids"] < 1:
        return {"primary_score": 0.0, "err": "empty_solid", "cand": cand}

    g_dims = gold["dims_sorted"]
    c_dims = cand["dims_sorted"]
    dim_errs = [abs(c - g) / max(1e-5, abs(g)) for c, g in zip(c_dims, g_dims)]
    vol_err = abs(cand["volume"] - gold["volume"]) / max(1e-6, abs(gold["volume"]))
    area_err = abs(cand["area"] - gold["area"]) / max(1e-6, abs(gold["area"]))
    # Smooth geometric fidelity score
    dim_score = float(np.mean([max(0.0, 1.0 - e / 0.20) for e in dim_errs]))
    vol_score = max(0.0, 1.0 - vol_err / 0.25)
    area_score = max(0.0, 1.0 - area_err / 0.25)
    solid_ok = 1.0 if cand["n_solids"] == gold["n_solids"] else 0.7
    score = round(solid_ok * (0.45 * dim_score + 0.35 * vol_score + 0.20 * area_score), 4)
    return {
        "primary_score": score,
        "vol_err": round(vol_err, 4),
        "max_dim_err": round(max(dim_errs), 4),
        "cand_vol": round(cand["volume"], 6),
        "gold_vol": gold["volume"],
    }


def eval_sci_ml(task: UnifiedTask, res: SolveResult, work_dir: Path) -> Dict[str, Any]:
    from sklearn.metrics import accuracy_score, f1_score, r2_score, roc_auc_score

    out_rel = task.meta["output_fname"]
    pred_p = _find_in_ws(work_dir, out_rel)
    if not pred_p.is_file():
        return {"primary_score": 0.0, "err": f"missing:{out_rel}"}
    gold_df = pd.read_csv(task.meta["gold_csv"])
    try:
        pred_df = pd.read_csv(pred_p)
    except Exception as exc:
        return {"primary_score": 0.0, "err": f"bad_csv:{exc}"}

    id_col = task.meta["id_col"]
    tgt_col = task.meta["target_col"]
    if id_col not in pred_df.columns or tgt_col not in pred_df.columns:
        return {"primary_score": 0.0, "err": f"missing_cols:{list(pred_df.columns)}"}
    if len(pred_df) != len(gold_df):
        return {"primary_score": 0.0, "err": f"row_mismatch:{len(pred_df)}!={len(gold_df)}"}
    merged = gold_df.merge(pred_df[[id_col, tgt_col]], on=id_col, suffixes=("_gold", "_pred"))
    if len(merged) != len(gold_df):
        return {"primary_score": 0.0, "err": "id_alignment_mismatch"}
    yp = pd.to_numeric(merged[f"{tgt_col}_pred"], errors="coerce").values
    yg = pd.to_numeric(merged[f"{tgt_col}_gold"], errors="coerce").values
    if not np.all(np.isfinite(yp)):
        return {"primary_score": 0.0, "err": "nan_or_inf_predictions"}

    metric = task.meta["metric"]
    thresh = float(task.meta["threshold"])
    try:
        if metric == "roc_auc":
            val = float(roc_auc_score(yg, yp))
        elif metric == "f1_macro":
            val = float(f1_score(yg.astype(int), np.rint(yp).astype(int), average="macro"))
        elif metric == "accuracy":
            val = float(accuracy_score(yg.astype(int), np.rint(yp).astype(int)))
        elif metric == "r2":
            val = float(r2_score(yg, yp))
        else:
            return {"primary_score": 0.0, "err": f"unknown_metric:{metric}"}
    except Exception as exc:
        return {"primary_score": 0.0, "err": f"metric_err:{exc}"}

    passed = val >= thresh
    return {
        "primary_score": 1.0 if passed else 0.0,
        "metric": metric,
        "value": round(val, 4),
        "threshold": thresh,
        "passed": passed,
    }


def eval_stateful_mini(task: UnifiedTask, res: SolveResult, work_dir: Path) -> Dict[str, Any]:
    import sqlite3

    db_out = _find_in_ws(work_dir, "state_out.db")
    if not db_out.is_file():
        return {"primary_score": 0.0, "err": "missing_state_out_db"}
    orig_db = task.meta["orig_db"]
    spec = task.meta["check_spec"]
    arch = spec["archetype"]
    c0 = sqlite3.connect(orig_db)
    c0.row_factory = sqlite3.Row
    c1 = sqlite3.connect(str(db_out))
    c1.row_factory = sqlite3.Row
    try:
        if arch == "refund_group":
            tgt_ids = set(spec["target_order_ids"])
            o0 = {r["id"]: dict(r) for r in c0.execute("SELECT * FROM orders")}
            o1 = {r["id"]: dict(r) for r in c1.execute("SELECT * FROM orders")}
            if set(o0.keys()) != set(o1.keys()):
                return {"primary_score": 0.0, "err": "order_rows_changed"}
            for oid, row in o1.items():
                if oid in tgt_ids and row["status"] != "refunded":
                    return {"primary_score": 0.0, "err": f"order_{oid}_not_refunded"}
                if oid not in tgt_ids and row["status"] != o0[oid]["status"]:
                    return {"primary_score": 0.0, "err": f"order_{oid}_regressed"}
            w0 = {r["email"]: round(float(r["balance"]), 2) for r in c0.execute("SELECT * FROM wallets")}
            w1 = {r["email"]: round(float(r["balance"]), 2) for r in c1.execute("SELECT * FROM wallets")}
            exp_ref = spec["exp_refund_by_em"]
            se = spec["store_email"]
            for em, b0 in w0.items():
                delta = round(w1.get(em, -99999) - b0, 2)
                expected = round(-spec["total_refunded"], 2) if em == se else round(exp_ref.get(em, 0.0), 2)
                if abs(delta - expected) > 0.02:
                    return {"primary_score": 0.0, "err": f"wallet_{em}_delta={delta}_exp={expected}"}
            return {"primary_score": 1.0, "archetype": arch, "refunded": len(tgt_ids)}

        if arch == "promote_vip":
            prom = set(spec["promoted_emails"])
            p0 = {r["email"]: dict(r) for r in c0.execute("SELECT * FROM contacts")}
            p1 = {r["email"]: dict(r) for r in c1.execute("SELECT * FROM contacts")}
            for em, row in p1.items():
                if em in prom and row["group_name"].lower() != "vip":
                    return {"primary_score": 0.0, "err": f"not_promoted:{em}"}
                if em not in prom and row["group_name"] != p0[em]["group_name"]:
                    return {"primary_score": 0.0, "err": f"regressed_contact:{em}"}
            t0_n = c0.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
            new_tasks = [dict(r) for r in c1.execute("SELECT * FROM tasks WHERE id > ?", (t0_n,))]
            created_for = {
                r["owner_email"].lower()
                for r in new_tasks
                if r["priority"].lower() == "high" and "vip" in r["title"].lower()
            }
            if created_for != prom or len(new_tasks) != len(prom):
                return {"primary_score": 0.0, "err": f"tasks_mismatch:got={len(new_tasks)}_exp={len(prom)}"}
            return {"primary_score": 1.0, "archetype": arch, "promoted": len(prom)}

        if arch == "complete_group_high":
            tgt = set(spec["completed_task_ids"])
            t0 = {r["id"]: dict(r) for r in c0.execute("SELECT * FROM tasks")}
            t1 = {r["id"]: dict(r) for r in c1.execute("SELECT * FROM tasks")}
            if set(t0.keys()) != set(t1.keys()):
                return {"primary_score": 0.0, "err": "task_rows_changed"}
            for tid, row in t1.items():
                if tid in tgt and row["status"] != "done":
                    return {"primary_score": 0.0, "err": f"task_{tid}_not_done"}
                if tid not in tgt and row["status"] != t0[tid]["status"]:
                    return {"primary_score": 0.0, "err": f"task_{tid}_regressed"}
            return {"primary_score": 1.0, "archetype": arch, "completed": len(tgt)}

        if arch == "group_split":
            payer = spec["payer"]
            recips = set(spec["recipients"])
            share = float(spec["share"])
            w0 = {r["email"]: round(float(r["balance"]), 2) for r in c0.execute("SELECT * FROM wallets")}
            w1 = {r["email"]: round(float(r["balance"]), 2) for r in c1.execute("SELECT * FROM wallets")}
            for em, b0 in w0.items():
                delta = round(w1.get(em, -99999) - b0, 2)
                expected = (
                    round(-spec["total_sent"], 2) if em == payer else (share if em in recips else 0.0)
                )
                if abs(delta - expected) > 0.02:
                    return {"primary_score": 0.0, "err": f"wallet_{em}_delta={delta}_exp={expected}"}
            return {"primary_score": 1.0, "archetype": arch, "recipients": len(recips)}
        return {"primary_score": 0.0, "err": f"unknown_arch:{arch}"}
    finally:
        c0.close()
        c1.close()


def eval_sci_script(task: UnifiedTask, res: SolveResult, work_dir: Path) -> Dict[str, Any]:
    import subprocess

    script = task.meta.get("eval_script")
    if not script or not Path(script).is_file():
        return {"primary_score": 0.0, "err": f"missing_eval_script:{script}"}
    if (work_dir / "work" / "pred_results").is_dir():
        ws = work_dir / "work"
    elif (work_dir / "pred_results").is_dir():
        ws = work_dir
    else:
        ws = work_dir / "work" if (work_dir / "work").is_dir() else work_dir
    try:
        py_bin = getattr(B, "PYTHON", "python3")
        pr = subprocess.run(
            [str(py_bin), str(script), str(ws)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        out = (pr.stdout or "").strip().splitlines()
        for ln in reversed(out):
            ln = ln.strip()
            if ln.startswith("{") and ln.endswith("}"):
                return json.loads(ln)
        return {"primary_score": 0.0, "err": f"bad_eval_out:rc={pr.returncode}:{(pr.stderr or '')[-160:]}"}
    except Exception as exc:
        return {"primary_score": 0.0, "err": f"eval_exc:{exc}"}


def evaluate_training_task(task: UnifiedTask, res: SolveResult, work_dir: Path) -> Dict[str, Any]:
    et = str(task.meta.get("eval_type") or task.domain)
    if et == "cad_geom":
        return eval_cad_geom(task, res, work_dir)
    if et == "sci_ml":
        return eval_sci_ml(task, res, work_dir)
    if et == "sci_script":
        return eval_sci_script(task, res, work_dir)
    if et == "stateful_mini":
        return eval_stateful_mini(task, res, work_dir)
    if et == "appworld":
        # Restore original appworld task_id for official evaluator lookup
        orig_tid = task.meta.get("orig_task_id") or task.task_id.replace("sft_", "", 1)
        t_copy = dataclasses.replace(task, task_id=orig_tid)
        return B.EVALUATORS["appworld"](t_copy, res, work_dir)
    if et in B.EVALUATORS:
        return B.EVALUATORS[et](task, res, work_dir)
    raise ValueError(f"Unknown eval_type: {et}")
