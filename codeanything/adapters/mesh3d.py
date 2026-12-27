from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

from codeanything.adapters.base import RepresentationAdapter, collect_image_views
from codeanything.core.types import ExecResult, ProbePolicy, ProjectionBundle, Task
from codeanything.runtime.base import BaseRuntime, WorkspaceSnapshot


class Mesh3DAdapter(RepresentationAdapter):
    """Handles parametric 3D CAD solid generation (.stl/.obj/.step) with Blind-to-Contract
    Turn-1 Independence and 4-View Orthographic + Quantitative B-Rep Co-Auditing."""

    name = "mesh3d"
    description = (
        "Parametric 3D CAD geometry (.stl/.obj) with 4-view orthographic projection and B-Rep metrics."
    )
    priority = 15
    gate2_mode = "visual"
    accept_q_threshold = 0.90
    include_code_in_visual_gate2 = True
    primitive_tags = (
        "mesh",
        "stl",
        "3d",
        "geometry",
        "bbox",
        "volume",
        "watertight",
        "render",
        "solid",
        "ast",
    )

    def matches(self, task: Task) -> bool:
        return bool(
            task.expected_artifact
            and Path(task.expected_artifact).suffix.lower() in (".stl", ".obj", ".ply", ".glb")
        )

    def probe_policy(self, task: Task) -> ProbePolicy:
        # Blind-to-Contract Turn-1 Independence eliminates Turn-0 unit/datum anchoring!
        return ProbePolicy(explore_before_freeze=False, blind_turn1_contract=True)

    def lift_file(self, path: Path, rel_name: str) -> Optional[str]:
        if path.suffix.lower() not in (".stl", ".obj", ".ply"):
            return None
        try:
            import trimesh

            m = trimesh.load(str(path), force="mesh")
            ext = [round(float(x), 4) for x in (m.bounds[1] - m.bounds[0]).tolist()]
            return f"[3d mesh extents={ext} faces={len(m.faces)} watertight={bool(m.is_watertight)}]"
        except Exception:
            return None

    def solver_guidance(self, task: Task) -> str:
        return (
            "Modality Hygiene (3D Parametric Geometry):\n"
            "- Build clean parametric `cadquery` code directly binding `final_result` at top level and exporting the requested mesh (e.g., `output.stl`).\n"
            "- CRITICAL: Keep the EXACT numeric units stated in the prompt (NEVER multiply meters by `1000` into mm unless explicitly instructed!).\n"
            "- Fuse attached components with `.union(...)` (never `cq.Compound` unless disjoint parts are explicitly requested!), carefully verify mating datum planes (`faces('>Z')` vs `z=0`), and print `bbox_min`, `bbox_max`, `extents`, `volume`, and solid count in STDOUT."
        )

    def contract_guidance(self, task: Task) -> str:
        out_mesh = task.expected_artifact or "output.stl"
        return (
            "Modality Contract Rules (3D Parametric Geometry):\n"
            f"- Verify `{out_mesh}` via `ok, info, msg = cap.audit_mesh_geometry({out_mesh!r}, '_verify_view_1.png')`, assert explicit quantitative specs in the EXACT numeric units stated in the prompt (never assume unrequested `* 1000` mm conversion!), assert `info['is_watertight']` and `info['components'] == 1` (unless disjoint solids are explicitly specified), and verify `_action.py` directly binds `final_result` at top level via `cap.ast_check_script('_action.py', required_symbols=('final_result',), forbidden_substrings=('subprocess',))`.\n"
            "- Emit 2–3 concrete `perc_checks` covering exact units/dimensions, datum/mating-plane alignment, and 4-view topological fidelity."
        )

    def gate2_guidance(self, task: Task) -> str:
        return (
            "3D Quantitative + Visual Co-Audit Focus:\n"
            "- Cross-check BOTH the 4-view orthographic/isometric PNG AND exact `audit_mesh_geometry` metrics (`bbox_min`, `bbox_max`, `centroid`, `extents`, `volume`, `components`, `is_watertight`) + `_action.py`.\n"
            "- Catch concrete defects: (1) unrequested unit scaling (`* 1000` on meter dimensions), (2) unintended multi-solid `cq.Compound` (`components > 1`), (3) datum/mating-plane stacking errors (extruding from `z=0` instead of `faces('>Z')`), or (4) wrong axis orientation / missing cutouts.\n"
            "- Accept cleanly (`quality_score >= 0.92`) if units, topology, dimensions, datum planes, and 4-view shape accurately match the specification."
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
        stl_name = task.expected_artifact or "output.stl"
        has_v1 = (ws_cand.work_dir / "_verify_view_1.png").is_file()
        out_png = "" if has_v1 else "_g2_mesh_view.png"
        snippet = f"""
import json
try:
    import _ca_primitives as cap
    ok, info, msg = cap.audit_mesh_geometry({stl_name!r}, out_png={out_png!r})
    print("MESH_AUDIT_JSON:" + json.dumps({{"ok": ok, "info": info, "msg": msg}}, ensure_ascii=False))
except Exception as e:
    print("MESH_AUDIT_ERR:" + repr(e))
"""
        dx = runtime.exec_python(
            ws_cand,
            snippet,
            script_name="_ca_mesh_audit.py",
            timeout_s=35,
            python_bin=task.python_bin,
            extra_env=task.extra_env,
        )
        metrics: dict = {}
        diff_text = ""
        for ln in reversed((dx.stdout or "").splitlines()):
            if ln.startswith("MESH_AUDIT_JSON:"):
                diff_text = ln[len("MESH_AUDIT_JSON:") :][:2400]
                try:
                    metrics = json.loads(diff_text).get("info", {})
                except Exception:
                    pass
                break
        if not diff_text:
            diff_text = (dx.stdout or dx.stderr or "(mesh audit unavailable)")[:800]
        vp = (
            (ws_cand.work_dir / "_verify_view_1.png")
            if has_v1
            else (ws_cand.work_dir / "_g2_mesh_view.png")
        )
        views = []
        if vp.is_file():
            views.append((vp.name, vp))
        for vn, p in collect_image_views(ws_cand, prefer_names=contract_views, limit=2):
            if all(p != uv for _, uv in views):
                views.append((vn, p))
        act_path = ws_cand.work_dir / "_action.py"
        code = (
            act_path.read_text(encoding="utf-8", errors="replace")[:16000]
            if act_path.is_file()
            else (effective_code or "")[:16000]
        )
        return ProjectionBundle(views=views[:2], diff_text=diff_text, metrics=metrics, source_code=code)
