from __future__ import annotations

import json
from pathlib import Path
from typing import List

from codeanything.adapters.base import RepresentationAdapter, collect_image_views
from codeanything.adapters.chart import compute_external_visual_diff
from codeanything.core.types import ExecResult, ProbePolicy, ProjectionBundle, Task
from codeanything.runtime.base import BaseRuntime, WorkspaceSnapshot


class TikZAdapter(RepresentationAdapter):
    """Compile a TikZ program and compare its rendered page with the task image."""

    name = "document_slides"
    description = "Executable PDF reports, PowerPoint (.pptx) decks, and LaTeX (.tex) documents with page-grid & visual-diff auditing."
    priority = 15
    gate2_mode = "visual"
    accept_q_threshold = 0.89
    primitive_tags = (
        "document",
        "pdf",
        "pptx",
        "latex",
        "slides",
        "pages",
        "render",
        "visual",
        "ast",
        "diff",
    )

    DOC_EXTS = {".tex"}
    IMG_EXTS = {".png", ".jpg", ".jpeg"}

    def matches(self, task: Task) -> bool:
        return bool(task.expected_artifact and Path(task.expected_artifact).suffix.lower() in self.DOC_EXTS)

    def probe_policy(self, task: Task) -> ProbePolicy:
        has_non_img_input = any(
            Path(k).suffix.lower() not in self.IMG_EXTS for k in task.input_files.keys()
        )
        return ProbePolicy(
            explore_before_freeze=has_non_img_input,
            max_probe_turns=1 if has_non_img_input else 0,
            hard_deadline_turn=1 if has_non_img_input else 0,
            blind_turn1_contract=False,
        )

    def solver_guidance(self, task: Task) -> str:
        return (
            "Modality Hygiene (LaTeX / TikZ Publication & Vector Diagram Synthesis):\n"
            "- Write a clean, self-contained `pdflatex`-compatible `.tex` file (NEVER rely on XeLaTeX-only `fontspec` or external non-standard `.sty` files!).\n"
            "- For standalone diagrams/figures (especially when reconstructing a reference figure), ALWAYS use `\\documentclass[tikz,border=3pt]{standalone}` (NEVER uncropped A4 `\\documentclass{article}`!), AND check the reference image's exact `W×H` aspect ratio in the workspace manifest: match BOTH the diagram geometry AND the rendered canvas `W/H` aspect ratio cleanly (if the reference figure sits centered in a wider/taller/square frame, set a matching symmetric `\\useasboundingbox` around your centered TikZ picture so the compiled PDF matches the reference aspect ratio and composition!).\n"
            "- Load standard packages (`tikz`, `amsmath`, `amssymb`, `xcolor`, and standard TikZ libraries like `arrows.meta`, `positioning`, `calc`, `shapes.geometric`, `decorations.pathreplacing`, `fit`, `backgrounds`, `patterns`). Faithfully match EVERY visible text label, math symbol, arrow/line style, color, and spatial proportion.\n"
            '- Write the `.tex` file cleanly using a Python script (raw string `r"""..."""`) AND verify compilation via `pdflatex -interaction=nonstopmode -halt-on-error` (exit code 0) before exiting.'
        )

    def contract_guidance(self, task: Task) -> str:
        out_doc = task.expected_artifact or "output.pdf"
        suf = Path(out_doc).suffix.lower()
        extra = ""
        if suf == ".tex" and task.input_images:
            extra = "- For standalone figure `.tex`: also check that `output.tex` uses `standalone` documentclass (tight cropping matching reference aspect ratio, not an uncropped A4 page) and includes key visible figure labels/symbols.\n"
        return (
            "Modality Contract Rules (Documents, Slide Decks & LaTeX):\n"
            f"- ALWAYS call `ok, info, msg = cap.audit_document_pages({out_doc!r}, out_png='_verify_view_1.png')` to compile (if `.pptx`/`.docx`/`.tex`), render every page via `pdftoppm`, and build a labeled Page Contact-Sheet PNG `_verify_view_1.png`.\n"
            "- Assert `ok` (`page_count >= 1`, matching exact requested page/slide count if specified), `info['blank_pages'] == 0`, and key required titles/terms present in extracted text (`info['extracted_text']` or `python-pptx`).\n"
            + extra
            + "- Emit 2–3 concrete visual `perc_checks` auditing layout balance, zero text overlap or margin clipping, figure/table/diagram fidelity, and visual polish across every rendered page."
        )

    def gate2_guidance(self, task: Task) -> str:
        if task.input_images:
            return (
                "LaTeX / Document Visual Reconstruction Audit Focus:\n"
                "- Compare the Reference Image against the Rendered Candidate AND the 3-Panel Visual Diff (`Reference | Candidate | 3x Diff`) alongside quantitative metrics (`ssim`, `hist_corr`, `ar_rel_diff`, `page_sizes_px`).\n"
                "- Catch concrete defects: wrong aspect ratio / uncropped A4 page (`ar_rel_diff > 0.15`), missing or mispositioned nodes/arrows/curves/sub-diagrams, missing or misspelled visible text/math labels, wrong line/fill colors, or overlapping labels.\n"
                "- Give concrete coordinate/spacing/label repair hints when `ssim < 0.85` or `ar_rel_diff > 0.15`. Accept cleanly (`quality_score >= 0.90`) when geometry, aspect ratio, labels, and colors closely match the reference."
            )
        return ""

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
        doc_name = task.expected_artifact or "output.pdf"
        has_v1 = (ws_cand.work_dir / "_verify_view_1.png").is_file()
        out_png = "" if has_v1 else "_g2_doc_view.png"
        need_raw_p1 = bool(task.input_images and task.input_images[0].is_file())
        raw_p1_name = "_g2_raw_page1.png" if need_raw_p1 else ""
        snippet = f"""
import json
try:
    import _ca_primitives as cap
    try:
        ok, info, msg = cap.audit_document_pages({doc_name!r}, out_png={out_png!r}, raw_page1_png={raw_p1_name!r})
    except TypeError:
        ok, info, msg = cap.audit_document_pages({doc_name!r}, out_png={out_png!r})
    info_slim = dict(info)
    if "extracted_text" in info_slim:
        info_slim["extracted_text"] = str(info_slim["extracted_text"])[:1600]
    print("DOC_AUDIT_JSON:" + json.dumps({{"ok": ok, "info": info_slim, "msg": msg}}, ensure_ascii=False))
except Exception as e:
    print("DOC_AUDIT_ERR:" + repr(e))
"""
        dx = runtime.exec_python(
            ws_cand,
            snippet,
            script_name="_ca_doc_audit.py",
            timeout_s=60,
            python_bin=task.python_bin,
            extra_env=task.extra_env,
        )
        metrics: dict = {}
        diff_text = ""
        for ln in reversed((dx.stdout or "").splitlines()):
            if ln.startswith("DOC_AUDIT_JSON:"):
                diff_text = ln[len("DOC_AUDIT_JSON:") :][:2600]
                try:
                    metrics = json.loads(diff_text).get("info", {})
                except Exception:
                    pass
                break
        if not diff_text:
            diff_text = (dx.stdout or dx.stderr or "(document audit unavailable)")[:900]
        raw_p1 = ws_cand.work_dir / raw_p1_name if raw_p1_name else None
        vp = (
            (ws_cand.work_dir / "_verify_view_1.png") if has_v1 else (ws_cand.work_dir / "_g2_doc_view.png")
        )
        views = []
        temp_paths: List[Path] = []
        cand_for_diff = (
            raw_p1 if (raw_p1 is not None and raw_p1.is_file()) else (vp if vp.is_file() else None)
        )
        if cand_for_diff is not None:
            views.append((cand_for_diff.name, cand_for_diff))
            if need_raw_p1:
                panel_p, diff_m = compute_external_visual_diff(task.input_images[0], cand_for_diff)
                if diff_m:
                    metrics.update(diff_m)
                if panel_p is not None and panel_p.is_file():
                    views.append(("3-Panel Visual Diff: Reference | Candidate | 3x Diff", panel_p))
                    temp_paths.append(panel_p)
        for vn, p in collect_image_views(ws_cand, prefer_names=contract_views, limit=2):
            if all(p != uv for _, uv in views):
                views.append((vn, p))
        return ProjectionBundle(
            views=views[:3],
            diff_text=diff_text,
            metrics=metrics,
            source_code=(effective_code or "")[:12000],
            temp_paths=temp_paths,
        )
