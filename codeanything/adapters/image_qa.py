from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from codeanything.adapters.base import RepresentationAdapter, collect_image_views
from codeanything.core.types import ExecResult, ProbePolicy, ProjectionBundle, Task
from codeanything.runtime.base import BaseRuntime, WorkspaceSnapshot


class ImageQAAdapter(RepresentationAdapter):
    """Lifts high-resolution images via programmatic native-resolution cropping & measurement,
    verified via Blind-First Perceptual Consensus + Non-Disturbing 2-of-3 Visual Arbitration."""

    name = "image_qa"
    description = (
        "High-resolution visual understanding via native-res programmatic zoom crops and blind consensus."
    )
    priority = 10
    gate2_mode = "visual_blind_consensus"
    accept_q_threshold = 0.90
    primitive_tags = ("image", "png", "visual", "crop", "zoom", "json", "answer")

    def matches(self, task: Task) -> bool:
        return bool(len(task.input_images) > 0 and task.expected_artifact is None)

    def probe_policy(self, task: Task) -> ProbePolicy:
        return ProbePolicy(
            explore_before_freeze=True,
            max_probe_turns=3,
            hard_deadline_turn=4,
            blind_turn1_contract=False,
            omit_images_on_compile=True,
        )

    def lift_file(self, path: Path, rel_name: str) -> Optional[str]:
        if path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            return None
        try:
            from PIL import Image

            with Image.open(path) as im:
                return f"[image {im.size[0]}x{im.size[1]} {im.mode}]"
        except Exception:
            return None

    def solver_guidance(self, task: Task) -> str:
        return (
            "Modality Hygiene (High-Resolution Visual Understanding):\n"
            "- Never guess tiny details from a downscaled full image. On Turn 1, open the input image at native full resolution and save TWO separate full-resolution PNGs:\n"
            "  (1) `diagnostic.png`: dedicated 3x–5x native-resolution zoomed crop(s) of the exact target region(s) filling the full image width (never squash the full image beside it!), and\n"
            "  (2) `overview_box.png`: the full image with crisp labeled bounding box(es) showing exact global spatial context.\n"
            "- Print native dimensions, crop pixel coordinates `(x0, y0, x1, y1)`, and objective measurements (positions, counts, RGB/scale readings). Inspect both views on Turn 2 and commit `answer.json`."
        )

    def contract_guidance(self, task: Task) -> str:
        return (
            "Modality Contract Rules (Visual Understanding):\n"
            "- Assert `answer.json` exists and matches the exact canonical answer format requested (single option letter `A`–`K` for MCQ, or exact concise number/short phrase for open-ended).\n"
            "- Assert `diagnostic.png` exists, is non-blank (`cap.check_png_nonblank('diagnostic.png')`), and has sufficient resolution (`>= 120px` per side). NEVER hard-code an unknown answer.\n"
            "- Emit 1–2 strictly NEUTRAL `perc_checks` (NEVER pre-solve or state a specific option letter, count, color, or spatial conclusion inside `perc_checks`)."
        )

    def initial_turn_instruction(self, task: Task, contract_brief: str) -> str:
        img_rel = next(
            (
                k
                for k in task.input_files.keys()
                if Path(k).suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp")
            ),
            "image.png",
        )
        return (
            "STAGE 1 (ACTIVE FULL-RESOLUTION VISUAL PROBE — ZOOM BEFORE ANSWERING):\n"
            f"Do NOT guess the final answer blindly from the downscaled full image! Write a concise Python script that opens `../input/{img_rel}` at native full resolution and saves TWO crisp, separate full-resolution images: "
            "(1) `diagnostic.png`: dedicated 3x–5x native-resolution zoomed crop(s) of the exact target region(s) filling the full image width (never squash the full image beside it!), and "
            "(2) `overview_box.png`: the full image with crisp labeled bounding box(es) showing exactly where each crop came from in global spatial context. "
            "Print native image dimensions, crop pixel coordinates `(x0, y0, x1, y1)`, and any objective pixel/color/count measurements. "
            "Do NOT write `answer.json` or `<answer>` on this turn—wait until you visually inspect your full-resolution zoomed crop and overview box on the next turn!"
        )

    def probe_followup_instruction(
        self, task: Task, turn: int, t_max: int, probe_turns_used: int, is_error: bool = False
    ) -> str:
        if is_error:
            return super().probe_followup_instruction(task, turn, t_max, probe_turns_used, is_error=True)
        if turn >= t_max - 1:
            return 'FINAL TURN NEXT: Inspect your full-resolution zoomed crop(s) above and write a concise ```python ... ``` script saving your final verified `answer.json` (`{"answer": "..."}`, keeping `diagnostic.png`) NOW!'
        if turn >= t_max - 2:
            return (
                f"PROBE DEADLINE ({turn}/{t_max}): Only 2 turns remain—do NOT run another probe-only script! "
                'Inspect your full-resolution zoomed crop(s) above carefully alongside the full image and measurements, and on the NEXT turn write a concise ```python ... ``` script saving your verified answer to `answer.json` (`{"answer": "..."}`, preserving the clearest `diagnostic.png` in `.`)!'
            )
        return (
            "Inspect your full-resolution zoomed crop(s) above carefully alongside the original full image and printed measurements. "
            "If the target detail is still unclear, clipped, or off-target, run another concise script to zoom tighter into the exact target (saving a full-resolution crop to `diagnostic.png`); "
            'otherwise write a concise ```python ... ``` script saving your final verified answer to `answer.json` (`{"answer": "..."}`, preserving the clearest `diagnostic.png` in `.`).'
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
        views = collect_image_views(
            ws_cand, prefer_names=list(contract_views) + ["diagnostic.png", "overview_box.png"], limit=2
        )
        return ProjectionBundle(views=views, diff_text=probe_obs[-1200:])
