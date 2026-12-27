from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from codeanything.adapters.base import RepresentationAdapter, collect_image_views
from codeanything.core.types import ExecResult, ProbePolicy, ProjectionBundle, Task
from codeanything.runtime.base import BaseRuntime, WorkspaceSnapshot


def compute_external_visual_diff(
    ref_path: Path, cand_path: Path
) -> Tuple[Optional[Path], Dict[str, float]]:
    """Outside-sandbox quantitative SSIM/RGB-hist similarity + 3-panel [Ref | Cand | 3x Diff] PNG."""
    metrics: Dict[str, float] = {}
    panel_path: Optional[Path] = None
    try:
        import numpy as np
        from PIL import Image
        from skimage.metrics import structural_similarity as ssim

        with Image.open(ref_path) as r_im, Image.open(cand_path) as c_im:
            rw, rh = r_im.size
            cw, ch = c_im.size
            ar_diff = abs((rw / max(1, rh)) - (cw / max(1, ch))) / max(0.01, (rw / max(1, rh)))
            r_512 = np.array(r_im.convert("RGB").resize((512, 512)))
            c_512 = np.array(c_im.convert("RGB").resize((512, 512)))
            s_val = float(ssim(r_512, c_512, channel_axis=2))
            corrs = []
            for ch_i in range(3):
                hr, _ = np.histogram(r_512[:, :, ch_i], bins=32, range=(0, 256), density=True)
                hc, _ = np.histogram(c_512[:, :, ch_i], bins=32, range=(0, 256), density=True)
                denom = float(np.linalg.norm(hr) * np.linalg.norm(hc))
                corrs.append(float(np.dot(hr, hc) / denom) if denom > 0 else 0.0)
            hist_sim = sum(corrs) / 3.0
            metrics = {
                "ssim": round(s_val, 4),
                "hist_corr": round(hist_sim, 4),
                "ar_rel_diff": round(ar_diff, 4),
                "ref_size_px": [int(rw), int(rh)],
                "cand_size_px": [int(cw), int(ch)],
                "ref_ar": round(rw / max(1.0, float(rh)), 3),
                "cand_ar": round(cw / max(1.0, float(ch)), 3),
                "visual_sim": round(
                    max(0.0, min(1.0, 0.6 * max(0.0, s_val) + 0.4 * max(0.0, hist_sim))), 4
                ),
            }
            scale = min(1.0, 480.0 / max(1, max(rw, rh)))
            tw, th = max(64, int(rw * scale)), max(64, int(rh * scale))
            r_s = r_im.convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
            c_s = c_im.convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
            diff = np.clip(
                np.abs(np.array(r_s, dtype=np.int16) - np.array(c_s, dtype=np.int16)) * 3, 0, 255
            ).astype(np.uint8)
            d_s = Image.fromarray(diff, mode="RGB")
            panel = Image.new("RGB", (tw * 3 + 12, th), (240, 240, 240))
            panel.paste(r_s, (0, 0))
            panel.paste(c_s, (tw + 6, 0))
            panel.paste(d_s, (tw * 2 + 12, 0))
            tmp_f = Path(tempfile.mktemp(prefix="ca_g2_diff_", suffix=".png"))
            panel.save(tmp_f, format="PNG")
            panel_path = tmp_f
    except Exception:
        pass
    return panel_path, metrics


class ChartAdapter(RepresentationAdapter):
    """Handles declarative chart / figure generation and image-to-code reconstruction."""

    name = "chart"
    description = (
        "Declarative scientific visualization (.png/.jpg) with outside-sandbox 3-panel SSIM visual diff."
    )
    priority = 20
    gate2_mode = "visual"
    accept_q_threshold = 0.87
    primitive_tags = ("image", "png", "visual", "chart", "render", "ast", "diff")

    def matches(self, task: Task) -> bool:
        return bool(
            task.expected_artifact
            and Path(task.expected_artifact).suffix.lower() in (".png", ".jpg", ".jpeg")
        )

    def probe_policy(self, task: Task) -> ProbePolicy:
        return ProbePolicy(explore_before_freeze=False, blind_turn1_contract=False)

    def solver_guidance(self, task: Task) -> str:
        return (
            "Modality Hygiene (Declarative Visualization):\n"
            "- ALWAYS use the EXACT high-level semantic plotting API matching the chart type (`plt.subplots` + `ax.hist` for histograms NEVER `ax.bar`, `ax.boxplot`, `ax.quiver`, `ax.contour`/`ax.contourf`, `ax.imshow`/`sns.heatmap`, `ax.pie`, `ax.errorbar`, `projection='3d'`; for split/half-violins or ridgeline density curves you may use `sns.violinplot(..., split=True)` or `ax.fill_betweenx`; for Picture-in-Picture inset panels use `inset_axes`/`add_axes`).\n"
            "- Keep the plotting script strictly pure & declarative: save directly at top level via `plt.savefig(...)` / `fig.savefig(...)` and exit cleanly. NEVER fake charts with `PIL` pixel patches, NEVER read back/open/stat/`imread`/`getsize` the saved output PNG inside your plotting script (the external contract verifier inspects the saved PNG!), and NEVER wrap code in string literals/`subprocess`."
        )

    def contract_guidance(self, task: Task) -> str:
        out_img = task.expected_artifact or "output.png"
        return (
            "Modality Contract Rules (Declarative Visualization):\n"
            "- Inspect `_action.py` via `cap.ast_check_script('_action.py', forbidden_substrings=('subprocess',))` to enforce a `scope='keep'` Declarative-API & Pure-Script Guard: "
            "confirm high-level plotting APIs (`subplots`/`subplot` for regular grids—allow `inset_axes`/`add_axes` ONLY for genuine inset sub-axes and `GridSpec` ONLY for asymmetric grids—plus `hist` for histograms NEVER `bar`, `violinplot`/`sns.violinplot` or `fill_betweenx` ONLY for split-violins/density curves, `boxplot`, `quiver`, `contour`/`contourf`, `imshow`/`heatmap`, `pie`, `errorbar`, `projection='3d'`), and strictly forbid importing `PIL` OR reading back/opening/stat-ing the saved output image (`open(`, `imread(`, `getsize(`, `Path(` on output PNG) inside `_action.py`.\n"
            f"- Check `{out_img}` via `cap.check_png_nonblank`. Emit 2–3 concrete visual `perc_checks` (layout, chart type, labels/legend, colors/data fidelity)."
        )

    def gate2_guidance(self, task: Task) -> str:
        return (
            "Visual Chart Audit Focus:\n"
            "- Evaluate ONLY the rendered views, 3-panel visual diff, and quantitative SSIM/histogram metrics (NEVER reject for not printing source code, and NEVER demand replacing standard high-level plotting APIs with manual low-level patches!).\n"
            "- If layout, chart type, text labels, legend, colors, and data trends closely match the reference/spec, accept cleanly (`quality_score >= 0.90`)."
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
            ws_cand,
            prefer_names=list(contract_views)
            + ([task.expected_artifact] if task.expected_artifact else []),
            limit=2,
        )
        temp_paths: List[Path] = []
        metrics: Dict[str, float] = {}
        if task.input_images and task.expected_artifact:
            cand_p = ws_cand.work_dir / task.expected_artifact
            if cand_p.is_file() and cand_p.suffix.lower() in (".png", ".jpg", ".jpeg"):
                panel_p, metrics = compute_external_visual_diff(task.input_images[0], cand_p)
                if panel_p is not None and panel_p.is_file():
                    views.append(("3-Panel Visual Diff: Reference | Candidate | 3x Diff", panel_p))
                    temp_paths.append(panel_p)
        return ProjectionBundle(views=views, metrics=metrics, temp_paths=temp_paths)
