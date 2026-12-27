from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from PIL import Image
from skimage.metrics import structural_similarity as ssim

from codeanything.core.types import SolveResult
from codeanything.core.types import Task as UnifiedTask

DATA_ROOT = Path(os.environ.get("CA_DATA", Path(__file__).resolve().parents[1] / "data")).resolve()
TKZ_PARQUET = DATA_ROOT / "datikz_v3/data/test-00000-of-00001.parquet"
TKZ_CACHE = Path(os.environ.get("CA_CACHE", ".cache")).resolve() / "cache_datikz_imgs"


def _extract_tex_labels(tex_str: str) -> List[str]:
    # Extract readable text tokens inside { ... } and math symbols
    s = re.sub(r"%.*", " ", tex_str or "")
    s = re.sub(r"\\[a-zA-Z]+\*?", " ", s)
    return re.findall(r"[a-zA-Z0-9]{2,}", s.lower())


def _tok_f1(ref_t: List[str], cand_t: List[str]) -> float:
    if not ref_t and not cand_t:
        return 1.0
    if not ref_t or not cand_t:
        return 0.0
    cr, cc = Counter(ref_t), Counter(cand_t)
    inter = sum((cr & cc).values())
    p = inter / max(1, len(cand_t))
    r = inter / max(1, len(ref_t))
    return (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0


def load_datikz(n: int = 100) -> List[UnifiedTask]:
    TKZ_CACHE.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(TKZ_PARQUET)
    # Filter to reasonably compact clean TikZ diagrams (< 6000 chars, valid image)
    valid_idxs = [i for i in range(len(df)) if 150 <= len(str(df.iloc[i]["code"] or "")) <= 5500]
    step = max(1, len(valid_idxs) // max(1, n))
    chosen = valid_idxs[::step][:n]

    tasks: List[UnifiedTask] = []
    for idx in chosen:
        row = df.iloc[idx]
        tid = f"datikz_{idx:03d}"
        img_p = TKZ_CACHE / f"{tid}.png"
        if not img_p.is_file():
            raw = row["image"]
            if isinstance(raw, dict) and raw.get("bytes"):
                im = Image.open(io.BytesIO(raw["bytes"])).convert("RGB")
            elif isinstance(raw, Image.Image):
                im = raw.convert("RGB")
            else:
                im = Image.open(io.BytesIO(bytes(raw))).convert("RGB")
            im.save(img_p, format="PNG")

        cap_txt = str(row.get("caption") or "").strip()[:500]
        ref_code = str(row.get("code") or "")
        inst = (
            "Reconstruct the scientific LaTeX/TikZ diagram shown in `../input/reference.png` as a clean, "
            "self-contained compilable LaTeX file saved to `output.tex` (e.g. `\\documentclass[tikz,border=4pt]{standalone}` + `\\usepackage{tikz,amsmath,amssymb}` + standard TikZ libraries).\n"
            + (f"- Original paper figure caption for context: {cap_txt}\n" if cap_txt else "")
            + "- Faithfully reproduce all nodes, arrows/connectors, labels, mathematical notation, spatial layout, and color styling.\n"
            "- Make sure `pdflatex -interaction=nonstopmode -halt-on-error output.tex` compiles cleanly with exit code 0 and produces a crisp non-blank PDF."
        )
        tasks.append(
            UnifiedTask(
                task_id=tid,
                domain="datikz",
                instruction=inst,
                input_files={"reference.png": img_p},
                input_images=[img_p],
                expected_artifact="output.tex",
                exec_timeout_s=90,
                meta={"ref_png": str(img_p), "ref_code": ref_code},
            )
        )
    return tasks


def eval_datikz(task: UnifiedTask, result: SolveResult, ws_dir: Path) -> Dict[str, Any]:
    tex_p = ws_dir / "output.tex"
    if not tex_p.is_file() or tex_p.stat().st_size < 30:
        return {"primary_score": 0.0, "compile_ok": False, "err": "missing_output_tex"}

    cand_code = tex_p.read_text(encoding="utf-8", errors="replace")
    ref_png = Path(task.meta["ref_png"])
    ref_code = str(task.meta.get("ref_code") or "")

    with tempfile.TemporaryDirectory(prefix="ca_tkz_eval_") as td:
        td_p = Path(td)
        shutil.copy2(tex_p, td_p / "output.tex")
        pr = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "output.tex"],
            cwd=str(td_p),
            capture_output=True,
            text=True,
            timeout=45,
        )
        pdf_p = td_p / "output.pdf"
        if pr.returncode != 0 or not pdf_p.is_file():
            return {"primary_score": 0.0, "compile_ok": False, "err": (pr.stdout or pr.stderr)[-220:]}

        r_pr = subprocess.run(
            ["pdftoppm", "-png", "-r", "150", "-singlefile", str(pdf_p), str(td_p / "cand")],
            capture_output=True,
            text=True,
            timeout=30,
        )
        cand_png = td_p / "cand.png"
        if r_pr.returncode != 0 or not cand_png.is_file():
            return {"primary_score": 0.0, "compile_ok": True, "err": "pdftoppm_failed"}

        with Image.open(ref_png) as r_im, Image.open(cand_png) as c_im:
            r_rgb = r_im.convert("RGB")
            c_rgb = c_im.convert("RGB")
            c_arr = np.asarray(c_rgb, dtype=np.float32)
            bg = np.median(c_arr.reshape(-1, 3), axis=0)
            nonblank = float(((np.abs(c_arr - bg).max(axis=2)) > 14.0).mean())
            if nonblank < 0.001:
                return {"primary_score": 0.0, "compile_ok": True, "err": "blank_pdf"}

            rw, rh = r_rgb.size
            cw, ch = c_rgb.size
            ar_r, ar_c = rw / max(1.0, float(rh)), cw / max(1.0, float(ch))
            ar_sim = max(0.0, 1.0 - min(1.0, abs(ar_r - ar_c) / max(0.1, ar_r)))

            r_512 = np.asarray(r_rgb.resize((512, 512), Image.Resampling.LANCZOS))
            c_512 = np.asarray(c_rgb.resize((512, 512), Image.Resampling.LANCZOS))
            s_val = max(0.0, float(ssim(r_512, c_512, channel_axis=2)))

            corrs = []
            for ch_i in range(3):
                hr, _ = np.histogram(r_512[:, :, ch_i], bins=32, range=(0, 256), density=True)
                hc, _ = np.histogram(c_512[:, :, ch_i], bins=32, range=(0, 256), density=True)
                denom = float(np.linalg.norm(hr) * np.linalg.norm(hc))
                corrs.append(float(np.dot(hr, hc) / denom) if denom > 0 else 0.0)
            hist_sim = max(0.0, sum(corrs) / 3.0)

        txt_f1 = _tok_f1(_extract_tex_labels(ref_code), _extract_tex_labels(cand_code))
        primary = 0.40 * s_val + 0.25 * hist_sim + 0.20 * txt_f1 + 0.15 * ar_sim
        return {
            "primary_score": round(float(primary), 4),
            "compile_ok": True,
            "ssim": round(s_val, 4),
            "hist_sim": round(hist_sim, 4),
            "text_f1": round(txt_f1, 4),
            "ar_sim": round(ar_sim, 4),
        }
