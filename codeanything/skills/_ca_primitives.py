from __future__ import annotations

import ast
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


class ContractReport:
    """Structured collector for dual-scope (keep/new) hard/soft verification checks."""

    def __init__(self):
        self.checks = []
        self.views = []

    def add(self, cid: str, scope: str, severity: str, passed: bool, detail: str = "") -> bool:
        ok = bool(passed)
        self.checks.append(
            {
                "id": str(cid),
                "scope": "keep" if str(scope).lower() == "keep" else "new",
                "severity": "soft" if str(severity).lower() == "soft" else "hard",
                "passed": ok,
                "detail": str(detail)[:240],
            }
        )
        return ok

    def add_view(self, path: str) -> None:
        if path and Path(path).is_file() and str(path) not in self.views:
            self.views.append(str(path))

    def emit(self) -> None:
        print(
            "CONTRACT_JSON:" + json.dumps({"checks": self.checks, "views": self.views}, ensure_ascii=False)
        )


def check_file_nonempty(path: str, min_bytes: int = 1) -> tuple[bool, str]:
    p = Path(path)
    if not p.is_file():
        return False, f"Missing file: {path}"
    sz = p.stat().st_size
    return (sz >= int(min_bytes)), f"{path} size={sz} bytes (min={min_bytes})"


def check_json_answer(path: str = "answer.json", required_keys: tuple = ("answer",), allowed_values=None):
    p = Path(path)
    if not p.is_file():
        return False, None, f"Missing {path}"
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, None, f"Invalid JSON in {path}: {exc}"
    if not isinstance(obj, dict):
        return False, None, f"Expected JSON object in {path}"
    missing = [k for k in required_keys if k not in obj or obj[k] is None or str(obj[k]).strip() == ""]
    if missing:
        return False, obj, f"Missing/empty keys: {missing}"
    if allowed_values is not None and str(obj.get("answer", "")).strip() not in set(allowed_values):
        return False, obj, f"Answer {obj.get('answer')!r} not in allowed set"
    return True, obj, f"Valid JSON with keys={list(obj.keys())}"


def ast_check_script(
    script_path: str = "_action.py", required_symbols: tuple = (), forbidden_substrings: tuple = ()
):
    p = Path(script_path)
    if not p.is_file():
        return False, f"Missing script: {script_path}"
    src = p.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(src, filename=str(script_path))
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"
    defined = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    defined.add(tgt.id)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                defined.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                defined.add(alias.name)
                if alias.asname:
                    defined.add(alias.asname)
        elif isinstance(node, ast.Name):
            defined.add(node.id)
        elif isinstance(node, ast.Attribute):
            defined.add(node.attr)
    miss = [s for s in required_symbols if s not in defined]
    if miss:
        return False, f"Missing required symbols: {miss}"
    bad = [sub for sub in forbidden_substrings if sub in src]
    if bad:
        return False, f"Script contains forbidden substring(s): {bad}"
    return True, f"Valid AST ({len(src.splitlines())} lines, symbols_ok={len(required_symbols)})"


def replay_script_isolated(
    script_path: str, expected_outputs: tuple = (), timeout_s: int = 35, preserve_input: bool = True
):
    p = Path(script_path)
    if not p.is_file():
        return False, f"Missing script: {script_path}"
    tmp = Path(tempfile.mkdtemp(prefix="ca_prim_rep_"))
    try:
        work = tmp / "work"
        work.mkdir(parents=True, exist_ok=True)
        in_src = Path("../input")
        if preserve_input and in_src.is_dir():
            shutil.copytree(in_src, tmp / "input", symlinks=False)
        dst = work / p.name
        shutil.copy2(p, dst)
        pr = subprocess.run(
            [sys.executable, "-u", str(dst)],
            cwd=str(work),
            capture_output=True,
            text=True,
            timeout=max(30, int(timeout_s)),
        )
        if pr.returncode != 0:
            return False, f"Replay failed rc={pr.returncode}: {(pr.stderr or pr.stdout)[-220:]}"
        missing = [
            f for f in expected_outputs if not (work / f).is_file() or (work / f).stat().st_size == 0
        ]
        if missing:
            return False, f"Replay succeeded but missing outputs: {missing}"
        return True, f"Clean isolated replay OK (outputs={list(expected_outputs)})"
    except Exception as exc:
        return False, f"Replay exception: {exc}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_numeric_close(actual, expected, rtol: float = 1e-3, atol: float = 1e-6):
    try:
        a, b = float(actual), float(expected)
    except Exception as exc:
        return False, f"Non-numeric comparison: {actual!r} vs {expected!r} ({exc})"
    if not (math.isfinite(a) and math.isfinite(b)):
        return False, f"Non-finite number: {a} vs {b}"
    diff = abs(a - b)
    ok = diff <= max(float(atol), float(rtol) * max(abs(b), 1.0))
    return ok, f"actual={a:.6g}, expected={b:.6g}, diff={diff:.3g}"


def diff_protected_map(before: dict, after: dict, ignore_keys=(), tol: float = 1e-6):
    ign = set(ignore_keys)
    total = 0
    preserved = 0
    changed = []
    for k, v0 in before.items():
        if k in ign:
            continue
        total += 1
        if k not in after:
            changed.append((k, v0, None))
            continue
        v1 = after[k]
        same = v0 == v1
        if not same:
            try:
                f0, f1 = float(v0), float(v1)
                same = math.isfinite(f0) and math.isfinite(f1) and abs(f0 - f1) <= max(tol, 1e-6 * abs(f0))
            except Exception:
                same = str(v0).strip() == str(v1).strip()
        if same:
            preserved += 1
        elif len(changed) < 12:
            changed.append((k, v0, v1))
    rate = (preserved / total) if total > 0 else 1.0
    return (len(changed) == 0), round(rate, 4), changed


def check_no_bad_tokens(
    values, bad_tokens=("#REF!", "#VALUE!", "#NAME?", "#DIV/0!", "#N/A", "#NUM!", "NAN", "INF", "-INF")
):
    bad_set = {str(t).strip().upper() for t in bad_tokens}
    hits = []
    for idx, v in enumerate(values):
        if isinstance(v, float) and not math.isfinite(v):
            hits.append((idx, repr(v)))
        elif isinstance(v, str) and v.strip().upper() in bad_set:
            hits.append((idx, v.strip()))
        if len(hits) >= 10:
            break
    return (len(hits) == 0), hits


def check_png_nonblank(path: str, min_size: tuple = (64, 64)):
    p = Path(path)
    if not p.is_file():
        return False, (0, 0), f"Missing image: {path}"
    try:
        from PIL import Image

        with Image.open(p) as im:
            im.load()
            w, h = im.size
            rgb = im.convert("RGB")
            extrema = rgb.getextrema()
            non_uniform = any(lo < hi for lo, hi in extrema)
        ok = w >= min_size[0] and h >= min_size[1] and non_uniform
        return ok, (w, h), f"size={w}x{h}, non_uniform={non_uniform}"
    except Exception as exc:
        return False, (0, 0), f"Image decode error: {exc}"


def make_zoom_crop(img_path: str, box: tuple, out_path: str = "_verify_view_1.png", min_side: int = 512):
    from PIL import Image

    with Image.open(img_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        x0, y0, x1, y1 = box
        if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.0:
            x0, y0, x1, y1 = int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(w, int(x1)), min(h, int(y1))
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            return None
        crop = im.crop((x0, y0, x1, y1))
        cw, ch = crop.size
        if max(cw, ch) < min_side:
            sc = min_side / float(max(cw, ch))
            crop = crop.resize((max(1, int(cw * sc)), max(1, int(ch * sc))), Image.Resampling.LANCZOS)
        crop.save(out_path, format="PNG")
    return out_path


def run_cmd_capture(cmd: list, cwd=None, timeout_s: int = 35):
    try:
        pr = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=int(timeout_s))
        return (pr.returncode == 0), (pr.stdout or "")[:2000], (pr.stderr or "")[:2000]
    except Exception as exc:
        return False, "", repr(exc)


def recalc_table_values(wb_path: str, max_rows: int = 2000, max_cols: int = 100):
    import openpyxl

    p = Path(wb_path)
    if not p.is_file():
        return {}, [f"missing:{wb_path}"]
    tmp = Path(tempfile.mkdtemp(prefix="ca_prim_wb_"))
    try:
        src = tmp / "in.xlsx"
        shutil.copy2(p, src)
        out_dir = tmp / "out"
        out_dir.mkdir(exist_ok=True)
        prof = tmp / "lo_prof"
        subprocess.run(
            [
                "soffice",
                "--headless",
                "--norestore",
                f"-env:UserInstallation=file://{prof}",
                "--convert-to",
                "xlsx",
                "--outdir",
                str(out_dir),
                str(src),
            ],
            capture_output=True,
            text=True,
            timeout=40,
        )
        rec = out_dir / "in.xlsx"
        target = rec if rec.is_file() else src
        wb = openpyxl.load_workbook(target, data_only=True)
        vals = {}
        err_toks = {"#REF!", "#VALUE!", "#NAME?", "#DIV/0!", "#N/A", "#NUM!", "ERR:"}
        errs = []
        for sname in wb.sheetnames:
            ws = wb[sname]
            mr = min(ws.max_row or 0, int(max_rows))
            mc = min(ws.max_column or 0, int(max_cols))
            for r in range(1, mr + 1):
                for c in range(1, mc + 1):
                    cell = ws.cell(r, c)
                    v = cell.value
                    if v is not None:
                        vals[(sname, cell.coordinate)] = v
                        if isinstance(v, str) and any(tok in v.upper() for tok in err_toks):
                            errs.append(f"{sname}!{cell.coordinate}={v}")
        wb.close()
        return vals, errs
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def audit_workbook_edit(
    before_path: str, after_path: str, ignore_keys=(), max_rows: int = 2000, max_cols: int = 100
):
    import openpyxl

    before_vals, before_errs = recalc_table_values(before_path, max_rows=max_rows, max_cols=max_cols)
    after_vals, after_errs = recalc_table_values(after_path, max_rows=max_rows, max_cols=max_cols)
    before_err_set = set(before_errs)
    new_errors = [e for e in after_errs if e not in before_err_set]
    err_toks = {"#REF!", "#VALUE!", "#NAME?", "#DIV/0!", "#N/A", "#NUM!", "ERR:"}
    # Normalize common month-name locale drift (e.g., LibreOffice recalc of Spanish/French/German month names)
    month_groups = [
        {"january", "jan", "enero", "ene", "janvier", "januar"},
        {"february", "feb", "febrero", "fevrier", "février", "februar"},
        {"march", "mar", "marzo", "mars", "marz", "märz"},
        {"april", "apr", "abril", "abr", "avril"},
        {"may", "mayo", "mai"},
        {"june", "jun", "junio", "juin", "juni"},
        {"july", "jul", "julio", "juillet", "juli"},
        {"august", "aug", "agosto", "ago", "aout", "août"},
        {"september", "sep", "sept", "septiembre", "septembre"},
        {"october", "oct", "octubre", "octobre", "oktober"},
        {"november", "nov", "noviembre", "novembre"},
        {"december", "dec", "diciembre", "dic", "decembre", "décembre", "dezember"},
    ]

    def _same_month(a, b):
        sa, sb = str(a).strip().lower(), str(b).strip().lower()
        return any(sa in g and sb in g for g in month_groups)

    ign = set(ignore_keys)
    # Also accept bare coordinate strings like "C2" if single-sheet ignore_keys were passed
    ign_coords = {k for k in ign if isinstance(k, str)}
    total = 0
    preserved = 0
    protected_changed = []
    for k, v0 in before_vals.items():
        if k in ign or (
            isinstance(k, tuple) and len(k) == 2 and (k[1] in ign_coords or f"{k[0]}!{k[1]}" in ign_coords)
        ):
            continue
        # Never penalize fixing a pre-existing formula error token in input.xlsx
        if isinstance(v0, str) and any(tok in v0.upper() for tok in err_toks):
            continue
        total += 1
        if k not in after_vals:
            if len(protected_changed) < 15:
                protected_changed.append((k, v0, None))
            continue
        v1 = after_vals[k]
        same = v0 == v1
        if not same:
            try:
                f0, f1 = float(v0), float(v1)
                same = math.isfinite(f0) and math.isfinite(f1) and abs(f0 - f1) <= max(1e-6, 1e-6 * abs(f0))
            except Exception:
                s0, s1 = str(v0).strip(), str(v1).strip()
                same = (s0 == s1) or _same_month(s0, s1)
        if same:
            preserved += 1
        elif len(protected_changed) < 15:
            protected_changed.append((k, v0, v1))

    # Extract concise changed/added cells with formulas for diagnostics
    formulas = {}
    try:
        wb_f = openpyxl.load_workbook(after_path, data_only=False)
        for sname in wb_f.sheetnames:
            ws_f = wb_f[sname]
            mr = min(ws_f.max_row or 0, int(max_rows))
            mc = min(ws_f.max_column or 0, int(max_cols))
            for r in range(1, mr + 1):
                for c in range(1, mc + 1):
                    val = ws_f.cell(r, c).value
                    if isinstance(val, str) and val.startswith("="):
                        formulas[(sname, ws_f.cell(r, c).coordinate)] = val
        wb_f.close()
    except Exception:
        pass

    changed_cells = []
    all_keys = sorted(set(before_vals.keys()) | set(after_vals.keys()) | set(formulas.keys()))
    for k in all_keys:
        v0 = before_vals.get(k)
        v1 = after_vals.get(k)
        f1 = formulas.get(k)
        same = v0 == v1
        if not same and v0 is not None and v1 is not None:
            try:
                f0v, f1v = float(v0), float(v1)
                same = (
                    math.isfinite(f0v)
                    and math.isfinite(f1v)
                    and abs(f0v - f1v) <= max(1e-6, 1e-6 * abs(f0v))
                )
            except Exception:
                same = (str(v0).strip() == str(v1).strip()) or _same_month(v0, v1)
        if not same:
            changed_cells.append(
                {
                    "sheet": k[0],
                    "coord": k[1],
                    "before": None if v0 is None else str(v0)[:80],
                    "after": None if v1 is None else str(v1)[:80],
                    "formula": f1[:120] if f1 else None,
                }
            )
            if len(changed_cells) >= 60:
                break

    rate = (preserved / total) if total > 0 else 1.0
    return {
        "ok_no_new_errors": len(new_errors) == 0,
        "new_errors": new_errors,
        "before_errors": before_errs,
        "after_errors": after_errs,
        "protected_ok": len(protected_changed) == 0,
        "protected_rate": round(rate, 4),
        "protected_changed": protected_changed,
        "before_vals": before_vals,
        "after_vals": after_vals,
        "changed_cells": changed_cells,
    }


def audit_mesh_geometry(mesh_path: str, out_png: str = "_verify_view_1.png"):
    p = Path(mesh_path)
    if not p.is_file() or p.stat().st_size == 0:
        return False, {}, f"Missing or empty mesh: {mesh_path}"
    try:
        import trimesh

        m = trimesh.load(str(p), force="mesh")
        if isinstance(m, trimesh.Scene):
            m = trimesh.util.concatenate(tuple(m.geometry.values()))
        bounds = m.bounds
        ext = (bounds[1] - bounds[0]).tolist()
        comps = len(m.split(only_watertight=False)) if hasattr(m, "split") else 1
        info = {
            "bbox_min": [round(float(x), 4) for x in bounds[0].tolist()],
            "bbox_max": [round(float(x), 4) for x in bounds[1].tolist()],
            "centroid": [round(float(x), 4) for x in m.centroid.tolist()],
            "extents": [round(float(x), 4) for x in ext],
            "volume": round(float(abs(m.volume)), 4),
            "area": round(float(m.area), 4),
            "is_watertight": bool(m.is_watertight),
            "watertight": bool(m.is_watertight),
            "components": int(comps),
            "faces": int(len(m.faces)),
        }
        if out_png:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d.art3d import Poly3DCollection

            verts = m.vertices
            faces = m.faces
            if len(faces) > 4000:
                step = max(1, len(faces) // 4000)
                faces = faces[::step]
            fig = plt.figure(figsize=(8.4, 8.6), dpi=110)
            views = [(90, -90, "Top (XY)"), (0, -90, "Front (XZ)"), (0, 0, "Right (YZ)"), (28, 40, "Iso")]
            for idx, (el, az, ttl) in enumerate(views, 1):
                ax = fig.add_subplot(2, 2, idx, projection="3d")
                poly = Poly3DCollection(
                    verts[faces], alpha=0.65, facecolor="#5b8def", edgecolor="#1e3a5f", linewidth=0.15
                )
                ax.add_collection3d(poly)
                ax.set_xlim(bounds[0][0], bounds[1][0])
                ax.set_ylim(bounds[0][1], bounds[1][1])
                ax.set_zlim(bounds[0][2], bounds[1][2])
                ax.set_xlabel("X", fontsize=8)
                ax.set_ylabel("Y", fontsize=8)
                ax.set_zlabel("Z", fontsize=8)
                ax.view_init(elev=el, azim=az)
                ax.set_title(ttl, fontsize=9)
            fig.suptitle(
                f"ext={info['extents']} min={info['bbox_min']} max={info['bbox_max']} vol={info['volume']} comps={info['components']} wt={info['is_watertight']}",
                fontsize=8,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            fig.savefig(out_png, dpi=110)
            plt.close(fig)
        return (
            True,
            info,
            f"extents={info['extents']}, vol={info['volume']}, watertight={info['is_watertight']}, comps={info['components']}",
        )
    except Exception as exc:
        return False, {}, f"Mesh audit error: {exc}"


def compare_image_metrics(ref_path: str, cand_path: str):
    try:
        import numpy as np
        from PIL import Image
        from skimage.metrics import structural_similarity as ssim

        with Image.open(ref_path) as r_im, Image.open(cand_path) as c_im:
            rw, rh = r_im.size
            cw, ch = c_im.size
            ar_diff = abs((rw / max(1, rh)) - (cw / max(1, ch))) / max(0.01, (rw / max(1, rh)))
            r_arr = np.array(r_im.convert("RGB").resize((512, 512)))
            c_arr = np.array(c_im.convert("RGB").resize((512, 512)))
        s_val = float(ssim(r_arr, c_arr, channel_axis=2))
        corrs = []
        for ch_i in range(3):
            hr, _ = np.histogram(r_arr[:, :, ch_i], bins=32, range=(0, 256), density=True)
            hc, _ = np.histogram(c_arr[:, :, ch_i], bins=32, range=(0, 256), density=True)
            denom = float(np.linalg.norm(hr) * np.linalg.norm(hc))
            corrs.append(float(np.dot(hr, hc) / denom) if denom > 0 else 0.0)
        hist_sim = sum(corrs) / 3.0
        info = {"ssim": round(s_val, 4), "hist_corr": round(hist_sim, 4), "ar_rel_diff": round(ar_diff, 4)}
        return True, info, f"ssim={info['ssim']}, hist={info['hist_corr']}, ar_diff={info['ar_rel_diff']}"
    except Exception as exc:
        return False, {}, f"Image compare error: {exc}"


def make_visual_diff_panel(ref_path: str, cand_path: str, out_path: str = "_verify_view_1.png"):
    try:
        import numpy as np
        from PIL import Image

        with Image.open(ref_path) as r_im, Image.open(cand_path) as c_im:
            r_rgb = r_im.convert("RGB")
            w, h = r_rgb.size
            scale = min(1.0, 520.0 / max(1, max(w, h)))
            tw, th = max(64, int(w * scale)), max(64, int(h * scale))
            r_s = r_rgb.resize((tw, th), Image.Resampling.LANCZOS)
            c_s = c_im.convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
            diff = np.clip(
                np.abs(np.array(r_s, dtype=np.int16) - np.array(c_s, dtype=np.int16)) * 3, 0, 255
            ).astype(np.uint8)
            d_s = Image.fromarray(diff, mode="RGB")
            panel = Image.new("RGB", (tw * 3 + 12, th), (240, 240, 240))
            panel.paste(r_s, (0, 0))
            panel.paste(c_s, (tw + 6, 0))
            panel.paste(d_s, (tw * 2 + 12, 0))
            panel.save(out_path, format="PNG")
        return out_path
    except Exception:
        return None


def audit_document_pages(path, out_png="_verify_view_1.png", max_pages=9, dpi=120, raw_page1_png=""):
    """Compile (.pptx/.docx/.tex -> .pdf), rasterize pages via pdftoppm, and render a labeled Page Contact-Sheet PNG."""
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    import numpy as np
    from PIL import Image, ImageDraw

    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        return False, {}, f"missing_or_empty:{path}"

    suf = p.suffix.lower()
    extracted_chunks = []
    with tempfile.TemporaryDirectory(prefix="ca_doc_audit_") as td:
        td_p = Path(td)
        pdf_path = p

        pil_pages = []
        nonblank_ratios = []
        sizes = []
        used_fallback_pptx = False

        if suf in (".pptx", ".ppt", ".docx", ".doc"):
            if suf == ".pptx":
                try:
                    from pptx import Presentation

                    prs = Presentation(str(p))
                    for si, sl_obj in enumerate(prs.slides, 1):
                        txts = [
                            sh.text.strip()
                            for sh in sl_obj.shapes
                            if getattr(sh, "has_text_frame", False) and sh.text.strip()
                        ]
                        extracted_chunks.append(f"[Slide {si}] " + " | ".join(txts))
                except Exception:
                    pass
            cmd = [
                "soffice",
                "--headless",
                f"-env:UserInstallation=file://{td_p}/lo_prof",
                "--convert-to",
                "pdf",
                "--outdir",
                str(td_p),
                str(p.resolve()),
            ]
            pr = subprocess.run(cmd, capture_output=True, text=True, timeout=50)
            cands = list(td_p.glob("*.pdf"))
            if pr.returncode == 0 and cands:
                pdf_path = cands[0]
            elif suf == ".pptx":
                # Pure-Python python-pptx + PIL fallback renderer (works even without libreoffice-impress!)
                import io as _io

                from pptx import Presentation

                prs = Presentation(str(p))
                sw_in = float(prs.slide_width.inches) if prs.slide_width else 13.333
                sh_in = float(prs.slide_height.inches) if prs.slide_height else 7.5
                pw, ph = 1280, max(360, int(round(1280.0 * sh_in / max(0.1, sw_in))))
                sx, sy = pw / max(0.1, sw_in), ph / max(0.1, sh_in)
                for si, sl_obj in enumerate(prs.slides, 1):
                    bg_rgb = (255, 255, 255)
                    try:
                        if (
                            sl_obj.background
                            and sl_obj.background.fill
                            and sl_obj.background.fill.type is not None
                        ):
                            rgb_c = sl_obj.background.fill.fore_color.rgb
                            if rgb_c is not None:
                                bg_rgb = (rgb_c[0], rgb_c[1], rgb_c[2])
                    except Exception:
                        pass
                    canvas_im = Image.new("RGB", (pw, ph), bg_rgb)
                    dr = ImageDraw.Draw(canvas_im)
                    for shape in sl_obj.shapes:
                        try:
                            x0 = int(round((shape.left / 914400.0) * sx))
                            y0 = int(round((shape.top / 914400.0) * sy))
                            x1 = int(round(((shape.left + shape.width) / 914400.0) * sx))
                            y1 = int(round(((shape.top + shape.height) / 914400.0) * sy))
                        except Exception:
                            continue
                        # Picture shape
                        if getattr(shape, "shape_type", None) == 13:
                            try:
                                with Image.open(_io.BytesIO(shape.image.blob)) as pic:
                                    pic_r = pic.convert("RGB").resize(
                                        (max(1, x1 - x0), max(1, y1 - y0)), Image.Resampling.LANCZOS
                                    )
                                    canvas_im.paste(pic_r, (x0, y0))
                                continue
                            except Exception:
                                pass
                        # Filled box outline
                        fill_c = None
                        try:
                            if (
                                shape.fill
                                and shape.fill.type is not None
                                and shape.fill.fore_color
                                and shape.fill.fore_color.rgb
                            ):
                                rc = shape.fill.fore_color.rgb
                                fill_c = (rc[0], rc[1], rc[2])
                        except Exception:
                            pass
                        if fill_c is not None:
                            dr.rectangle([x0, y0, x1, y1], fill=fill_c, outline=(180, 190, 210))
                        if getattr(shape, "has_text_frame", False):
                            ty = y0 + 6
                            for para in shape.text_frame.paragraphs:
                                txt = (para.text or "").strip()
                                if txt:
                                    tc = (25, 32, 48)
                                    try:
                                        if para.font and para.font.color and para.font.color.rgb:
                                            rc = para.font.color.rgb
                                            tc = (rc[0], rc[1], rc[2])
                                        elif (
                                            fill_c
                                            and (0.299 * fill_c[0] + 0.587 * fill_c[1] + 0.114 * fill_c[2])
                                            < 120
                                        ):
                                            tc = (245, 248, 255)
                                    except Exception:
                                        pass
                                    dr.text((x0 + 8, ty), txt[:120], fill=tc)
                                    ty += 18
                    arr = np.asarray(canvas_im, dtype=np.float32)
                    bg = np.median(arr.reshape(-1, 3), axis=0)
                    ratio = float(((np.abs(arr - bg).max(axis=2)) > 14.0).mean())
                    sizes.append([pw, ph])
                    nonblank_ratios.append(round(ratio, 4))
                    if si <= int(max_pages):
                        pil_pages.append((si, canvas_im))
                used_fallback_pptx = True
            else:
                return False, {"stderr": (pr.stderr or pr.stdout)[-400:]}, "soffice_pdf_convert_failed"
        elif suf == ".tex":
            compiler = shutil.which("pdflatex") or shutil.which("xelatex")
            if not compiler:
                return False, {}, "no_latex_compiler"
            shutil.copy2(p, td_p / p.name)
            for _ in range(2):
                pr = subprocess.run(
                    [compiler, "-interaction=nonstopmode", "-halt-on-error", p.name],
                    cwd=str(td_p),
                    capture_output=True,
                    text=True,
                    timeout=45,
                )
            cands = list(td_p.glob("*.pdf"))
            if pr.returncode != 0 or not cands:
                return False, {"stderr": (pr.stdout or pr.stderr)[-450:]}, "latex_compile_failed"
            pdf_path = cands[0]
        elif suf != ".pdf":
            return False, {}, f"unsupported_doc_ext:{suf}"

        if not used_fallback_pptx:
            # Extract text via pdftotext if available and not already extracted from pptx
            if not extracted_chunks and shutil.which("pdftotext"):
                try:
                    t_out = subprocess.check_output(
                        ["pdftotext", str(pdf_path), "-"], text=True, stderr=subprocess.DEVNULL, timeout=15
                    )
                    if t_out.strip():
                        extracted_chunks.append(t_out.strip())
                except Exception:
                    pass

            # Rasterize pages via pdftoppm
            prefix = str(td_p / "page")
            r_pr = subprocess.run(
                ["pdftoppm", "-png", "-r", str(int(dpi)), str(pdf_path), prefix],
                capture_output=True,
                text=True,
                timeout=45,
            )
            page_imgs = sorted(td_p.glob("page-*.png"))
            if r_pr.returncode != 0 or not page_imgs:
                return False, {"stderr": (r_pr.stderr or r_pr.stdout)[-400:]}, "pdftoppm_failed"

            for idx, img_p in enumerate(page_imgs):
                with Image.open(img_p) as im:
                    rgb = im.convert("RGB")
                    sizes.append(list(rgb.size))
                    arr = np.asarray(rgb, dtype=np.float32)
                    bg = np.median(arr.reshape(-1, 3), axis=0)
                    diff = np.abs(arr - bg).max(axis=2)
                    ratio = float((diff > 14.0).mean())
                    nonblank_ratios.append(round(ratio, 4))
                    if idx < int(max_pages):
                        pil_pages.append((idx + 1, rgb.copy()))

        n_total_pages = len(nonblank_ratios)
        blank_pages = sum(1 for r in nonblank_ratios if r < 0.0002)

        if raw_page1_png and pil_pages:
            pil_pages[0][1].save(raw_page1_png, format="PNG")

        if out_png and pil_pages:
            n_show = len(pil_pages)
            cols = 1 if n_show == 1 else (2 if n_show <= 4 else 3)
            rows = (n_show + cols - 1) // cols
            cell_w = 560 if cols <= 2 else 420
            w0, h0 = pil_pages[0][1].size
            cell_h = max(240, min(620, int(cell_w * (h0 / max(1, w0)))))
            hdr = 26
            pad = 12
            sheet = Image.new(
                "RGB", (cols * (cell_w + pad) + pad, rows * (cell_h + hdr + pad) + pad), (235, 238, 245)
            )
            draw = ImageDraw.Draw(sheet)
            for idx, (pg_num, im_pg) in enumerate(pil_pages):
                r_i, c_i = divmod(idx, cols)
                x0 = pad + c_i * (cell_w + pad)
                y0 = pad + r_i * (cell_h + hdr + pad)
                draw.rectangle([x0, y0, x0 + cell_w, y0 + hdr], fill=(30, 41, 70))
                draw.text(
                    (x0 + 8, y0 + 6),
                    f"Page {pg_num}/{n_total_pages}  (nonblank={nonblank_ratios[pg_num - 1]:.4f})",
                    fill=(245, 248, 255),
                )
                thumb = im_pg.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
                sheet.paste(thumb, (x0, y0 + hdr))
            sheet.save(out_png, format="PNG")

    info = {
        "page_count": n_total_pages,
        "blank_pages": int(blank_pages),
        "nonblank_ratios": nonblank_ratios,
        "page_sizes_px": sizes[:6],
        "renderer": ("python_pptx_fallback" if used_fallback_pptx else "soffice_pdftoppm"),
        "extracted_text": "\n".join(extracted_chunks)[:4000],
    }
    ok = n_total_pages >= 1 and blank_pages == 0
    return ok, info, ("ok" if ok else f"blank_pages={blank_pages}")


def audit_svg_diagram(path, out_png="_verify_view_1.png", output_width=1400):
    """Validate SVG XML, extract viewBox/element/text stats, and rasterize via CairoSVG."""
    import xml.etree.ElementTree as ET
    from pathlib import Path

    import numpy as np
    from PIL import Image

    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        return False, {}, f"missing_or_empty:{path}"
    try:
        tree = ET.parse(str(p))
        root = tree.getroot()
    except Exception as e:
        return False, {"xml_error": repr(e)}, f"invalid_xml:{e}"

    root_tag = root.tag.split("}")[-1].lower()
    if root_tag != "svg":
        return False, {"root_tag": root_tag}, f"root_not_svg:{root_tag}"

    vb = root.attrib.get("viewBox", "")
    vb_nums = []
    if vb:
        try:
            vb_nums = [float(x) for x in vb.replace(",", " ").split()]
        except Exception:
            vb_nums = []
    counts = {}
    texts = []
    for el in root.iter():
        t = el.tag.split("}")[-1].lower()
        if t in ("rect", "circle", "ellipse", "path", "line", "polyline", "polygon", "text", "g"):
            counts[t] = counts.get(t, 0) + 1
        if t == "text":
            full_txt = "".join(el.itertext()).strip()
            if full_txt:
                texts.append(full_txt)

    nonblank_ratio = 0.0
    rendered_size = [0, 0]
    if out_png:
        try:
            import cairosvg

            cairosvg.svg2png(url=str(p.resolve()), write_to=str(out_png), output_width=int(output_width))
            with Image.open(out_png) as im:
                rgb = im.convert("RGB")
                rendered_size = list(rgb.size)
                arr = np.asarray(rgb, dtype=np.float32)
                bg = np.median(arr.reshape(-1, 3), axis=0)
                nonblank_ratio = float(((np.abs(arr - bg).max(axis=2)) > 14.0).mean())
        except Exception as e:
            return (
                False,
                {"render_error": repr(e), "counts": counts, "texts": texts[:40]},
                f"cairosvg_failed:{e}",
            )

    n_shapes = sum(
        counts.get(k, 0) for k in ("rect", "circle", "ellipse", "path", "line", "polyline", "polygon")
    )
    info = {
        "viewBox": vb,
        "viewBox_valid": (len(vb_nums) == 4 and vb_nums[2] > 0 and vb_nums[3] > 0),
        "width_attr": root.attrib.get("width", ""),
        "height_attr": root.attrib.get("height", ""),
        "element_counts": counts,
        "shape_count": n_shapes,
        "text_count": len(texts),
        "texts": texts[:60],
        "rendered_size_px": rendered_size,
        "nonblank_ratio": round(nonblank_ratio, 4),
    }
    ok = (n_shapes >= 1) and ((not out_png) or (nonblank_ratio >= 0.001 and rendered_size[0] >= 100))
    return ok, info, ("ok" if ok else "empty_or_blank_svg")


def audit_video_filmstrip(path, out_png="_verify_view_1.png", num_frames=6):
    """Extract metadata, motion energy, and a 2x3 Timestamped Keyframe Filmstrip PNG from MP4/GIF."""
    from pathlib import Path

    import numpy as np
    from PIL import Image, ImageDraw

    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        return False, {}, f"missing_or_empty:{path}"

    frames_rgb = []
    fps = 0.0
    suf = p.suffix.lower()
    if suf == ".gif":
        try:
            with Image.open(p) as im:
                n_f = getattr(im, "n_frames", 1)
                dur_ms = float(im.info.get("duration", 100) or 100)
                fps = round(1000.0 / max(1.0, dur_ms), 3)
                for i in range(n_f):
                    im.seek(i)
                    frames_rgb.append(np.asarray(im.convert("RGB")))
        except Exception as e:
            return False, {"error": repr(e)}, f"gif_read_failed:{e}"
    else:
        try:
            import cv2

            cap_v = cv2.VideoCapture(str(p))
            fps = float(cap_v.get(cv2.CAP_PROP_FPS) or 0.0)
            while True:
                ret, bgr = cap_v.read()
                if not ret:
                    break
                frames_rgb.append(bgr[:, :, ::-1].copy())
            cap_v.release()
        except Exception:
            frames_rgb = []
        if not frames_rgb:
            try:
                import imageio.v2 as imageio

                rdr = imageio.get_reader(str(p))
                meta = rdr.get_meta_data() or {}
                fps = float(meta.get("fps", 24.0) or 24.0)
                for fr in rdr:
                    frames_rgb.append(np.asarray(fr)[:, :, :3])
                rdr.close()
            except Exception as e:
                return False, {"error": repr(e)}, f"video_read_failed:{e}"

    n_total = len(frames_rgb)
    if n_total == 0:
        return False, {}, "zero_frames"
    h, w = frames_rgb[0].shape[:2]
    duration_s = round(n_total / fps, 3) if fps > 0 else 0.0

    # Sample evenly spaced keyframes
    k = max(2, min(int(num_frames), n_total))
    idxs = [int(round(i * (n_total - 1) / max(1, k - 1))) for i in range(k)]
    sampled = [frames_rgb[i] for i in idxs]
    diffs = [
        float(np.abs(sampled[i + 1].astype(np.float32) - sampled[i].astype(np.float32)).mean())
        for i in range(len(sampled) - 1)
    ]
    mean_motion = round(sum(diffs) / max(1, len(diffs)), 4) if diffs else 0.0
    stds = [float(fr.astype(np.float32).std()) for fr in sampled]
    nonblank_frames = sum(1 for s in stds if s > 2.5)

    if out_png:
        cols = 3 if k >= 3 else k
        rows = (k + cols - 1) // cols
        cell_w = 420
        cell_h = max(180, min(420, int(cell_w * (h / max(1, w)))))
        hdr = 26
        pad = 10
        sheet = Image.new(
            "RGB", (cols * (cell_w + pad) + pad, rows * (cell_h + hdr + pad) + pad), (20, 24, 38)
        )
        draw = ImageDraw.Draw(sheet)
        for pos, (f_idx, fr) in enumerate(zip(idxs, sampled)):
            r_i, c_i = divmod(pos, cols)
            x0 = pad + c_i * (cell_w + pad)
            y0 = pad + r_i * (cell_h + hdr + pad)
            t_s = (f_idx / fps) if fps > 0 else 0.0
            draw.rectangle([x0, y0, x0 + cell_w, y0 + hdr], fill=(38, 48, 82))
            draw.text(
                (x0 + 8, y0 + 6), f"Frame {f_idx + 1}/{n_total}  |  t = {t_s:.2f}s", fill=(235, 242, 255)
            )
            thumb = Image.fromarray(fr).resize((cell_w, cell_h), Image.Resampling.LANCZOS)
            sheet.paste(thumb, (x0, y0 + hdr))
        sheet.save(out_png, format="PNG")

    info = {
        "width": int(w),
        "height": int(h),
        "even_dimensions": (w % 2 == 0 and h % 2 == 0),
        "frame_count": int(n_total),
        "fps": round(fps, 3),
        "duration_s": duration_s,
        "mean_motion_diff": mean_motion,
        "nonblank_keyframes": int(nonblank_frames),
        "sampled_indices": idxs,
    }
    ok = n_total >= 2 and nonblank_frames == len(sampled) and w >= 64 and h >= 64
    return ok, info, ("ok" if ok else "invalid_or_blank_video")


def audit_audio_signal(path, out_png="_verify_view_1.png"):
    """Compute exact DSP metrics and render a 2-panel Waveform + STFT Spectrogram PNG for a WAV file."""
    from pathlib import Path

    import numpy as np
    from scipy import signal as sp_sig
    from scipy.io import wavfile

    p = Path(path)
    if not p.is_file() or p.stat().st_size < 44:
        return False, {}, f"missing_or_empty:{path}"
    try:
        sr, data = wavfile.read(str(p))
    except Exception as e:
        return False, {"error": repr(e)}, f"wav_read_failed:{e}"

    arr = np.asarray(data)
    if arr.ndim == 1:
        channels = 1
        mono = arr.astype(np.float64)
    else:
        channels = int(arr.shape[1])
        mono = arr.astype(np.float64).mean(axis=1)

    if np.issubdtype(arr.dtype, np.integer):
        scale = float(max(abs(np.iinfo(arr.dtype).min), np.iinfo(arr.dtype).max))
        mono = mono / scale

    n_samples = len(mono)
    if n_samples == 0 or sr <= 0:
        return False, {}, "empty_signal"
    duration_s = round(n_samples / float(sr), 4)
    peak_amp = float(np.max(np.abs(mono)))
    clipped_ratio = float(np.mean(np.abs(mono) >= 0.995))
    rms = float(np.sqrt(np.mean(mono**2)))
    rms_dbfs = round(20.0 * float(np.log10(max(rms, 1e-12))), 2)
    dc_offset = round(float(np.mean(mono)), 6)

    # Silent fraction across 50ms windows
    win = max(1, int(0.05 * sr))
    n_w = max(1, n_samples // win)
    w_rms = [float(np.sqrt(np.mean(mono[i * win : (i + 1) * win] ** 2))) for i in range(n_w)]
    silent_ratio = round(sum(1 for r in w_rms if r < 1e-4) / float(n_w), 4)

    # Top dominant FFT peaks
    n_fft = min(n_samples, 131072)
    spec = np.abs(np.fft.rfft(mono[:n_fft] * np.hanning(n_fft)))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    peaks, _ = sp_sig.find_peaks(
        spec,
        distance=max(1, int(15.0 * n_fft / sr)),
        height=float(spec.max()) * 0.08 if spec.max() > 0 else 1.0,
    )
    top_idx = sorted(peaks, key=lambda idx: -spec[idx])[:8]
    dom_freqs = [round(float(freqs[i]), 2) for i in top_idx if freqs[i] >= 20.0]

    if out_png:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        t_axis = np.linspace(0.0, duration_s, n_samples, endpoint=False)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 6.2), dpi=130)
        step = max(1, n_samples // 4000)
        ax1.plot(t_axis[::step], mono[::step], color="#2563eb", linewidth=0.8)
        ax1.axhline(0.95, color="#dc2626", linestyle="--", linewidth=0.7, alpha=0.6)
        ax1.axhline(-0.95, color="#dc2626", linestyle="--", linewidth=0.7, alpha=0.6)
        ax1.set_ylim(-1.08, 1.08)
        ax1.set_ylabel("Amplitude")
        ax1.set_title(
            f"Waveform — {sr} Hz | {channels}ch | {duration_s:.2f}s | peak={peak_amp:.3f} | RMS={rms_dbfs:.1f} dBFS | clip={clipped_ratio:.4f}"
        )
        ax1.grid(True, alpha=0.25)

        nperseg = min(1024, max(64, n_samples // 8))
        f_stft, t_stft, Sxx = sp_sig.spectrogram(mono, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
        S_db = 10.0 * np.log10(np.maximum(Sxx, 1e-12))
        max_f = min(float(sr) / 2.0, 5000.0)
        mask = f_stft <= max_f
        pcm = ax2.pcolormesh(t_stft, f_stft[mask], S_db[mask, :], shading="gouraud", cmap="magma")
        ax2.set_ylabel("Frequency (Hz)")
        ax2.set_xlabel("Time (s)")
        ax2.set_title(f"STFT Spectrogram (0–{int(max_f)} Hz) | Top FFT Peaks: {dom_freqs[:6]} Hz")
        fig.colorbar(pcm, ax=ax2, label="Power (dB)")
        fig.tight_layout()
        fig.savefig(out_png, dpi=130)
        plt.close(fig)

    info = {
        "sample_rate": int(sr),
        "channels": int(channels),
        "duration_s": duration_s,
        "peak_amp": round(peak_amp, 4),
        "clipped_ratio": round(clipped_ratio, 6),
        "rms_dbfs": rms_dbfs,
        "dc_offset": dc_offset,
        "silent_ratio": silent_ratio,
        "dominant_freqs_hz": dom_freqs,
    }
    ok = duration_s > 0.05 and rms_dbfs > -55.0 and clipped_ratio < 0.01
    return ok, info, ("ok" if ok else f"audio_issue:rms={rms_dbfs},clip={clipped_ratio}")


def audit_html_webpage(path, out_png="_verify_view_1.png", viewport_width=1280, viewport_height=900):
    """Render an HTML file via Playwright Chromium and extract DOM & visual metrics."""
    from pathlib import Path

    import numpy as np
    from bs4 import BeautifulSoup
    from PIL import Image

    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        return False, {}, f"missing_or_empty:{path}"

    raw_html = p.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(raw_html, "html.parser")
    for s in soup(["script", "style"]):
        s.decompose()
    visible_text = " ".join(soup.get_text(" ", strip=True).split())
    tag_counts = {}
    for el in BeautifulSoup(raw_html, "html.parser").find_all(True):
        t = el.name.lower()
        if t in (
            "header",
            "nav",
            "main",
            "section",
            "article",
            "footer",
            "div",
            "table",
            "img",
            "button",
            "a",
            "h1",
            "h2",
            "h3",
            "p",
            "ul",
            "li",
            "form",
            "input",
        ):
            tag_counts[t] = tag_counts.get(t, 0) + 1

    rendered_size = [0, 0]
    nonblank_ratio = 0.0
    broken_images = 0
    total_images = 0
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as pw:
            browser = pw.chromium.launch(args=["--no-sandbox", "--disable-dev-shm-usage"])
            page = browser.new_page(viewport={"width": int(viewport_width), "height": int(viewport_height)})
            page.route(
                "**/*",
                lambda route: (
                    route.continue_()
                    if route.request.url.startswith("file://") or route.request.url.startswith("data:")
                    else route.abort()
                ),
            )
            page.goto(p.resolve().as_uri(), wait_until="load", timeout=15000)
            page.wait_for_timeout(150)
            img_stats = page.evaluate("""() => {
                const imgs = Array.from(document.querySelectorAll('img'));
                const broken = imgs.filter(i => !i.complete || i.naturalWidth === 0).length;
                return {total: imgs.length, broken: broken};
            }""")
            total_images = int(img_stats.get("total", 0))
            broken_images = int(img_stats.get("broken", 0))
            shot_target = str(out_png) if out_png else str(p.parent / "_tmp_web_shot.png")
            page.screenshot(path=shot_target, full_page=True)
            browser.close()
        with Image.open(shot_target) as im:
            rgb = im.convert("RGB")
            rendered_size = list(rgb.size)
            arr = np.asarray(rgb, dtype=np.float32)
            bg = np.median(arr.reshape(-1, 3), axis=0)
            nonblank_ratio = float(((np.abs(arr - bg).max(axis=2)) > 14.0).mean())
        if not out_png:
            Path(shot_target).unlink(missing_ok=True)
    except Exception as e:
        return False, {"render_error": repr(e), "tag_counts": tag_counts}, f"chromium_failed:{e}"

    info = {
        "rendered_size_px": rendered_size,
        "nonblank_ratio": round(nonblank_ratio, 4),
        "total_images": total_images,
        "broken_images": broken_images,
        "tag_counts": tag_counts,
        "visible_text_len": len(visible_text),
        "visible_text": visible_text[:3000],
    }
    ok = rendered_size[0] >= 200 and rendered_size[1] >= 100 and nonblank_ratio >= 0.0005
    return ok, info, ("ok" if ok else "blank_or_invalid_webpage")
