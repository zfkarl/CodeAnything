from __future__ import annotations

import base64
import csv
import io
import json
import os
import re
import shutil
import signal as _ca_signal
import subprocess


def _run_pg(cmd, *, input=None, cwd=None, env=None, capture_output=True, text=True, timeout=None):
    allowed = {
        "PATH",
        "LD_LIBRARY_PATH",
        "LD_PRELOAD",
        "HOME",
        "LANG",
        "MPLBACKEND",
        "MPLCONFIGDIR",
        "APPWORLD_ROOT",
        "TMPDIR",
        "PYTHONPATH",
    }
    run_env = {k: v for k, v in (os.environ if env is None else env).items() if k in allowed}
    for k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "TBB_NUM_THREADS",
    ):
        run_env.setdefault(k, "1")
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=run_env,
        stdin=subprocess.PIPE if input is not None else None,
        stdout=subprocess.PIPE if capture_output else None,
        stderr=subprocess.PIPE if capture_output else None,
        text=text,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(input=input, timeout=timeout)
        return subprocess.CompletedProcess(cmd, proc.returncode, out, err)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, _ca_signal.SIGKILL)
        except ProcessLookupError:
            pass
        except Exception:
            proc.kill()
        try:
            out, err = proc.communicate(timeout=5)
        except Exception:
            out, err = "", ""
        raise subprocess.TimeoutExpired(cmd, timeout, output=out, stderr=err)
    finally:
        try:
            os.killpg(proc.pid, _ca_signal.SIGKILL)
        except ProcessLookupError:
            pass
        except Exception:
            pass
        try:
            proc.wait(timeout=3)
        except Exception:
            pass


import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from codeanything.core.types import SolveResult
from codeanything.core.types import Task as UnifiedTask

WORK_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("CA_DATA", WORK_ROOT / "data")).resolve()
REPOS_ROOT = DATA_ROOT / "repos"
CACHE = Path(os.environ.get("CA_CACHE", ".cache")).resolve()
PYTHON = sys.executable


def check_runtime(domains):
    """Check the selected evaluators before requesting any model output."""
    domains = set(domains)
    checks = {
        "chartmimic": (
            "import colormath.color_objects, dotenv, matplotlib_venn, networkx, squarify; "
            "import multiprocessing as mp; mp.Lock()",
            "Install ChartMimic dependencies and check writable shared memory (/dev/shm).",
        ),
        "cadtestbench": (
            "import OCP, cadquery as cq; v = cq.Workplane('XY').box(1,2,3).val().Volume(); "
            "raise SystemExit(not abs(v - 6) < 1e-6)",
            "Install compatible CadQuery and OCP wheels (see README).",
        ),
        "appworld": ("import appworld.apps.admin.models", "Run appworld install in the active environment."),
        "scienceagentbench": ("import rasterio, rdkit, Bio", "Install the ScienceAgentBench dependencies."),
    }
    if "chartmimic" in domains:
        repo = REPOS_ROOT / "ChartMimic"
        tools = repo / "chart2code/utils/evaluator"
        if not (repo / "eval_configs/global_config.py").is_file() or not all(
            (tools / f"{name}_evaluator.py").is_file() for name in ("text", "chart_type", "color", "layout")
        ):
            raise RuntimeError("Clone the official ChartMimic evaluator into repos/ChartMimic under CA_DATA.")
    if "datikz" in domains:
        for tool in ("pdflatex", "pdftoppm", "pdfinfo", "kpsewhich"):
            if not shutil.which(tool):
                raise RuntimeError(f"Missing {tool}. Install TeX Live and Poppler for DaTikZ-v3.")
        for package in ("standalone.cls", "tikz.sty"):
            if subprocess.run(["kpsewhich", package], capture_output=True).returncode:
                raise RuntimeError(f"Missing {package}. Install the corresponding TeX Live package.")
    for domain, (probe, hint) in checks.items():
        if domain not in domains:
            continue
        result = _run_pg([PYTHON, "-c", probe], timeout=90)
        if result.returncode:
            raise RuntimeError(f"{domain} runtime check failed. {hint}")


def _pick_even(seq: List[Any], k: int) -> List[Any]:
    """Deterministic evenly-spaced selection without modulo wraparound duplicates."""
    if k <= 0 or not seq:
        return []
    if k >= len(seq):
        return list(seq)
    return [seq[int(i * len(seq) / k)] for i in range(k)]


def load_zoom_tree(n: int = 20, seed: int = 42) -> List[UnifiedTask]:
    cache_dir = CACHE / "cache_zoom_tree_imgs"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tasks: List[UnifiedTask] = []

    n_tree = n
    csv.field_size_limit(min(sys.maxsize, 100_000_000))
    tb_rows = []
    with open(DATA_ROOT / "treebench/TreeBench.tsv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            tb_rows.append(row)
    for idx in _pick_even(list(range(len(tb_rows))), n_tree):
        row = tb_rows[idx]
        tid = str(row["index"])
        img_path = cache_dir / f"tb_{tid}.png"
        if not img_path.exists():
            raw = base64.b64decode(row["image"])
            with Image.open(io.BytesIO(raw)) as im:
                im.convert("RGB").save(img_path, format="PNG")
        opts = []
        for k in "ABCDEFGHIJK":
            val = (row.get(k) or "").strip()
            if val and val.lower() != "nan":
                opts.append(f"{k}. {val}")
        q = row["question"].strip() + ("\n" + "\n".join(opts) if opts else "")
        instr = (
            f"Analyze the full-resolution image `../input/image.png` to answer the spatial/visual question accurately.\n"
            f"Question:\n{q}\n\n"
            f"Output requirement: Respond with ONLY the single option letter (e.g., A, B, C, or D).\n"
            f'If writing Python code, save your final answer to `answer.json` as `{{"answer": "..."}}` '
            f"and save an annotated crop/diagnostic view to `diagnostic.png`."
        )
        tasks.append(
            UnifiedTask(
                task_id=f"tree_{tid}",
                domain="zoom_tree",
                instruction=instr,
                input_files={"image.png": img_path},
                input_images=[img_path],
                expected_artifact=None,
                python_bin=PYTHON,
                meta={
                    "subset": "treebench",
                    "qtype": "mcq",
                    "category": row.get("category", ""),
                    "gold": str(row["answer"]).strip(),
                },
            )
        )

    return tasks


def eval_zoom_tree(task: UnifiedTask, res: SolveResult, work_dir: Path) -> Dict[str, Any]:
    pred_raw = (res.answer_text or "").strip()
    gold = str(task.meta["gold"]).strip()
    qtype = task.meta.get("qtype", "mcq")
    if qtype == "mcq":
        m = re.search(r"\b([A-K])\b", pred_raw.upper())
        pred = m.group(1) if m else pred_raw.upper()[:1]
        ok = pred == gold.upper()
    else:
        p_norm = re.sub(r"[\s,]+", "", pred_raw.lower()).strip(".")
        g_norm = re.sub(r"[\s,]+", "", gold.lower()).strip(".")
        ok = p_norm == g_norm
        if not ok:
            try:
                ok = abs(float(p_norm) - float(g_norm)) <= 1e-4
            except Exception:
                ok = g_norm in p_norm and len(p_norm) <= len(g_norm) + 8
        pred = pred_raw
    return {"primary_score": 1.0 if ok else 0.0, "exact_match": ok, "pred": pred, "gold": gold}


def load_mamo(n: int = 20) -> List[UnifiedTask]:
    raw = (DATA_ROOT / "mamo/MAMO_ComplexLP.json").read_text(encoding="utf-8").strip()
    items = (
        [json.loads(l) for l in raw.splitlines() if l.strip()] if raw.startswith("{") else json.loads(raw)
    )
    chosen = _pick_even(items, min(n, len(items)))
    tasks: List[UnifiedTask] = []
    for idx, item in enumerate(chosen):
        q = str(item["en_question"]).strip()
        ans = str(item["en_answer"]).strip()
        instr = (
            f"Formulate and solve the following mathematical optimization / operations research problem.\n\n"
            f"Problem:\n{q}\n\n"
            f"Note: Python packages `scipy.optimize` (`linprog`, `milp`) and `pulp` are available in the sandbox.\n"
            f"Output requirement: Provide ONLY the optimal numerical objective value (e.g., `57.0` or `1234.56`).\n"
            f"If writing Python code, verify every constraint explicitly on the solver's solution and save the "
            f'final numerical answer to `answer.json` as `{{"answer": "<number>"}}`.'
        )
        tasks.append(
            UnifiedTask(
                task_id=f"mamo_clp_{idx:03d}",
                domain="mamo",
                instruction=instr,
                input_files={},
                input_images=[],
                expected_artifact=None,
                python_bin=PYTHON,
                meta={"gold": ans},
            )
        )
    return tasks


def eval_mamo(task: UnifiedTask, res: SolveResult, work_dir: Path) -> Dict[str, Any]:
    pred_raw = (res.answer_text or "").strip().replace(",", "")
    gold_val = float(str(task.meta["gold"]).replace(",", "").strip())
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", pred_raw)
    pred_val = float(nums[-1]) if nums else None
    if pred_val is None:
        return {
            "primary_score": 0.0,
            "exact_match": False,
            "pred": pred_raw,
            "gold": gold_val,
            "rel_err": None,
        }
    rel_err = abs(pred_val - gold_val) / max(1.0, abs(gold_val))
    ok = rel_err <= 0.01  # Standard MAMO 1% relative tolerance
    return {
        "primary_score": 1.0 if ok else 0.0,
        "exact_match": ok,
        "strict_1e3": rel_err <= 1e-3,
        "pred": pred_val,
        "gold": gold_val,
        "rel_err": round(rel_err, 6),
    }


def load_chartmimic(n: int = 20) -> List[UnifiedTask]:
    cm_dir = DATA_ROOT / "chartmimic_iclr/direct_600"
    py_files = sorted(cm_dir.glob("*.py"))
    # Stratify across chart type prefixes (3d, area, bar, box, heatmap, line, pie, radar, scatter, violin, etc.)
    by_type: Dict[str, List[Path]] = {}
    for p in py_files:
        if (cm_dir / f"{p.stem}.png").is_file():
            ctype = re.sub(r"_\d+$", "", p.stem)
            by_type.setdefault(ctype, []).append(p)
    ctypes = sorted(by_type.keys())
    chosen: List[Path] = []
    ci = 0
    while len(chosen) < n and ctypes:
        ct = ctypes[ci % len(ctypes)]
        if by_type[ct]:
            chosen.append(by_type[ct].pop(0))
        else:
            ctypes.remove(ct)
            continue
        ci += 1

    tasks: List[UnifiedTask] = []
    for py_path in chosen[:n]:
        png_path = cm_dir / f"{py_path.stem}.png"
        instr = (
            "Reconstruct the scientific chart shown in the provided reference image by writing self-contained Python "
            "(Matplotlib / Seaborn / NumPy) code that faithfully reproduces the chart type, subplot layout, data values, "
            "axis labels, ticks, titles, legends, gridlines, annotations, and colors.\n\n"
            "Output requirements:\n"
            "1. Use standard Matplotlib subplot APIs (`plt.subplots(...)` / `plt.subplot(...)`) rather than raw `fig.add_axes(...)` "
            "so the subplot layout is cleanly structured.\n"
            "2. Save your rendered chart image to `./output.png` (high resolution, clean layout).\n"
            "3. Your executable script must be 100% self-contained (do NOT read any external image files) and cleanly render `./output.png`."
        )
        tasks.append(
            UnifiedTask(
                task_id=f"chart_{py_path.stem}",
                domain="chartmimic",
                instruction=instr,
                input_files={},
                input_images=[png_path],
                expected_artifact="output.png",
                python_bin=PYTHON,
                meta={"golden_py": str(py_path), "reference_png": str(png_path)},
            )
        )
    return tasks


def eval_chartmimic(task: UnifiedTask, res: SolveResult, work_dir: Path) -> Dict[str, Any]:
    out_png = work_dir / "output.png"
    ref_png = Path(task.meta["reference_png"])
    exec_ok = out_png.is_file() and out_png.stat().st_size > 1000
    ssim_score = 0.0
    if exec_ok:
        try:
            from skimage.metrics import structural_similarity as ssim

            im_ref = np.array(Image.open(ref_png).convert("RGB").resize((512, 512)))
            im_out = np.array(Image.open(out_png).convert("RGB").resize((512, 512)))
            ssim_score = float(ssim(im_ref, im_out, channel_axis=2))
        except Exception:
            ssim_score = 0.0

    # Official ChartMimic Low-Level Code-Tracer Evaluation (separate subprocess)
    low_scores: Dict[str, float] = {}
    eval_errors: Dict[str, str] = {}
    gen_src = res.final_code or (
        (work_dir / "_action.py").read_text(encoding="utf-8") if (work_dir / "_action.py").is_file() else ""
    )
    if exec_ok and gen_src:
        cm_repo = REPOS_ROOT / "ChartMimic"
        gold_src = Path(task.meta["golden_py"])
        tmp_eval = Path(tempfile.mkdtemp(prefix="ca_cm_eval_"))
        try:
            (tmp_eval / "chart2code").symlink_to(cm_repo / "chart2code")
            (tmp_eval / "eval_configs").symlink_to(cm_repo / "eval_configs")
            (tmp_eval / "gen").mkdir()
            (tmp_eval / "gold").mkdir()

            gen_code = gen_src
            # Prevent plt.close(...) from wiping plt.gcf() before ChartMimic EOF suffixes inspect axes/texts
            gen_code = (
                "import matplotlib.pyplot as _ca_plt\n_ca_plt.close = lambda *a, **k: None\n" + gen_code
            )
            gen_code = re.sub(r"\bplt\.close\s*\([^)]*\)", "pass", gen_code)
            # ChartMimic's official TextEvaluator hooks RendererPdf.draw_text (triggers ONLY on .pdf savefig!)
            gen_code = re.sub(
                r"(['\"])(?:\./)?output\.png\1",
                lambda m: f"{m.group(1)}{gold_src.stem}.pdf{m.group(1)}",
                gen_code,
            )
            # Guard TextEvaluator(use_axs=False) when generated code uses fig.savefig instead of plt.savefig
            if "plt.savefig" not in gen_code and re.search(r"\b\w+\.savefig\s*\(", gen_code):
                gen_code = re.sub(r"\b(\w+)\.savefig\s*\(", "plt.savefig(", gen_code)

            gen_py = tmp_eval / "gen" / gold_src.name
            gold_py = tmp_eval / "gold" / gold_src.name
            gen_py.write_text(gen_code, encoding="utf-8")
            shutil.copy2(gold_src, gold_py)

            eval_script = r"""
import json, os, sys
import numpy as np
if not hasattr(np, "asscalar"):
    np.asscalar = lambda a: a.item()

project_path = sys.argv[1]
gen_py = sys.argv[2]
gold_py = sys.argv[3]
os.environ["PROJECT_PATH"] = project_path
sys.path.insert(0, os.path.join(project_path, "chart2code"))
sys.path.insert(0, project_path)

from utils.evaluator.text_evaluator import TextEvaluator
from utils.evaluator.chart_type_evaluator import ChartTypeEvaluator
from utils.evaluator.color_evaluator import ColorEvaluator
from utils.evaluator.layout_evaluator import LayoutEvaluator

scores = {}
errors = {}
for name, ev in [
    ("text", TextEvaluator(use_position=False, use_axs=False)),
    ("chart_type", ChartTypeEvaluator()),
    ("color", ColorEvaluator()),
    ("layout", LayoutEvaluator()),
]:
    try:
        ev(gen_py, gold_py)
    except FileNotFoundError as exc:
        # ChartMimic can remove a missing PDF after computing the metric.
        if not str(exc.filename).endswith(".pdf") or not getattr(ev, "metrics", None):
            raise
    except Exception as exc:
        errors[name] = repr(exc)[:200]
    metrics = getattr(ev, "metrics", {}) or {}
    f1 = metrics.get("f1", None)
    if f1 is None and isinstance(metrics, dict):
        vals = [v for v in metrics.values() if isinstance(v, (int, float))]
        f1 = float(vals[-1]) if vals else 0.0
    scores[name] = round(float(f1 or 0.0), 4)

print("CM_EVAL_JSON:" + json.dumps({"scores": scores, "errors": errors}))
"""
            env = os.environ.copy()
            env["PROJECT_PATH"] = str(tmp_eval)
            env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
            env["LD_LIBRARY_PATH"] = (
                str(Path(sys.prefix) / "lib") + os.pathsep + env.get("LD_LIBRARY_PATH", "")
            )
            env["MPLBACKEND"] = "Agg"
            proc = _run_pg(
                [PYTHON, "-c", eval_script, str(tmp_eval), str(gen_py), str(gold_py)],
                cwd=str(tmp_eval),
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
            )
            for ln in reversed((proc.stdout or "").splitlines()):
                if ln.startswith("CM_EVAL_JSON:"):
                    payload = json.loads(ln[len("CM_EVAL_JSON:") :])
                    low_scores = payload.get("scores", {})
                    eval_errors = payload.get("errors", {})
                    break
            if not low_scores:
                raise RuntimeError("ChartMimic evaluator returned no metrics. Check the evaluator and runtime.")
        finally:
            shutil.rmtree(tmp_eval, ignore_errors=True)

    avg_low = round(sum(low_scores.values()) / max(1, len(low_scores)), 4) if low_scores else 0.0
    out = {
        "primary_score": avg_low,
        "exec_ok": exec_ok,
        "low_level_avg": avg_low,
        "low_level_breakdown": low_scores,
        "ssim": round(ssim_score, 4),
    }
    if eval_errors:
        out["eval_errors"] = eval_errors
    return out


def load_cadtestbench(n: int = 20, partition: str = "mixed") -> List[UnifiedTask]:
    """Load CADTestBench parts stratified across complexity (test count) & partition (`detailed` + `abstract`)."""

    def _load_part(part: str, k: int) -> List[UnifiedTask]:
        if k <= 0:
            return []
        samples_t = pq.read_table(DATA_ROOT / f"cadtestbench/samples/{part}.parquet")
        tests_t = pq.read_table(DATA_ROOT / f"cadtestbench/cadtests/{part}.parquet")

        tests_by_sid: Dict[str, List[Dict[str, Any]]] = {}
        for i in range(tests_t.num_rows):
            sid = str(tests_t["sample_id"][i].as_py())
            tests_by_sid.setdefault(sid, []).append(
                {
                    "cadtest_id": str(tests_t["cadtest_id"][i].as_py()),
                    "cadtest_code": str(tests_t["cadtest_code"][i].as_py()),
                    "cadtest_type": str(tests_t["cadtest_type"][i].as_py()),
                    "cadtest_description": str(tests_t["cadtest_description"][i].as_py()),
                }
            )

        min_tests = 1 if k >= 100 else 6
        rows = []
        for i in range(samples_t.num_rows):
            sid = str(samples_t["sample_id"][i].as_py())
            if sid in tests_by_sid and len(tests_by_sid[sid]) >= min_tests:
                rows.append((len(tests_by_sid[sid]), sid, str(samples_t["prompt"][i].as_py()).strip()))

        # Sort by descending geometric complexity (test count), then stratify across quantiles
        rows.sort(key=lambda x: (-x[0], x[1]))
        if k == 1:
            # Pick a representative medium-high complexity part rather than trivial cylinder
            chosen = [rows[len(rows) // 4]]
        else:
            chosen = _pick_even(rows, min(k, len(rows)))

        out: List[UnifiedTask] = []
        for _, sid, prompt in chosen:
            instr = (
                f"{prompt}\n\n"
                f"STRICT OUTPUT REQUIREMENTS:\n"
                f"1. Write clean Python using `import cadquery as cq`.\n"
                f"2. Assign your final 3D CadQuery Workplane/Shape object to a top-level variable named `final_result`.\n"
                f"3. Export `final_result` to `./output.stl` via `cq.exporters.export(final_result, 'output.stl')`.\n"
                f"4. Optionally render orthogonal preview views of `./output.stl` using `trimesh` + `matplotlib` to `./preview.png` for visual verification."
            )
            out.append(
                UnifiedTask(
                    task_id=f"cad_{part}_{sid}",
                    domain="cadtestbench",
                    instruction=instr,
                    input_files={},
                    input_images=[],
                    expected_artifact="output.stl",
                    python_bin=PYTHON,
                    meta={"sample_id": sid, "partition": part, "cadtests": tests_by_sid[sid]},
                )
            )
        return out

    if partition == "mixed" and n >= 2:
        n_det = n // 2
        n_abs = n - n_det
        return _load_part("detailed", n_det) + _load_part("abstract", n_abs)
    part = "detailed" if partition == "mixed" else partition
    return _load_part(part, n)


def eval_cadtestbench(task: UnifiedTask, res: SolveResult, work_dir: Path) -> Dict[str, Any]:
    """Execute official CADTestBench B-Rep assertions in a separate subprocess."""
    code = res.final_code or ""
    if not code.strip():
        return {
            "primary_score": 0.0,
            "all_passed": False,
            "passed": 0,
            "total": len(task.meta["cadtests"]),
            "valid_brep": False,
        }

    eval_script = r"""
import json, math, sys, traceback
import cadquery as cq

payload = json.loads(sys.stdin.read())
user_code = payload["code"]
cadtests = payload["cadtests"]

ns = {"__name__": "__main__", "__file__": "solution.py"}
try:
    exec(compile(user_code, "solution.py", "exec"), ns)
except Exception as e:
    print(json.dumps({"valid_brep": False, "error": repr(e), "passed": 0, "total": len(cadtests)}))
    sys.exit(0)

model = ns.get("final_result")
if model is None:
    # Fallback: find last cq.Workplane or cq.Shape
    for v in reversed(list(ns.values())):
        if isinstance(v, (cq.Workplane, cq.Shape)):
            model = v
            break
if model is None:
    print(json.dumps({"valid_brep": False, "error": "final_result not defined", "passed": 0, "total": len(cadtests)}))
    sys.exit(0)

# Normalize to Workplane if Shape
if isinstance(model, cq.Shape) and not isinstance(model, cq.Workplane):
    model = cq.Workplane("XY").add(model)

passed = 0
details = []
for ct in cadtests:
    test_ns = {"math": math, "cq": cq, "final_result": model}
    def check(cond, pass_msg="", fail_msg=""):
        if not cond:
            raise AssertionError(fail_msg or "check failed")
    test_ns["check"] = check
    try:
        exec(compile(ct["cadtest_code"], f"test_{ct['cadtest_id']}.py", "exec"), test_ns)
        passed += 1
        details.append({"id": ct["cadtest_id"], "passed": True})
    except Exception as e:
        details.append({"id": ct["cadtest_id"], "passed": False, "err": str(e)[:160]})

print(json.dumps({"valid_brep": True, "passed": passed, "total": len(cadtests), "details": details}))
"""
    tmp_dir = Path(tempfile.mkdtemp(prefix="ca_cad_eval_"))
    try:
        ev_env = os.environ.copy()
        libexpat = str(Path(sys.prefix) / "lib/libexpat.so.1")
        if Path(libexpat).is_file():
            ev_env["LD_PRELOAD"] = libexpat
        ev_env["MPLBACKEND"] = "Agg"
        proc = _run_pg(
            [PYTHON, "-c", eval_script],
            input=json.dumps({"code": code, "cadtests": task.meta["cadtests"]}),
            cwd=str(tmp_dir),
            env=ev_env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        lines = [l for l in (proc.stdout or "").splitlines() if l.strip().startswith("{")]
        if not lines:
            return {
                "primary_score": 0.0,
                "all_passed": False,
                "passed": 0,
                "total": len(task.meta["cadtests"]),
                "valid_brep": False,
                "err": (proc.stderr or "")[:200],
            }
        out = json.loads(lines[-1])
        total = max(1, int(out.get("total", 1)))
        passed = int(out.get("passed", 0))
        all_ok = bool(out.get("valid_brep")) and passed == total
        res_dict = {
            "primary_score": round(passed / total, 4),
            "all_passed": all_ok,
            "pass_rate": round(passed / total, 4),
            "passed": passed,
            "total": total,
            "valid_brep": bool(out.get("valid_brep")),
        }
        if out.get("error"):
            res_dict["err"] = str(out["error"])[:200]
        return res_dict
    except Exception as exc:
        return {
            "primary_score": 0.0,
            "all_passed": False,
            "passed": 0,
            "total": len(task.meta["cadtests"]),
            "valid_brep": False,
            "err": repr(exc)[:200],
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


APPWORLD_ROOT = DATA_ROOT / "appworld"

APPWORLD_HELPER_SRC = '''"""Neutral sandbox helper for interacting with the local AppWorld runtime."""
import os
import shutil
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def open_world(fresh_id: str | None = None):
    from appworld import AppWorld
    task_id = os.environ["AW_TASK_ID"]
    base_exp = os.environ.get("AW_EXP_BASE", "ca_run")
    exp_name = f"{base_exp}_{fresh_id or uuid.uuid4().hex[:8]}"
    try:
        with AppWorld(task_id=task_id, experiment_name=exp_name, load_ground_truth=False) as world:
            yield world
    finally:
        aw_root = os.environ.get("APPWORLD_ROOT")
        if aw_root:
            shutil.rmtree(Path(aw_root) / "experiments/outputs" / exp_name, ignore_errors=True)
'''


def load_appworld(n: int = 20, split: str = "dev") -> List[UnifiedTask]:
    """Read the selected AppWorld split from its local task specifications."""
    os.environ["APPWORLD_ROOT"] = str(APPWORLD_ROOT)
    # Prepare neutral helper file in data cache
    CACHE.mkdir(parents=True, exist_ok=True)
    helper_path = CACHE / "cache_appworld_helper.py"
    helper_path.write_text(APPWORLD_HELPER_SRC, encoding="utf-8")

    # Read official split task IDs directly from data/datasets/{split}.txt (or via appworld if needed)
    split_file = APPWORLD_ROOT / "data/datasets" / f"{split}.txt"
    if split_file.is_file():
        ids = [ln.strip() for ln in split_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        proc = _run_pg(
            [
                PYTHON,
                "-c",
                f"import json, os; os.environ['APPWORLD_ROOT']={str(APPWORLD_ROOT)!r}; from appworld import load_task_ids; print(json.dumps(load_task_ids({split!r})))",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Failed loading AppWorld split={split}: {proc.stderr[:500]}")
        ids = json.loads([l for l in proc.stdout.splitlines() if l.strip().startswith("[")][-1])

    chosen = list(ids)[:n]
    items = []
    for tid in chosen:
        sp_path = APPWORLD_ROOT / "data/tasks" / tid / "specs.json"
        spec = json.loads(sp_path.read_text(encoding="utf-8"))
        sup = spec["supervisor"]
        items.append(
            {
                "task_id": tid,
                "instruction": spec["instruction"],
                "supervisor": {
                    "first_name": sup["first_name"],
                    "last_name": sup["last_name"],
                    "email": sup["email"],
                    "phone_number": sup["phone_number"],
                },
                "datetime": str(spec["datetime"]),
            }
        )

    tasks: List[UnifiedTask] = []
    for it in items:
        tid = it["task_id"]
        sup = it["supervisor"]
        instr = (
            f"Complete the following multi-app interactive task using the local AppWorld API environment.\n\n"
            f"Supervisor Profile: {sup['first_name']} {sup['last_name']} | "
            f"email: {sup['email']} | phone: {sup['phone_number']}\n"
            f"Current Date/Time: {it['datetime']}\n\n"
            f"Task Instruction:\n{it['instruction']}\n\n"
            f"HOW TO USE APPWORLD IN PYTHON:\n"
            f"```python\n"
            f"import sys; sys.path.insert(0, '../input')\n"
            f"from appworld_helper import open_world\n"
            f"with open_world() as world:\n"
            f"    # world.apis exposes: api_docs, supervisor, phone, gmail, venmo, spotify, amazon, splitwise, simple_note, file_system\n"
            f"    # Inspect docs first via world.apis.api_docs.show_app_descriptions(),\n"
            f"    # world.apis.api_docs.show_api_descriptions(app_name='...'),\n"
            f"    # world.apis.api_docs.show_api_doc(app_name='...', api_name='...').\n"
            f"    # IMPORTANT: Remember to log in to apps using supervisor credentials from world.apis.supervisor.show_account_passwords()!\n"
            f"    # Finish by calling world.apis.supervisor.complete_task(answer=...) (or complete_task() if no answer needed).\n"
            f"```\n\n"
            f"DELIVERABLE REQUIREMENT:\n"
            f"Save your complete, self-contained, replayable solution script as `./solution.py` (which imports `open_world` from `../input/appworld_helper.py` "
            f"and performs ALL required steps cleanly from a fresh world state, ending with `complete_task`).\n"
            f"Also execute it to verify it runs cleanly without errors and preserves all unrelated records!"
        )
        tasks.append(
            UnifiedTask(
                task_id=f"appworld_{tid}",
                domain="appworld",
                instruction=instr,
                input_files={"appworld_helper.py": helper_path},
                input_images=[],
                expected_artifact="solution.py",
                python_bin=PYTHON,
                exec_timeout_s=60,
                extra_env={
                    "APPWORLD_ROOT": str(APPWORLD_ROOT),
                    "AW_TASK_ID": tid,
                    "AW_EXP_BASE": f"ca_sbx_{tid}",
                },
                meta={"aw_task_id": tid, "split": split},
            )
        )
    return tasks


def eval_appworld(task: UnifiedTask, res: SolveResult, work_dir: Path) -> Dict[str, Any]:
    """Replay solution.py in a brand-new official AppWorld instance and run official world.evaluate()."""
    sol_path = work_dir / "solution.py"
    code = sol_path.read_text(encoding="utf-8") if sol_path.is_file() else (res.final_code or "")
    if not code.strip():
        return {"primary_score": 0.0, "success": False, "m_keep": 0.0, "err": "solution.py missing"}

    aw_tid = task.meta["aw_task_id"]
    eval_code = f"""
import json, os, shutil, sys, tempfile, traceback, uuid
from pathlib import Path
os.environ["APPWORLD_ROOT"] = {str(APPWORLD_ROOT)!r}
os.environ["AW_TASK_ID"] = {aw_tid!r}
from appworld import AppWorld

exp_name = "ca_official_eval_" + uuid.uuid4().hex[:10]
user_code = sys.stdin.read()
tmp_run = Path(tempfile.mkdtemp(prefix="ca_aw_eval_"))
sol_file = tmp_run / "solution.py"
sol_file.write_text(user_code, encoding="utf-8")

# Intercept open_world so user script executes directly inside our graded world instance!
class _GradedWorldProxy:
    def __init__(self, w):
        self._w = w
    def __enter__(self):
        return self._w
    def __exit__(self, *args):
        return False

old_cwd = os.getcwd()
try:
    os.chdir(tmp_run)
    with AppWorld(task_id={aw_tid!r}, experiment_name=exp_name, load_ground_truth=True) as world:
        import types
        mod = types.ModuleType("appworld_helper")
        mod.open_world = lambda fresh_id=None: _GradedWorldProxy(world)
        sys.modules["appworld_helper"] = mod
        exec_err = None
        try:
            ns = {{"__name__": "__main__", "__file__": str(sol_file), "world": world, "apis": world.apis}}
            exec(compile(user_code, str(sol_file), "exec"), ns)
        except Exception as e:
            exec_err = repr(e)
        # Flush in-memory changes before grading the database state.
        world._save_state(world.output_db_home_path_on_disk)
        world.save_logs()
        ev = world.evaluate(suppress_errors=True).to_dict()
        passes = ev.get("passes", []) or []
        fails = ev.get("failures", []) or []
        keep_pass = sum(1 for x in passes if "no_op" in str(x.get("label", "")) or "no model changes" in str(x.get("requirement", "")).lower())
        keep_fail = sum(1 for x in fails if "no_op" in str(x.get("label", "")) or "no model changes" in str(x.get("requirement", "")).lower())
        m_keep = (keep_pass / (keep_pass + keep_fail)) if (keep_pass + keep_fail) > 0 else (1.0 if ev.get("success") else 0.0)
        print("AW_EVAL_JSON:" + json.dumps({{
            "success": bool(ev.get("success", False)),
            "num_tests": int(ev.get("num_tests", 0)),
            "passed": len(passes),
            "failed": len(fails),
            "m_keep": round(m_keep, 4),
            "difficulty": ev.get("difficulty"),
            "exec_err": exec_err,
        }}))
finally:
    os.chdir(old_cwd)
    shutil.rmtree(tmp_run, ignore_errors=True)
    shutil.rmtree(Path({str(APPWORLD_ROOT)!r}) / "experiments/outputs" / exp_name, ignore_errors=True)
"""
    try:
        proc = _run_pg(
            [PYTHON, "-c", eval_code],
            input=code,
            capture_output=True,
            text=True,
            timeout=75,
        )
        for ln in reversed((proc.stdout or "").splitlines()):
            if ln.startswith("AW_EVAL_JSON:"):
                out = json.loads(ln[len("AW_EVAL_JSON:") :])
                return {
                    "primary_score": 1.0 if out["success"] else 0.0,
                    "success": out["success"],
                    "test_pass_rate": round(out["passed"] / max(1, out["num_tests"]), 4),
                    "passed": out["passed"],
                    "num_tests": out["num_tests"],
                    "m_keep": out["m_keep"],
                    "difficulty": out.get("difficulty"),
                    "exec_err": out.get("exec_err"),
                }
    except Exception as exc:
        raise RuntimeError(f"AppWorld evaluation failed ({type(exc).__name__}).") from None
    raise RuntimeError("AppWorld returned no test results. Check appworld install and the data directory.")


# Unified Registry


from codeanything.benchmarks_datikz import eval_datikz, load_datikz
from codeanything.benchmarks_sab import eval_scienceagentbench, load_scienceagentbench

LOADERS = dict(
    zoom_tree=load_zoom_tree,
    mamo=load_mamo,
    chartmimic=load_chartmimic,
    datikz=load_datikz,
    cadtestbench=load_cadtestbench,
    appworld=load_appworld,
    scienceagentbench=load_scienceagentbench,
)
EVALUATORS = dict(
    zoom_tree=eval_zoom_tree,
    mamo=eval_mamo,
    chartmimic=eval_chartmimic,
    datikz=eval_datikz,
    cadtestbench=eval_cadtestbench,
    appworld=eval_appworld,
    scienceagentbench=eval_scienceagentbench,
)
