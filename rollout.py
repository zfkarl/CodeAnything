"""Collect online RL groups from the currently served policy."""

import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

from codeanything.benchmarks import PYTHON, check_runtime, load_appworld
from codeanything.core.types import Task
from codeanything.record import TrajectoryRecorderClient, record_rollout
from codeanything.rewards import evaluate_training_task
from evaluate import engine


def load_tasks(path):
    root = path.resolve().parents[1]
    apps = {}
    for row in map(json.loads, path.open()):
        meta = row["meta"]
        if row["domain"] == "appworld":
            split = meta["split"]
            if split not in apps:
                apps[split] = {task.task_id: task for task in load_appworld(n=100000, split=split)}
            task = replace(
                apps[split][meta["orig_task_id"]], task_id=row["task_id"], meta=meta, exec_timeout_s=45
            )
        else:

            def resolve(name):
                p = (root / name).resolve()
                if not p.is_relative_to(root) or not p.is_file():
                    raise FileNotFoundError(name)
                return p

            meta = {
                k: str(resolve(v)) if isinstance(v, str) and v.startswith("inputs/") else v
                for k, v in meta.items()
            }
            task = Task(
                task_id=row["task_id"],
                instruction=row["instruction"],
                domain=row["domain"],
                input_files={k: resolve(v) for k, v in row["input_files"].items()},
                input_images=[resolve(n) for n in row["input_images"]],
                expected_artifact=row["expected_artifact"],
                meta=meta,
                python_bin=PYTHON,
            )
        yield task, row["adapter_family"], row["source"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--group-size", type=int, default=8)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    solver = engine("Qwen3.5-9B")
    with args.tasks.open() as stream:
        check_runtime(row["domain"] for row in map(json.loads, stream))
    client = TrajectoryRecorderClient(solver.llm, image_dir=args.out / "images")
    solver.llm = client
    records = args.out / "rollouts.jsonl"
    done = set()
    if records.exists():
        for row in map(json.loads, records.open()):
            if not row.get("error"):
                done.add(row["task_id"])

    def collect(item):
        task, family, source = item
        with tempfile.TemporaryDirectory() as tmp:
            with client.capture_task(task.task_id, family, source) as calls:
                result = solver.solve(task, export_dir=Path(tmp))
            if result.error:
                return dict(task_id=task.task_id, error="solver failure")
            ev = evaluate_training_task(task, result, Path(tmp))
            row = record_rollout(
                task_id=task.task_id,
                domain=family,
                source=source,
                calls=calls,
                solve_dict=asdict(result),
                eval_dict=ev,
                score=float(ev.get("primary_score") or 0),
            )
            row["benchmark_domain"] = task.domain
            return row

    jobs = []
    for task, family, source in load_tasks(args.tasks):
        for i in range(args.group_size):
            tid = f"{task.task_id}__rlg{i}"
            if tid not in done:
                env = dict(task.extra_env)
                if task.domain in {"appworld", "stateful_mini"}:
                    env["AW_EXP_BASE"] = tid
                jobs.append((replace(task, task_id=tid, extra_env=env), family, source))
    with records.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        for row in pool.map(collect, jobs):
            print(json.dumps(row, ensure_ascii=False), file=f, flush=True)


if __name__ == "__main__":
    main()
