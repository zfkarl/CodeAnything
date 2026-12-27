"""Evaluate Code Anything on the seven paper benchmarks."""

import argparse
import json
import os
import tempfile
from pathlib import Path
from statistics import fmean

from codeanything.benchmarks import EVALUATORS, LOADERS, check_runtime
from codeanything.core.engine import UniversalEngine
from codeanything.providers.client import OpenAICompatClient

# Candidate pools precede filtering by the published task IDs.
POOLS = {
    "treebench": ("zoom_tree", 200),
    "mamo": ("mamo", 211),
    "chartmimic": ("chartmimic", 300),
    "datikz-v3": ("datikz", 100),
    "cadtestbench": ("cadtestbench", 400),
    "appworld": ("appworld", 168),
    "scienceagentbench": ("scienceagentbench", 36),
}
MODELS = [
    "gpt-6.2-sol",
    "qwen4-max",
    "Qwen3.5-9B",
    "CodeAnything-Qwen3.5-9B-SFT",
    "CodeAnything-Qwen3.5-9B-RL",
]
IDS = json.loads((Path(__file__).parent / "codeanything/task_ids.json").read_text())


def load(name):
    domain, size = POOLS[name]
    kw = {"split": "test_normal"} if domain == "appworld" else {}
    allowed = set(IDS)
    return [t for t in LOADERS[domain](n=size, **kw) if t.task_id in allowed]


def engine(model):
    local = "qwen3.5" in model.lower()
    url = os.getenv("CA_BASE_URL") or ("http://127.0.0.1:8000/v1" if local else None)
    client = OpenAICompatClient(
        model, base_url=url, api_key="" if local else os.getenv("CA_API_KEY"), timeout_s=600
    )
    effort = "medium" if model == "gpt-6.2-sol" else "low"
    os.environ.pop("CA_API_KEY", None)
    os.environ.pop("CA_BASE_URL", None)
    return UniversalEngine(client, effort=effort, gate2_effort=effort, contract_effort=effort, t_max=6)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=MODELS, default=MODELS[0])
    ap.add_argument("--benchmarks", nargs="+", choices=POOLS, default=list(POOLS))
    ap.add_argument("--limit", type=int, help="First N selected tasks per benchmark")
    ap.add_argument(
        "--check-data", action="store_true", help="Check the runtime, task IDs and inputs without model calls"
    )
    ap.add_argument("--output", type=Path, default=Path("results"))
    args = ap.parse_args()
    solver = None if args.check_data else engine(args.model)
    check_runtime(POOLS[name][0] for name in args.benchmarks)
    file = args.output / (args.model + ".jsonl")
    saved = {}
    if file.exists() and solver:
        for line in file.read_text().splitlines():
            record = json.loads(line)
            saved[record["task_id"]] = record["score"]
    all_ids = set()
    macro = []
    pooled = []
    for name in args.benchmarks:
        tasks = load(name)
        print(name, len(tasks), flush=True)
        if not tasks:
            raise ValueError(f"No tasks matched for {name}")
        scores = []
        for task in tasks[: args.limit]:
            tid = task.task_id
            if tid in all_ids:
                raise ValueError(f"Duplicate task {tid}")
            all_ids.add(tid)
            if args.check_data:
                for path in [*task.input_files.values(), *task.input_images]:
                    if not Path(path).is_file():
                        raise FileNotFoundError(path)
                continue
            if tid not in saved:
                with tempfile.TemporaryDirectory() as tmp:
                    result = solver.solve(task, export_dir=Path(tmp))
                    if result.error:
                        raise RuntimeError(f"{tid} failed. Check the model endpoint and runtime.")
                    metric = EVALUATORS[task.domain](task, result, Path(tmp))
                score = float(metric["primary_score"])
                if not 0 <= score <= 1:
                    raise ValueError(f"Invalid score for {tid}")
                saved[tid] = score
                file.parent.mkdir(parents=True, exist_ok=True)
                with file.open("a") as f:
                    print(json.dumps(dict(benchmark=name, task_id=tid, score=score)), file=f)
            scores.append(saved[tid])
        if scores:
            macro.append(fmean(scores))
            pooled.extend(scores)
            print(f"{name}: {100 * macro[-1]:.2f}", flush=True)
    if set(args.benchmarks) == set(POOLS) and not args.limit and all_ids != set(IDS):
        raise ValueError(f"Missing {len(set(IDS) - all_ids)} tasks from the evaluation split")
    if pooled:
        print(f"Average {100 * fmean(macro):.2f}   Overall {100 * fmean(pooled):.2f}")
    else:
        print(f"Validated {len(all_ids)} tasks")


if __name__ == "__main__":
    main()
