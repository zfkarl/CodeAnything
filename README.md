# Code Anything: Turning Frontier Coding LLMs into Universal Solvers

<p align="center">
  <a href="https://huggingface.co/spaces/Karl28/CodeAnything"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Space-Code%20Anything-ffd24d.svg" alt="Hugging Face Space"></a>
  <a href="#-checkpoints"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Models-Qwen3.5--9B-yellow.svg" alt="Model checkpoints"></a>
  <a href="#-data"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Data-SFT%20%26%20RL-yellow.svg" alt="Training data"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="Apache 2.0"></a>
  <img src="https://img.shields.io/badge/Python-3.11-green.svg" alt="Python 3.11">
  <img src="https://img.shields.io/badge/Framework-PyTorch%20FSDP-orange.svg" alt="PyTorch FSDP">
</p>

**Code Anything** uses *code as universal representations* for multimodal tasks. The same solver can answer a visual question, reconstruct a figure or automate a sequence of application calls. In each case, the solver writes a program and checks its output against a task-specific contract.

## 📰 News

- **[2026.12]** We release the seven-benchmark evaluation suite, training code, two Qwen3.5-9B checkpoints and the [SFT and online RL datasets](https://huggingface.co/spaces/Karl28/CodeAnything).

## 🏗️ Overview

<p align="center">
  <img src="figs/code_anything.png" width="100%" alt="Code Anything checks a slide edit for numerical accuracy and image visibility, then uses execution traces for SFT and online RL.">
</p>

- **Agent harness.** Executable checks catch errors in the output. A second audit can inspect its visual or semantic properties. The solver keeps the best workspace and uses feedback from each attempt to revise the program.
- **Data flywheel.** The same harness collects verified trajectories for supervised fine-tuning (SFT) and runs groups of attempts for online reinforcement learning (RL). With the harness fixed, these two training runs improve Qwen3.5-9B by **8.66** and **3.84** points on average.

## 📊 Main Results

All rows use Code Anything. **Average** weights the seven benchmarks equally. **Overall** weights individual tasks equally. Scores are on a 0 to 100 scale.

| Model | TreeBench | MAMO | ChartMimic | DaTikZ-v3 | CADTestBench | AppWorld | ScienceAgentBench | Average | Overall |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| GPT-6.2-Sol | 80.00 | 70.62 | 82.24 | 79.82 | 95.06 | 89.88 | 36.11 | **76.25** | 83.38 |
| Qwen4-Max | 74.00 | 73.46 | 81.72 | 74.19 | 94.53 | 87.50 | 33.33 | **74.10** | 81.94 |
| Qwen3.5-9B | 51.50 | 29.38 | 73.94 | 56.32 | 24.15 | 0.60 | 2.78 | **34.10** | 38.29 |
| Qwen3.5-9B + SFT | 52.00 | 31.28 | 74.81 | 62.44 | 45.05 | 30.95 | 2.78 | **42.76** | 48.77 |
| Qwen3.5-9B + Online RL | 53.00 | 39.34 | 74.52 | 57.03 | 36.15 | 0.00 | 5.56 | **37.94** | 43.55 |

## 📦 Checkpoints

Both runs start from [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B). Each model repository contains a standalone full-parameter checkpoint in SafeTensors format.

| Run | Checkpoint | Training data |
|:--|:--|:--|
| SFT | [CodeAnything-Qwen3.5-9B-SFT](https://huggingface.co/Karl28/CodeAnything-Qwen3.5-9B-SFT) | [2,898 target turns](https://huggingface.co/datasets/Karl28/CodeAnything-SFT) |
| Online RL | [CodeAnything-Qwen3.5-9B-RL](https://huggingface.co/Karl28/CodeAnything-Qwen3.5-9B-RL) | [1,536 tasks across eight rounds](https://huggingface.co/datasets/Karl28/CodeAnything-RL) |

## 🚀 Installation

Use a fresh Python 3.11 environment on Linux. Install TeX Live with TikZ and `standalone`, Poppler (`pdftoppm` and `pdfinfo`) and `unzip`. Use a separate vLLM environment for serving. The harness executes model-generated Python and benchmark evaluators in local subprocesses. Use a disposable, isolated environment with restricted network access, no personal files and no mounted credentials. Workspace snapshots and timeouts do not provide isolation.

```bash
git clone https://github.com/zfkarl/CodeAnything.git
cd CodeAnything
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt huggingface_hub
appworld install
python -m pip check
```

Run `appworld install` inside the active environment, then install the official data separately. ChartMimic needs a writable `/dev/shm` for multiprocessing. Run the checks below in the same container that will execute the evaluator.

<details>
<summary>CadQuery on older Linux distributions</summary>

If pip cannot resolve `cadquery-ocp`, use a newer Linux image with compatible wheels. Avoid downgrading to CadQuery 2.3, which can pass `pip check` without providing `OCP`.

On Linux x86-64 with glibc 2.28, we tested the following fallback. It builds a pinned CadQuery revision with the updated OCP 8 wheel. Python 3.13 is only used to build the wheel. Run these commands in the activated Python 3.11 environment in place of the installation commands above.

```bash
build_dir=$(mktemp -d)
git clone https://github.com/CadQuery/cadquery.git "$build_dir/cadquery"
git -C "$build_dir/cadquery" checkout --detach 5d71e5f8fefd399a12443bba4a87f6506992d7a0
sed -i 's/cadquery-ocp==8[.]0[.]1[.]1"/cadquery-ocp==8.0.1.2.0"/' "$build_dir/cadquery/setup.py"
IGNORE_CONDA=1 python3.13 -m pip wheel --no-deps "$build_dir/cadquery" -w "$build_dir/wheels"
python -m pip install "$build_dir"/wheels/cadquery*.whl -r requirements.txt huggingface_hub
appworld install
python -m pip check
```

</details>

## 🗂️ Data

### Evaluation Benchmarks

Obtain the official files below. Paths are relative to `data/` or the directory in `CA_DATA`. The task list is in [task_ids.json](codeanything/task_ids.json).

| Benchmark | Tasks | Required layout |
|:--|--:|:--|
| [TreeBench](https://huggingface.co/datasets/HaochenWang/TreeBench) | 200 | `treebench/TreeBench.tsv` |
| [MAMO](https://huggingface.co/datasets/CardinalOperations/MAMO) | 211 | `mamo/MAMO_ComplexLP.json` |
| [ChartMimic](https://huggingface.co/datasets/ChartMimic/ChartMimic) | 300 | Extract `direct_600` from `dataset-iclr.tar.gz` into `chartmimic_iclr/direct_600/`. Clone the [evaluator](https://github.com/ChartMimic/ChartMimic) into `repos/ChartMimic/`. |
| [DaTikZ-v3](https://huggingface.co/datasets/nllg/datikz-v3) | 100 | `datikz_v3/data/test-00000-of-00001.parquet` |
| [CADTestBench](https://huggingface.co/datasets/dimitrismallis/CADTestBench) | 400 | Keep `abstract.parquet` and `detailed.parquet` under both `cadtestbench/samples/` and `cadtestbench/cadtests/`. |
| [AppWorld](https://github.com/StonyBrookNLP/appworld) | 168 | Install the official data under `appworld/data/` with `tasks/` and `datasets/`. Evaluation uses `test_normal`. Online training uses `train` and `dev`. |
| [ScienceAgentBench](https://huggingface.co/datasets/osunlp/ScienceAgentBench) | 36 | Save `scienceagentbench_hf/data/verified-00000-of-00001.parquet` and unpack the official artifacts into `scienceagentbench_artifacts/extracted/benchmark/` with `datasets/` and `eval_programs/`. |

Validate the selected task IDs, inputs and evaluator dependencies before starting inference. This command makes no model calls. It checks all 1,415 tasks by default. Append `--benchmarks mamo` for a single benchmark. The runtime checks include a CadQuery solid, a shared memory lock and an import of the installed AppWorld apps. They do not grade model outputs.

```bash
python evaluate.py --check-data
```

### Training Data

SFT combines Qwen4-Max rollouts with rejection sampling from Qwen3.8-27B and Qwen3.5-9B. The RL release includes task inputs and 15,953 retained solver turns. Both releases mask local paths and simulated login details. Newly collected traces can contain simulator data and should remain private.

```bash
hf download Karl28/CodeAnything-SFT --repo-type dataset --local-dir data/sft
(cd data/sft && sha256sum -c SHA256SUMS && unzip -qo images.zip)
hf download Karl28/CodeAnything-RL --repo-type dataset --local-dir data/rl
(
  set -e
  cd data/rl
  sha256sum -c SHA256SUMS
  unzip -qo inputs.zip
  for d in round_*; do unzip -qo "$d/images.zip" -d "$d"; done
)
```

## 🏋️ Training

Install the training requirements in the same environment as the harness. Use CUDA with PyTorch FSDP. The launchers default to eight GPUs. Changing `GPUS` also changes the effective batch size. Both launchers read `BASE` from the environment.

```bash
python -m pip install -r train/requirements.txt
export BASE="$PWD/models/Qwen3.5-9B"
hf download Qwen/Qwen3.5-9B --local-dir "$BASE"
```

For small subsets, each rank needs a sample of the same modality. The launchers repeat samples to complete a distributed batch and pad the final gradient accumulation window. If an optional Hub kernel fails during backpropagation, set `USE_HUB_KERNELS=NO` before launching training. Use a separate, clean `HF_HUB_CACHE` if incompatible kernels are already cached.

### Supervised Fine-Tuning

```bash
bash train/sft.sh
```

Only the current assistant turn contributes to the loss. The checkpoint after three epochs is saved to `checkpoints/sft/epoch_3/`.

### Online Reinforcement Learning

Serve the current policy in another shell. For round 1, serve the base model. For rounds 2 through 8, replace the model path with the previous round's `checkpoints/rl/round_N/` directory and keep the same served name.

```bash
vllm serve models/Qwen3.5-9B --served-model-name Qwen3.5-9B --reasoning-parser qwen3
```

Collect eight rollouts per task. Stop the server before the update if the two stages share GPUs. The update uses the base model as the reference policy. Repeat both commands with the next round number.

```bash
unset CA_API_KEY CA_BASE_URL
bash train/rl.sh collect 1
bash train/rl.sh update 1
```

To train from the released turns without resampling, use `bash train/rl.sh replay 1` in a fresh output directory and repeat sequentially. Replay recomputes log probabilities on sanitized turns. Redactions and sampling can change the resulting weights.

## 🧪 Evaluation

### Proprietary Models

Use a trusted HTTPS provider that supports streaming, image inputs and the requested model. Enter a base URL ending in `/v1` or the full `/v1/chat/completions` URL for Chat Completions. For the [Responses API](https://developers.openai.com/api/docs/guides/migrate-to-responses), enter the full URL ending in `/v1/responses`. The client selects the protocol from the URL. The provider receives task inputs and execution feedback, including simulated AppWorld user details.

Run this example in Bash with the matching provider URL and key. The subshell limits the lifetime of the environment variables. Enter the key at the hidden prompt and keep credentials out of URLs and source files.

```bash
(
  read -rp "Provider URL: " CA_BASE_URL
  read -rsp "Provider key: " CA_API_KEY && echo
  export CA_BASE_URL CA_API_KEY
  python evaluate.py --model gpt-6.2-sol
)
```

For Qwen4-Max, repeat with `--model qwen4-max` and its Chat Completions endpoint. To try one task first, append `--benchmarks mamo --limit 1 --output results/quickstart`.

### Open-Source Models

Serve one checkpoint at a time in a separate shell. Replace `SFT` with `RL` in both commands for the online RL checkpoint. For the base model use `Qwen/Qwen3.5-9B` and the served name `Qwen3.5-9B`.

```bash
vllm serve Karl28/CodeAnything-Qwen3.5-9B-SFT --served-model-name CodeAnything-Qwen3.5-9B-SFT --reasoning-parser qwen3
```

```bash
unset CA_API_KEY CA_BASE_URL
python evaluate.py --model CodeAnything-Qwen3.5-9B-SFT
```

If image prompts stall during prefill, try adding `--max-num-batched-tokens 8192` to the vLLM command, subject to available GPU memory.

The local client defaults to `http://127.0.0.1:8000/v1`. Results resume by task ID from `results/<model>.jsonl`. Use a different `--output` directory for each run you want to keep separate. Choose a fresh directory after fixing an evaluator installation, as cached zero scores are also reused.

## 🙏 Acknowledgments

We thank the Qwen team, the benchmark authors and the maintainers of the open-source tools used in this project.

## 📄 License

The code is released under the [Apache License 2.0](LICENSE). The original terms of the models, datasets and external evaluation tools apply to their respective materials.
