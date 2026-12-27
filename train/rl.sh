#!/usr/bin/env bash
# Run one round. Call "collect" against the current vLLM policy, then "update" on free GPUs.
set -euo pipefail
: "${BASE:?Set BASE to the downloaded Qwen3.5-9B directory}"
action=${1:?Expected collect, update or replay}
r=${2:?Expected round number from 1 to 8}
[[ "$r" =~ ^[1-8]$ ]] || exit 2
out=${RL_OUT:-checkpoints/rl}
data=$(printf "%s/round_%02d" "${RL_DATA:-data/rl}" "$r")
work="$out/batch_$r"
mkdir -p "$work"
current="$BASE"
if ((r>1));then current="$out/round_$((r-1))";fi
[[ -f "$current/config.json" ]] || { echo "Missing current policy"; exit 1; }
batch="$work/grpo_examples.jsonl"
case "$action" in
  collect)
    CA_PRESENCE_PENALTY=1.5 python rollout.py --tasks "$data/tasks.jsonl" --out "$work" --workers "${WORKERS:-8}"
    exit 0 ;;
  update)
    python train/prepare.py --raw-jsonl "$work/rollouts.jsonl" --out-jsonl "$batch" \
      --stats-json "$work/stats.json" --init-model "$BASE" ;;
  replay) batch="$data/grpo_examples.jsonl" ;;
  *) echo "Expected collect, update or replay"; exit 2 ;;
esac
[[ -s "$batch" ]] || { echo "Empty policy batch"; exit 1; }
llm=(0 4.8e-7 4.5e-7 4e-7 3.5e-7 3e-7 2.5e-7 2e-7 1.6e-7)
merger=(0 1.9e-8 1.8e-8 1.6e-8 1.4e-8 1.2e-8 1e-8 8e-9 6.4e-9)
vit=(0 1.9e-9 1.8e-9 1.6e-9 1.4e-9 1.2e-9 1e-9 8e-10 6.4e-10)
run=(torchrun --standalone --nproc_per_node="${GPUS:-8}" train/rl.py --data-jsonl "$batch" \
  --cutoff-len 16000 --max-pixels 1572864 --chunk-size 256)
"${run[@]}" --mode compute_logp --init-model "$current" --out-logp-pt "$work/old.pt"
if ((r==1));then cp "$work/old.pt" "$work/ref.pt"
else "${run[@]}" --mode compute_logp --init-model "$BASE" --out-logp-pt "$work/ref.pt"; fi
"${run[@]}" --mode train --init-model "$current" --model-tag "CodeAnything-Qwen3.5-9B-RL-$r" \
  --old-logp-pt "$work/old.pt" --ref-logp-pt "$work/ref.pt" --out-dir "$out/round_$r" \
  --mini-epochs 1 --grad-accum 8 --clip-low 0.20 --clip-high 0.28 --beta-kl 0.035 \
  --pos-nll-coef 0 --dr-grpo-ref-len 1024 --lr-llm "${llm[r]}" --lr-merger "${merger[r]}" \
  --lr-vit "${vit[r]}" --weight-decay 0.01 --warmup-frac 0.10 --min-lr-ratio 0.35 \
  --max-grad-norm 0.8 --seed "$((202612+r*37))" --log-every 4 --curves-dir "$out/metrics" --round-idx "$r"
