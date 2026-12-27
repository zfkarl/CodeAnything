from __future__ import annotations

import argparse
import functools
import gc
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import (
    MixedPrecision,
    ShardingStrategy,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.checkpoint import checkpoint
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5VisionBlock,
)

WORK = Path(__file__).resolve().parents[1]

import sft as sft_mod  # noqa: E402


def _chunked_grpo_step(
    h_chunk: torch.Tensor,
    lm_weight: torch.Tensor,
    l_chunk: torch.Tensor,
    old_lp_chunk: torch.Tensor,
    ref_lp_chunk: torch.Tensor,
    adv_val: float,
    clip_low: float,
    clip_high: float,
    beta_kl: float,
    pos_nll_weight: float = 0.0,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    logits = F.linear(h_chunk, lm_weight).float()
    log_probs = F.log_softmax(logits, dim=-1)
    cur_lp = log_probs.gather(-1, l_chunk.unsqueeze(-1)).squeeze(-1)  # [C]

    with torch.no_grad():
        probs = log_probs.exp()
        ent_sum = -(probs * log_probs).sum()

    # Asymmetric DAPO Clip-Higher PPO policy gradient
    log_ratio = (cur_lp - old_lp_chunk).clamp(-8.0, 8.0)
    ratio = torch.exp(log_ratio)
    clipped = ratio.clamp(1.0 - clip_low, 1.0 + clip_high)
    surr1 = ratio * adv_val
    surr2 = clipped * adv_val
    pg_tok = -torch.minimum(surr1, surr2)

    # Exact unbiased non-negative Schulman k3 KL estimator:
    # KL(pi || pi_ref) = E_{pi}[exp(log_ref - log_cur) - (log_ref - log_cur) - 1] >= 0
    delta_ref = (ref_lp_chunk - cur_lp).clamp(-5.0, 5.0)
    kl_tok = (torch.exp(delta_ref) - delta_ref - 1.0).clamp(0.0, 20.0)

    if pos_nll_weight > 0.0:
        nll_tok = -cur_lp
        tok_loss = pg_tok + beta_kl * kl_tok + pos_nll_weight * nll_tok
    else:
        nll_tok = torch.zeros_like(cur_lp)
        tok_loss = pg_tok + beta_kl * kl_tok

    with torch.no_grad():
        cl_cnt = (ratio < (1.0 - clip_low)).float().sum()
        ch_cnt = (ratio > (1.0 + clip_high)).float().sum()
        ratio_sum = ratio.sum()
        pg_sum = pg_tok.sum()
        kl_sum = kl_tok.sum()
        nll_sum = (
            (pos_nll_weight * nll_tok).sum()
            if pos_nll_weight > 0.0
            else torch.zeros((), device=cur_lp.device, dtype=torch.float32)
        )

    return tok_loss.sum(), pg_sum, kl_sum, ent_sum, cl_cnt, ch_cnt, ratio_sum, nll_sum


class GRPOModelWrapper(nn.Module):
    """Wrapper around Qwen3_5ForConditionalGeneration for exact chunked logp & Dr. GRPO/DAPO."""

    def __init__(
        self,
        base_model: Qwen3_5ForConditionalGeneration,
        chunk_size: int = 256,
        clip_low: float = 0.20,
        clip_high: float = 0.28,
        beta_kl: float = 0.02,
        dr_grpo_ref_len: float = 1024.0,
    ):
        super().__init__()
        self.base_model = base_model
        self.chunk_size = int(chunk_size)
        self.clip_low = float(clip_low)
        self.clip_high = float(clip_high)
        self.beta_kl = float(beta_kl)
        self.dr_grpo_ref_len = float(dr_grpo_ref_len)

    def _forward_hidden_and_active(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        mm_token_type_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "use_cache": False,
        }
        if pixel_values is not None:
            kwargs["pixel_values"] = pixel_values
        if image_grid_thw is not None:
            kwargs["image_grid_thw"] = image_grid_thw
        if mm_token_type_ids is not None:
            kwargs["mm_token_type_ids"] = mm_token_type_ids

        outputs = self.base_model.model(**kwargs)
        hidden = outputs[0]  # [B, T, H]
        shift_hidden = hidden[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        valid_mask = shift_labels.ne(-100)
        vh = shift_hidden[valid_mask]
        vl = shift_labels[valid_mask]
        return hidden, vh, vl

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        mm_token_type_ids: Optional[torch.Tensor] = None,
        mode: str = "train",
        old_lp: Optional[torch.Tensor] = None,
        ref_lp: Optional[torch.Tensor] = None,
        adv: float = 0.0,
        turn_weight: float = 1.0,
        pos_nll_weight: float = 0.0,
    ) -> Any:
        hidden, vh, vl = self._forward_hidden_and_active(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
        )
        lm_w = self.base_model.lm_head.weight
        total_n = int(vh.shape[0])

        if mode == "compute_logp":
            if total_n == 0:
                return torch.empty((0,), device=hidden.device, dtype=torch.float32)
            chunks: List[torch.Tensor] = []
            cs = max(self.chunk_size, 512)
            for s in range(0, total_n, cs):
                e = min(s + cs, total_n)
                logits = F.linear(vh[s:e], lm_w).float()
                lp_c = -F.cross_entropy(logits, vl[s:e], reduction="none")
                chunks.append(lp_c)
            return torch.cat(chunks, dim=0)

        # mode == "train"
        if total_n == 0:
            zero = hidden.sum() * 0.0
            return zero, {
                "n_tok": 0,
                "pg_mean": 0.0,
                "kl_mean": 0.0,
                "ent_mean": 0.0,
                "cl_cnt": 0.0,
                "ch_cnt": 0.0,
                "ratio_mean": 1.0,
                "nll_mean": 0.0,
            }

        assert old_lp is not None and ref_lp is not None
        assert old_lp.shape[0] == total_n and ref_lp.shape[0] == total_n, (
            f"logp length mismatch: cur={total_n} old={old_lp.shape[0]} ref={ref_lp.shape[0]}"
        )

        loss_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
        pg_sum = 0.0
        kl_sum = 0.0
        ent_sum = 0.0
        cl_cnt = 0.0
        ch_cnt = 0.0
        ratio_sum = 0.0
        nll_sum = 0.0

        cs = self.chunk_size
        for s in range(0, total_n, cs):
            e = min(s + cs, total_n)
            hc = vh[s:e]
            lc = vl[s:e]
            olp_c = old_lp[s:e]
            rlp_c = ref_lp[s:e]
            if self.training and torch.is_grad_enabled():
                ls, ps, ks, es, cl, ch, rs, ns = checkpoint(
                    _chunked_grpo_step,
                    hc,
                    lm_w,
                    lc,
                    olp_c,
                    rlp_c,
                    float(adv),
                    self.clip_low,
                    self.clip_high,
                    self.beta_kl,
                    float(pos_nll_weight),
                    use_reentrant=False,
                )
            else:
                ls, ps, ks, es, cl, ch, rs, ns = _chunked_grpo_step(
                    hc,
                    lm_w,
                    lc,
                    olp_c,
                    rlp_c,
                    float(adv),
                    self.clip_low,
                    self.clip_high,
                    self.beta_kl,
                    float(pos_nll_weight),
                )
            loss_sum = loss_sum + ls
            pg_sum += float(ps.detach().item())
            kl_sum += float(ks.detach().item())
            ent_sum += float(es.detach().item())
            cl_cnt += float(cl.detach().item())
            ch_cnt += float(ch.detach().item())
            ratio_sum += float(rs.detach().item())
            nll_sum += float(ns.detach().item())

        # Dr. GRPO unbiased constant-denominator length norm (capped smoothly for giant outlier turns)
        denom = max(self.dr_grpo_ref_len, float(total_n) / 3.0)
        loss = (loss_sum / denom) * float(turn_weight)
        stats = {
            "n_tok": total_n,
            "pg_mean": pg_sum / float(total_n),
            "kl_mean": kl_sum / float(total_n),
            "ent_mean": ent_sum / float(total_n),
            "cl_cnt": cl_cnt,
            "ch_cnt": ch_cnt,
            "ratio_mean": ratio_sum / float(total_n),
            "nll_mean": nll_sum / float(total_n),
        }
        return loss, stats


def build_rl_logp_schedule(
    mm_meta: List[Tuple[int, int]],
    txt_meta: List[Tuple[int, int]],
    world_size: int,
) -> List[Tuple[str, List[int]]]:
    """Deterministic modality-synchronized, length-sorted groups covering 100% of examples."""
    sched: List[Tuple[str, List[int]]] = []
    for mod, meta in (("mm", mm_meta), ("txt", txt_meta)):
        if not meta:
            continue
        ordered = [idx for idx, _ in sorted(meta, key=lambda x: x[1])]
        rem = len(ordered) % world_size
        if rem != 0:
            pad = world_size - rem
            ordered.extend((ordered * math.ceil(pad / len(ordered)))[:pad])
        for i in range(0, len(ordered), world_size):
            sched.append((mod, ordered[i : i + world_size]))
    return sched


def build_rl_train_schedule(
    mm_meta: List[Tuple[int, int]],
    txt_meta: List[Tuple[int, int]],
    world_size: int,
    grad_accum: int,
    seed: int,
) -> List[Tuple[str, List[int]]]:
    """Modality-synchronized, length-bucketed schedule (gracefully handles any MM/TXT ratio)."""
    rng = random.Random(seed)

    def _make_groups(meta: List[Tuple[int, int]]) -> List[List[int]]:
        if not meta:
            return []
        noisy = [(idx, est_len + rng.randint(-400, 400)) for idx, est_len in meta]
        noisy.sort(key=lambda x: x[1])
        ordered = [idx for idx, _ in noisy]
        rem = len(ordered) % world_size
        if rem != 0:
            pad = world_size - rem
            ordered.extend((ordered * math.ceil(pad / len(ordered)))[:pad])
        groups = [ordered[i : i + world_size] for i in range(0, len(ordered), world_size)]
        rng.shuffle(groups)
        for g in groups:
            rng.shuffle(g)
        return groups

    mm_groups = _make_groups(mm_meta)
    txt_groups = _make_groups(txt_meta)
    total = len(mm_groups) + len(txt_groups)
    if total == 0:
        return []
    if total % grad_accum != 0:
        need = grad_accum - (total % grad_accum)
        for k in range(need):
            if k % 2 == 0 and mm_groups:
                mm_groups.append(mm_groups[k % len(mm_groups)])
            elif txt_groups:
                txt_groups.append(txt_groups[k % len(txt_groups)])
            elif mm_groups:
                mm_groups.append(mm_groups[k % len(mm_groups)])
    total = len(mm_groups) + len(txt_groups)

    schedule: List[Tuple[str, List[int]]] = []
    mi, ti = 0, 0
    n_mm, n_txt = len(mm_groups), len(txt_groups)
    for step in range(total):
        target_mm = int(round((step + 1) * n_mm / max(total, 1)))
        if mi < n_mm and (mi < target_mm or ti >= n_txt):
            schedule.append(("mm", mm_groups[mi]))
            mi += 1
        else:
            schedule.append(("txt", txt_groups[ti]))
            ti += 1
    return schedule


def _move_batch(b: Dict[str, Any], device: torch.device):
    input_ids = b["input_ids"].to(device, non_blocking=True)
    attention_mask = b["attention_mask"].to(device, non_blocking=True)
    labels = b["labels"].to(device, non_blocking=True)
    mm_tt = b.get("mm_token_type_ids")
    if mm_tt is not None:
        mm_tt = mm_tt.to(device, non_blocking=True)
    pv = b.get("pixel_values")
    if pv is not None:
        pv = pv.to(device, dtype=torch.bfloat16, non_blocking=True)
    gthw = b.get("image_grid_thw")
    if gthw is not None:
        gthw = gthw.to(device, non_blocking=True)
    return input_ids, attention_mask, labels, pv, gthw, mm_tt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["compute_logp", "train"])
    ap.add_argument("--init-model", required=True)
    ap.add_argument("--model-tag", default="CodeAnything-Qwen3.5-9B-RL")
    ap.add_argument("--data-jsonl", required=True)
    ap.add_argument("--out-logp-pt", default=None, help="Required for --mode compute_logp")
    ap.add_argument("--old-logp-pt", default=None, help="Required for --mode train")
    ap.add_argument("--ref-logp-pt", default=None, help="Required for --mode train")
    ap.add_argument("--out-dir", default=None, help="Required for --mode train")
    ap.add_argument("--mini-epochs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--cutoff-len", type=int, default=16000)
    ap.add_argument("--max-pixels", type=int, default=1572864)
    ap.add_argument("--chunk-size", type=int, default=256)
    ap.add_argument("--clip-low", type=float, default=0.20)
    ap.add_argument("--clip-high", type=float, default=0.28)
    ap.add_argument("--beta-kl", type=float, default=0.02)
    ap.add_argument("--pos-nll-coef", type=float, default=0.0)
    ap.add_argument("--round-idx", type=int, default=0)
    ap.add_argument("--step-offset", type=int, default=0)
    ap.add_argument("--dr-grpo-ref-len", type=float, default=1024.0)
    ap.add_argument("--lr-llm", type=float, default=5.0e-7)
    ap.add_argument("--lr-merger", type=float, default=2.0e-8)
    ap.add_argument("--lr-vit", type=float, default=2.0e-9)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-frac", type=float, default=0.10)
    ap.add_argument("--min-lr-ratio", type=float, default=0.20)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=4)
    ap.add_argument("--curves-dir", type=str, default=str(WORK / "results/training"))
    ap.add_argument("--attn-impl", type=str, default="sdpa")
    ap.add_argument("--no-save", action="store_true", help="Skip saving checkpoint (for smoke tests)")
    args = ap.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    t_start = time.time()
    data_file = Path(args.data_jsonl)
    data_dir = data_file.parent
    rows = [json.loads(l) for l in data_file.open(encoding="utf-8") if l.strip()]

    processor = AutoProcessor.from_pretrained(args.init_model)
    ct_kwargs = {"enable_thinking": True}
    asst_hdr = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    im_end_id = processor.tokenizer.encode("<|im_end|>", add_special_tokens=False)[0]
    vision_end_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    think_open_ids = processor.tokenizer.encode("<think>\n", add_special_tokens=False)

    # Index rows by exact modality & sequence length
    mm_meta: List[Tuple[int, int]] = []
    txt_meta: List[Tuple[int, int]] = []
    for idx, r in enumerate(rows):
        has_img = bool(r.get("has_images")) if "has_images" in r else bool(r.get("images"))
        est_len = int(r.get("seq_len") or 2048)
        if has_img:
            mm_meta.append((idx, est_len))
        else:
            txt_meta.append((idx, est_len))

    if args.mode == "compute_logp":
        assert args.out_logp_pt, "--out-logp-pt required for --mode compute_logp"
        out_pt = Path(args.out_logp_pt)
        if rank == 0:
            out_pt.parent.mkdir(parents=True, exist_ok=True)
        dist.barrier()

        t_load = time.time()
        base_model = Qwen3_5ForConditionalGeneration.from_pretrained(
            args.init_model,
            dtype=torch.bfloat16,
            attn_implementation=args.attn_impl,
        ).to(device)
        base_model.config.use_cache = False
        for p in base_model.parameters():
            p.requires_grad = False
        # CRITICAL: Qwen3.5 Gated-DeltaNet uses fused FP32-acc `fla` kernel cleanly under train()+autocast(bf16)
        # (matching exact FSDP train forward to ~1e-4 with zero eval-mode bf16 NaN!). Qwen3.5 has 0.0 dropout.
        base_model.train()

        if rank == 0:
            alloc_gb = torch.cuda.memory_allocated(device) / (1024**3)
            print(
                f"[rl-grpo][compute_logp] {world_size}-GPU DP ready in {time.time() - t_load:.1f}s | model={args.init_model} | "
                f"rows={len(rows)} (mm={len(mm_meta)} txt={len(txt_meta)}) | gpu0={alloc_gb:.2f}GB",
                flush=True,
            )

        # Length-sorted round-robin shard across 8 ranks (balances GPU work evenly with zero sync barrier)
        sorted_indices = sorted(
            range(len(rows)), key=lambda i: int(rows[i].get("seq_len") or 2048), reverse=True
        )
        my_indices = sorted_indices[rank::world_size]
        local_map: Dict[str, torch.Tensor] = {}
        cs = max(args.chunk_size, 512)

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for loc_i, idx in enumerate(my_indices):
                row = rows[idx]
                item = sft_mod.prepare_example_tensors(
                    row=row,
                    data_dir=data_dir,
                    processor=processor,
                    ct_kwargs=ct_kwargs,
                    asst_hdr=asst_hdr,
                    im_end_id=im_end_id,
                    vision_end_id=vision_end_id,
                    cutoff_len=args.cutoff_len,
                    max_pixels=args.max_pixels,
                    last_turn_only=True,
                    think_open_ids=think_open_ids,
                )
                assert item is not None, (
                    f"compute_logp: prepare_example_tensors returned None for id={row['id']}"
                )
                input_ids, attention_mask, labels, pv, gthw, mm_tt = _move_batch(item["batch"], device)
                kw: Dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "use_cache": False,
                }
                if pv is not None:
                    kw["pixel_values"] = pv
                if gthw is not None:
                    kw["image_grid_thw"] = gthw
                if mm_tt is not None:
                    kw["mm_token_type_ids"] = mm_tt

                hidden = base_model.model(**kw)[0]
                shift_hidden = hidden[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                valid_mask = shift_labels.ne(-100)
                vh = shift_hidden[valid_mask]
                vl = shift_labels[valid_mask]
                lm_w = base_model.lm_head.weight
                total_n = int(vh.shape[0])
                chunks: List[torch.Tensor] = []
                for s in range(0, total_n, cs):
                    e = min(s + cs, total_n)
                    logits = F.linear(vh[s:e], lm_w).float()
                    chunks.append(-F.cross_entropy(logits, vl[s:e], reduction="none"))
                lp = torch.cat(chunks, dim=0).detach().to(dtype=torch.float32).cpu()
                assert torch.isfinite(lp).all(), f"Non-finite logp detected for id={row['id']}!"
                local_map[str(row["id"])] = lp
                if rank == 0 and ((loc_i + 1) % 30 == 0 or (loc_i + 1) == len(my_indices)):
                    print(
                        f"[rl-grpo][compute_logp] rank0 {loc_i + 1}/{len(my_indices)} "
                        f"elapsed={time.time() - t_start:.1f}s",
                        flush=True,
                    )

        shard_p = out_pt.parent / f".{out_pt.name}.rank{rank}.pt"
        torch.save(local_map, shard_p)
        dist.barrier()

        if rank == 0:
            merged: Dict[str, torch.Tensor] = {}
            for r_i in range(world_size):
                sp = out_pt.parent / f".{out_pt.name}.rank{r_i}.pt"
                part = torch.load(sp, map_location="cpu", weights_only=True)
                merged.update(part)
                sp.unlink(missing_ok=True)
            expected_ids = {str(r["id"]) for r in rows}
            missing = expected_ids - set(merged.keys())
            assert not missing, f"Missing {len(missing)} logp entries!"
            tmp_out = out_pt.with_suffix(".pt.tmp")
            torch.save(merged, tmp_out)
            tmp_out.replace(out_pt)
            sz_mb = out_pt.stat().st_size / (1024 * 1024)
            print(
                f"[rl-grpo][compute_logp] SAVED {len(merged)} exact FP32 logp vectors -> {out_pt} "
                f"({sz_mb:.2f} MB) in {time.time() - t_start:.1f}s",
                flush=True,
            )

        torch.cuda.synchronize()
        dist.barrier()
        dist.destroy_process_group()
        return

    # Load model & wrap in FSDP FULL_SHARD for --mode train
    t_load = time.time()
    base_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.init_model,
        dtype=torch.bfloat16,
        attn_implementation=args.attn_impl,
    )
    base_model.config.use_cache = False
    base_model.to(dtype=torch.float32)
    base_model.enable_input_require_grads()
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for p in base_model.parameters():
        p.requires_grad = True

    total_params = sum(p.numel() for p in base_model.parameters())
    trainable_params = sum(p.numel() for p in base_model.parameters() if p.requires_grad)

    wrapper = GRPOModelWrapper(
        base_model=base_model,
        chunk_size=args.chunk_size,
        clip_low=args.clip_low,
        clip_high=args.clip_high,
        beta_kl=args.beta_kl,
        dr_grpo_ref_len=args.dr_grpo_ref_len,
    )
    auto_wrap = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={Qwen3_5DecoderLayer, Qwen3_5VisionBlock},
    )
    mp_policy = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        buffer_dtype=torch.bfloat16,
    )
    model = FSDP(
        wrapper,
        auto_wrap_policy=auto_wrap,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=mp_policy,
        device_id=device,
        use_orig_params=True,
        limit_all_gathers=True,
    )
    gc.collect()
    torch.cuda.empty_cache()

    if rank == 0:
        alloc_gb = torch.cuda.memory_allocated(device) / (1024**3)
        print(
            f"[rl-grpo][{args.mode}] FSDP ready in {time.time() - t_load:.1f}s | model={args.init_model} | "
            f"rows={len(rows)} (mm={len(mm_meta)} txt={len(txt_meta)}) | "
            f"params={total_params / 1e9:.2f}B trainable={trainable_params / 1e9:.2f}B gpu0={alloc_gb:.2f}GB",
            flush=True,
        )

    assert args.old_logp_pt and args.ref_logp_pt and args.out_dir
    out_root = Path(args.out_dir)
    if rank == 0:
        out_root.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    old_logp_map: Dict[str, torch.Tensor] = torch.load(
        args.old_logp_pt, map_location="cpu", weights_only=True
    )
    ref_logp_map: Dict[str, torch.Tensor] = torch.load(
        args.ref_logp_pt, map_location="cpu", weights_only=True
    )

    epoch_schedules = [
        build_rl_train_schedule(mm_meta, txt_meta, world_size, args.grad_accum, seed=args.seed + ep * 1009)
        for ep in range(1, args.mini_epochs + 1)
    ]
    steps_per_ep = [len(s) // args.grad_accum for s in epoch_schedules]
    total_opt_steps = sum(steps_per_ep)
    warmup_steps = max(2, int(round(total_opt_steps * args.warmup_frac)))

    if rank == 0:
        print(
            f"[rl-grpo][train] START Full-Param Dr.GRPO+DAPO | tag={args.model_tag} | "
            f"mini_epochs={args.mini_epochs} grad_accum={args.grad_accum} eff_bs={world_size * args.grad_accum} | "
            f"total_opt_steps={total_opt_steps} ({steps_per_ep[0]}/mep) warmup={warmup_steps} | "
            f"clip=[-{args.clip_low},+{args.clip_high}] beta_kl={args.beta_kl} L_ref={args.dr_grpo_ref_len} | "
            f"lr_llm={args.lr_llm:.2e} lr_merger={args.lr_merger:.2e} lr_vit={args.lr_vit:.2e}",
            flush=True,
        )

    param_groups = sft_mod.build_param_groups(
        model,
        lr_llm=args.lr_llm,
        lr_merger=args.lr_merger,
        lr_vit=args.lr_vit,
        weight_decay=args.weight_decay,
    )
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    metrics_path = out_root / "rl_train_metrics.jsonl"

    model.train()
    optimizer.zero_grad(set_to_none=True)

    global_opt_step = 0
    mep_summaries: List[Dict[str, Any]] = []

    for mep in range(1, args.mini_epochs + 1):
        t_ep = time.time()
        sched = epoch_schedules[mep - 1]
        # Window & epoch accumulators:
        # [0:loss_sum, 1:pg_tok_sum, 2:kl_tok_sum, 3:ent_tok_sum, 4:ratio_tok_sum,
        #  5:cl_cnt, 6:ch_cnt, 7:n_tok, 8:n_ex, 9:adv_abs_sum, 10:rw_sum, 11:raw_sc_sum, 12:pos_cnt]
        step_acc = [0.0] * 14
        ep_acc = [0.0] * 14
        perm_curves_dir = Path(args.curves_dir)
        if rank == 0:
            perm_curves_dir.mkdir(parents=True, exist_ok=True)
        perm_metrics_path = perm_curves_dir / f"{args.model_tag}_steps.jsonl"
        unified_curve_path = perm_curves_dir / "all_steps_curve.jsonl"
        time.time()

        for mb_i, (modality, rank_indices) in enumerate(sched):
            my_idx = rank_indices[rank]
            row = rows[my_idx]
            ex_id = str(row["id"])
            item = sft_mod.prepare_example_tensors(
                row=row,
                data_dir=data_dir,
                processor=processor,
                ct_kwargs=ct_kwargs,
                asst_hdr=asst_hdr,
                im_end_id=im_end_id,
                vision_end_id=vision_end_id,
                cutoff_len=args.cutoff_len,
                max_pixels=args.max_pixels,
                last_turn_only=True,
                think_open_ids=think_open_ids,
            )
            assert item is not None, f"train: prepare_example_tensors returned None for id={ex_id}"
            input_ids, attention_mask, labels, pv, gthw, mm_tt = _move_batch(item["batch"], device)
            olp = old_logp_map[ex_id].to(device, dtype=torch.float32, non_blocking=True)
            rlp = ref_logp_map[ex_id].to(device, dtype=torch.float32, non_blocking=True)
            adv = float(row["advantage"])
            tw = float(row.get("turn_weight", 1.0))
            pos_nll_w = (
                float(args.pos_nll_coef)
                if (args.pos_nll_coef > 0.0 and bool(row.get("is_verified_pos", False)))
                else 0.0
            )

            loss, st = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                pixel_values=pv,
                image_grid_thw=gthw,
                mm_token_type_ids=mm_tt,
                mode="train",
                old_lp=olp,
                ref_lp=rlp,
                adv=adv,
                turn_weight=tw,
                pos_nll_weight=pos_nll_w,
            )
            assert torch.isfinite(loss).all(), f"Non-finite loss at id={ex_id}!"
            (loss / float(args.grad_accum)).backward()

            nt = float(st["n_tok"])
            rw_val = float(row.get("reward", 0.0))
            raw_sc_val = float(row.get("raw_score", 0.0))
            vals = [
                float(loss.detach().item()),
                st["pg_mean"] * nt,
                st["kl_mean"] * nt,
                st["ent_mean"] * nt,
                st["ratio_mean"] * nt,
                st["cl_cnt"],
                st["ch_cnt"],
                nt,
                1.0,
                abs(adv),
                rw_val,
                raw_sc_val,
                1.0 if adv > 0.0 else 0.0,
                st.get("nll_mean", 0.0) * nt,
            ]
            for k in range(14):
                step_acc[k] += vals[k]
                ep_acc[k] += vals[k]

            is_sync_step = (mb_i + 1) % args.grad_accum == 0
            if is_sync_step:
                grad_norm = float(model.clip_grad_norm_(args.max_grad_norm).item())
                if math.isfinite(grad_norm):
                    optimizer.step()
                else:
                    if rank == 0:
                        print(
                            f"[rl-grpo][WARN] non-finite grad_norm={grad_norm} at step={global_opt_step + 1}, skipping opt step!",
                            flush=True,
                        )
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1

                # Aggregate step metrics across workers.
                t_stat = torch.tensor(step_acc, device=device, dtype=torch.float64)
                dist.all_reduce(t_stat, op=dist.ReduceOp.SUM)
                v = [float(x) for x in t_stat.tolist()]
                ntok = max(v[7], 1.0)
                nex = max(v[8], 1.0)
                avg_loss = v[0] / nex
                avg_pg = v[1] / ntok
                avg_kl = v[2] / ntok
                avg_ent = v[3] / ntok
                avg_ratio = v[4] / ntok
                cl_pct = 100.0 * v[5] / ntok
                ch_pct = 100.0 * v[6] / ntok
                avg_abs_adv = v[9] / nex
                avg_rw = v[10] / nex
                avg_raw_sc = v[11] / nex
                pos_frac = v[12] / nex
                cur_lr = float(max(g["lr"] for g in optimizer.param_groups))
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                elapsed_min = (time.time() - t_start) / 60.0

                if rank == 0:
                    rec = {
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "model_tag": args.model_tag,
                        "mini_epoch": mep,
                        "step": global_opt_step,
                        "total_steps": total_opt_steps,
                        "mean_reward": round(avg_rw, 5),
                        "mean_raw_score": round(avg_raw_sc, 5),
                        "pos_adv_frac": round(pos_frac, 4),
                        "loss": round(avg_loss, 5),
                        "pg_loss": round(avg_pg, 5),
                        "kl_k3": round(avg_kl, 5),
                        "entropy": round(avg_ent, 4),
                        "mean_ratio": round(avg_ratio, 4),
                        "clip_low_pct": round(cl_pct, 2),
                        "clip_high_pct": round(ch_pct, 2),
                        "mean_abs_adv": round(avg_abs_adv, 3),
                        "grad_norm": round(grad_norm, 3) if math.isfinite(grad_norm) else -1.0,
                        "lr_llm": cur_lr,
                        "resp_tok_per_ex": round(ntok / nex, 1),
                        "peak_vram_gb": round(peak_gb, 2),
                        "elapsed_min": round(elapsed_min, 2),
                    }
                    rec["round"] = int(args.round_idx)
                    rec["global_step"] = int(args.step_offset) + int(global_opt_step)
                    rec["pos_nll_loss"] = round(v[13] / ntok, 5)
                    line_s = json.dumps(rec, ensure_ascii=False) + "\n"
                    with metrics_path.open("a", encoding="utf-8") as mf:
                        mf.write(line_s)
                    with perm_metrics_path.open("a", encoding="utf-8") as pmf:
                        pmf.write(line_s)
                    if args.round_idx > 0:
                        with unified_curve_path.open("a", encoding="utf-8") as ucf:
                            ucf.write(line_s)
                    if (
                        global_opt_step == 1
                        or (global_opt_step % args.log_every == 0)
                        or (mb_i + 1 == len(sched))
                    ):
                        print(
                            f"[rl-grpo][{args.model_tag}] mep={mep}/{args.mini_epochs} step={global_opt_step}/{total_opt_steps} "
                            f"rw={avg_rw:.4f} sc={avg_raw_sc:.4f} loss={avg_loss:+.4f} pg={avg_pg:+.4f} kl={avg_kl:.4f} ent={avg_ent:.3f} "
                            f"ratio={avg_ratio:.3f} clip=[{cl_pct:.1f}%,{ch_pct:.1f}%] gnorm={grad_norm:.2f} "
                            f"lr={cur_lr:.2e} peak={peak_gb:.1f}GB t={elapsed_min:.1f}m",
                            flush=True,
                        )
                step_acc = [0.0] * 14
                time.time()

        ep_t = torch.tensor(ep_acc, device=device, dtype=torch.float64)
        dist.all_reduce(ep_t, op=dist.ReduceOp.SUM)
        ev = [float(x) for x in ep_t.tolist()]
        entok = max(ev[7], 1.0)
        enex = max(ev[8], 1.0)
        mep_info = {
            "mini_epoch": mep,
            "avg_reward": round(ev[10] / enex, 5),
            "avg_raw_score": round(ev[11] / enex, 5),
            "avg_loss": round(ev[0] / enex, 5),
            "avg_pg_loss": round(ev[1] / entok, 5),
            "avg_kl_k3": round(ev[2] / entok, 5),
            "avg_entropy": round(ev[3] / entok, 4),
            "avg_ratio": round(ev[4] / entok, 4),
            "clip_low_pct": round(100.0 * ev[5] / entok, 2),
            "clip_high_pct": round(100.0 * ev[6] / entok, 2),
            "resp_tokens_global": int(ev[7]),
            "duration_min": round((time.time() - t_ep) / 60.0, 2),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024**3), 2),
        }
        mep_summaries.append(mep_info)
        if rank == 0:
            print(
                f"[rl-grpo][{args.model_tag}] === MINI-EPOCH {mep}/{args.mini_epochs} DONE: {json.dumps(mep_info)} ===",
                flush=True,
            )

    if not args.no_save:
        del optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()
        summary_payload = {
            "model_tag": args.model_tag,
            "init_model": args.init_model,
            "data_jsonl": args.data_jsonl,
            "algorithm": "Dr.GRPO + DAPO Clip-Higher + Schulman k3 KL (Full-Param FSDP)",
            "full_parameter_rl": True,
            "lora": False,
            "mini_epochs": args.mini_epochs,
            "total_opt_steps": global_opt_step,
            "effective_batch_size": world_size * args.grad_accum,
            "clip_low": args.clip_low,
            "clip_high": args.clip_high,
            "beta_kl": args.beta_kl,
            "dr_grpo_ref_len": args.dr_grpo_ref_len,
            "lr_llm": args.lr_llm,
            "lr_merger": args.lr_merger,
            "lr_vit": args.lr_vit,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "mini_epoch_summaries": mep_summaries,
            "total_elapsed_min": round((time.time() - t_start) / 60.0, 2),
        }
        sft_mod.save_hf_checkpoint_from_fsdp(
            model=model,
            orig_base_model=base_model,
            init_model_dir=Path(args.init_model),
            out_dir=out_root,
            rank=rank,
            train_summary=summary_payload,
        )

    torch.cuda.synchronize()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
