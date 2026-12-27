from __future__ import annotations

import argparse
import functools
import gc
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.distributed.fsdp import (
    FullStateDictConfig,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.checkpoint import checkpoint
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5VisionBlock,
)

Image.MAX_IMAGE_PIXELS = None


def _sanitize_non_assistant_text(text: str) -> str:
    """Prevent accidental literal ChatML markers inside user/system text from colliding with loss masks."""
    if "<|im_start|>" in text:
        text = text.replace("<|im_start|>", "< |im_start| >")
    if "<|im_end|>" in text:
        text = text.replace("<|im_end|>", "< |im_end| >")
    return text


def _load_and_resize_image(path: Path, max_pixels: int, min_dim: int = 28) -> Image.Image:
    with Image.open(path) as im:
        img = im.convert("RGB")
    w, h = img.size
    if w * h > max_pixels:
        scale = math.sqrt(float(max_pixels) / float(w * h))
        nw = max(min_dim, int(round(w * scale)))
        nh = max(min_dim, int(round(h * scale)))
        img = img.resize((nw, nh), Image.LANCZOS)
        w, h = img.size
    if w < min_dim or h < min_dim:
        scale = max(float(min_dim) / max(w, 1), float(min_dim) / max(h, 1))
        img = img.resize(
            (max(min_dim, int(math.ceil(w * scale))), max(min_dim, int(math.ceil(h * scale)))),
            Image.LANCZOS,
        )
    return img


def _build_template_messages_and_img_paths(
    raw_messages: List[Dict[str, Any]], data_dir: Path
) -> Tuple[List[Dict[str, Any]], List[Path]]:
    clean_msgs: List[Dict[str, Any]] = []
    img_paths: List[Path] = []
    for m in raw_messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        new_m: Dict[str, Any] = {"role": role}
        if isinstance(content, str):
            new_m["content"] = _sanitize_non_assistant_text(content) if role != "assistant" else content
        elif isinstance(content, list):
            parts = []
            for p in content:
                if not isinstance(p, dict):
                    continue
                ptype = p.get("type")
                if ptype == "text":
                    t = str(p.get("text", ""))
                    parts.append(
                        {
                            "type": "text",
                            "text": _sanitize_non_assistant_text(t) if role != "assistant" else t,
                        }
                    )
                elif ptype in ("image", "image_url"):
                    rel = p.get("image_path") or p.get("image") or (p.get("image_url") or {}).get("url")
                    if rel:
                        ip = Path(rel)
                        if not ip.is_absolute():
                            ip = data_dir / rel
                        img_paths.append(ip)
                        parts.append({"type": "image"})
            new_m["content"] = parts
        else:
            new_m["content"] = str(content)
        if role == "assistant" and m.get("reasoning_content"):
            new_m["reasoning_content"] = str(m["reasoning_content"])
        clean_msgs.append(new_m)
    return clean_msgs, img_paths


def _mask_assistant_labels(
    input_ids_1d: List[int],
    asst_hdr: List[int],
    im_end_id: int,
    last_turn_only: bool = False,
    think_open_ids: Optional[List[int]] = None,
) -> Tuple[List[int], int]:
    """Supervise assistant reply tokens through `<|im_end|>` inclusive.

    When `last_turn_only=True`:
      - Supervises EXCLUSIVELY the final assistant turn (matching vLLM inference prefix).
      - Starts loss strictly AFTER `<think>\n` so the first supervised token aligns 1:1
        with `add_generation_prompt=True` on Qwen3.5-9B.
    """
    n = len(input_ids_1d)
    hlen = len(asst_hdr)
    starts: List[int] = []
    i = 0
    while i <= n - hlen:
        if input_ids_1d[i : i + hlen] == asst_hdr:
            starts.append(i + hlen)
            i += hlen
        else:
            i += 1
    labels = [-100] * n
    if not starts:
        return labels, 0
    target_starts = [starts[-1]] if last_turn_only else starts
    tlen = len(think_open_ids) if think_open_ids else 0
    for st in target_starts:
        j = st
        if last_turn_only and tlen > 0 and input_ids_1d[j : j + tlen] == think_open_ids:
            j += tlen
        while j < n:
            labels[j] = input_ids_1d[j]
            if input_ids_1d[j] == im_end_id:
                break
            j += 1
    return labels, len(target_starts)


def prepare_example_tensors(
    row: Dict[str, Any],
    data_dir: Path,
    processor: Any,
    ct_kwargs: Dict[str, Any],
    asst_hdr: List[int],
    im_end_id: int,
    vision_end_id: int,
    cutoff_len: int,
    max_pixels: int,
    last_turn_only: bool = False,
    think_open_ids: Optional[List[int]] = None,
) -> Optional[Dict[str, Any]]:
    """Tokenize one multimodal or text example with exact assistant-only labels and image-safe truncation."""
    clean_msgs, img_paths = _build_template_messages_and_img_paths(row["messages"], data_dir)
    text = processor.apply_chat_template(
        clean_msgs, tokenize=False, add_generation_prompt=False, **ct_kwargs
    )
    has_images = len(img_paths) > 0

    if not has_images:
        batch = processor(text=[text], return_tensors="pt")
        ids = batch["input_ids"][0].tolist()
        labels, n_spans = _mask_assistant_labels(
            ids, asst_hdr, im_end_id, last_turn_only=last_turn_only, think_open_ids=think_open_ids
        )
        if len(ids) > cutoff_len:
            ids = ids[:cutoff_len]
            labels = labels[:cutoff_len]
            batch["input_ids"] = batch["input_ids"][:, :cutoff_len].contiguous()
            batch["attention_mask"] = batch["attention_mask"][:, :cutoff_len].contiguous()
            if "mm_token_type_ids" in batch and batch["mm_token_type_ids"] is not None:
                batch["mm_token_type_ids"] = batch["mm_token_type_ids"][:, :cutoff_len].contiguous()
        valid_tok = sum(1 for x in labels[1:] if x != -100)
        if valid_tok < 4:
            return None
        batch["labels"] = torch.tensor([labels], dtype=torch.long)
        return {
            "batch": batch,
            "seq_len": len(ids),
            "valid_tok": valid_tok,
            "n_spans": n_spans,
            "has_images": False,
        }

    # Multimodal path: adaptively cap image pixels if needed so ALL vision spans stay safely < cutoff_len
    pixel_budgets = [max_pixels]
    for b in (786_432, 524_288, 327_680, 196_608):
        if b < max_pixels:
            pixel_budgets.append(b)

    batch = None
    ids: List[int] = []
    labels: List[int] = []
    n_spans = 0
    for px_cap in pixel_budgets:
        pil_imgs = [_load_and_resize_image(ip, max_pixels=px_cap) for ip in img_paths]
        cand = processor(text=[text], images=pil_imgs, return_tensors="pt")
        c_ids = cand["input_ids"][0].tolist()
        c_labels, c_spans = _mask_assistant_labels(
            c_ids, asst_hdr, im_end_id, last_turn_only=last_turn_only, think_open_ids=think_open_ids
        )
        if len(c_ids) <= cutoff_len:
            batch, ids, labels, n_spans = cand, c_ids, c_labels, c_spans
            break
        # Check whether last <|vision_end|> is safely inside cutoff_len so slicing NEVER cuts image tokens
        last_vis_end = -1
        for idx_tok in range(len(c_ids) - 1, -1, -1):
            if c_ids[idx_tok] == vision_end_id:
                last_vis_end = idx_tok
                break
        if last_vis_end < cutoff_len - 32:
            c_ids_t = c_ids[:cutoff_len]
            c_labels_t = c_labels[:cutoff_len]
            if sum(1 for x in c_labels_t[1:] if x != -100) >= 8:
                cand["input_ids"] = cand["input_ids"][:, :cutoff_len].contiguous()
                cand["attention_mask"] = cand["attention_mask"][:, :cutoff_len].contiguous()
                if "mm_token_type_ids" in cand and cand["mm_token_type_ids"] is not None:
                    cand["mm_token_type_ids"] = cand["mm_token_type_ids"][:, :cutoff_len].contiguous()
                batch, ids, labels, n_spans = cand, c_ids_t, c_labels_t, c_spans
                break

    if batch is None:
        return None
    valid_tok = sum(1 for x in labels[1:] if x != -100)
    if valid_tok < 4:
        return None
    batch["labels"] = torch.tensor([labels], dtype=torch.long)
    return {
        "batch": batch,
        "seq_len": len(ids),
        "valid_tok": valid_tok,
        "n_spans": n_spans,
        "has_images": True,
    }


def _chunked_linear_ce_sum(
    h_chunk: torch.Tensor, lm_weight: torch.Tensor, l_chunk: torch.Tensor
) -> torch.Tensor:
    logits = F.linear(h_chunk, lm_weight)
    return F.cross_entropy(logits.float(), l_chunk, reduction="sum")


class SFTModelWrapper(nn.Module):
    """Thin wrapper around Qwen3_5ForConditionalGeneration with chunked active-token LM-head CE."""

    def __init__(self, base_model: Qwen3_5ForConditionalGeneration, ce_chunk_size: int = 512):
        super().__init__()
        self.base_model = base_model
        self.ce_chunk_size = int(ce_chunk_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        mm_token_type_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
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
        n_valid = valid_mask.sum()
        if int(n_valid.item()) == 0:
            zero_loss = hidden.sum() * 0.0
            return zero_loss, n_valid

        vh = shift_hidden[valid_mask]  # [N_valid, H]
        vl = shift_labels[valid_mask]  # [N_valid]
        lm_w = self.base_model.lm_head.weight

        total_n = vh.shape[0]
        loss_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
        cs = self.ce_chunk_size
        for s in range(0, total_n, cs):
            e = min(s + cs, total_n)
            hc = vh[s:e]
            lc = vl[s:e]
            if self.training and torch.is_grad_enabled():
                chunk_loss = checkpoint(_chunked_linear_ce_sum, hc, lm_w, lc, use_reentrant=False)
            else:
                chunk_loss = _chunked_linear_ce_sum(hc, lm_w, lc)
            loss_sum = loss_sum + chunk_loss

        mean_loss = loss_sum / float(total_n)
        return mean_loss, n_valid


def build_param_groups(
    model: nn.Module,
    lr_llm: float,
    lr_merger: float,
    lr_vit: float,
    weight_decay: float = 0.01,
) -> List[Dict[str, Any]]:
    buckets: Dict[Tuple[str, bool], List[nn.Parameter]] = {
        ("vit", True): [],
        ("vit", False): [],
        ("merger", True): [],
        ("merger", False): [],
        ("llm", True): [],
        ("llm", False): [],
    }
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "visual" in name and "merger" in name:
            b = "merger"
        elif "visual" in name:
            b = "vit"
        else:
            b = "llm"
        no_decay = (param.ndim < 2) or ("norm" in name.lower()) or name.endswith(".bias")
        buckets[(b, not no_decay)].append(param)

    lr_map = {"vit": lr_vit, "merger": lr_merger, "llm": lr_llm}
    groups: List[Dict[str, Any]] = []
    for (b, decay), params in buckets.items():
        if params:
            groups.append(
                {
                    "params": params,
                    "lr": lr_map[b],
                    "weight_decay": weight_decay if decay else 0.0,
                    "group_name": f"{b}_{'wd' if decay else 'nowd'}",
                }
            )
    return groups


def build_epoch_schedule(
    mm_meta: List[Tuple[int, int]],
    txt_meta: List[Tuple[int, int]],
    world_size: int,
    grad_accum: int,
    seed: int,
) -> List[Tuple[str, List[int]]]:
    """Build modality-synchronized, length-bucketed 8-rank micro-batches for one epoch.

    Guarantees:
    1. Every global micro-batch has homogeneous modality across all `world_size` ranks (0% VisionBlock deadlock).
    2. Within each micro-batch, all `world_size` items have similar sequence length (minimizes sync barrier idle).
    3. Multimodal & text micro-batches are proportionally interleaved so every `grad_accum` window gets >=1 MM batch.
    """
    rng = random.Random(seed)

    def _make_groups(meta: List[Tuple[int, int]]) -> List[List[int]]:
        if not meta:
            return []
        noisy = [(idx, est_len + rng.randint(-600, 600)) for idx, est_len in meta]
        noisy.sort(key=lambda x: x[1])
        ordered = [idx for idx, _ in noisy]
        rem = len(ordered) % world_size
        if rem != 0:
            pad = world_size - rem
            ordered.extend(ordered[:pad])
        groups = [ordered[i : i + world_size] for i in range(0, len(ordered), world_size)]
        rng.shuffle(groups)
        # Shuffle rank assignment within each group
        for g in groups:
            rng.shuffle(g)
        return groups

    mm_groups = _make_groups(mm_meta)
    txt_groups = _make_groups(txt_meta)

    # Interleave proportionally (Bresenham) so every grad_accum window contains >=1 MM batch
    total = len(mm_groups) + len(txt_groups)
    # Trim or pad so total is a clean multiple of grad_accum (every opt step is full grad_accum)
    if total % grad_accum != 0:
        need = grad_accum - (total % grad_accum)
        for k in range(need):
            if k % 2 == 0 and mm_groups:
                mm_groups.append(mm_groups[k % len(mm_groups)])
            elif txt_groups:
                txt_groups.append(txt_groups[k % len(txt_groups)])
    total = len(mm_groups) + len(txt_groups)

    schedule: List[Tuple[str, List[int]]] = []
    mi = 0
    ti = 0
    n_mm = len(mm_groups)
    n_txt = len(txt_groups)
    for step in range(total):
        target_mm = int(round((step + 1) * n_mm / max(total, 1)))
        if mi < n_mm and (mi < target_mm or ti >= n_txt):
            schedule.append(("mm", mm_groups[mi]))
            mi += 1
        else:
            schedule.append(("txt", txt_groups[ti]))
            ti += 1
    if n_mm > 0 and grad_accum > 1:
        for w0 in range(0, len(schedule), grad_accum):
            win = schedule[w0 : w0 + grad_accum]
            assert any(m == "mm" for m, _ in win), f"Window {w0 // grad_accum} has 0 multimodal batches!"
    return schedule


def save_hf_checkpoint_from_fsdp(
    model: FSDP,
    orig_base_model: Qwen3_5ForConditionalGeneration,
    init_model_dir: Path,
    out_dir: Path,
    rank: int,
    train_summary: Dict[str, Any],
):
    cfg_sd = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, cfg_sd):
        full_sd = model.state_dict()

    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        base_sd: Dict[str, torch.Tensor] = {}
        for k, v in full_sd.items():
            bk = k[len("base_model.") :] if k.startswith("base_model.") else k
            base_sd[bk] = (
                v.detach().to(dtype=torch.bfloat16).cpu() if v.is_floating_point() else v.detach().cpu()
            )
        del full_sd
        gc.collect()

        orig_base_model.save_pretrained(
            str(out_dir),
            state_dict=base_sd,
            safe_serialization=True,
            max_shard_size="5GB",
        )
        del base_sd
        gc.collect()

        # Only copy inference assets, even if the model directory contains local settings.
        assets = (
            "LICENSE",
            "config.json",
            "generation_config.json",
            "chat_template.jinja",
            "merges.txt",
            "vocab.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "preprocessor_config.json",
            "processor_config.json",
            "video_preprocessor_config.json",
        )
        for name in assets:
            src = init_model_dir / name
            if src.is_file():
                shutil.copy2(src, out_dir / name)

        (out_dir / "train_summary.json").write_text(
            json.dumps(train_summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (out_dir / "_COMPLETE").write_text(
            f"completed_at={time.strftime('%Y-%m-%d %H:%M:%S')}\n", encoding="utf-8"
        )
        print(f"[sft] SAVED full HF checkpoint -> {out_dir}", flush=True)


def run_dataset_dry_run(args: argparse.Namespace):
    """Pure-CPU verification across 100% of dataset examples (no GPU touched)."""
    t0 = time.time()
    data_file = Path(args.data_jsonl)
    data_dir = data_file.parent
    rows = [json.loads(l) for l in data_file.open(encoding="utf-8") if l.strip()]
    processor = AutoProcessor.from_pretrained(args.init_model)
    ct_kwargs = {"enable_thinking": True}
    asst_hdr = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    im_end_id = processor.tokenizer.encode("<|im_end|>", add_special_tokens=False)[0]
    vision_end_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    think_open_ids = processor.tokenizer.encode("<think>\n", add_special_tokens=False)
    img_pad_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")

    print(
        f"[dry-run] model={args.model_tag} ct_kwargs={ct_kwargs} total_rows={len(rows)} "
        f"cutoff={args.cutoff_len} max_pixels={args.max_pixels}",
        flush=True,
    )
    ok_mm, ok_txt, dropped, span_mismatch, img_tok_mismatch = 0, 0, 0, 0, 0
    seq_lens, valid_toks = [], []

    limit = args.dry_run_limit if args.dry_run_limit > 0 else len(rows)
    for i, r in enumerate(rows[:limit]):
        expected_asst = (
            1 if args.last_turn_only else sum(1 for m in r["messages"] if m.get("role") == "assistant")
        )
        item = prepare_example_tensors(
            row=r,
            data_dir=data_dir,
            processor=processor,
            ct_kwargs=ct_kwargs,
            asst_hdr=asst_hdr,
            im_end_id=im_end_id,
            vision_end_id=vision_end_id,
            cutoff_len=args.cutoff_len,
            max_pixels=args.max_pixels,
            last_turn_only=args.last_turn_only,
            think_open_ids=think_open_ids,
        )
        if item is None:
            dropped += 1
            continue
        if item["n_spans"] != expected_asst:
            span_mismatch += 1
        if item["has_images"]:
            ok_mm += 1
            n_pad = int((item["batch"]["input_ids"] == img_pad_id).sum().item())
            grid = item["batch"]["image_grid_thw"]
            expected_pad = int((grid[:, 0] * grid[:, 1] * grid[:, 2] // 4).sum().item())
            if n_pad != expected_pad:
                img_tok_mismatch += 1
        else:
            ok_txt += 1
        seq_lens.append(item["seq_len"])
        valid_toks.append(item["valid_tok"])
        if (i + 1) % 500 == 0:
            print(
                f"  [dry-run] checked {i + 1}/{limit} (mm={ok_mm} txt={ok_txt} drop={dropped} t={time.time() - t0:.1f}s)",
                flush=True,
            )

    seq_lens.sort()
    n = len(seq_lens)
    print(
        f"[dry-run] DONE in {time.time() - t0:.1f}s | checked={limit} ok_mm={ok_mm} ok_txt={ok_txt} "
        f"dropped={dropped} span_mismatch={span_mismatch} img_tok_mismatch={img_tok_mismatch} | "
        f"seq p50={seq_lens[n // 2]} p95={seq_lens[int(n * 0.95)]} max={seq_lens[-1]} | "
        f"total_valid_asst_tok={sum(valid_toks):,} (mean={sum(valid_toks) / max(n, 1):.0f})",
        flush=True,
    )
    assert img_tok_mismatch == 0, f"Image token mismatch found: {img_tok_mismatch}"
    assert span_mismatch == 0, f"Assistant span mismatch found: {span_mismatch}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-model", required=True)
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--data-jsonl", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--save-epochs", type=str, default="5")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--cutoff-len", type=int, default=16384)
    ap.add_argument("--max-pixels", type=int, default=1572864)
    ap.add_argument("--ce-chunk-size", type=int, default=512)
    ap.add_argument("--lr-llm", type=float, default=1.0e-5)
    ap.add_argument("--lr-merger", type=float, default=1.0e-5)
    ap.add_argument("--lr-vit", type=float, default=2.0e-6)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--attn-impl", type=str, default="sdpa")
    ap.add_argument(
        "--last-turn-only",
        action="store_true",
        help="Supervise strictly final assistant turn after <think>\n",
    )
    ap.add_argument("--dry-run-dataset", action="store_true")
    ap.add_argument("--dry-run-limit", type=int, default=0)
    args = ap.parse_args()

    if args.dry_run_dataset:
        run_dataset_dry_run(args)
        return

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
    out_root = Path(args.out_dir)
    if rank == 0:
        out_root.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    save_epochs = sorted({int(x.strip()) for x in args.save_epochs.split(",") if x.strip()})
    data_file = Path(args.data_jsonl)
    data_dir = data_file.parent
    rows = [json.loads(l) for l in data_file.open(encoding="utf-8") if l.strip()]

    processor = AutoProcessor.from_pretrained(args.init_model)
    ct_kwargs = {"enable_thinking": True}
    asst_hdr = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    im_end_id = processor.tokenizer.encode("<|im_end|>", add_special_tokens=False)[0]
    vision_end_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    think_open_ids = processor.tokenizer.encode("<think>\n", add_special_tokens=False)

    # Build fast modality & estimated-length index for modality-synchronized length bucketing
    mm_meta: List[Tuple[int, int]] = []
    txt_meta: List[Tuple[int, int]] = []
    for idx, r in enumerate(rows):
        n_img = 0
        chars = 0
        for m in r["messages"]:
            c = m.get("content")
            if isinstance(c, str):
                chars += len(c)
            elif isinstance(c, list):
                for p in c:
                    if isinstance(p, dict):
                        if p.get("type") == "text":
                            chars += len(str(p.get("text", "")))
                        elif p.get("type") in ("image", "image_url"):
                            n_img += 1
            if m.get("reasoning_content"):
                chars += len(str(m["reasoning_content"]))
        est_len = min(args.cutoff_len, int(chars / 3.5 + n_img * 800))
        if n_img > 0:
            mm_meta.append((idx, est_len))
        else:
            txt_meta.append((idx, est_len))

    # Build full 5-epoch schedule deterministically on all ranks so total_opt_steps is exact
    epoch_schedules = [
        build_epoch_schedule(mm_meta, txt_meta, world_size, args.grad_accum, seed=args.seed + ep * 1009)
        for ep in range(1, args.epochs + 1)
    ]
    steps_per_epoch = [len(s) // args.grad_accum for s in epoch_schedules]
    total_opt_steps = sum(steps_per_epoch)
    warmup_steps = max(5, int(total_opt_steps * args.warmup_frac))

    if rank == 0:
        print(
            f"[sft] START full-parameter FSDP SFT | model={args.model_tag} init={args.init_model}\n"
            f"  world_size={world_size} grad_accum={args.grad_accum} eff_bs={world_size * args.grad_accum}\n"
            f"  dataset={len(rows)} (mm={len(mm_meta)} txt={len(txt_meta)}) epochs={args.epochs} save_epochs={save_epochs}\n"
            f"  total_opt_steps={total_opt_steps} ({steps_per_epoch[0]}/ep) warmup={warmup_steps} cutoff={args.cutoff_len}\n"
            f"  lr_llm={args.lr_llm:.2e} lr_merger={args.lr_merger:.2e} lr_vit={args.lr_vit:.2e} ct_kwargs={ct_kwargs}",
            flush=True,
        )

    # Load model on CPU in bf16 first (fast disk read), then promote to fp32 master params right before FSDP shard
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

    wrapper = SFTModelWrapper(base_model, ce_chunk_size=args.ce_chunk_size)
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
            f"[sft] FSDP FULL_SHARD ready in {time.time() - t_load:.1f}s | "
            f"params={total_params / 1e9:.2f}B (100% trainable={trainable_params / 1e9:.2f}B) | "
            f"gpu0_alloc={alloc_gb:.2f} GB",
            flush=True,
        )

    param_groups = build_param_groups(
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
    metrics_path = out_root / "train_metrics.jsonl"

    model.train()
    optimizer.zero_grad(set_to_none=True)

    global_opt_step = 0
    epoch_summaries: List[Dict[str, Any]] = []
    # Safe fallback indices per modality in case any single item returns None after truncation
    fallback_mm_idx = mm_meta[0][0]
    fallback_txt_idx = txt_meta[0][0]

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        sched = epoch_schedules[ep - 1]
        ep_loss_sum = 0.0
        ep_loss_cnt = 0
        ep_tokens_local = 0
        win_loss_sum = 0.0
        win_loss_cnt = 0
        win_tokens_local = 0
        t_win = time.time()

        for mb_i, (modality, rank_indices) in enumerate(sched):
            my_idx = rank_indices[rank]
            item = prepare_example_tensors(
                row=rows[my_idx],
                data_dir=data_dir,
                processor=processor,
                ct_kwargs=ct_kwargs,
                asst_hdr=asst_hdr,
                im_end_id=im_end_id,
                vision_end_id=vision_end_id,
                cutoff_len=args.cutoff_len,
                max_pixels=args.max_pixels,
                last_turn_only=args.last_turn_only,
                think_open_ids=think_open_ids,
            )
            if item is None:
                fb_idx = fallback_mm_idx if modality == "mm" else fallback_txt_idx
                item = prepare_example_tensors(
                    row=rows[fb_idx],
                    data_dir=data_dir,
                    processor=processor,
                    ct_kwargs=ct_kwargs,
                    asst_hdr=asst_hdr,
                    im_end_id=im_end_id,
                    vision_end_id=vision_end_id,
                    cutoff_len=args.cutoff_len,
                    max_pixels=args.max_pixels,
                    last_turn_only=args.last_turn_only,
                    think_open_ids=think_open_ids,
                )
            assert item is not None, f"Fallback item failed for modality={modality}"

            b = item["batch"]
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

            is_sync_step = (mb_i + 1) % args.grad_accum == 0
            loss, n_valid = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                pixel_values=pv,
                image_grid_thw=gthw,
                mm_token_type_ids=mm_tt,
            )
            (loss / float(args.grad_accum)).backward()

            lv = float(loss.detach().item())
            ep_loss_sum += lv
            ep_loss_cnt += 1
            win_loss_sum += lv
            win_loss_cnt += 1
            ep_tokens_local += int(input_ids.numel())
            win_tokens_local += int(input_ids.numel())

            if is_sync_step:
                grad_norm = float(model.clip_grad_norm_(args.max_grad_norm).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1

                if (
                    global_opt_step == 1
                    or (global_opt_step % args.log_every == 0)
                    or (mb_i + 1 == len(sched))
                ):
                    stat_t = torch.tensor(
                        [win_loss_sum, float(win_loss_cnt), float(win_tokens_local)],
                        device=device,
                        dtype=torch.float64,
                    )
                    dist.all_reduce(stat_t, op=dist.ReduceOp.SUM)
                    avg_loss = float(stat_t[0].item() / max(stat_t[1].item(), 1.0))
                    tot_toks = float(stat_t[2].item())
                    dt = max(time.time() - t_win, 1e-3)
                    tps = tot_toks / dt
                    cur_lr = float(max(g["lr"] for g in optimizer.param_groups))
                    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                    elapsed_min = (time.time() - t_start) / 60.0
                    eta_min = (
                        elapsed_min * max(0, total_opt_steps - global_opt_step) / max(global_opt_step, 1)
                    )

                    if rank == 0:
                        rec = {
                            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "epoch": ep,
                            "step": global_opt_step,
                            "total_steps": total_opt_steps,
                            "loss": round(avg_loss, 4),
                            "grad_norm": round(grad_norm, 3),
                            "lr_llm": cur_lr,
                            "tok_per_sec_global": round(tps, 1),
                            "peak_vram_gb": round(peak_gb, 2),
                            "elapsed_min": round(elapsed_min, 1),
                            "eta_min": round(eta_min, 1),
                        }
                        with metrics_path.open("a", encoding="utf-8") as mf:
                            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        print(
                            f"[sft][{args.model_tag}] ep={ep}/{args.epochs} step={global_opt_step}/{total_opt_steps} "
                            f"loss={avg_loss:.4f} gnorm={grad_norm:.2f} lr={cur_lr:.2e} "
                            f"tok/s={tps:.0f} peak={peak_gb:.1f}GB elapsed={elapsed_min:.1f}m eta={eta_min:.1f}m",
                            flush=True,
                        )
                    win_loss_sum = 0.0
                    win_loss_cnt = 0
                    win_tokens_local = 0
                    t_win = time.time()

        ep_t = torch.tensor(
            [ep_loss_sum, float(ep_loss_cnt), float(ep_tokens_local)], device=device, dtype=torch.float64
        )
        dist.all_reduce(ep_t, op=dist.ReduceOp.SUM)
        ep_avg_loss = float(ep_t[0].item() / max(ep_t[1].item(), 1.0))
        ep_dur_min = (time.time() - t_ep) / 60.0
        ep_info = {
            "epoch": ep,
            "avg_loss": round(ep_avg_loss, 4),
            "global_tokens": int(ep_t[2].item()),
            "duration_min": round(ep_dur_min, 2),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024**3), 2),
        }
        epoch_summaries.append(ep_info)
        if rank == 0:
            print(
                f"[sft][{args.model_tag}] === EPOCH {ep}/{args.epochs} DONE: {json.dumps(ep_info)} ===",
                flush=True,
            )

        if ep in save_epochs:
            ckpt_dir = out_root / f"epoch_{ep}"
            summary_payload = {
                "model_tag": args.model_tag,
                "init_model": args.init_model,
                "data_jsonl": args.data_jsonl,
                "full_parameter_sft": True,
                "lora": False,
                "saved_epoch": ep,
                "total_epochs": args.epochs,
                "total_opt_steps": global_opt_step,
                "effective_batch_size": world_size * args.grad_accum,
                "cutoff_len": args.cutoff_len,
                "max_pixels": args.max_pixels,
                "lr_llm": args.lr_llm,
                "lr_merger": args.lr_merger,
                "lr_vit": args.lr_vit,
                "total_params": total_params,
                "trainable_params": trainable_params,
                "epochs": epoch_summaries,
                "total_elapsed_min": round((time.time() - t_start) / 60.0, 2),
            }
            if ep == args.epochs:
                del optimizer, scheduler
                gc.collect()
                torch.cuda.empty_cache()
            save_hf_checkpoint_from_fsdp(
                model=model,
                orig_base_model=base_model,
                init_model_dir=Path(args.init_model),
                out_dir=ckpt_dir,
                rank=rank,
                train_summary=summary_payload,
            )
            dist.barrier()

    torch.cuda.synchronize()
    dist.barrier()
    if rank == 0:
        print(
            f"[sft][{args.model_tag}] ALL {args.epochs} EPOCHS COMPLETE in {(time.time() - t_start) / 60.0:.1f} min!",
            flush=True,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
