from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _has_degenerate_loop(text: str, min_seg: int = 80, max_repeats: int = 5) -> bool:
    if not text or len(text) < min_seg * max_repeats:
        return False
    seen: Dict[str, int] = {}
    step = max(20, min_seg // 2)
    for i in range(0, len(text) - min_seg + 1, step):
        seg = text[i : i + min_seg]
        if len(set(seg)) > 8:
            seen[seg] = seen.get(seg, 0) + 1
            if seen[seg] >= max_repeats:
                return True
    return False


def compute_verifiable_reward(rec: Dict[str, Any]) -> Tuple[float, str, bool]:
    """Return `(reward, tag, is_strict_verified_high)` strictly from verifiable execution outputs."""
    dom = str(rec.get("domain") or "")
    src = str(rec.get("source") or "")
    score = float(rec.get("score") or 0.0)
    se = rec.get("solver_example") or {}
    ev = se.get("eval_summary") or {}
    tmeta = se.get("turn_meta") or []
    any_clean_exec = any(tm.get("exit_code") == 0 for tm in tmeta if isinstance(tm, dict))
    err_str = " ".join(
        str(ev.get(k) or "").strip() for k in ("err", "error", "reason", "detail") if ev.get(k)
    ).lower()

    if dom == "chart":
        exec_ok = bool(ev.get("exec_ok", score > 0.0))
        if (not exec_ok) or score <= 0.0:
            return -0.10, "chart_fail_or_blank", False
        ll = float(ev.get("low_level_avg", score))
        ssim = max(0.0, min(1.0, float(ev.get("ssim", 0.0))))
        bd = ev.get("low_level_breakdown") or {}
        if isinstance(bd, dict) and ("chart_type" in bd or "color" in bd):
            ct = float(bd.get("chart_type", ll))
            col = float(bd.get("color", ll))
            struct_min = min(ct, col)
            rw = 0.65 * ll + 0.25 * struct_min + 0.10 * ssim
            is_high = (ll >= 0.85) and (ct >= 0.80) and (col >= 0.75)
            tag = (
                "chart_struct_high"
                if is_high
                else ("chart_ct_col_zero" if struct_min < 0.05 else "chart_struct_mid")
            )
            return round(min(1.0, max(0.0, rw)), 4), tag, is_high
        # Fallback if breakdown absent
        rw = 0.88 * ll + 0.12 * ssim
        return round(min(1.0, max(0.0, rw)), 4), "chart_fallback", (ll >= 0.88)

    if dom == "scientific_pipeline":
        if score >= 0.99:
            return 1.00, "full_pass", True
        is_missing = any(
            k in err_str
            for k in ("missing", "not_found", "not found", "no such file", "no_file", "file_missing")
        )
        has_artifact = (not is_missing) and (
            score > 0.0
            or (err_str == "" and ev.get("passed") is False)
            or bool(ev.get("file_exists"))
            or bool(ev.get("produced"))
            or any(k in err_str for k in ("bad_csv", "metric", "row_mismatch", "missing_cols"))
            or any(k in ev for k in ("value", "r2", "auc", "f1", "acc"))
        )
        if has_artifact:
            return round(min(0.60, 0.25 + 0.35 * max(0.0, score)), 4), "artifact_produced_partial", False
        if any_clean_exec:
            return 0.05, "clean_exec_no_artifact", False
        return -0.05, "crash_no_artifact", False

    if dom == "image_qa":
        if score >= 0.99:
            return 1.00, "exact_mcq", True
        pred = str(ev.get("pred") or "").strip()
        if not pred:
            return -0.10, "empty_or_no_commit", False
        return 0.00, "wrong_option", False

    if dom == "math_opt":
        if score >= 0.99:
            return 1.00, "exact_opt", True
        if any_clean_exec:
            return 0.08, "clean_exec_wrong_val", False
        return 0.00, "crash_or_empty", False

    if dom == "stateful_script":
        if score >= 0.99:
            return 1.00, "stateful_full_pass", True
        # stateful_mini is crisp binary 0/1; AppWorld needs anti-no-op threshold (>=0.50 ratio)
        if src.startswith("stateful_mini_"):
            return (0.00 if any_clean_exec else -0.05), "mini_fail", False
        n_tests = int(ev.get("num_tests") or 0)
        passed = int(ev.get("passed") or 0)
        exec_err = ev.get("exec_err")
        clean_run = exec_err is None or str(exec_err).strip() == ""
        if n_tests > 0 and passed > 0:
            ratio = float(passed) / float(n_tests)
            if ratio >= 0.70:
                rw = 0.28 + 0.34 * ((ratio - 0.70) / 0.30)
                return round(min(0.62, rw), 4), "aw_high_partial", False
            if ratio >= 0.50:
                return round(0.10 + 0.15 * ((ratio - 0.50) / 0.20), 4), "aw_mid_partial", False
            # Below 0.50 is typically trivial invariant-only no-op; do NOT reward doing nothing!
            return (0.00 if clean_run else -0.05), "aw_noop_or_low", False
        return (0.00 if (clean_run and any_clean_exec) else -0.05), "aw_fail", False

    if dom == "document_slides":
        if score > 0.0:
            is_high = score >= 0.72
            return round(min(1.0, score), 4), ("datikz_high" if is_high else "datikz_mid"), is_high
        return (-0.08 if not any_clean_exec else 0.00), "datikz_fail", False

    if dom == "mesh3d":
        if score > 0.0:
            is_high = score >= 0.85
            return round(min(1.0, score), 4), ("cad_high" if is_high else "cad_mid"), is_high
        return (-0.08 if not any_clean_exec else 0.00), "cad_fail", False

    if score > 0.0:
        return round(min(1.0, score), 4), "continuous_score", (score >= 0.85)
    return (-0.05 if not any_clean_exec else 0.00), "zero_score", False


def _build_last_turn_msgs(
    msgs: List[Dict[str, Any]], target_asst_idx: int
) -> Optional[List[Dict[str, Any]]]:
    if target_asst_idx < 0 or target_asst_idx >= len(msgs):
        return None
    target = msgs[target_asst_idx]
    if target.get("role") != "assistant":
        return None
    rc = str(target.get("reasoning_content") or "").strip()
    txt = str(target.get("content") or "").strip()
    if len(rc) < 12 or len(txt) < 4:
        return None
    out: List[Dict[str, Any]] = []
    for i in range(target_asst_idx):
        m = msgs[i]
        if m.get("role") == "assistant":
            out.append({"role": "assistant", "content": str(m.get("content") or "")})
        else:
            out.append(m)
    out.append({"role": "assistant", "reasoning_content": rc, "content": txt})
    return out


def _select_turns_for_rollout(
    msgs: List[Dict[str, Any]],
    tmeta: List[Dict[str, Any]],
    adv: float,
    max_turns_per_rollout: int = 3,
) -> List[Tuple[int, float, str]]:
    """Select up to 3 turns: [probe/initial turn, post-Gate-2 visual repair turn, final commit turn]."""
    asst_indices = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
    if not asst_indices:
        return []
    n_asst = len(asst_indices)
    final_idx = asst_indices[-1]
    if max_turns_per_rollout <= 1 or n_asst == 1:
        return [(final_idx, 1.0, "final")]

    # Identify post-Gate-2 / visual-repair turns by inspecting immediately preceding user feedback
    repair_candidates: List[int] = []
    for ti in range(1, n_asst - 1):
        u_idx = asst_indices[ti] - 1
        u_txt = str(msgs[u_idx].get("content") or "").lower() if u_idx >= 0 else ""
        is_repair = any(
            k in u_txt for k in ("gate-2", "audit", "diff", "repair", "visual", "reject", "feedback")
        )
        if is_repair:
            repair_candidates.append(ti)

    chosen: List[Tuple[int, str]] = []
    if adv > 0:
        # 1) Clean initial probe/synthesis turn
        for ti in range(n_asst - 1):
            ec = tmeta[ti].get("exit_code") if ti < len(tmeta) and isinstance(tmeta[ti], dict) else 0
            if ec == 0 or ec is None:
                chosen.append((asst_indices[ti], "probe_or_init"))
                break
        # 2) Clean post-Gate-2 visual repair turn (if distinct)
        if max_turns_per_rollout >= 3 and repair_candidates:
            for ti in reversed(repair_candidates):
                idx = asst_indices[ti]
                ec = tmeta[ti].get("exit_code") if ti < len(tmeta) and isinstance(tmeta[ti], dict) else 0
                if (ec == 0 or ec is None) and all(idx != x[0] for x in chosen):
                    chosen.append((idx, "visual_repair"))
                    break
    else:
        # Negative rollout: pick crashed turn or last repair turn before failure
        crash_pick = None
        for ti in range(n_asst - 1):
            ec = tmeta[ti].get("exit_code") if ti < len(tmeta) and isinstance(tmeta[ti], dict) else 0
            if ec not in (0, None):
                crash_pick = asst_indices[ti]
                break
        if crash_pick is not None:
            chosen.append((crash_pick, "prior_crash"))
        elif repair_candidates:
            chosen.append((asst_indices[repair_candidates[-1]], "prior_repair_fail"))
        elif n_asst >= 2:
            chosen.append((asst_indices[-2], "penultimate"))

    chosen.append((final_idx, "final"))
    # Deduplicate preserving order
    uniq: List[Tuple[int, str]] = []
    seen_i = set()
    for idx, kind in chosen:
        if idx not in seen_i:
            seen_i.add(idx)
            uniq.append((idx, kind))
    uniq = uniq[-max_turns_per_rollout:]

    if len(uniq) == 1:
        return [(uniq[0][0], 1.0, uniq[0][1])]
    if len(uniq) == 2:
        return [(uniq[0][0], 0.35, uniq[0][1]), (uniq[1][0], 0.65, uniq[1][1])]
    return [
        (uniq[0][0], 0.20, uniq[0][1]),
        (uniq[1][0], 0.30, uniq[1][1]),
        (uniq[2][0], 0.50, uniq[2][1]),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-jsonl", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--stats-json", required=True)
    ap.add_argument("--init-model", required=True)
    ap.add_argument("--cutoff-len", type=int, default=16000)
    ap.add_argument("--max-pixels", type=int, default=1572864)
    ap.add_argument("--min-spread", type=float, default=0.04)
    ap.add_argument("--std-floor", type=float, default=0.15)
    ap.add_argument("--chart-std-floor", type=float, default=0.12)
    ap.add_argument("--adv-clip", type=float, default=2.5)
    ap.add_argument("--min-abs-adv", type=float, default=0.05)
    ap.add_argument("--max-turns-per-rollout", type=int, default=3)
    ap.add_argument(
        "--max-dom-share", type=float, default=0.22, help="Cap each domain's total solver weight share"
    )
    args = ap.parse_args()
    raw_p = Path(args.raw_jsonl)
    out_p = Path(args.out_jsonl)
    stats_p = Path(args.stats_json)
    data_dir = raw_p.parent

    by_tid: Dict[str, Dict[str, Any]] = {}
    raw_lines = 0
    raw_errors = 0
    for ln in raw_p.open(encoding="utf-8"):
        if not ln.strip():
            continue
        raw_lines += 1
        try:
            r = json.loads(ln)
        except Exception:
            continue
        tid = str(r.get("task_id") or "")
        if not tid:
            continue
        if r.get("error") or not r.get("solver_example"):
            raw_errors += 1
            if tid not in by_tid:
                by_tid[tid] = r
            continue
        by_tid[tid] = r

    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for tid, rec in by_tid.items():
        m = re.match(r"^(.*)__rlg(\d+)$", tid)
        gid = m.group(1) if m else tid
        groups[gid].append(rec)

    import sft as sft_mod
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(args.init_model)
    ct_kwargs = {"enable_thinking": True}
    asst_hdr = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    im_end_id = processor.tokenizer.encode("<|im_end|>", add_special_tokens=False)[0]
    vision_end_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    think_open_ids = processor.tokenizer.encode("<think>\n", add_special_tokens=False)

    def _validate_row(row_obj: Dict[str, Any]) -> Optional[Tuple[int, int, bool]]:
        item = sft_mod.prepare_example_tensors(
            row=row_obj,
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
        if item is None:
            return None
        b = item["batch"]
        n_valid = int((b["labels"][:, 1:] != -100).sum().item())
        seq_len = int(b["input_ids"].shape[1])
        has_vis = b.get("pixel_values") is not None
        if n_valid < 8:
            return None
        return seq_len, n_valid, has_vis

    solver_examples: List[Dict[str, Any]] = []

    dom_stats: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "n_groups": 0,
            "kept_groups": 0,
            "drop_small_group": 0,
            "drop_zero_var": 0,
            "all_pass_groups": 0,
            "all_zero_groups": 0,
            "rollouts": 0,
            "raw_score_sum": 0.0,
            "reward_sum": 0.0,
            "pass_cnt": 0,
            "think_chars_sum": 0,
            "n_turns_sum": 0,
            "examples_emitted": 0,
            "pos_examples": 0,
            "neg_examples": 0,
            "verified_pos_examples": 0,
            "reward_tags": Counter(),
            "drop_reasons": Counter(),
        }
    )

    for gid, recs in sorted(groups.items()):
        valid_recs = [
            r
            for r in recs
            if (not r.get("error")) and r.get("solver_example") and r["solver_example"].get("messages")
        ]
        dom = str((valid_recs[0] if valid_recs else recs[0]).get("domain") or "unknown")
        st = dom_stats[dom]
        st["n_groups"] += 1

        rewards: List[float] = []
        rtags: List[str] = []
        highs: List[bool] = []
        for r in valid_recs:
            rw, rtag, is_high = compute_verifiable_reward(r)
            rewards.append(rw)
            rtags.append(rtag)
            highs.append(is_high)
            st["rollouts"] += 1
            sc = float(r.get("score") or 0.0)
            st["raw_score_sum"] += sc
            st["reward_sum"] += rw
            if sc >= 0.99 or (dom in ("chart", "document_slides", "mesh3d") and sc >= 0.75):
                st["pass_cnt"] += 1
            se = r["solver_example"]
            st["n_turns_sum"] += int(se.get("n_turns") or 1)
            for tm in se.get("turn_meta") or []:
                st["think_chars_sum"] += int(tm.get("thinking_chars") or 0)
            st["reward_tags"][rtag] += 1

        if len(valid_recs) < 2:
            st["drop_small_group"] += 1
            continue

        r_min, r_max = min(rewards), max(rewards)
        if r_max - r_min < args.min_spread:
            st["drop_zero_var"] += 1
            if r_min >= 0.95:
                st["all_pass_groups"] += 1
            elif r_max <= 0.05:
                st["all_zero_groups"] += 1
            continue

        mean_r = sum(rewards) / len(rewards)
        var_r = sum((x - mean_r) ** 2 for x in rewards) / len(rewards)
        std_r = math.sqrt(var_r)
        dom_floor = args.chart_std_floor if dom == "chart" else args.std_floor
        denom = max(std_r, dom_floor)

        st["kept_groups"] += 1
        for r, rw, rtag, is_high in zip(valid_recs, rewards, rtags, highs):
            adv = max(-args.adv_clip, min(args.adv_clip, (rw - mean_r) / denom))

            if abs(adv) >= args.min_abs_adv:
                se = r["solver_example"]
                msgs = se.get("messages") or []
                tmeta = se.get("turn_meta") or []
                picks = _select_turns_for_rollout(
                    msgs, tmeta, adv, max_turns_per_rollout=args.max_turns_per_rollout
                )
                cand_rows: List[Tuple[Dict[str, Any], float]] = []
                for asst_idx, tw, tkind in picks:
                    lt_msgs = _build_last_turn_msgs(msgs, asst_idx)
                    if lt_msgs is None:
                        st["drop_reasons"]["missing_think_or_txt"] += 1
                        continue
                    last_m = lt_msgs[-1]
                    if adv > 0 and (
                        _has_degenerate_loop(last_m.get("reasoning_content", ""))
                        or _has_degenerate_loop(last_m.get("content", ""))
                    ):
                        st["drop_reasons"]["pos_degenerate_loop"] += 1
                        continue
                    row_obj = {
                        "id": f"{r['task_id']}__t{asst_idx}",
                        "task_id": r["task_id"],
                        "rl_group_id": gid,
                        "domain": dom,
                        "source": str(r.get("source") or ""),
                        "role_type": "solver",
                        "turn_kind": tkind,
                        "raw_score": round(float(r.get("score") or 0.0), 4),
                        "reward": round(float(rw), 4),
                        "reward_tag": rtag,
                        "group_mean_reward": round(float(mean_r), 4),
                        "group_std_reward": round(float(std_r), 4),
                        "advantage": round(float(adv), 5),
                        "is_verified_pos": False,
                        "turn_weight": float(tw),
                        "images": se.get("images") or [],
                        "messages": lt_msgs,
                    }
                    val = _validate_row(row_obj)
                    if val is None:
                        st["drop_reasons"]["cutoff_or_invalid"] += 1
                        continue
                    seq_len, n_valid, has_vis = val
                    row_obj["seq_len"] = seq_len
                    row_obj["n_valid_tok"] = n_valid
                    row_obj["has_vision"] = has_vis
                    cand_rows.append((row_obj, tw))

                if cand_rows:
                    w_sum = sum(w for _, w in cand_rows)
                    for row_obj, w in cand_rows:
                        row_obj["turn_weight"] = round(float(w) / float(w_sum), 5)
                        solver_examples.append(row_obj)
                        st["examples_emitted"] += 1
                        if adv > 0:
                            st["pos_examples"] += 1
                        else:
                            st["neg_examples"] += 1
                        if row_obj["is_verified_pos"]:
                            st["verified_pos_examples"] += 1
    # Limit the contribution of any one domain to the policy update.
    dom_w_sums: Dict[str, float] = defaultdict(float)
    for ex in solver_examples:
        dom_w_sums[ex["domain"]] += float(ex["turn_weight"]) * abs(float(ex["advantage"]))
    tot_solver_w = sum(dom_w_sums.values())
    dom_scale: Dict[str, float] = {}
    if tot_solver_w > 0:
        for dom, dw in dom_w_sums.items():
            share = dw / tot_solver_w
            if share > args.max_dom_share:
                dom_scale[dom] = args.max_dom_share / share
            else:
                dom_scale[dom] = 1.0
        for ex in solver_examples:
            sc_f = dom_scale.get(ex["domain"], 1.0)
            if sc_f < 0.999:
                ex["turn_weight"] = round(float(ex["turn_weight"]) * sc_f, 5)

    seen_ids = set()
    final_examples: List[Dict[str, Any]] = []
    for ex in solver_examples:
        eid = str(ex["id"])
        if eid in seen_ids:
            continue
        seen_ids.add(eid)
        final_examples.append(ex)

    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        for ex in final_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    tot_groups = sum(v["n_groups"] for v in dom_stats.values())
    kept_groups = sum(v["kept_groups"] for v in dom_stats.values())
    mm_cnt = sum(1 for ex in final_examples if ex["has_vision"])
    txt_cnt = len(final_examples) - mm_cnt
    role_cnt = Counter(ex["role_type"] for ex in final_examples)

    summary = {
        "raw_jsonl": str(raw_p),
        "raw_lines": raw_lines,
        "raw_errors": raw_errors,
        "unique_rollouts": len(by_tid),
        "total_groups": tot_groups,
        "kept_groups": kept_groups,
        "kept_groups_pct": round(100.0 * kept_groups / max(1, tot_groups), 1),
        "total_examples": len(final_examples),
        "mm_examples": mm_cnt,
        "txt_examples": txt_cnt,
        "role_counts": dict(role_cnt),
        "verified_pos_total": sum(1 for ex in final_examples if ex.get("is_verified_pos")),
        "domain_grad_scales": {k: round(v, 3) for k, v in sorted(dom_scale.items())},
        "mean_seq_len": round(sum(e["seq_len"] for e in final_examples) / max(1, len(final_examples)), 1),
        "mean_valid_tok": round(
            sum(e["n_valid_tok"] for e in final_examples) / max(1, len(final_examples)), 1
        ),
        "by_domain": {},
    }
    for dom, st in sorted(dom_stats.items()):
        nr = max(1, st["rollouts"])
        summary["by_domain"][dom] = {
            "n_groups": st["n_groups"],
            "kept_groups": st["kept_groups"],
            "drop_small_group": st["drop_small_group"],
            "drop_zero_var": st["drop_zero_var"],
            "all_pass_groups": st["all_pass_groups"],
            "all_zero_groups": st["all_zero_groups"],
            "rollouts": st["rollouts"],
            "mean_raw_score": round(st["raw_score_sum"] / nr, 4),
            "mean_reward": round(st["reward_sum"] / nr, 4),
            "pass_rate": round(st["pass_cnt"] / nr, 4),
            "mean_turns": round(st["n_turns_sum"] / nr, 2),
            "mean_think_chars": round(st["think_chars_sum"] / max(1, st["n_turns_sum"]), 1),
            "examples_emitted": st["examples_emitted"],
            "pos_examples": st["pos_examples"],
            "neg_examples": st["neg_examples"],
            "verified_pos_examples": st["verified_pos_examples"],
            "reward_tags": dict(st["reward_tags"]),
            "drop_reasons": dict(st["drop_reasons"]),
        }

    stats_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[prepare] DONE | groups={kept_groups}/{tot_groups} ({summary['kept_groups_pct']}%) | "
        f"examples={len(final_examples)} (mm={mm_cnt}, txt={txt_cnt}) | roles={dict(role_cnt)} | "
        f"vpos={summary['verified_pos_total']}"
    )
    for dom, ds in summary["by_domain"].items():
        print(
            f"  {dom:20s}: kept={ds['kept_groups']:2d}/{ds['n_groups']:2d} "
            f"(all_pass={ds['all_pass_groups']}, all_zero={ds['all_zero_groups']}) | "
            f"raw={ds['mean_raw_score']:.3f} rw={ds['mean_reward']:.3f} | "
            f"ex={ds['examples_emitted']} (+{ds['pos_examples']}/-{ds['neg_examples']}, vpos={ds['verified_pos_examples']})"
        )


if __name__ == "__main__":
    main()
