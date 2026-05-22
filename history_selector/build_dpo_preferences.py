from __future__ import annotations

import argparse
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .build_selector_manifest import normalize_stage2_row
from .config import (
    DEFAULT_DEDUP_CSV,
    DEFAULT_INTERACTION_LABELS,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_PRED_EMB_DIR,
    DEFAULT_TRAIN_STAGE2_MANIFEST,
    SelectorDefaults,
)
from .select_history import load_model, score_row
from .utils import (
    load_dedup_map,
    read_interaction_labels,
    read_jsonl,
    write_jsonl,
)


def estimate_tokens(text: str, chars_per_token: float = 4.0) -> int:
    return int(math.ceil(len(text or "") / chars_per_token))


def render_history(candidates: list[dict[str, Any]], token_budget: int, chars_per_token: float) -> tuple[str, int]:
    chunks: list[str] = []
    for cand in sorted(candidates, key=lambda x: int(x["step_id"])):
        chunks.append(
            f"Step {cand['step_id']}:\n"
            f"Instruction: {cand.get('instruction', '')}\n"
            f"Code:\n{cand.get('target_code', '')}\n"
        )
    text = "\n".join(chunks)
    tokens = estimate_tokens(text, chars_per_token)
    if tokens <= token_budget:
        return text, tokens
    budget_chars = int(token_budget * chars_per_token)
    return text[-budget_chars:], token_budget


def token_len_candidate(candidate: dict[str, Any], chars_per_token: float) -> int:
    text = (
        f"Step {candidate['step_id']}:\n"
        f"Instruction: {candidate.get('instruction', '')}\n"
        f"Code:\n{candidate.get('target_code', '')}\n"
    )
    return estimate_tokens(text, chars_per_token)


def take_with_budget(
    candidates: list[dict[str, Any]],
    token_budget: int,
    top_k: int,
    chars_per_token: float,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    used = 0
    for cand in candidates:
        cost = token_len_candidate(cand, chars_per_token)
        if selected and used + cost > token_budget:
            continue
        if cost > token_budget:
            continue
        selected.append(cand)
        used += cost
        if len(selected) >= top_k:
            break
    return sorted(selected, key=lambda x: int(x["step_id"]))


def softmax_sample(
    scored: list[dict[str, Any]],
    rng: random.Random,
    top_k: int,
    token_budget: int,
    chars_per_token: float,
    temperature: float,
) -> list[dict[str, Any]]:
    remaining = list(scored)
    selected: list[dict[str, Any]] = []
    used = 0
    while remaining and len(selected) < top_k:
        scores = np.array([float(c.get("score", 0.0)) for c in remaining], dtype=np.float64)
        scores = scores / max(temperature, 1e-6)
        scores = scores - scores.max()
        probs = np.exp(scores)
        probs = probs / probs.sum()
        idx = int(rng.choices(range(len(remaining)), weights=probs, k=1)[0])
        cand = remaining.pop(idx)
        cost = token_len_candidate(cand, chars_per_token)
        if selected and used + cost > token_budget:
            continue
        if cost > token_budget:
            continue
        selected.append(cand)
        used += cost
    return sorted(selected, key=lambda x: int(x["step_id"]))


def unique_subset(rows: list[dict[str, Any]]) -> tuple[int, ...]:
    return tuple(sorted(int(r["step_id"]) for r in rows))


def build_rows_from_stage2(
    stage2_manifest: str,
    interaction_labels: str,
    pred_embedding_dir: str,
    dedup_csv: str,
) -> list[dict[str, Any]]:
    labels = read_interaction_labels(interaction_labels)
    dedup_map = load_dedup_map(dedup_csv)
    raw_rows = read_jsonl(stage2_manifest)
    rows = [
        r
        for r in (normalize_stage2_row(row, "train", pred_embedding_dir, dedup_map) for row in raw_rows)
        if r is not None
    ]
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_group[row["group_index"]].append(row)
    for group_rows in by_group.values():
        group_rows.sort(key=lambda x: int(x["step_id"]))

    output: list[dict[str, Any]] = []
    for row in rows:
        if row.get("op") not in {"extrude", "revolve"}:
            continue
        history = [h for h in by_group[row["group_index"]] if int(h["step_id"]) < int(row["step_id"])]
        label_map = labels.get((row["group_index"], int(row["step_id"])), {})
        candidates = [
            {
                "step_id": int(hist["step_id"]),
                "sample_id": hist["sample_id"],
                "instruction": hist.get("instruction", ""),
                "target_code": hist.get("target_code", ""),
                "op": hist.get("op") or "other",
                "pred_embedding_path": hist.get("pred_embedding_path", ""),
                "instruction_embedding_path": "",
                "label": float(label_map.get(int(hist["step_id"]), 0.0)),
            }
            for hist in history
        ]
        output.append(
            {
                "sample_id": row["sample_id"],
                "group_index": row["group_index"],
                "step_id": int(row["step_id"]),
                "split": "train",
                "current_op": row["op"],
                "instruction": row.get("instruction", ""),
                "target_code": row.get("target_code", ""),
                "current_pred_embedding_path": row.get("pred_embedding_path", ""),
                "current_instruction_embedding_path": "",
                "history_candidates": candidates,
            }
        )
    return output


def subset_variants(
    row: dict[str, Any],
    scored: list[dict[str, Any]],
    rng: random.Random,
    top_k: int,
    token_budget: int,
    chars_per_token: float,
) -> list[tuple[str, list[dict[str, Any]]]]:
    variants: list[tuple[str, list[dict[str, Any]]]] = []
    by_score = sorted(scored, key=lambda x: float(x.get("score", 0.0)), reverse=True)
    variants.append(("mlp_topk", take_with_budget(by_score, token_budget, top_k, chars_per_token)))

    for temp in (0.7, 1.0, 1.5):
        variants.append(
            (
                f"mlp_sample_t{temp}",
                softmax_sample(scored, rng, top_k, token_budget, chars_per_token, temp),
            )
        )

    noisy = [dict(c, score=float(c.get("score", 0.0)) + rng.gauss(0.0, 0.5)) for c in scored]
    noisy.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)
    variants.append(("noisy_mlp_topk", take_with_budget(noisy, token_budget, top_k, chars_per_token)))

    recent = sorted(scored, key=lambda x: int(x["step_id"]), reverse=True)
    variants.append(("recent", take_with_budget(recent, token_budget, top_k, chars_per_token)))

    positives = [c for c in scored if float(c.get("label", 0.0)) > 0]
    positives.sort(key=lambda x: int(x["step_id"]))
    if positives:
        variants.append(("oracle_gt", take_with_budget(positives, token_budget, top_k, chars_per_token)))

    for idx in range(2):
        shuffled = list(scored)
        rng.shuffle(shuffled)
        variants.append((f"random_{idx}", take_with_budget(shuffled, token_budget, top_k, chars_per_token)))

    seen: set[tuple[int, ...]] = set()
    unique: list[tuple[str, list[dict[str, Any]]]] = []
    for name, subset in variants:
        key = unique_subset(subset)
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append((name, subset))
    return unique


def build_variant_rows(args: argparse.Namespace) -> int:
    rng = random.Random(args.seed)
    if args.stage2_manifest:
        rows = build_rows_from_stage2(
            args.stage2_manifest,
            args.interaction_labels,
            args.pred_embedding_dir,
            args.dedup_csv,
        )
    else:
        rows = read_jsonl(args.selector_manifest)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, ckpt = load_model(args.checkpoint, device)
    max_steps = int(ckpt.get("max_steps", args.max_steps))
    output: list[dict[str, Any]] = []
    kept_samples = 0
    seen_eligible = 0
    for row in rows:
        candidates = row.get("history_candidates", [])
        if row.get("current_op") not in {"extrude", "revolve"}:
            continue
        if len(candidates) < args.min_history_steps:
            continue
        full_history, full_tokens = render_history(candidates, 10**9, args.chars_per_token)
        if full_tokens <= args.cutoff_len:
            continue
        seen_eligible += 1
        if seen_eligible <= args.skip_samples:
            continue
        scored = score_row(model, row, max_steps, device)
        variants = subset_variants(
            row, scored, rng, args.top_k, args.cutoff_len, args.chars_per_token
        )
        if len(variants) < args.min_variants:
            continue
        kept_samples += 1
        for variant_name, subset in variants:
            selected_history, selected_tokens = render_history(
                subset, args.cutoff_len, args.chars_per_token
            )
            variant_id = f"{row['sample_id']}::{variant_name}"
            output.append(
                {
                    "variant_id": variant_id,
                    "sample_id": row["sample_id"],
                    "group_index": row["group_index"],
                    "step_id": int(row["step_id"]),
                    "current_op": row.get("current_op"),
                    "policy": variant_name,
                    "full_history_tokens": full_tokens,
                    "selected_history_tokens": selected_tokens,
                    "selected_step_ids": [int(c["step_id"]) for c in subset],
                    "selected_scores": [float(c.get("score", 0.0)) for c in subset],
                    "selected_history": selected_history,
                    "instruction": row.get("instruction", ""),
                    "target_code": row.get("target_code", ""),
                    "pred_embedding_path": row.get("current_pred_embedding_path", ""),
                    "history_candidates": subset,
                }
            )
        if args.limit and kept_samples >= args.limit:
            break
    count = write_jsonl(args.output, output)
    print(f"wrote variants={count} samples={kept_samples} to {args.output}")
    return count


def get_reward(row: dict[str, Any], reward_field: str) -> float | None:
    if reward_field in row and row[reward_field] is not None:
        return float(row[reward_field])
    metrics = row.get("metrics")
    if isinstance(metrics, dict) and reward_field in metrics:
        return float(metrics[reward_field])
    return None


def build_preference_rows(args: argparse.Namespace) -> int:
    rows = read_jsonl(args.scored_variants)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        reward = get_reward(row, args.reward_field)
        if reward is None:
            continue
        row = dict(row)
        row["reward"] = reward
        groups[str(row.get("sample_id") or row.get("group_index"))].append(row)

    prefs: list[dict[str, Any]] = []
    for sample_id, variants in groups.items():
        if len(variants) < 2:
            continue
        variants.sort(key=lambda x: float(x["reward"]), reverse=True)
        chosen = variants[0]
        for rejected in variants[1 : 1 + args.rejected_per_chosen]:
            margin = float(chosen["reward"]) - float(rejected["reward"])
            if margin < args.margin:
                continue
            prefs.append(
                {
                    "sample_id": sample_id,
                    "group_index": chosen.get("selector_group_index") or str(chosen["group_index"]).split("/step", 1)[0],
                    "step_id": int(chosen["step_id"]),
                    "current_op": chosen.get("current_op"),
                    "instruction": chosen.get("instruction", ""),
                    "target_code": chosen.get("target_code", ""),
                    "current_pred_embedding_path": chosen.get("current_pred_embedding_path") or chosen.get("pred_embedding_path", ""),
                    "chosen_policy": chosen.get("policy"),
                    "rejected_policy": rejected.get("policy"),
                    "chosen_reward": float(chosen["reward"]),
                    "rejected_reward": float(rejected["reward"]),
                    "reward_margin": margin,
                    "chosen_step_ids": chosen.get("selected_step_ids", []),
                    "rejected_step_ids": rejected.get("selected_step_ids", []),
                    "chosen_history_candidates": chosen.get("history_candidates", []),
                    "rejected_history_candidates": rejected.get("history_candidates", []),
                }
            )
    count = write_jsonl(args.output, prefs)
    print(f"wrote preferences={count} groups={len(groups)} to {args.output}")
    return count


def main() -> None:
    defaults = SelectorDefaults()
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    sample = sub.add_parser("sample")
    sample.add_argument("--stage2_manifest", default=DEFAULT_TRAIN_STAGE2_MANIFEST)
    sample.add_argument("--selector_manifest", default=f"{DEFAULT_OUTPUT_ROOT}/selector_train_extrude_revolve.jsonl")
    sample.add_argument("--interaction_labels", default=DEFAULT_INTERACTION_LABELS)
    sample.add_argument("--pred_embedding_dir", default=DEFAULT_PRED_EMB_DIR)
    sample.add_argument("--dedup_csv", default=DEFAULT_DEDUP_CSV)
    sample.add_argument("--checkpoint", default=f"{DEFAULT_OUTPUT_ROOT}/checkpoints/mlp_selector_v1/best.pt")
    sample.add_argument("--output", default=f"{DEFAULT_OUTPUT_ROOT}/dpo_variants_extrude_revolve.jsonl")
    sample.add_argument("--cutoff_len", type=int, default=4096)
    sample.add_argument("--top_k", type=int, default=defaults.top_k)
    sample.add_argument("--max_steps", type=int, default=defaults.max_steps)
    sample.add_argument("--min_history_steps", type=int, default=defaults.top_k)
    sample.add_argument("--min_variants", type=int, default=3)
    sample.add_argument("--limit", type=int, default=0)
    sample.add_argument("--skip_samples", type=int, default=0)
    sample.add_argument("--chars_per_token", type=float, default=4.0)
    sample.add_argument("--seed", type=int, default=defaults.seed)
    sample.add_argument("--cpu", action="store_true")

    prefs = sub.add_parser("prefs")
    prefs.add_argument("--scored_variants", required=True)
    prefs.add_argument("--output", default=f"{DEFAULT_OUTPUT_ROOT}/dpo_prefs_extrude_revolve.jsonl")
    prefs.add_argument("--reward_field", default="reward")
    prefs.add_argument("--margin", type=float, default=0.0)
    prefs.add_argument("--rejected_per_chosen", type=int, default=2)

    args = parser.parse_args()
    if args.command == "sample":
        build_variant_rows(args)
    elif args.command == "prefs":
        build_preference_rows(args)


if __name__ == "__main__":
    main()
