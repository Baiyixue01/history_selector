from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from .utils import read_jsonl, write_jsonl


def pid_for_variant(row: dict[str, Any]) -> str:
    sample_id = str(row.get("sample_id", ""))
    if "/step" in sample_id:
        return sample_id
    return f"{row['group_index']}/step{int(row['step_id'])}"


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)[:180]


def prepare_prompts(args: argparse.Namespace) -> None:
    rows = read_jsonl(args.variants)
    prev_dir = Path(args.prev_code_dir)
    prev_dir.mkdir(parents=True, exist_ok=True)
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(args.mapping_jsonl).parent.mkdir(parents=True, exist_ok=True)

    mapping_rows: list[dict[str, Any]] = []
    with open(args.output_csv, "w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "group_index",
            "sample_id",
            "variant_id",
            "policy",
            "prompt_text",
            "op",
            "prev_code_path",
            "embedding_path",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, row in enumerate(rows):
            pid = pid_for_variant(row)
            variant_id = str(row["variant_id"])
            prev_path = prev_dir / f"{idx:07d}_{safe_name(variant_id)}.py"
            prev_path.write_text(row.get("selected_history", ""), encoding="utf-8")
            out = {
                "group_index": pid,
                "sample_id": pid.replace("/", "_"),
                "variant_id": variant_id,
                "policy": row.get("policy", ""),
                "prompt_text": row.get("instruction", ""),
                "op": row.get("current_op", ""),
                "prev_code_path": str(prev_path),
                "embedding_path": row.get("pred_embedding_path", ""),
            }
            writer.writerow(out)
            mapping_rows.append(
                {
                    "order": idx,
                    "group_index": pid,
                    "sample_id": row.get("sample_id", pid),
                    "selector_group_index": row.get("group_index", ""),
                    "step_id": row.get("step_id"),
                    "current_op": row.get("current_op", ""),
                    "instruction": row.get("instruction", ""),
                    "target_code": row.get("target_code", ""),
                    "current_pred_embedding_path": row.get("pred_embedding_path", ""),
                    "variant_id": variant_id,
                    "policy": row.get("policy", ""),
                    "selected_step_ids": row.get("selected_step_ids", []),
                    "selected_history_tokens": row.get("selected_history_tokens"),
                    "full_history_tokens": row.get("full_history_tokens"),
                    "history_candidates": row.get("history_candidates", []),
                }
            )
    write_jsonl(args.mapping_jsonl, mapping_rows)
    print(f"wrote prompts_csv={args.output_csv} mapping={args.mapping_jsonl} rows={len(mapping_rows)}")


def merge_generations(args: argparse.Namespace) -> None:
    mapping = read_jsonl(args.mapping_jsonl)
    generations = read_jsonl(args.generations_jsonl)
    by_pid: dict[str, deque[dict[str, Any]]] = defaultdict(deque)
    for row in generations:
        if args.mode and str(row.get("mode", "")) != args.mode:
            continue
        by_pid[str(row.get("group_index", ""))].append(row)

    output: list[dict[str, Any]] = []
    missing = 0
    for item in mapping:
        pid = str(item["group_index"])
        if not by_pid[pid]:
            missing += 1
            gen = {"code": "", "raw_text": "", "err": "generation_missing"}
        else:
            gen = by_pid[pid].popleft()
        output.append(
            {
                "group_index": pid,
                "sample_id": item.get("sample_id", pid),
                "selector_group_index": item.get("selector_group_index", ""),
                "step_id": item.get("step_id"),
                "current_op": item.get("current_op", ""),
                "instruction": item.get("instruction", ""),
                "target_code": item.get("target_code", ""),
                "current_pred_embedding_path": item.get("current_pred_embedding_path", ""),
                "variant_id": item["variant_id"],
                "policy": item.get("policy", ""),
                "selected_step_ids": item.get("selected_step_ids", []),
                "selected_history_tokens": item.get("selected_history_tokens"),
                "full_history_tokens": item.get("full_history_tokens"),
                "history_candidates": item.get("history_candidates", []),
                "backend": gen.get("mode") or gen.get("backend") or "local_generation",
                "code": gen.get("code", ""),
                "raw_text": gen.get("raw_text", "") or gen.get("text", ""),
                "input_tokens": gen.get("input_tokens"),
                "output_tokens": gen.get("output_tokens"),
                "err": gen.get("err", ""),
                "embedding_path": gen.get("embedding_path"),
            }
        )
    count = write_jsonl(args.output_candidates, output)
    print(f"wrote candidates={count} missing_generations={missing} to {args.output_candidates}")


def parse_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out):
        return None
    return out


def compute_reward(row: dict[str, Any]) -> float:
    geom_scale = 1000.0
    cd_full_weight = 1.5
    hd_full_weight = 0.5
    cd_single_weight = 0.5
    hd_single_weight = 0.1

    exec_full = int(float(row.get("exec_ok_full") or 0))
    metric_full = int(float(row.get("metric_ok_full") or 0))
    exec_single = int(float(row.get("exec_ok_single") or 0))
    metric_single = int(float(row.get("metric_ok_single") or 0))
    cd_full = parse_float(row.get("cd_full"))
    hd_full = parse_float(row.get("hd_full"))
    cd_single = parse_float(row.get("cd_single"))
    hd_single = parse_float(row.get("hd_single"))

    reward = 2.0 * exec_full + 4.0 * metric_full + 0.5 * exec_single + 1.0 * metric_single
    if cd_full is not None:
        reward -= cd_full_weight * math.log1p(geom_scale * max(cd_full, 0.0))
    else:
        reward -= 4.0
    if hd_full is not None:
        reward -= hd_full_weight * math.log1p(geom_scale * max(hd_full, 0.0))
    else:
        reward -= 1.0
    if cd_single is not None:
        reward -= cd_single_weight * math.log1p(geom_scale * max(cd_single, 0.0))
    if hd_single is not None:
        reward -= hd_single_weight * math.log1p(geom_scale * max(hd_single, 0.0))
    return float(reward)


def merge_eval(args: argparse.Namespace) -> None:
    candidates = read_jsonl(args.candidates_jsonl)
    cand_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    counters: dict[str, int] = defaultdict(int)
    for cand in candidates:
        pid = str(cand["group_index"])
        k_idx = counters[pid]
        counters[pid] += 1
        cand_by_key[(pid, k_idx)] = cand

    output: list[dict[str, Any]] = []
    with open(args.cands_csv, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for metric in reader:
            pid = str(metric.get("group_index", ""))
            try:
                k_idx = int(metric.get("k_index", 0))
            except ValueError:
                continue
            cand = cand_by_key.get((pid, k_idx))
            if cand is None:
                continue
            row = dict(cand)
            row["metrics"] = metric
            row["reward"] = compute_reward(metric)
            output.append(row)
    count = write_jsonl(args.output_scored, output)
    print(f"wrote scored_variants={count} to {args.output_scored}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare-prompts")
    prep.add_argument("--variants", required=True)
    prep.add_argument("--output_csv", required=True)
    prep.add_argument("--mapping_jsonl", required=True)
    prep.add_argument("--prev_code_dir", required=True)

    merge_gen = sub.add_parser("merge-generations")
    merge_gen.add_argument("--mapping_jsonl", required=True)
    merge_gen.add_argument("--generations_jsonl", required=True)
    merge_gen.add_argument("--output_candidates", required=True)
    merge_gen.add_argument("--mode", default="baseline")

    merge = sub.add_parser("merge-eval")
    merge.add_argument("--candidates_jsonl", required=True)
    merge.add_argument("--cands_csv", required=True)
    merge.add_argument("--output_scored", required=True)

    args = parser.parse_args()
    if args.command == "prepare-prompts":
        prepare_prompts(args)
    elif args.command == "merge-generations":
        merge_generations(args)
    elif args.command == "merge-eval":
        merge_eval(args)


if __name__ == "__main__":
    main()
