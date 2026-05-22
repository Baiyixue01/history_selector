#!/usr/bin/env python3
"""Build selector inference rows for op-cad filtered test over-cutoff samples."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from stage2_code_decoder.history_selector.build_selector_manifest import candidate_pool, normalize_stage2_row
from stage2_code_decoder.history_selector.config import (
    DEFAULT_DEDUP_CSV,
    DEFAULT_PRED_EMB_DIR,
    DEFAULT_TEST_STAGE2_MANIFEST,
    DEFAULT_TRAIN_STAGE2_MANIFEST,
    SelectorDefaults,
)
from stage2_code_decoder.history_selector.utils import load_dedup_map, normalize_op, read_jsonl, write_jsonl


def estimate_tokens(text: str, chars_per_token: float) -> int:
    return int(math.ceil(len(text or "") / chars_per_token))


def prompt_pid_to_sample_id(pid: str) -> str:
    group, step = pid.split("/step", 1)
    return f"{group}_step{int(step)}"


def load_prev_code(pid: str, base_dir: Path) -> tuple[str, Path | None]:
    if pid.endswith("/step0"):
        return "", None
    parts = pid.split("/")
    fname = "_".join(parts) + ".py"
    candidates = []
    if len(parts) > 1:
        candidates.append(base_dir.joinpath(*parts[:-1], fname))
    candidates.append(base_dir / fname)
    for path in candidates:
        if path.exists():
            return path.read_text(encoding="utf-8"), path
    return "", None


def load_split_members(path: str, key: str) -> set[str]:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    vals = obj[key] if isinstance(obj, dict) else obj
    return {str(v) for v in vals}


def collect_overcutoff_targets(
    prompts_csv: str,
    split_json: str,
    split_key: str,
    pre_code_dir: str,
    cutoff_len: int,
    chars_per_token: float,
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    members = load_split_members(split_json, split_key)
    targets: dict[str, dict[str, Any]] = {}
    counts = {
        "prompt_rows": 0,
        "split_rows": 0,
        "over_cutoff": 0,
        "under_or_equal_cutoff": 0,
        "missing_pre_code": 0,
    }
    with open(prompts_csv, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            counts["prompt_rows"] += 1
            pid = str(row.get("group_index", ""))
            sample_id = prompt_pid_to_sample_id(pid)
            if pid not in members and sample_id not in members:
                continue
            counts["split_rows"] += 1
            prev_code, src = load_prev_code(pid, Path(pre_code_dir))
            if src is None and not pid.endswith("/step0"):
                counts["missing_pre_code"] += 1
            tokens = estimate_tokens(prev_code, chars_per_token)
            if tokens <= cutoff_len:
                counts["under_or_equal_cutoff"] += 1
                continue
            counts["over_cutoff"] += 1
            raw_op = str(row.get("op", "")).strip().lower()
            op = raw_op if raw_op in {"extrude", "revolve"} else normalize_op(row.get("op"), row.get("prompt_text", ""))
            targets[sample_id] = {
                "prompt_group_index": pid,
                "sample_id": sample_id,
                "op": op,
                "pre_code_tokens": tokens,
                "source_pre_code": str(src) if src else "",
            }
    return targets, counts


def build_selector_rows(
    stage2_manifests: list[str],
    targets: dict[str, dict[str, Any]],
    pred_embedding_dir: str,
    dedup_csv: str,
    max_candidate_steps: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    dedup_map = load_dedup_map(dedup_csv)
    raw_rows: list[dict[str, Any]] = []
    for manifest in stage2_manifests:
        raw_rows.extend(read_jsonl(manifest))
    rows = [
        row
        for row in (
            normalize_stage2_row(raw, "test", pred_embedding_dir, dedup_map)
            for raw in raw_rows
        )
        if row
    ]

    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_sample_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        by_group[row["group_index"]].append(row)
        by_sample_id[row["sample_id"]] = row
    for group_rows in by_group.values():
        group_rows.sort(key=lambda x: x["step_id"])

    output: list[dict[str, Any]] = []
    counts = {
        "stage2_rows": len(rows),
        "target_rows": len(targets),
        "target_missing_stage2": 0,
        "unsupported_op": 0,
        "insufficient_history": 0,
        "written_rows": 0,
    }
    for sample_id, meta in targets.items():
        row = by_sample_id.get(sample_id)
        if row is None:
            counts["target_missing_stage2"] += 1
            continue
        current_op = meta.get("op") if meta.get("op") in {"extrude", "revolve"} else row["op"]
        if current_op not in {"extrude", "revolve"}:
            counts["unsupported_op"] += 1
            continue
        history = [h for h in by_group[row["group_index"]] if h["step_id"] < row["step_id"]]
        if len(history) < 1:
            counts["insufficient_history"] += 1
            continue
        pool = candidate_pool(history, set(), max_candidate_steps)
        candidates = [
            {
                "step_id": hist["step_id"],
                "sample_id": hist["sample_id"],
                "instruction": hist["instruction"],
                "target_code": hist["target_code"],
                "op": hist["op"] or "other",
                "pred_embedding_path": hist["pred_embedding_path"],
                "instruction_embedding_path": "",
                "label": 0.0,
            }
            for hist in pool
        ]
        output.append(
            {
                "sample_id": row["sample_id"],
                "group_index": row["group_index"],
                "step_id": row["step_id"],
                "split": "test",
                "current_op": current_op,
                "instruction": row["instruction"],
                "target_code": row["target_code"],
                "current_pred_embedding_path": row["pred_embedding_path"],
                "current_instruction_embedding_path": "",
                "history_candidates": candidates,
                "source": {
                    "kind": "opcad_filtered_test_overcutoff",
                    **meta,
                },
            }
        )
        counts["written_rows"] += 1
    return output, counts


def main() -> None:
    defaults = SelectorDefaults()
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts-csv", default="/home/baiyixue/project/flowcad/data/prompt.csv")
    parser.add_argument("--split-json", default="/home/baiyixue/project/flowcad/data/split_result_filtered.json")
    parser.add_argument("--split-key", default="test")
    parser.add_argument("--pre-code-dir", default="/home/baiyixue/project/flowcad/data/pre_code")
    parser.add_argument(
        "--stage2-manifest",
        action="append",
        default=None,
        help="Repeatable. Defaults to test manifest plus train manifest so history candidates are complete.",
    )
    parser.add_argument("--pred-embedding-dir", default=DEFAULT_PRED_EMB_DIR)
    parser.add_argument("--dedup-csv", default=DEFAULT_DEDUP_CSV)
    parser.add_argument("--output-jsonl", default="/home/baiyixue/project/history_selector/selector_opcad_filtered_test_overcutoff.jsonl")
    parser.add_argument("--summary-json", default="")
    parser.add_argument("--cutoff-len", type=int, default=4096)
    parser.add_argument("--chars-per-token", type=float, default=4.0)
    parser.add_argument("--max-candidate-steps", type=int, default=defaults.max_candidate_steps)
    args = parser.parse_args()

    targets, target_counts = collect_overcutoff_targets(
        args.prompts_csv,
        args.split_json,
        args.split_key,
        args.pre_code_dir,
        args.cutoff_len,
        args.chars_per_token,
    )
    stage2_manifests = args.stage2_manifest or [DEFAULT_TEST_STAGE2_MANIFEST, DEFAULT_TRAIN_STAGE2_MANIFEST]
    rows, build_counts = build_selector_rows(
        stage2_manifests,
        targets,
        args.pred_embedding_dir,
        args.dedup_csv,
        args.max_candidate_steps,
    )
    out = Path(args.output_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = write_jsonl(out, rows)
    summary = {
        **target_counts,
        **build_counts,
        "written_jsonl": written,
        "cutoff_len": args.cutoff_len,
        "output_jsonl": str(out),
        "stage2_manifests": stage2_manifests,
    }
    summary_path = Path(args.summary_json) if args.summary_json else out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
