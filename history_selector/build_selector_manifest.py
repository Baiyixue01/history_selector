from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

from .config import (
    DEFAULT_DEDUP_CSV,
    DEFAULT_INTERACTION_LABELS,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_PRE_CODE_ROOT,
    DEFAULT_PRED_EMB_DIR,
    DEFAULT_TEST_STAGE2_MANIFEST,
    DEFAULT_TRAIN_STAGE2_MANIFEST,
    SelectorDefaults,
)
from .utils import (
    canonical_sample_id,
    coalesce,
    ensure_text_embedding,
    extract_step_code,
    load_dedup_map,
    normalize_op,
    parse_step_id,
    read_interaction_labels,
    read_jsonl,
    resolve_pred_embedding_path,
    write_jsonl,
)


_INSTRUCTION_PATH_CACHE: dict[str, str] = {}


def normalize_stage2_row(row: dict[str, Any], split: str, pred_dir: str, dedup_map: dict[str, str]) -> dict[str, Any] | None:
    group = coalesce(row, "group_index", "group", "group_id")
    step_id = parse_step_id(coalesce(row, "step_id", "step"), str(coalesce(row, "sample_id", default="")))
    if not group or step_id is None:
        return None
    instruction = str(coalesce(row, "instruction", "prompt", "prompt_text", default=""))
    op = normalize_op(coalesce(row, "op", "operation", "current_op"), instruction)
    target_code = str(coalesce(row, "target_code", "code", "cadquery_code", default=""))
    if not target_code:
        target_code = extract_step_code(DEFAULT_PRE_CODE_ROOT, str(group), step_id)
    pred_path = resolve_pred_embedding_path(row, pred_dir, dedup_map)
    return {
        "sample_id": str(coalesce(row, "sample_id", default=canonical_sample_id(str(group), step_id))),
        "group_index": str(group),
        "step_id": int(step_id),
        "split": split,
        "op": op,
        "instruction": instruction,
        "target_code": target_code,
        "pred_embedding_path": pred_path,
        "raw": row,
    }


def candidate_pool(history: list[dict[str, Any]], positives: set[int], max_candidates: int) -> list[dict[str, Any]]:
    if len(history) <= max_candidates:
        return history
    selected: dict[int, dict[str, Any]] = {}
    for row in history[-16:]:
        selected[row["step_id"]] = row
    for row in history:
        if row["step_id"] in positives:
            selected[row["step_id"]] = row
    for row in history[-max_candidates:]:
        if len(selected) >= max_candidates:
            break
        selected[row["step_id"]] = row
    return sorted(selected.values(), key=lambda x: x["step_id"])[:max_candidates]


def build_split(
    manifest_path: str,
    split: str,
    labels: dict[tuple[str, int], dict[int, float]],
    output_dir: str,
    pred_dir: str,
    dedup_map: dict[str, str],
    max_candidate_steps: int,
    text_dim: int,
    cache_instruction_embeddings: bool,
) -> list[dict[str, Any]]:
    raw_rows = read_jsonl(manifest_path)
    rows = [r for r in (normalize_stage2_row(row, split, pred_dir, dedup_map) for row in raw_rows) if r]
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_group[row["group_index"]].append(row)
    for group_rows in by_group.values():
        group_rows.sort(key=lambda x: x["step_id"])

    output: list[dict[str, Any]] = []
    for row in rows:
        current_op = row["op"]
        if current_op not in {"extrude", "revolve"}:
            continue
        history = [h for h in by_group[row["group_index"]] if h["step_id"] < row["step_id"]]
        if len(history) < 2:
            continue
        label_map = labels.get((row["group_index"], row["step_id"]), {})
        positives = {sid for sid, value in label_map.items() if value > 0}
        pool = candidate_pool(history, positives, max_candidate_steps)
        cur_instr_path = ""
        cur_key = f"{row['group_index']}/step{row['step_id']}"
        if cache_instruction_embeddings:
            cur_instr_path = _INSTRUCTION_PATH_CACHE.setdefault(
                cur_key,
                ensure_text_embedding(row["instruction"], output_dir, cur_key, dim=text_dim),
            )
        candidates = []
        for hist in pool:
            hist_instr_path = ""
            hist_key = f"{hist['group_index']}/step{hist['step_id']}"
            if cache_instruction_embeddings:
                hist_instr_path = _INSTRUCTION_PATH_CACHE.setdefault(
                    hist_key,
                    ensure_text_embedding(hist["instruction"], output_dir, hist_key, dim=text_dim),
                )
            candidates.append(
                {
                    "step_id": hist["step_id"],
                    "sample_id": hist["sample_id"],
                    "instruction": hist["instruction"],
                    "target_code": hist["target_code"],
                    "op": hist["op"] or "other",
                    "pred_embedding_path": hist["pred_embedding_path"],
                    "instruction_embedding_path": hist_instr_path,
                    "label": float(label_map.get(hist["step_id"], 0.0)),
                }
            )
        output.append(
            {
                "sample_id": row["sample_id"],
                "group_index": row["group_index"],
                "step_id": row["step_id"],
                "split": split,
                "current_op": current_op,
                "instruction": row["instruction"],
                "target_code": row["target_code"],
                "current_pred_embedding_path": row["pred_embedding_path"],
                "current_instruction_embedding_path": cur_instr_path,
                "history_candidates": candidates,
            }
        )
    return output


def main() -> None:
    defaults = SelectorDefaults()
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_manifest", default=DEFAULT_TRAIN_STAGE2_MANIFEST)
    parser.add_argument("--test_manifest", default=DEFAULT_TEST_STAGE2_MANIFEST)
    parser.add_argument("--interaction_labels", default=DEFAULT_INTERACTION_LABELS)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--pred_embedding_dir", default=DEFAULT_PRED_EMB_DIR)
    parser.add_argument("--dedup_csv", default=DEFAULT_DEDUP_CSV)
    parser.add_argument("--max_candidate_steps", type=int, default=defaults.max_candidate_steps)
    parser.add_argument("--text_dim", type=int, default=defaults.text_dim)
    parser.add_argument("--cache_instruction_embeddings", action="store_true")
    args = parser.parse_args()

    labels = read_interaction_labels(args.interaction_labels)
    dedup_map = load_dedup_map(args.dedup_csv)
    train = build_split(
        args.train_manifest, "train", labels, args.output_dir, args.pred_embedding_dir,
        dedup_map, args.max_candidate_steps, args.text_dim, args.cache_instruction_embeddings
    )
    test = build_split(
        args.test_manifest, "test", labels, args.output_dir, args.pred_embedding_dir,
        dedup_map, args.max_candidate_steps, args.text_dim, args.cache_instruction_embeddings
    )
    output_dir = Path(args.output_dir)
    n_train = write_jsonl(output_dir / "selector_train_extrude_revolve.jsonl", train)
    n_test = write_jsonl(output_dir / "selector_test_extrude_revolve.jsonl", test)
    print(f"wrote train={n_train} test={n_test} to {output_dir}")


if __name__ == "__main__":
    main()
