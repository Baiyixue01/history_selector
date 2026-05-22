#!/usr/bin/env python3
"""Build a q3 train manifest whose over-cutoff histories are selector filtered.

This keeps the Stage 2/q3 manifest schema unchanged and only replaces `history`.
For selected rows, history is rebuilt from `pre_code_cop` step blocks so it has
the same style as the original q3 history, but skips unselected steps.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import torch
from tqdm.auto import tqdm

from stage2_code_decoder.history_selector.features import pair_to_tensors
from stage2_code_decoder.history_selector.select_history import load_model


STEP_RE = re.compile(r"^## step(\d+):.*?(?=^## step\d+:|\Z)", re.M | re.S)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def estimate_tokens(text: str, chars_per_token: float) -> int:
    return int(math.ceil(len(text or "") / chars_per_token))


def load_selector_rows(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        sample_id = str(row.get("sample_id", ""))
        if sample_id:
            out[sample_id] = row
    return out


def cop_path(pre_code_cop_dir: Path, group_index: str, step_id: int) -> Path:
    name = f"{group_index}_step{step_id}.py"
    nested = pre_code_cop_dir / group_index / name
    if nested.exists():
        return nested
    return pre_code_cop_dir / name


def parse_cop_blocks(path: Path) -> tuple[str, dict[int, str]]:
    text = path.read_text(encoding="utf-8")
    first = re.search(r"^## step\d+:", text, re.M)
    prefix = text[: first.start()].rstrip() if first else ""
    blocks: dict[int, str] = {}
    for m in STEP_RE.finditer(text):
        blocks[int(m.group(1))] = m.group(0).strip()
    return prefix, blocks


def block_cost(block: str, chars_per_token: float) -> int:
    return estimate_tokens(block, chars_per_token)


def select_steps(
    model,
    selector_row: dict[str, Any],
    blocks: dict[int, str],
    cutoff_len: int,
    top_k: int,
    max_steps: int,
    chars_per_token: float,
    device: torch.device,
) -> tuple[list[int], int]:
    scored = score_selector_row_batched(model, selector_row, max_steps, device)
    by_step = {int(c["step_id"]): c for c in scored if int(c["step_id"]) in blocks}
    current_step = int(selector_row["step_id"])

    selected: list[int] = []
    used = 0

    # Keep the immediate previous step when it fits. This preserves the local
    # continuation anchor used by downstream generation.
    recent_step = current_step - 1
    if recent_step in by_step:
        cost = block_cost(blocks[recent_step], chars_per_token)
        if cost <= cutoff_len:
            selected.append(recent_step)
            used += cost

    ranked = sorted(by_step.values(), key=lambda x: float(x.get("score", 0.0)), reverse=True)
    for cand in ranked:
        sid = int(cand["step_id"])
        if sid in selected:
            continue
        if len(selected) >= top_k:
            break
        cost = block_cost(blocks[sid], chars_per_token)
        if cost > cutoff_len:
            continue
        if selected and used + cost > cutoff_len:
            continue
        selected.append(sid)
        used += cost

    selected.sort()
    return selected, used


def score_selector_row_batched(
    model,
    row: dict[str, Any],
    max_steps: int,
    device: torch.device,
    batch_size: int = 256,
) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    candidates = list(row.get("history_candidates", []))
    action_dim = model.action_dim
    text_dim = model.text_dim
    with torch.no_grad():
        for start in range(0, len(candidates), batch_size):
            chunk = candidates[start : start + batch_size]
            tensor_rows = [pair_to_tensors(row, cand, action_dim, text_dim, max_steps) for cand in chunk]
            batch = {
                key: torch.stack([item[key] for item in tensor_rows], dim=0).to(device)
                for key in tensor_rows[0]
            }
            scores = model(batch).detach().float().cpu().view(-1).tolist()
            for cand, score in zip(chunk, scores, strict=True):
                out = dict(cand)
                out["score"] = float(score)
                scored.append(out)
    return scored


def render_selected_history(prefix: str, blocks: dict[int, str], selected: list[int]) -> str:
    chunks: list[str] = []
    if prefix:
        chunks.append(prefix)
    chunks.extend(blocks[sid] for sid in selected if sid in blocks)
    return "\n\n".join(chunks).rstrip() + ("\n" if chunks else "")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--train-manifest",
        default="/home/baiyixue/project/jepa-cad-stage2-train/stage2_code_decoder/outputs/manifests/train_stage2_manifest.jsonl",
    )
    ap.add_argument(
        "--selector-manifest",
        default="/home/baiyixue/project/history_selector/selector_train_extrude_revolve.jsonl",
    )
    ap.add_argument("--pre-code-cop-dir", default="/home/baiyixue/project/flowcad/data/pre_code_cop")
    ap.add_argument(
        "--checkpoint",
        default="/home/baiyixue/project/history_selector/checkpoints/mlp_selector_dpo_3b_7b_geom_v1/best.pt",
    )
    ap.add_argument(
        "--output",
        default="/home/baiyixue/project/jepa-cad-stage2-train/stage2_code_decoder/outputs/manifests/train_stage2_manifest_selector_dpo_mixed_copstyle.jsonl",
    )
    ap.add_argument(
        "--selector-only-output",
        default="/home/baiyixue/project/jepa-cad-stage2-train/stage2_code_decoder/outputs/manifests/train_stage2_manifest_selector_dpo_mixed_copstyle_applied_only.jsonl",
    )
    ap.add_argument(
        "--audit",
        default="/home/baiyixue/project/jepa-cad-stage2-train/stage2_code_decoder/outputs/manifests/train_stage2_manifest_selector_dpo_mixed_copstyle.audit.jsonl",
    )
    ap.add_argument(
        "--summary",
        default="/home/baiyixue/project/jepa-cad-stage2-train/stage2_code_decoder/outputs/manifests/train_stage2_manifest_selector_dpo_mixed_copstyle.summary.json",
    )
    ap.add_argument("--cutoff-len", type=int, default=4096)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=128)
    ap.add_argument("--chars-per-token", type=float, default=4.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    train_rows = read_jsonl(Path(args.train_manifest))
    selector_rows = load_selector_rows(Path(args.selector_manifest))
    pre_code_cop_dir = Path(args.pre_code_cop_dir)

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    model, ckpt = load_model(args.checkpoint, device)
    max_steps = int(ckpt.get("max_steps", args.max_steps))

    out_rows: list[dict[str, Any]] = []
    applied_rows: list[dict[str, Any]] = []
    counts = {
        "input_rows": 0,
        "written_rows": 0,
        "under_or_equal_cutoff_copied": 0,
        "over_cutoff": 0,
        "selector_applied": 0,
        "selector_missing_copied": 0,
        "pre_code_cop_missing_copied": 0,
        "pre_code_cop_no_blocks_copied": 0,
        "empty_selection_copied": 0,
    }

    audit_path = Path(args.audit)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("w", encoding="utf-8") as audit:
        for row in tqdm(train_rows, desc="build selector q3 train manifest"):
            if args.limit and counts["input_rows"] >= args.limit:
                break
            counts["input_rows"] += 1

            new_row = dict(row)
            original_history = str(row.get("history", ""))
            original_tokens = estimate_tokens(original_history, args.chars_per_token)
            method = "copy_under_or_equal_cutoff"
            selected_steps: list[int] = []
            selected_tokens = original_tokens

            if original_tokens > args.cutoff_len:
                counts["over_cutoff"] += 1
                sample_id = str(row.get("sample_id", ""))
                selector_row = selector_rows.get(sample_id)
                if selector_row is None:
                    counts["selector_missing_copied"] += 1
                    method = "copy_selector_missing"
                else:
                    group_index = str(row["group_index"])
                    step_id = int(row["step_id"])
                    cp = cop_path(pre_code_cop_dir, group_index, step_id)
                    if not cp.exists():
                        counts["pre_code_cop_missing_copied"] += 1
                        method = "copy_pre_code_cop_missing"
                    else:
                        prefix, blocks = parse_cop_blocks(cp)
                        if not blocks:
                            counts["pre_code_cop_no_blocks_copied"] += 1
                            method = "copy_pre_code_cop_no_blocks"
                        else:
                            selected_steps, selected_tokens = select_steps(
                                model,
                                selector_row,
                                blocks,
                                args.cutoff_len,
                                args.top_k,
                                max_steps,
                                args.chars_per_token,
                                device,
                            )
                            if selected_steps:
                                new_row["history"] = render_selected_history(prefix, blocks, selected_steps)
                                counts["selector_applied"] += 1
                                method = "selector"
                                applied_rows.append(dict(new_row))
                            else:
                                counts["empty_selection_copied"] += 1
                                method = "copy_empty_selection"
            else:
                counts["under_or_equal_cutoff_copied"] += 1

            out_rows.append(new_row)
            counts["written_rows"] += 1
            audit.write(
                json.dumps(
                    {
                        "sample_id": row.get("sample_id"),
                        "group_index": row.get("group_index"),
                        "step_id": row.get("step_id"),
                        "method": method,
                        "original_tokens": original_tokens,
                        "selected_tokens": selected_tokens,
                        "selected_step_ids": selected_steps,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    write_jsonl(Path(args.output), out_rows)
    write_jsonl(Path(args.selector_only_output), applied_rows)
    summary = {
        **counts,
        "selector_only_rows": len(applied_rows),
        "cutoff_len": args.cutoff_len,
        "top_k": args.top_k,
        "chars_per_token": args.chars_per_token,
        "checkpoint": args.checkpoint,
        "train_manifest": args.train_manifest,
        "selector_manifest": args.selector_manifest,
        "output": args.output,
        "selector_only_output": args.selector_only_output,
        "audit": args.audit,
    }
    Path(args.summary).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
