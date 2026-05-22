#!/usr/bin/env python3
"""Build an op-cad evaluator-ready test set with selector-truncated prompt pre_code.

The generated prompt_pre_code directory is for model prompting only. The evaluator
should still use the original executable pre_code/full_pre_code for geometry
execution.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from pathlib import Path
from typing import Any

import torch

from stage2_code_decoder.history_selector.build_dpo_preferences import (
    render_history,
    score_row,
    token_len_candidate,
)
from stage2_code_decoder.history_selector.select_history import load_model
from stage2_code_decoder.history_selector.utils import read_jsonl


DEFAULT_SELECTOR_MANIFESTS = [
    "/home/baiyixue/project/history_selector/selector_test_extrude_revolve.jsonl",
    "/home/baiyixue/project/history_selector/selector_train_extrude_revolve.jsonl",
]


def estimate_tokens(text: str, chars_per_token: float) -> int:
    return int(math.ceil(len(text or "") / chars_per_token))


def load_prev_code(pid: str, base_dir: Path) -> tuple[str, Path | None]:
    if pid.endswith("/step0"):
        return "", None
    parts = pid.split("/")
    fname = "_".join(parts) + ".py"
    candidates = []
    if len(parts) > 1:
        candidates.append(base_dir.joinpath(*parts[:-1], fname))
    candidates.append(base_dir / fname)
    for p in candidates:
        if p.exists():
            return p.read_text(encoding="utf-8"), p
    return "", None


def split_members(path: str | None, key: str) -> set[str] | None:
    if not path:
        return None
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    vals = obj[key] if isinstance(obj, dict) else obj
    return {str(v) for v in vals}


def pid_to_selector_sample_id(pid: str) -> str:
    group, step = pid.split("/step", 1)
    return f"{group}_step{int(step)}"


def pid_parts(pid: str) -> tuple[str, int]:
    group, step = pid.split("/step", 1)
    return group, int(step)


def write_prompt_pre_code(out_dir: Path, pid: str, text: str) -> None:
    group, step = pid_parts(pid)
    fname = f"{group}_step{step}.py"
    nested = out_dir / group / fname
    flat = out_dir / fname
    nested.parent.mkdir(parents=True, exist_ok=True)
    nested.write_text(text, encoding="utf-8")
    flat.write_text(text, encoding="utf-8")


def load_selector_rows(paths: list[str]) -> tuple[dict[str, dict[str, Any]], dict[str, str], dict[str, int]]:
    rows: dict[str, dict[str, Any]] = {}
    sources: dict[str, str] = {}
    counts: dict[str, int] = {}
    for raw_path in paths:
        path = Path(raw_path)
        if not path.exists():
            counts[str(path)] = 0
            continue
        loaded = 0
        for row in read_jsonl(path):
            sample_id = str(row.get("sample_id", ""))
            if not sample_id or sample_id in rows:
                continue
            rows[sample_id] = row
            sources[sample_id] = str(path)
            loaded += 1
        counts[str(path)] = loaded
    return rows, sources, counts


def select_history_text(
    model,
    selector_row: dict[str, Any],
    cutoff_len: int,
    top_k: int,
    max_steps: int,
    chars_per_token: float,
    device: torch.device,
) -> tuple[str, list[int], int]:
    scored = score_row(model, selector_row, max_steps, device)
    by_step = {int(c["step_id"]): c for c in scored}
    current_step = int(selector_row["step_id"])
    forced = by_step.get(current_step - 1)

    selected: list[dict[str, Any]] = []
    used = 0
    if forced is not None:
        cost = token_len_candidate(forced, chars_per_token)
        if cost <= cutoff_len:
            selected.append(forced)
            used += cost

    for cand in sorted(scored, key=lambda x: float(x.get("score", 0.0)), reverse=True):
        if forced is not None and int(cand["step_id"]) == int(forced["step_id"]):
            continue
        if len(selected) >= top_k:
            break
        cost = token_len_candidate(cand, chars_per_token)
        if selected and used + cost > cutoff_len:
            continue
        if cost > cutoff_len:
            continue
        selected.append(cand)
        used += cost

    selected = sorted(selected, key=lambda x: int(x["step_id"]))
    text, toks = render_history(selected, cutoff_len, chars_per_token)
    return text, [int(c["step_id"]) for c in selected], toks


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts-csv", default="/home/baiyixue/project/flowcad/data/prompt.csv")
    ap.add_argument("--split-json", default="/home/baiyixue/project/flowcad/data/split_result.json")
    ap.add_argument("--split-key", default="test")
    ap.add_argument("--pre-code-dir", default="/home/baiyixue/project/flowcad/data/pre_code")
    ap.add_argument(
        "--selector-manifest",
        action="append",
        default=None,
        help="Repeatable. Defaults to selector test manifest first, then train manifest.",
    )
    ap.add_argument(
        "--checkpoint",
        default="/home/baiyixue/project/history_selector/checkpoints/mlp_selector_dpo_3b_7b_geom_v1/best.pt",
    )
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--cutoff-len", type=int, default=4096)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=128)
    ap.add_argument("--chars-per-token", type=float, default=4.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fail-on-missing-selector", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    manifest_paths = args.selector_manifest or DEFAULT_SELECTOR_MANIFESTS

    out = Path(args.output_dir)
    if out.exists():
        shutil.rmtree(out)
    pre_out = out / "prompt_pre_code"
    out.mkdir(parents=True, exist_ok=True)
    pre_out.mkdir(parents=True, exist_ok=True)

    members = split_members(args.split_json, args.split_key)
    selector_rows, selector_sources, manifest_counts = load_selector_rows(manifest_paths)

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    model, ckpt = load_model(args.checkpoint, device)
    max_steps = int(ckpt.get("max_steps", args.max_steps))

    counts = {
        "total_prompt_rows": 0,
        "split_rows": 0,
        "written_rows": 0,
        "over_cutoff": 0,
        "selector_applied": 0,
        "selector_missing": 0,
        "copied_under_cutoff": 0,
        "missing_original_pre_code": 0,
    }
    audit_path = out / "selector_precode_audit.jsonl"

    with open(args.prompts_csv, "r", encoding="utf-8-sig", newline="") as f, (
        out / "prompts.csv"
    ).open("w", encoding="utf-8", newline="") as pf, audit_path.open("w", encoding="utf-8") as af:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        writer = csv.DictWriter(pf, fieldnames=fieldnames)
        writer.writeheader()
        for row in reader:
            counts["total_prompt_rows"] += 1
            pid = str(row.get("group_index", ""))
            selector_id = pid_to_selector_sample_id(pid)
            if members is not None and pid not in members and selector_id not in members:
                continue
            if args.limit and counts["written_rows"] >= args.limit:
                break
            counts["split_rows"] += 1

            original, src = load_prev_code(pid, Path(args.pre_code_dir))
            if src is None and not pid.endswith("/step0"):
                counts["missing_original_pre_code"] += 1
            original_tokens = estimate_tokens(original, args.chars_per_token)
            output_text = original
            method = "copy_under_cutoff"
            selected_steps: list[int] = []
            selected_tokens = original_tokens
            selector_source = ""

            if original_tokens > args.cutoff_len:
                counts["over_cutoff"] += 1
                srow = selector_rows.get(selector_id)
                if srow is None:
                    counts["selector_missing"] += 1
                    method = "copy_selector_missing"
                    if args.fail_on_missing_selector:
                        raise RuntimeError(f"missing selector row for over-cutoff sample {pid} ({selector_id})")
                else:
                    output_text, selected_steps, selected_tokens = select_history_text(
                        model,
                        srow,
                        args.cutoff_len,
                        args.top_k,
                        max_steps,
                        args.chars_per_token,
                        device,
                    )
                    method = "selector"
                    selector_source = selector_sources.get(selector_id, "")
                    counts["selector_applied"] += 1
            else:
                counts["copied_under_cutoff"] += 1

            write_prompt_pre_code(pre_out, pid, output_text)
            writer.writerow(row)
            counts["written_rows"] += 1
            af.write(
                json.dumps(
                    {
                        "group_index": pid,
                        "selector_id": selector_id,
                        "method": method,
                        "original_tokens": original_tokens,
                        "selected_tokens": selected_tokens,
                        "selected_step_ids": selected_steps,
                        "source_pre_code": str(src) if src else "",
                        "selector_manifest": selector_source,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    summary = {
        **counts,
        "cutoff_len": args.cutoff_len,
        "selector_manifest_counts": manifest_counts,
        "checkpoint": args.checkpoint,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"wrote prompts_csv={out / 'prompts.csv'} prompt_pre_code={pre_out} audit={audit_path}")


if __name__ == "__main__":
    main()
