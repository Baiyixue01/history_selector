from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .config import DEFAULT_OUTPUT_ROOT, SelectorDefaults
from .features import pair_to_tensors
from .model import PairwiseHistorySelector
from .utils import read_jsonl, write_jsonl


def load_model(checkpoint: str, device: torch.device) -> tuple[PairwiseHistorySelector, dict]:
    ckpt = torch.load(checkpoint, map_location=device)
    model = PairwiseHistorySelector(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def score_row(model: PairwiseHistorySelector, row: dict, max_steps: int, device: torch.device) -> list[dict]:
    scored: list[dict] = []
    action_dim = model.action_dim
    text_dim = model.text_dim
    with torch.no_grad():
        for cand in row.get("history_candidates", []):
            tensors = pair_to_tensors(row, cand, action_dim, text_dim, max_steps)
            batch = {k: v.unsqueeze(0).to(device) for k, v in tensors.items()}
            score = float(model(batch).item())
            out = dict(cand)
            out["score"] = score
            scored.append(out)
    return scored


def select_for_row(
    model: PairwiseHistorySelector,
    row: dict,
    top_k: int,
    max_steps: int,
    device: torch.device,
    mandatory_recent_step: bool = False,
) -> dict:
    scored = score_row(model, row, max_steps, device)
    selected = sorted(scored, key=lambda x: x["score"], reverse=True)[:top_k]
    if mandatory_recent_step and scored:
        recent = max(scored, key=lambda x: int(x["step_id"]))
        if all(int(c["step_id"]) != int(recent["step_id"]) for c in selected):
            selected = (selected + [recent])[:top_k]
    selected_by_step = sorted(selected, key=lambda x: int(x["step_id"]))
    return {
        "sample_id": row["sample_id"],
        "group_index": row["group_index"],
        "step_id": row["step_id"],
        "current_op": row.get("current_op"),
        "selected_step_ids": [int(c["step_id"]) for c in selected_by_step],
        "selected_scores": [float(c["score"]) for c in selected_by_step],
        "selected_candidates": selected_by_step,
    }


def main() -> None:
    defaults = SelectorDefaults()
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=f"{DEFAULT_OUTPUT_ROOT}/selector_test_extrude_revolve.jsonl")
    parser.add_argument("--checkpoint", default=f"{DEFAULT_OUTPUT_ROOT}/checkpoints/mlp_selector_v1/best.pt")
    parser.add_argument("--output", default=f"{DEFAULT_OUTPUT_ROOT}/selected_history_extrude_revolve.jsonl")
    parser.add_argument("--top_k", type=int, default=defaults.top_k)
    parser.add_argument("--max_steps", type=int, default=defaults.max_steps)
    parser.add_argument("--mandatory_recent_step", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model(args.checkpoint, device)
    max_steps = int(ckpt.get("max_steps", args.max_steps))
    rows = read_jsonl(args.manifest)
    output = [
        select_for_row(model, row, args.top_k, max_steps, device, args.mandatory_recent_step)
        for row in rows
    ]
    count = write_jsonl(args.output, output)
    print(f"wrote {count} selections to {Path(args.output)}")


if __name__ == "__main__":
    main()

