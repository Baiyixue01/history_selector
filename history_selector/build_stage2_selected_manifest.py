from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .config import DEFAULT_OUTPUT_ROOT, SelectorDefaults
from .select_history import load_model, select_for_row
from .utils import read_jsonl, write_jsonl


def render_selected_history(candidates: list[dict], token_budget: int) -> str:
    chunks: list[str] = []
    budget_chars = token_budget * 4
    for cand in sorted(candidates, key=lambda x: int(x["step_id"])):
        text = (
            f"Step {cand['step_id']}:\n"
            f"Instruction: {cand.get('instruction', '')}\n"
            f"Code:\n{cand.get('target_code', '')}\n"
        )
        chunks.append(text)
    rendered = "\n".join(chunks)
    if len(rendered) > budget_chars:
        rendered = rendered[-budget_chars:]
    return rendered


def main() -> None:
    defaults = SelectorDefaults()
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage2_manifest", required=False)
    parser.add_argument("--selector_manifest", default=f"{DEFAULT_OUTPUT_ROOT}/selector_train_extrude_revolve.jsonl")
    parser.add_argument("--checkpoint", default=f"{DEFAULT_OUTPUT_ROOT}/checkpoints/mlp_selector_v1/best.pt")
    parser.add_argument("--output", default=f"{DEFAULT_OUTPUT_ROOT}/train_stage2_selected_history_extrude_revolve.jsonl")
    parser.add_argument("--top_k", type=int, default=defaults.top_k)
    parser.add_argument("--max_steps", type=int, default=defaults.max_steps)
    parser.add_argument("--selected_history_token_budget", type=int, default=3000)
    parser.add_argument("--mandatory_recent_step", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model(args.checkpoint, device)
    max_steps = int(ckpt.get("max_steps", args.max_steps))
    selector_rows = read_jsonl(args.selector_manifest)
    output = []
    for row in selector_rows:
        selected = select_for_row(model, row, args.top_k, max_steps, device, args.mandatory_recent_step)
        selected_history = render_selected_history(
            selected["selected_candidates"], args.selected_history_token_budget
        )
        output.append(
            {
                "sample_id": row["sample_id"],
                "group_index": row["group_index"],
                "step_id": row["step_id"],
                "selection_method": "mlp_selector_v1",
                "selected_step_ids": selected["selected_step_ids"],
                "selected_scores": selected["selected_scores"],
                "selected_history": selected_history,
                "instruction": row.get("instruction", ""),
                "target_code": row.get("target_code", ""),
                "pred_embedding_path": row.get("current_pred_embedding_path", ""),
                "current_op": row.get("current_op", ""),
            }
        )
    count = write_jsonl(args.output, output)
    print(f"wrote {count} selected-history rows to {Path(args.output)}")


if __name__ == "__main__":
    main()

