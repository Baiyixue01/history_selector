from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import DEFAULT_OUTPUT_ROOT, SelectorDefaults
from .dataset import SelectorPairDataset
from .features import infer_embedding_dim
from .model import PairwiseHistorySelector
from .utils import read_jsonl


def collate(batch: list[dict]) -> dict[str, torch.Tensor]:
    return {key: torch.stack([item[key] for item in batch]) for key in batch[0]}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate_loss(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    loss_fn = nn.BCEWithLogitsLoss()
    losses: list[float] = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(batch)
            losses.append(float(loss_fn(logits, batch["label"]).item()))
    return float(np.mean(losses)) if losses else float("inf")


def main() -> None:
    defaults = SelectorDefaults()
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_manifest", default=f"{DEFAULT_OUTPUT_ROOT}/selector_train_extrude_revolve.jsonl")
    parser.add_argument("--test_manifest", default=f"{DEFAULT_OUTPUT_ROOT}/selector_test_extrude_revolve.jsonl")
    parser.add_argument("--output_dir", default=f"{DEFAULT_OUTPUT_ROOT}/checkpoints/mlp_selector_v1")
    parser.add_argument("--top_k", type=int, default=defaults.top_k)
    parser.add_argument("--max_candidate_steps", type=int, default=defaults.max_candidate_steps)
    parser.add_argument("--hidden_dim", type=int, default=defaults.hidden_dim)
    parser.add_argument("--op_dim", type=int, default=defaults.op_dim)
    parser.add_argument("--dropout", type=float, default=defaults.dropout)
    parser.add_argument("--batch_size", type=int, default=defaults.batch_size)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--learning_rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--weight_decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--num_workers", type=int, default=defaults.num_workers)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--text_dim", type=int, default=defaults.text_dim)
    parser.add_argument("--action_dim", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=defaults.max_steps)
    args = parser.parse_args()

    set_seed(args.seed)
    rows = read_jsonl(args.train_manifest)
    action_dim = args.action_dim or infer_embedding_dim(rows, "current_pred_embedding_path", 1536)
    text_dim = args.text_dim
    train_ds = SelectorPairDataset(args.train_manifest, action_dim, text_dim, args.max_steps, seed=args.seed)
    test_ds = SelectorPairDataset(args.test_manifest, action_dim, text_dim, args.max_steps, seed=args.seed)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PairwiseHistorySelector(
        action_dim=action_dim,
        text_dim=text_dim,
        hidden_dim=args.hidden_dim,
        op_dim=args.op_dim,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses: list[float] = []
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(batch)
            loss = loss_fn(logits, batch["label"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.item()))
        val = evaluate_loss(model, test_loader, device)
        train_loss = float(np.mean(losses)) if losses else float("inf")
        print(f"epoch={epoch} train_loss={train_loss:.6f} val_loss={val:.6f}")
        ckpt = {
            "model": model.state_dict(),
            "config": model.checkpoint_config(),
            "epoch": epoch,
            "val_loss": val,
            "top_k": args.top_k,
            "max_steps": args.max_steps,
        }
        torch.save(ckpt, output_dir / "last.pt")
        if val < best:
            best = val
            torch.save(ckpt, output_dir / "best.pt")
    print(f"saved best checkpoint to {output_dir / 'best.pt'}")


if __name__ == "__main__":
    main()

