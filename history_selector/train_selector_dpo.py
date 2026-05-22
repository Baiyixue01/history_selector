from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .config import DEFAULT_OUTPUT_ROOT, SelectorDefaults
from .features import pair_to_tensors
from .model import PairwiseHistorySelector
from .select_history import load_model
from .utils import read_jsonl


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PreferenceDataset(Dataset):
    def __init__(self, path: str) -> None:
        self.rows = read_jsonl(path)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        return self.rows[idx]


def collate_identity(batch: list[dict]) -> list[dict]:
    return batch


def make_current_row(pref: dict) -> dict:
    return {
        "sample_id": pref["sample_id"],
        "group_index": pref["group_index"],
        "step_id": int(pref["step_id"]),
        "current_op": pref.get("current_op"),
        "instruction": pref.get("instruction", ""),
        "target_code": pref.get("target_code", ""),
        "current_pred_embedding_path": pref.get("current_pred_embedding_path", ""),
        "current_instruction_embedding_path": pref.get("current_instruction_embedding_path", ""),
    }


def subset_logprob(
    model: PairwiseHistorySelector,
    pref: dict,
    subset_key: str,
    action_dim: int,
    text_dim: int,
    max_steps: int,
    device: torch.device,
) -> torch.Tensor:
    current = make_current_row(pref)
    candidates = pref.get(subset_key, [])
    if not candidates:
        return torch.tensor(-50.0, device=device)
    logits = []
    for cand in candidates:
        tensors = pair_to_tensors(current, cand, action_dim, text_dim, max_steps)
        batch = {k: v.unsqueeze(0).to(device) for k, v in tensors.items()}
        logits.append(model(batch).squeeze(0))
    stacked = torch.stack(logits)
    # Treat selected subset probability as independent Bernoulli inclusion scores.
    return F.logsigmoid(stacked).mean()


def train_epoch(
    policy: PairwiseHistorySelector,
    reference: PairwiseHistorySelector,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    beta: float,
    max_steps: int,
) -> float:
    policy.train()
    reference.eval()
    losses: list[float] = []
    action_dim = policy.action_dim
    text_dim = policy.text_dim
    for batch_rows in loader:
        batch_losses = []
        for pref in batch_rows:
            pi_chosen = subset_logprob(
                policy, pref, "chosen_history_candidates", action_dim, text_dim, max_steps, device
            )
            pi_rejected = subset_logprob(
                policy, pref, "rejected_history_candidates", action_dim, text_dim, max_steps, device
            )
            with torch.no_grad():
                ref_chosen = subset_logprob(
                    reference, pref, "chosen_history_candidates", action_dim, text_dim, max_steps, device
                )
                ref_rejected = subset_logprob(
                    reference, pref, "rejected_history_candidates", action_dim, text_dim, max_steps, device
                )
            pi_logratio = pi_chosen - pi_rejected
            ref_logratio = ref_chosen - ref_rejected
            batch_losses.append(-F.logsigmoid(beta * (pi_logratio - ref_logratio)))
        loss = torch.stack(batch_losses).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else 0.0


@torch.no_grad()
def eval_loss(
    policy: PairwiseHistorySelector,
    reference: PairwiseHistorySelector,
    loader: DataLoader,
    device: torch.device,
    beta: float,
    max_steps: int,
) -> float:
    policy.eval()
    reference.eval()
    losses: list[float] = []
    action_dim = policy.action_dim
    text_dim = policy.text_dim
    for batch_rows in loader:
        batch_losses = []
        for pref in batch_rows:
            pi_chosen = subset_logprob(
                policy, pref, "chosen_history_candidates", action_dim, text_dim, max_steps, device
            )
            pi_rejected = subset_logprob(
                policy, pref, "rejected_history_candidates", action_dim, text_dim, max_steps, device
            )
            ref_chosen = subset_logprob(
                reference, pref, "chosen_history_candidates", action_dim, text_dim, max_steps, device
            )
            ref_rejected = subset_logprob(
                reference, pref, "rejected_history_candidates", action_dim, text_dim, max_steps, device
            )
            batch_losses.append(
                -F.logsigmoid(beta * ((pi_chosen - pi_rejected) - (ref_chosen - ref_rejected)))
            )
        losses.append(float(torch.stack(batch_losses).mean().item()))
    return float(np.mean(losses)) if losses else 0.0


def main() -> None:
    defaults = SelectorDefaults()
    parser = argparse.ArgumentParser()
    parser.add_argument("--pref_manifest", default=f"{DEFAULT_OUTPUT_ROOT}/dpo_prefs_extrude_revolve.jsonl")
    parser.add_argument("--init_checkpoint", default=f"{DEFAULT_OUTPUT_ROOT}/checkpoints/mlp_selector_v1/best.pt")
    parser.add_argument("--output_dir", default=f"{DEFAULT_OUTPUT_ROOT}/checkpoints/mlp_selector_dpo_v1")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--max_steps", type=int, default=defaults.max_steps)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--val_fraction", type=float, default=0.05)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy, ckpt = load_model(args.init_checkpoint, device)
    reference, _ = load_model(args.init_checkpoint, device)
    for param in reference.parameters():
        param.requires_grad_(False)
    max_steps = int(ckpt.get("max_steps", args.max_steps))

    dataset = PreferenceDataset(args.pref_manifest)
    indices = list(range(len(dataset)))
    random.shuffle(indices)
    val_size = int(len(indices) * args.val_fraction)
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]
    train_ds = torch.utils.data.Subset(dataset, train_indices)
    val_ds = torch.utils.data.Subset(dataset, val_indices) if val_indices else None
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_identity)
    val_loader = (
        DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_identity)
        if val_ds is not None
        else None
    )

    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        train = train_epoch(policy, reference, train_loader, optimizer, device, args.beta, max_steps)
        val = eval_loss(policy, reference, val_loader, device, args.beta, max_steps) if val_loader else train
        print(f"epoch={epoch} train_dpo_loss={train:.6f} val_dpo_loss={val:.6f}")
        out = {
            "model": policy.state_dict(),
            "config": policy.checkpoint_config(),
            "epoch": epoch,
            "val_loss": val,
            "beta": args.beta,
            "max_steps": max_steps,
            "init_checkpoint": args.init_checkpoint,
        }
        torch.save(out, output_dir / "last.pt")
        if val <= best:
            best = val
            torch.save(out, output_dir / "best.pt")
    print(f"saved DPO selector checkpoint to {output_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
