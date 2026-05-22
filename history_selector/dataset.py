from __future__ import annotations

import random

from torch.utils.data import Dataset

from .config import SelectorDefaults
from .features import pair_to_tensors
from .utils import read_jsonl


class SelectorPairDataset(Dataset):
    def __init__(
        self,
        manifest_path: str,
        action_dim: int,
        text_dim: int,
        max_steps: int = SelectorDefaults.max_steps,
        max_pairs_per_sample: int | None = None,
        seed: int = 42,
    ) -> None:
        self.rows = read_jsonl(manifest_path)
        rng = random.Random(seed)
        self.pairs: list[tuple[dict, dict]] = []
        for row in self.rows:
            candidates = list(row.get("history_candidates", []))
            if max_pairs_per_sample and len(candidates) > max_pairs_per_sample:
                pos = [c for c in candidates if float(c.get("label", 0.0)) > 0]
                neg = [c for c in candidates if float(c.get("label", 0.0)) <= 0]
                rng.shuffle(neg)
                candidates = pos + neg[: max(0, max_pairs_per_sample - len(pos))]
            self.pairs.extend((row, cand) for cand in candidates)
        self.action_dim = action_dim
        self.text_dim = text_dim
        self.max_steps = max_steps

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        row, candidate = self.pairs[idx]
        return pair_to_tensors(row, candidate, self.action_dim, self.text_dim, self.max_steps)

