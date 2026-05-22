from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .utils import deterministic_text_embedding, relative_distance_features


OP_TO_ID = {"extrude": 0, "revolve": 1, "other": 2}
_TEXT_CACHE: dict[tuple[str, int], np.ndarray] = {}
_NPY_CACHE: dict[tuple[str, int | None], np.ndarray] = {}


def load_npy_or_zeros(path: str | None, dim: int | None = None) -> np.ndarray:
    cache_key = (path or "", dim)
    if cache_key in _NPY_CACHE:
        return _NPY_CACHE[cache_key]
    if path and Path(path).exists():
        arr = np.load(path).astype(np.float32).reshape(-1)
        if dim is None or arr.shape[0] == dim:
            _NPY_CACHE[cache_key] = arr
            return arr
        if arr.shape[0] > dim:
            out = arr[:dim]
            _NPY_CACHE[cache_key] = out
            return out
        out = np.zeros(dim, dtype=np.float32)
        out[: arr.shape[0]] = arr
        _NPY_CACHE[cache_key] = out
        return out
    if dim is None:
        raise FileNotFoundError(f"missing embedding and dim is unknown: {path}")
    return np.zeros(dim, dtype=np.float32)


def load_text_embedding(path: str | None, text: str, dim: int) -> np.ndarray:
    if path and Path(path).exists():
        return load_npy_or_zeros(path, dim)
    key = (text or "", dim)
    if key not in _TEXT_CACHE:
        _TEXT_CACHE[key] = deterministic_text_embedding(text, dim)
    return _TEXT_CACHE[key]


def infer_embedding_dim(manifest_rows: list[dict], key: str, fallback: int) -> int:
    for row in manifest_rows:
        path = row.get(key)
        if path and Path(path).exists():
            return int(np.load(path).reshape(-1).shape[0])
        for cand in row.get("history_candidates", []):
            path = cand.get(key.replace("current_", ""))
            if path and Path(path).exists():
                return int(np.load(path).reshape(-1).shape[0])
    return fallback


def pair_to_tensors(
    row: dict,
    candidate: dict,
    action_dim: int,
    text_dim: int,
    max_steps: int,
) -> dict[str, torch.Tensor]:
    cur_step = int(row["step_id"])
    hist_step = int(candidate["step_id"])
    rel = relative_distance_features(cur_step, hist_step, max_steps=max_steps)
    current_action = load_npy_or_zeros(row.get("current_pred_embedding_path"), action_dim)
    current_text = load_text_embedding(
        row.get("current_instruction_embedding_path"),
        row.get("instruction", ""),
        text_dim,
    )
    history_action = load_npy_or_zeros(candidate.get("pred_embedding_path"), action_dim)
    history_text = load_text_embedding(
        candidate.get("instruction_embedding_path"),
        candidate.get("instruction", ""),
        text_dim,
    )
    return {
        "current_action": torch.from_numpy(current_action),
        "current_text": torch.from_numpy(current_text),
        "current_step": torch.tensor([cur_step / float(max_steps)], dtype=torch.float32),
        "history_action": torch.from_numpy(history_action),
        "history_text": torch.from_numpy(history_text),
        "history_step": torch.tensor([hist_step / float(max_steps)], dtype=torch.float32),
        "history_op": torch.tensor(OP_TO_ID.get(candidate.get("op", "other"), 2), dtype=torch.long),
        "rel": torch.tensor(rel, dtype=torch.float32),
        "label": torch.tensor(float(candidate.get("label", 0.0)), dtype=torch.float32),
    }
