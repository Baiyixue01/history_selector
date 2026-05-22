from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def read_jsonl(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | os.PathLike[str], rows: Iterable[dict[str, Any]]) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def normalize_op(op: Any, instruction: str = "") -> str | None:
    text = f"{op or ''} {instruction or ''}".lower()
    if "fillet" in text or "chamfer" in text:
        return None
    if "revolve" in text:
        return "revolve"
    if "extrude" in text:
        return "extrude"
    return None


def coalesce(row: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return default


def parse_step_id(value: Any, fallback_text: str = "") -> int | None:
    if value is not None and value != "":
        try:
            return int(value)
        except (TypeError, ValueError):
            pass
    match = re.search(r"(?:step|_step)(\d+)", fallback_text, flags=re.I)
    if match:
        return int(match.group(1))
    return None


def canonical_sample_id(group_index: str, step_id: int) -> str:
    return f"{group_index}/step{step_id}"


def embedding_file_for(pred_dir: str, group_index: str, step_id: int) -> str:
    return str(Path(pred_dir) / f"{group_index}_step{step_id}.npy")


def load_dedup_map(path: str | None) -> dict[str, str]:
    if not path or not Path(path).exists():
        return {}
    mapping: dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            group = coalesce(row, "group_index", "group", "id")
            dup = coalesce(row, "duplicate_of_group_index", "duplicate_of", "dedup_group_index")
            if group and dup:
                mapping[str(group)] = str(dup)
    return mapping


def resolve_pred_embedding_path(
    row: dict[str, Any],
    pred_dir: str,
    dedup_map: dict[str, str] | None = None,
) -> str:
    existing = coalesce(row, "pred_embedding_path", "pred_emb_path", "z_pred_path")
    if existing:
        return str(existing)
    group = str(coalesce(row, "group_index", "group", "group_id", default=""))
    step_id = parse_step_id(coalesce(row, "step_id", "step"), str(coalesce(row, "sample_id", default="")))
    if step_id is None:
        return ""
    resolved_group = (dedup_map or {}).get(group, group)
    return embedding_file_for(pred_dir, resolved_group, step_id)


def deterministic_text_embedding(text: str, dim: int = 384) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[A-Za-z0-9_]+", (text or "").lower())
    for token in tokens or [""]:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=16).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


def ensure_text_embedding(text: str, output_dir: str, key: str, dim: int = 384) -> str:
    safe = hashlib.sha1(key.encode("utf-8")).hexdigest()
    path = Path(output_dir) / "instruction_embeddings" / f"{safe}.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        np.save(path, deterministic_text_embedding(text, dim=dim))
    return str(path)


def read_interaction_labels(path: str) -> dict[tuple[str, int], dict[int, float]]:
    if path.endswith(".jsonl"):
        return _read_interaction_jsonl(path)
    return _read_interaction_csv(path)


def _read_interaction_jsonl(path: str) -> dict[tuple[str, int], dict[int, float]]:
    labels: dict[tuple[str, int], dict[int, float]] = {}
    for row in read_jsonl(path):
        group = str(coalesce(row, "group_index", "group", "group_id", default=""))
        step_id = parse_step_id(coalesce(row, "step_id", "current_step_id"), str(coalesce(row, "sample_id", default="")))
        if not group or step_id is None:
            continue
        if isinstance(row.get("labels"), dict):
            labels[(group, step_id)] = {int(k): float(v) for k, v in row["labels"].items()}
        else:
            positives = coalesce(row, "positive_step_ids", "positive_ids", "history_step_ids", default=[])
            labels[(group, step_id)] = {int(v): 1.0 for v in positives}
    return labels


def _split_ids(value: Any) -> list[int]:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return [int(v) for v in value]
    text = str(value)
    return [int(v) for v in re.findall(r"\d+", text)]


def _read_interaction_csv(path: str) -> dict[tuple[str, int], dict[int, float]]:
    labels: dict[tuple[str, int], dict[int, float]] = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            group = str(coalesce(row, "group_index", "group", "group_id", "sample_group", default=""))
            if "/step" in group:
                group = group.split("/step", 1)[0]
            cur = parse_step_id(
                coalesce(row, "step_id", "current_step_id", "current_step", "target_step"),
                " ".join(str(v) for v in row.values()),
            )
            if not group or cur is None:
                continue
            acted = coalesce(row, "acted_group_index_list")
            if acted:
                try:
                    acted_values = json.loads(acted)
                except json.JSONDecodeError:
                    acted_values = _split_ids(acted)
                for item in acted_values:
                    hist = parse_step_id(None, str(item))
                    if hist is not None:
                        labels.setdefault((group, cur), {})[hist] = 1.0
                continue
            hist = parse_step_id(
                coalesce(row, "history_step_id", "hist_step_id", "prev_step_id", "source_step_id"),
                "",
            )
            if hist is not None:
                label = float(coalesce(row, "label", "value", "interaction", default=1.0))
                labels.setdefault((group, cur), {})[hist] = label
                continue
            positives = _split_ids(coalesce(row, "positive_step_ids", "positive_ids", "history_step_ids"))
            if positives:
                labels.setdefault((group, cur), {}).update({sid: 1.0 for sid in positives})
    return labels


def relative_distance_features(current_step: int, history_step: int, max_steps: int = 128, tau: float = 8.0) -> list[float]:
    distance = max(1, int(current_step) - int(history_step))
    return [
        distance / float(max_steps),
        math.exp(-distance / float(tau)),
        1.0 if distance == 1 else 0.0,
        1.0 if distance <= 3 else 0.0,
        1.0 if distance <= 8 else 0.0,
    ]


def extract_step_code(pre_code_root: str, group_index: str, step_id: int) -> str:
    path = Path(pre_code_root) / group_index / f"{group_index}_step{step_id}.py"
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="ignore")
    marker = re.compile(r"^##\s*step(\d+)\s*:", re.I | re.M)
    matches = list(marker.finditer(text))
    if not matches:
        return text
    for idx, match in enumerate(matches):
        if int(match.group(1)) == step_id:
            start = match.start()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            return text[start:end].strip()
    return ""
