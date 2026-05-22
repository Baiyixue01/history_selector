from __future__ import annotations

import argparse
import math
from collections import defaultdict

import numpy as np
import torch

from .config import DEFAULT_OUTPUT_ROOT, SelectorDefaults
from .select_history import load_model, score_row
from .utils import read_jsonl


def metrics_for(scores: list[dict], top_k: int) -> dict[str, float]:
    positives = {int(c["step_id"]) for c in scores if float(c.get("label", 0.0)) > 0}
    if not positives:
        return {}
    ranked = sorted(scores, key=lambda x: x["score"], reverse=True)
    top = ranked[:top_k]
    top_ids = [int(c["step_id"]) for c in top]
    hits = [sid for sid in top_ids if sid in positives]
    precision = len(hits) / float(top_k)
    recall = len(hits) / float(len(positives))
    hit = 1.0 if hits else 0.0
    rr = 0.0
    for idx, item in enumerate(ranked, start=1):
        if int(item["step_id"]) in positives:
            rr = 1.0 / idx
            break
    dcg = 0.0
    for idx, item in enumerate(top, start=1):
        rel = float(item.get("label", 0.0))
        dcg += rel / math.log2(idx + 1)
    ideal_labels = sorted([float(c.get("label", 0.0)) for c in scores], reverse=True)[:top_k]
    idcg = sum(rel / math.log2(idx + 1) for idx, rel in enumerate(ideal_labels, start=1))
    return {
        f"precision@{top_k}": precision,
        f"recall@{top_k}": recall,
        f"hit@{top_k}": hit,
        "mrr": rr,
        f"ndcg@{top_k}": dcg / idcg if idcg > 0 else 0.0,
    }


def baseline_scores(row: dict, method: str) -> list[dict]:
    candidates = [dict(c) for c in row.get("history_candidates", [])]
    if method == "recent":
        for c in candidates:
            c["score"] = float(c["step_id"])
    elif method == "random":
        rng = np.random.default_rng(abs(hash(row["sample_id"])) % (2**32))
        for c in candidates:
            c["score"] = float(rng.random())
    return candidates


def bucket(history_len: int) -> str:
    if history_len <= 4:
        return "history_len_1_4"
    if history_len <= 12:
        return "history_len_5_12"
    if history_len <= 32:
        return "history_len_13_32"
    return "history_len_gt_32"


def summarize(groups: dict[str, list[dict[str, float]]]) -> None:
    for name, rows in groups.items():
        if not rows:
            continue
        keys = rows[0].keys()
        values = {k: float(np.mean([r[k] for r in rows])) for k in keys}
        metric_str = " ".join(f"{k}={v:.4f}" for k, v in values.items())
        print(f"{name} n={len(rows)} {metric_str}")


def main() -> None:
    defaults = SelectorDefaults()
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=f"{DEFAULT_OUTPUT_ROOT}/selector_test_extrude_revolve.jsonl")
    parser.add_argument("--checkpoint", default=f"{DEFAULT_OUTPUT_ROOT}/checkpoints/mlp_selector_v1/best.pt")
    parser.add_argument("--top_k", type=int, default=defaults.top_k)
    parser.add_argument("--max_steps", type=int, default=defaults.max_steps)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model(args.checkpoint, device)
    max_steps = int(ckpt.get("max_steps", args.max_steps))
    rows = read_jsonl(args.manifest)
    groups: dict[str, list[dict[str, float]]] = defaultdict(list)
    recent: list[dict[str, float]] = []
    random_rows: list[dict[str, float]] = []
    for row in rows:
        scores = score_row(model, row, max_steps, device)
        m = metrics_for(scores, args.top_k)
        if not m:
            continue
        groups["overall"].append(m)
        groups[str(row.get("current_op", "unknown"))].append(m)
        groups[bucket(len(row.get("history_candidates", [])))].append(m)
        recent_m = metrics_for(baseline_scores(row, "recent"), args.top_k)
        random_m = metrics_for(baseline_scores(row, "random"), args.top_k)
        if recent_m:
            recent.append(recent_m)
        if random_m:
            random_rows.append(random_m)
    summarize(groups)
    summarize({"baseline_recent": recent, "baseline_random": random_rows})


if __name__ == "__main__":
    main()

