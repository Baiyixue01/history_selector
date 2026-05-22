from __future__ import annotations

from dataclasses import dataclass


DEFAULT_STAGE2_ROOT = "/home/baiyixue/project/jepa-cad-stage2-train"
DEFAULT_STAGE2_PKG = f"{DEFAULT_STAGE2_ROOT}/stage2_code_decoder"
DEFAULT_TRAIN_STAGE2_MANIFEST = (
    f"{DEFAULT_STAGE2_PKG}/outputs/manifests/train_stage2_manifest.jsonl"
)
DEFAULT_TEST_STAGE2_MANIFEST = (
    f"{DEFAULT_STAGE2_PKG}/outputs/manifests/test_stage2_manifest.jsonl"
)
DEFAULT_OUTPUT_ROOT = "/home/baiyixue/project/history_selector"
DEFAULT_INTERACTION_LABELS = (
    "/home/baiyixue/project/op-cad/data/"
    "acted_relationship_step_gt5_dedup_bool_ops_prefix_fixed.csv"
)
DEFAULT_PROMPT_CSV = "/home/baiyixue/project/flowcad/data/prompt.csv"
DEFAULT_DEDUP_CSV = "/home/baiyixue/project/flowcad/data/dedup.csv"
DEFAULT_PRED_EMB_DIR = (
    f"{DEFAULT_STAGE2_PKG}/outputs/embeddings/pred"
)
DEFAULT_PRE_CODE_ROOT = "/home/baiyixue/project/flowcad/data/pre_code_cop"

SUPPORTED_OPS = ("extrude", "revolve")


@dataclass(frozen=True)
class SelectorDefaults:
    max_candidate_steps: int = 64
    top_k: int = 8
    hidden_dim: int = 256
    op_dim: int = 32
    dropout: float = 0.1
    batch_size: int = 128
    epochs: int = 3
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    lambda_rank: float = 0.3
    num_workers: int = 4
    seed: int = 42
    text_dim: int = 384
    max_steps: int = 128
    distance_tau: float = 8.0

