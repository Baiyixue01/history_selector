#!/usr/bin/env bash
set -euo pipefail

ENV_PATH=${ENV_PATH:-/data/baiyixue/envs/jepa-cad2}
PROJECT_ROOT=${PROJECT_ROOT:-/home/baiyixue/project/jepa-cad-stage2-train}
STAGE1_ROOT=${STAGE1_ROOT:-/home/baiyixue/project/jepa-cad-stage1-clip}
LOG_DIR=${LOG_DIR:-logs}

GPUS=${GPUS:-0,1,2,3,4,5,6,7}
NUM_PROCESSES=${NUM_PROCESSES:-8}
PORT=${PORT:-29531}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-8}
USE_TOKENIZED_CACHE=${USE_TOKENIZED_CACHE:-auto}

set +u
source "$ENV_PATH/bin/activate"
set -u
cd "$PROJECT_ROOT"

export PYTHONPATH="$STAGE1_ROOT:$PROJECT_ROOT:${PYTHONPATH:-}"
export GRADIENT_ACCUMULATION_STEPS
export USE_TOKENIZED_CACHE
mkdir -p "$LOG_DIR"

python - <<'PY'
from pathlib import Path
from stage2_code_decoder import config
from stage2_code_decoder.utils import read_jsonl

base_model = Path("/data/baiyixue/inference_model/Qwen2.5-Coder-7B-Instruct")
train_manifest = config.TRAIN_MANIFEST_SELECTOR_DPO_MIXED_COPSTYLE
test_manifest = config.TEST_MANIFEST

required = [base_model, train_manifest, test_manifest]
missing = [str(path) for path in required if not Path(path).exists()]
if missing:
    raise SystemExit("Missing required files:\n" + "\n".join(missing))

rows = read_jsonl(train_manifest) + read_jsonl(test_manifest)
for source in ["gt", "pred"]:
    key = f"{source}_embedding_path"
    sample = rows[:16] + rows[-16:]
    absent = [row[key] for row in sample if not Path(row[key]).exists()]
    if absent:
        raise SystemExit(
            f"Missing sampled {source} embeddings; first missing: {absent[0]}\n"
            "Run precompute_embeddings before launching Q2/Q3."
        )

print(
    "preflight ok: "
    f"train_rows={len(read_jsonl(train_manifest))} "
    f"test_rows={len(read_jsonl(test_manifest))} "
    f"MAX_LENGTH={config.MAX_LENGTH} "
    f"base_model={base_model}"
)
PY

if ! command -v accelerate >/dev/null 2>&1; then
  echo "accelerate not found. Install/activate an environment with accelerate." >&2
  exit 1
fi

CUDA_VISIBLE_DEVICES="$GPUS" nohup accelerate launch \
  --multi_gpu \
  --num_processes "$NUM_PROCESSES" \
  --main_process_port "$PORT" \
  -m stage2_code_decoder.run_qwen_q2_7b_selector \
  --fresh \
  > "$LOG_DIR/train_qwen_q2_7b_selector_accelerate.log" 2>&1 &
pid=$!

echo "started Qwen2.5-Coder-7B Q2 selector training"
echo "gpus=$GPUS processes=$NUM_PROCESSES pid=$pid log=$LOG_DIR/train_qwen_q2_7b_selector_accelerate.log"
echo "GRADIENT_ACCUMULATION_STEPS=$GRADIENT_ACCUMULATION_STEPS USE_TOKENIZED_CACHE=$USE_TOKENIZED_CACHE"
