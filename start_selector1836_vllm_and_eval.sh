#!/usr/bin/env bash
set -euo pipefail

RUN_ROOT=/home/baiyixue/project/history_selector/results/opcad_selector1836_$(date +%Y%m%d_%H%M%S)
mkdir -p "$RUN_ROOT/logs"
ln -sfn "$RUN_ROOT" /home/baiyixue/project/history_selector/results/opcad_selector1836_latest

OPCAD=/home/baiyixue/project/op-cad
CONFIG=$OPCAD/config.json
BACKUP=$RUN_ROOT/config.json.before_selector1836
cp "$CONFIG" "$BACKUP"

python - <<'PY'
import json
from pathlib import Path

cfg_path = Path("/home/baiyixue/project/op-cad/config.json")
cfg = json.loads(cfg_path.read_text())
endpoints = cfg.setdefault("vllm", {}).setdefault("endpoints", {})
models = {
    "hs_qwen25_vl_3b": ("http://localhost:8101/v1/chat/completions", "Qwen2.5-VL-3B-Instruct"),
    "hs_qwen3_vl_8b": ("http://localhost:8102/v1/chat/completions", "Qwen3-VL-8B-Instruct"),
    "hs_llama31_8b_coop": ("http://localhost:8103/v1/chat/completions", "llama3.1-8b-coop-sft-full"),
    "hs_qwen25_coder_7b": ("http://localhost:8104/v1/chat/completions", "Qwen2.5-Coder-7B-Instruct"),
    "hs_qwen25_coder_3b": ("http://localhost:8105/v1/chat/completions", "Qwen2.5-Coder-3B-Instruct"),
}
for key, (url, model) in models.items():
    endpoints[key] = {"base_url": url, "model": model, "headers": {}}
cfg["vllm"]["default_key"] = "hs_qwen25_coder_3b"
cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
PY

VLLM=/data/baiyixue/envs/vllm-py310/bin/vllm
COMMON=(--host 127.0.0.1 --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.82 --tensor-parallel-size 1)

start_one() {
  local gpu=$1
  local port=$2
  local path=$3
  local served=$4
  local name=$5
  echo "starting $name gpu=$gpu port=$port model=$path" | tee -a "$RUN_ROOT/logs/start.log"
  CUDA_VISIBLE_DEVICES=$gpu nohup "$VLLM" serve "$path" \
    --port "$port" \
    --served-model-name "$served" \
    "${COMMON[@]}" \
    > "$RUN_ROOT/logs/vllm_${name}.log" 2>&1 &
  echo $! > "$RUN_ROOT/logs/vllm_${name}.pid"
}

start_one 1 8101 /data/baiyixue/inference_model/Qwen2.5-VL-3B-Instruct Qwen2.5-VL-3B-Instruct qwen25_vl_3b
start_one 2 8102 /data/baiyixue/inference_model/Qwen3-VL-8B-Instruct Qwen3-VL-8B-Instruct qwen3_vl_8b
start_one 3 8103 /data/baiyixue/inference_model/llama_3.1_8b_coop_sft_full llama3.1-8b-coop-sft-full llama31_8b_coop
start_one 5 8104 /data/baiyixue/inference_model/Qwen2.5-Coder-7B-Instruct Qwen2.5-Coder-7B-Instruct qwen25_coder_7b
start_one 7 8105 /data/baiyixue/inference_model/Qwen2.5-Coder-3B-Instruct Qwen2.5-Coder-3B-Instruct qwen25_coder_3b

cat > "$RUN_ROOT/run_eval_one.sh" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
KEY=$1
MODEL=$2
NAME=$3
RUN_ROOT=$(readlink -f /home/baiyixue/project/history_selector/results/opcad_selector1836_latest)
cd /home/baiyixue/project/op-cad
/data/baiyixue/envs/trl/bin/python reward/evaluation.py --mode std \
  --pre-code-dir /home/baiyixue/project/flowcad/data/pre_code \
  --prompt-pre-code-dir /home/baiyixue/project/history_selector/processed_eval/opcad_filtered_test_selector_dpo_mixed_selected1836_copstyle/prompt_pre_code \
  --cop-pre-code-dir /home/baiyixue/project/flowcad/data/pre_code_cop \
  --full-pre-code-dir /home/baiyixue/project/flowcad/data/pre_code \
  --meta-csv /home/baiyixue/project/flowcad/data/data_indication_out.csv \
  --bool-csv /home/baiyixue/project/flowcad/data/bool.csv \
  --out-root "$RUN_ROOT/eval/$NAME" \
  --prompts-csv /home/baiyixue/project/history_selector/processed_eval/opcad_filtered_test_selector_dpo_mixed_selected1836_copstyle/prompts.csv \
  --gt-image-dir /data/baiyixue/CAD/screenshots \
  --gt-single-step-dir /data/baiyixue/CAD/step_files \
  --op-orient-dir /data/baiyixue/CAD/op_oriented_step \
  --dedup-csv /home/baiyixue/project/flowcad/data/dedup.csv \
  --gt-edges-dir /home/baiyixue/project/flowcad/data/gt_edges_json \
  --split-json /home/baiyixue/project/flowcad/data/selector_test.json \
  --split-key test \
  --gen-mode api \
  --provider vllm \
  --vllm-endpoint-key "$KEY" \
  --http-model "$MODEL" \
  --nproc 8 \
  --resume
SH
chmod +x "$RUN_ROOT/run_eval_one.sh"

echo "RUN_ROOT=$RUN_ROOT" | tee "$RUN_ROOT/RUN_ROOT.txt"
