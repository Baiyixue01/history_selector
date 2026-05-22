#!/usr/bin/env bash
set -euo pipefail

REPO=/home/baiyixue/project/jepa-cad-stage2-train
OPCAD=/home/baiyixue/project/op-cad
PY=/data/baiyixue/envs/trl/bin/python
MANIFEST="$REPO/stage2_code_decoder/outputs/manifests/test_stage2_manifest_selector_dpo_mixed_copstyle.jsonl"
RUN_ROOT=/data/baiyixue/CAD/inference_result/jepa-cad/op-cad/FlowEye
WORK="$RUN_ROOT/selector_test_q2_floweye"
PROMPTS="$WORK/prompts.csv"
PROMPT_PRE_CODE="$WORK/prompt_pre_code"
LOG_DIR="$WORK/logs"
CANDIDATES="$WORK/qwen25_coder_3b_selector_q2_candidates.jsonl"
MODEL=/data/baiyixue/inference_model/Qwen2.5-Coder-3B-Selector
PROJECTOR="$REPO/stage2_code_decoder/outputs/stage2_qwen25_coder_q2_gt_embed/checkpoints/latest.pt"
EMBED_DIR="$REPO/stage2_code_decoder/outputs/embeddings/gt"
TEST_NAME=FlowEye_Qwen25_Coder_3B_Selector_q2_selector_test

DEVICES=${DEVICES:-cuda:0,cuda:1,cuda:2,cuda:3,cuda:4,cuda:5,cuda:6,cuda:7}
GEN_BATCH_SIZE=${GEN_BATCH_SIZE:-4}
EVAL_NPROC=${EVAL_NPROC:-64}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-2048}
MAX_INPUT_TOKENS=${MAX_INPUT_TOKENS:-32768}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}

mkdir -p "$PROMPT_PRE_CODE" "$LOG_DIR"

"$PY" - <<'PY'
from pathlib import Path
import csv
import json

manifest = Path('/home/baiyixue/project/jepa-cad-stage2-train/stage2_code_decoder/outputs/manifests/test_stage2_manifest_selector_dpo_mixed_copstyle.jsonl')
work = Path('/data/baiyixue/CAD/inference_result/jepa-cad/op-cad/FlowEye/selector_test_q2_floweye')
prompts = work / 'prompts.csv'
pre_dir = work / 'prompt_pre_code'
pre_dir.mkdir(parents=True, exist_ok=True)
rows = []
with manifest.open(encoding='utf-8') as f:
    for line in f:
        if not line.strip():
            continue
        r = json.loads(line)
        gid = str(r['group_index'])
        step = int(r['step_id'])
        sample_id = r.get('sample_id') or f'{gid}_step{step}'
        pre_name = f'{gid}_step{step}.py'
        (pre_dir / pre_name).write_text(r.get('history', '') or '', encoding='utf-8')
        rows.append({
            'group_index': f'{gid}/step{step}',
            'sample_id': sample_id,
            'prompt_text': r.get('instruction', '') or '',
            'op': r.get('op', '') or '',
            'embedding_path': r.get('gt_embedding_path', '') or '',
            'selection_method': r.get('selection_method', 'original'),
        })
with prompts.open('w', encoding='utf-8', newline='') as f:
    fieldnames = ['group_index', 'sample_id', 'prompt_text', 'op', 'embedding_path', 'selection_method']
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    w.writerows(rows)
summary = {
    'manifest': str(manifest),
    'prompts_csv': str(prompts),
    'prompt_pre_code': str(pre_dir),
    'rows': len(rows),
    'selector_rows': sum(1 for r in rows if r['selection_method'] != 'original'),
}
(work / 'prepared_inputs.summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps(summary, ensure_ascii=False, indent=2))
PY

cd "$OPCAD"

echo "[stage1] batched local-highlight generation"
echo "[stage1] devices=$DEVICES batch_size=$GEN_BATCH_SIZE model=$MODEL"
"$PY" reward/local_highlight_infer.py \
  --prompts-csv "$PROMPTS" \
  --pre-code-dir "$PROMPT_PRE_CODE" \
  --embed-dir "$EMBED_DIR" \
  --out-jsonl "$CANDIDATES" \
  --base-model "$MODEL" \
  --lora-adapter "" \
  --projector-checkpoint "$PROJECTOR" \
  --mode highlight \
  --devices "$DEVICES" \
  --batch-size "$GEN_BATCH_SIZE" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --max-input-tokens "$MAX_INPUT_TOKENS" \
  --max-model-len "$MAX_MODEL_LEN" \
  --attn-impl sdpa \
  --precision bf16 \
  --apply-chat-template \
  2>&1 | tee "$LOG_DIR/local_highlight_infer.log"

"$PY" - <<PY
prompts = sum(1 for _ in open('$PROMPTS', encoding='utf-8')) - 1
cands = sum(1 for line in open('$CANDIDATES', encoding='utf-8') if line.strip())
print({'prompts': prompts, 'candidates': cands})
if prompts != cands:
    raise SystemExit(f'candidate row mismatch: prompts={prompts} candidates={cands}')
PY

echo "[stage2] op-cad evaluation with precomputed candidates"
echo "[stage2] nproc=$EVAL_NPROC out=$RUN_ROOT/$TEST_NAME/std"
"$PY" reward/evaluation.py --mode std \
  --test-name "$TEST_NAME" \
  --prompts-csv "$PROMPTS" \
  --candidates-jsonl "$CANDIDATES" \
  --prompt-pre-code-dir "$PROMPT_PRE_CODE" \
  --pre-code-dir /home/baiyixue/project/flowcad/data/pre_code \
  --cop-pre-code-dir /home/baiyixue/project/flowcad/data/pre_code_cop \
  --full-pre-code-dir /home/baiyixue/project/flowcad/data/pre_code \
  --meta-csv /home/baiyixue/project/flowcad/data/data_indication_out.csv \
  --bool-csv /home/baiyixue/project/flowcad/data/bool.csv \
  --out-root "$RUN_ROOT" \
  --gt-image-dir /data/baiyixue/CAD/screenshots \
  --gt-single-step-dir /data/baiyixue/CAD/step_files \
  --op-orient-dir /data/baiyixue/CAD/op_oriented_step \
  --dedup-csv /home/baiyixue/project/flowcad/data/dedup.csv \
  --gt-edges-dir /home/baiyixue/project/flowcad/data/gt_edges_json \
  --gen-mode api \
  --provider vllm \
  --http-model precomputed_qwen25_coder_3b_selector_q2 \
  --nproc "$EVAL_NPROC" \
  --no-resume \
  2>&1 | tee "$LOG_DIR/evaluation.log"
