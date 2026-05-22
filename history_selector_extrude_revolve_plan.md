# Extrude / Revolve History Selector 实验实施计划

本文档用于交给 Codex 实施。目标是在现有 `jepa-cad-stage1-clip` 与 `jepa-cad-stage2-train` 项目基础上，实现一个针对 `extrude` / `revolve` 操作的 **Action-conditioned History Selector**。

核心流程：

```text
Stage 1 predicted highlight embedding + current instruction
        ↓
Pairwise MLP History Selector
        ↓
selected history step ids
        ↓
Stage2 code decoder
        ↓
current-step CadQuery code
```

后续增强：对超过 `cutoff_len` 的长上下文样本做 DPO-like preference optimization，只继续优化 selector。

---

## 0. 已知项目路径

请优先使用以下默认路径，都在octo的rlcad/rlcad2和jiangh200上，他们是互通的节点，挂载盘一样，所以数据路径一样，如果发现远端没有对应路径，可以写兼容方式，不要改代码逻辑。

```bash
# Stage 1: before image + instruction -> predicted highlight embedding
STAGE1_ROOT=/home/baiyixue/project/jepa-cad-stage1-clip

# Stage 2: history + instruction + optional highlight embedding -> CadQuery code
STAGE2_ROOT=/home/baiyixue/project/jepa-cad-stage2-train

# Stage2 Python package root
STAGE2_PKG=/home/baiyixue/project/jepa-cad-stage2-train/stage2_code_decoder

# Stage2 train/test manifest
TRAIN_STAGE2_MANIFEST=/home/baiyixue/project/jepa-cad-stage2-train/stage2_code_decoder/outputs/manifests/train_stage2_manifest.jsonl
TEST_STAGE2_MANIFEST=/home/baiyixue/project/jepa-cad-stage2-train/stage2_code_decoder/outputs/manifests/test_stage2_manifest.jsonl

# Selector output root
SELECTOR_OUTPUT_ROOT=/home/baiyixue/project/history_selector

# Selector manifests to be generated
SELECTOR_TRAIN_MANIFEST=/home/baiyixue/project/history_selector/selector_train_extrude_revolve.jsonl
SELECTOR_TEST_MANIFEST=/home/baiyixue/project/history_selector/selector_test_extrude_revolve.jsonl

# Selected-history manifests to be generated for Stage2 training / inference
SELECTED_TRAIN_MANIFEST=/home/baiyixue/project/history_selector/train_stage2_selected_history_extrude_revolve.jsonl
SELECTED_TEST_MANIFEST=/home/baiyixue/project/history_selector/test_stage2_selected_history_extrude_revolve.jsonl

# Long-context DPO data output
DPO_PREF_TRAIN=/home/baiyixue/project/history_selector/dpo_prefs_extrude_revolve.jsonl
```
#训练集和测试集划分文件
/home/baiyixue/project/flowcad/data/split_result_filtered.json

---

## 1. 需要用户补充 / 确认的路径

请在实施前把这些路径填好。不要在代码里写死不存在的路径。

```bash
# 必填：当前 step 与历史 step 的交互标签文件
# 需要包含每个 current step 对应的 positive history step ids 或 per-step labels。
INTERACTION_LABELS_PATH=/home/baiyixue/project/op-cad/data/acted_relationship_step_gt5_dedup_bool_ops_prefix_fixed.csv

# 可选：instruction embedding 缓存目录
# 如果 Stage2 manifest 中已有 instruction_embedding_path，可直接使用 manifest 字段。
# 如果没有，需要实现预计算脚本。
INSTRUCTION_EMB_DIR=none 需要实现预计算脚本，其中对应group_index的prompt在/home/baiyixue/project/flowcad/data/prompt.csv的prompt_text下

# history op 文件
# 第一版只强制使用 history_op
找到当前步骤的history的每一步对应code的方法，首先对应到/home/baiyixue/project/flowcad/data/pre_code_cop，对应的group_index的前序步骤代码在这个代码库的id_stepn.py下，比如00003_index_4/step1对应的就是00003_index_4_step1.py，里面的步骤都使用"## stepn:xxxxxd"的格式分开，你可以通过这个规律截取分隔历史代码

#：Stage2 code decoder checkpoint，用于 DPO 阶段打分。
# 第一版可以先跳过 DPO，不需要填。
STAGE2_DECODER_CKPT=/path/to/stage2_decoder_checkpoint

# 可选：Stage1 predicted embedding 目录。
# 如果 train_stage2_manifest.jsonl 已经包含 pred_embedding_path，则不需要额外路径。
/home/baiyixue/project/jepa-cad-stage2-train/tage2_code_decoder/outputs/embeddings/pred

  里面是按样本 step 存的 .npy，例如：

  stage2_code_decoder/outputs/embeddings/pred/03231_index_5_step3.npy
  stage2_code_decoder/outputs/embeddings/pred/00002_index_1_step1.npy

---

## 2. 实验范围

第一阶段只处理 current step 为以下操作的样本：

```text
extrude
revolve
```

如果 manifest 中 op 字段更细，统一映射：

```text
extrude_add  -> extrude
extrude_cut  -> extrude
Sketch-Extrude pair -> extrude
revolve_add  -> revolve
revolve_cut  -> revolve
Sketch-Revolve pair -> revolve
```

排除：

```text
fillet
chamfer
```

---

## 3. 模块目录结构

请在本地目录下新增模块：

```text
history_selector/
    __init__.py
    config.py
    build_selector_manifest.py
    features.py
    model.py
    dataset.py
    train_selector.py
    eval_selector.py
    select_history.py
    build_stage2_selected_manifest.py
    build_dpo_preferences.py
    train_selector_dpo.py
    utils.py
```

最小可行版本必须完成：

```text
config.py
build_selector_manifest.py
features.py
model.py
dataset.py
train_selector.py
eval_selector.py
select_history.py
build_stage2_selected_manifest.py
```

DPO 相关文件可以第二阶段再实现。

---

## 4. 数据准备：Selector manifest

### 4.1 输入来源

从以下 Stage2 manifest 读取基础样本：

```bash
$TRAIN_STAGE2_MANIFEST
$TEST_STAGE2_MANIFEST
```

每条 Stage2 manifest 预计包含或需要解析出：

```json
{
  "sample_id": "...",
  "group_index": "...",
  "step_id": 12,
  "split": "train",
  "op": "extrude",
  "instruction": "...",
  "history": "...",
  "target_code": "...",
  "gt_embedding_path": "...",
  "pred_embedding_path": "..."
}
```

如果字段名不同，请在 `build_selector_manifest.py` 中做兼容，不要破坏原 manifest。

### 4.2 Current step 输入

当前 step 的输入只能使用推理时可获得的信息：

```text
current_input_t = [
    pred_highlight_embedding_t,
    instruction_embedding_t,
    step_position_embedding_t
]
```

严格禁止当前步使用：

```text
current GT op embedding
current GT param embedding
current target_code 中解析出的参数
current gt_highlight_embedding
```

其中：

```text
pred_highlight_embedding_t:
    使用 Stage1 输出的 pred_embedding_path。

instruction_embedding_t:
    当前 instruction 的文本 embedding。
    如果没有缓存，需要实现预计算。

step_position_embedding_t:
    step_id 或 normalized step position。
```

### 4.3 History step 输入

历史 step 已经发生，因此可以使用历史 memory 信息。

第一版 history 输入：

```text
history_input_j = [
    history_action_embedding_j,
    history_instruction_embedding_j,
    history_step_position_embedding_j,
    relative_distance_feature(t, j)
]
```

其中：

```text
history_action_embedding_j:
    使用历史 step 的 pred_embedding_path，保持训练/推理一致，在进行索引的时候，拼接好group_index以后，先进入/home/baiyixue/project/flowcad/data/dedup.csv路径查询一下当前group_index是否已经被duplicate_of_group_index代替，如果不为空，就应该使用这个替代的duplicate_of_group_index来查找highlighlight embedding路径

history_instruction_embedding_j:
    这一步 历史 step instruction 的 embedding。

history_step_position_embedding_j:
    历史 step 的 step_id 或 normalized position。

relative_distance_feature(t, j):
    当前 step 与这一历史 step 的距离特征。
```

推荐 relative distance feature：

```python
distance = t - j
features = [
    distance / max_steps,
    exp(-distance / tau),
    1.0 if distance == 1 else 0.0,
    1.0 if distance <= 3 else 0.0,
    1.0 if distance <= 8 else 0.0,
]
```

### 4.4 训练标签

使用 `INTERACTION_LABELS_PATH` 提供的当前操作与历史步骤交互标签。

目标标签：

```text
y_{t,j} = 当前 step t 是否与历史 step j 有交互
```

支持两种格式。

格式 A：positive ids

```json
{
  "sample_id": "group_xxx/step12",
  "group_index": "group_xxx",
  "step_id": 12,
  "positive_step_ids": [3, 5, 9]
}
```

格式 B：soft labels

```json
{
  "sample_id": "group_xxx/step12",
  "group_index": "group_xxx",
  "step_id": 12,
  "labels": {
    "0": 0.0,
    "3": 1.0,
    "5": 1.0,
    "9": 0.5,
    "11": 0.3
  }
}
```

如果只有 positive ids，则构造：

```text
positive ids -> label 1.0
other history ids -> label 0.0
```

### 4.5 Selector manifest 输出格式

每条样本建议输出：

```json
{
  "sample_id": "group_xxx/step12",
  "group_index": "group_xxx",
  "step_id": 12,
  "split": "train",
  "current_op": "extrude",
  "instruction": "...",
  "target_code": "...",
  "current_pred_embedding_path": "...",
  "current_instruction_embedding_path": "...",
  "history_candidates": [
    {
      "step_id": 0,
      "sample_id": "group_xxx/step0",
      "instruction": "...",
      "target_code": "...",
      "op": "extrude",
      "pred_embedding_path": "...",
      "instruction_embedding_path": "...",
      "label": 0.0
    },
    {
      "step_id": 5,
      "sample_id": "group_xxx/step5",
      "instruction": "...",
      "target_code": "...",
      "op": "revolve",
      "pred_embedding_path": "...",
      "instruction_embedding_path": "...",
      "label": 1.0
    }
  ]
}
```

---

## 5. Selector 模型

### 5.1 模型定义

使用 Pairwise MLP Selector。

模型不直接输出 step 索引，而是对每个历史 step 打分：

```text
score_{t,j} = Selector(current_step_t, history_step_j)
```

对所有历史候选得到：

```text
score_{t,0}, score_{t,1}, ..., score_{t,t-1}
```

然后选 top-k：

```text
selected_step_ids = topk(score, k)
```

要求：

```text
0 <= selected_step_id < current_step_id
```

### 5.2 推荐结构

```text
Current Encoder:
    pred_highlight_embedding_t
    instruction_embedding_t
    step_position_embedding_t
        -> q_t

History Encoder:
    history_action_embedding_j
    history_instruction_embedding_j
    history_op_embedding_j
    history_step_position_embedding_j
    relative_distance_feature(t, j)
        -> h_j

Pairwise Scorer:
    [q_t, h_j, q_t * h_j, abs(q_t - h_j), relative_distance_feature]
        -> score_{t,j}
```

### 5.3 维度建议

```text
action embedding: 1536 -> 256
instruction embedding: text_dim -> 256
op embedding: 32
step position embedding: 32
relative distance feature: 5
hidden_dim: 256
```

---

## 6. Selector 训练

### 6.1 训练数据

第一阶段使用全量 extrude / revolve 样本。

跳过：

```text
history_len < 2
```

候选历史长度限制：

```text
max_candidate_steps = 64
```

如果历史超过 64，候选池构造：

```text
candidate_pool =
    recent 16 steps
  + positive interaction labeled steps
  + action-sim top 32
  + optional anchor steps
```

去重后最多 64。

### 6.2 负样本采样

每个 current step：

```text
保留所有 positive candidates
采样 random negatives
采样 hard negatives
采样 recent negatives
```

Hard negative 定义：

```text
action embedding 或 instruction embedding 相似，但 label 为 0 的历史 step
```

### 6.3 Loss

使用：

```text
loss = BCEWithLogitsLoss + lambda_rank * RankingLoss
```

建议：

```text
lambda_rank = 0.2 ~ 0.5
```

Ranking loss 目标：

```text
score_positive > score_negative
```

### 6.4 默认训练配置

```yaml
selector:
  max_candidate_steps: 64
  top_k: 8
  hidden_dim: 256
  op_dim: 32
  step_pos_dim: 32
  dropout: 0.1

training:
  batch_size: 128
  epochs: 3
  learning_rate: 0.0001
  weight_decay: 0.01
  lambda_rank: 0.3
  num_workers: 4
  seed: 42
```

---

## 7. Selector 评估

先单独评估 selector，不接 Stage2。

指标：

```text
Recall@k
Precision@k
Hit@k
MRR
NDCG@k
```

重点报告：

```text
Recall@8
Hit@8
NDCG@8
```

分组统计：

```text
Extrude only
Revolve only
Overall
```

长度分组：

```text
history_len 1~4
history_len 5~12
history_len 13~32
history_len >32
```

验收标准建议：

```text
MLP Selector 的 Recall@8 应显著高于 recent-k / random-k / action-sim baseline。
```

---

## 8. 生成 selected history manifest

训练好 selector 后，为 Stage2 生成 selected-history manifest。

输出字段建议：

```json
{
  "sample_id": "group_xxx/step12",
  "group_index": "group_xxx",
  "step_id": 12,
  "selection_method": "mlp_selector_v1",
  "selected_step_ids": [2, 5, 8, 11],
  "selected_scores": [0.91, 0.87, 0.75, 0.71],
  "selected_history": "...",
  "instruction": "...",
  "target_code": "...",
  "pred_embedding_path": "..."
}
```

注意：

```text
selected_step_ids 由 score top-k 产生。
输入 Stage2 前必须按 step_id 从小到大排序。
不要按 score 顺序拼接历史。
```

默认：

```text
top_k = 8
mandatory_recent_step = true
selected_history_token_budget = 2000 ~ 3000
```

---

## 9. Stage2 接入实验

### 9.1 输入格式

Stage2 输入：

```text
[soft action tokens from z_pred_t]
+
[Selected Previous Steps]
+
[Current Instruction]
```

Selected Previous Steps 中建议包含：

```text
Step id
Instruction
Code
Result variable
optional structured summary
```

### 9.2 Baseline

至少比较：

```text
Full History + z_pred
Recent-k History + z_pred
Random-k History + z_pred
Action-sim Retrieval + z_pred
Text-sim Retrieval + z_pred
MLP Selector + z_pred
Oracle Interaction History + z_pred
```

指标：

```text
Pass@1
Pass@2
Chamfer Distance
Hausdorff Distance
operation correctness
token length reduction
```

---

## 10. DPO-like 长上下文扩展

DPO 是第二阶段，不影响第一阶段最小可行版本。

### 10.1 DPO 样本选择

只选择训练数据集中 current op 为 extrude / revolve 且 full history的gpt方式记token长度大于4096的样本。

筛选条件：

```text
full_history_tokens > 4096
```

默认：

```text
cutoff_len = 4096
DPO samples = 5k ~ 20k
```

### 10.2 采样多个 history subset

每个样本构造：

```text
S1 = MLP selector top-k
S2 = MLP selector sample-k
S3 = recent-k
S4 = action-sim top-k
S5 = text-sim top-k
S6 = noisy selector top-k
S7 = oracle interaction top-k, only for training upper/reference
S8 = random-k
```

每个 subset 限制：

```text
top_k = 8
token_budget = 2000 ~ 3000
```

### 10.3 Reward

第一版优先使用便宜 reward：

```text
R(S) = - teacher_forcing_lm_loss(target_code | selected_history=S, instruction, z_pred)
```

如果可以跑执行评估，再用：

```text
R(S) =
    execution_success
  + op_correctness
  - normalized_CD
  - normalized_HD
  - token_length_penalty
```

### 10.4 Chosen / rejected 构造

```text
chosen = reward 最高的 subset
rejected = reward 较低的 subset
```

加 margin 过滤：

```text
R(chosen) - R(rejected) > margin
```

差距太小的 pair 不训练。

### 10.5 DPO 更新对象

DPO 阶段更新 selector，不更新 Qwen / Stage2 decoder。

```text
pi_ref = supervised selector, frozen
pi_theta = copy(pi_ref), trainable
```

训练目标：

```text
让 pi_theta 更倾向 chosen subset
让 pi_theta 远离 rejected subset
同时不要偏离 pi_ref 太远
```

命名建议：

```text
DPO-style optimization for history selection policy
```

不要写成训练 Qwen 的 DPO。

---

## 11. 实施顺序

请按以下顺序实施。

```text
1. 新增 history_selector 模块目录。
2. 实现 op 过滤和 op 映射。
3. 实现 interaction labels 读取。
4. 实现 selector manifest 构建。
5. 实现 embedding / feature loading。
6. 实现 Pairwise MLP Selector。
7. 实现 supervised selector training。
8. 实现 selector-only evaluation。
9. 实现 selected history 生成。
10. 接入 Stage2 manifest，跑 selected-history code generation。
11. 筛选 long-context samples。
12. 构造 DPO preference data。
13. DPO-like 微调 selector。
14. 重新生成 selected history 并复测 Stage2。
```

第一轮必须完成 1~10。

DPO 阶段 11~14 可作为第二轮。

---

## 12. 验收标准

第一阶段验收：

```text
1. 成功生成 selector_train_extrude_revolve.jsonl 和 selector_test_extrude_revolve.jsonl。
2. Selector 能正常训练并保存 checkpoint。
3. eval_selector.py 输出 Recall@8 / Hit@8 / NDCG@8。
4. MLP Selector 的 Recall@8 高于 random-k 和 recent-k。
5. 能生成 selected-history Stage2 manifest。
6. Stage2 能用 selected history 跑通至少一批推理。
```

第二阶段验收：

```text
1. 成功筛选 long-context DPO 样本。
2. 成功生成 chosen / rejected preference pairs。
3. DPO-like 训练后 selector 在长序列 Recall@8 / NDCG@8 或 Stage2 Pass@1 上有提升。
4. selected history 的 token 数显著低于 full history。
```

---

## 13. 注意事项

1. 当前 step 不允许使用 GT op、GT param、GT highlight embedding。
2. 当前 step 可以使用 Stage1 的 pred_highlight_embedding 和 instruction embedding。
3. 历史 step 已经发生，可以使用历史 op、历史参数摘要、历史代码和历史 action embedding。
4. 主实验使用 pred embedding，GT embedding 只做 upper-bound ablation。
5. selector 输出的是每个历史 step 的 score，不是直接生成文本。
6. 选出的 history 输入 Stage2 时必须按 step_id 排序。
7. DPO 阶段更新 selector，不更新 Qwen / Stage2 decoder。
8. 第一版先不要引入 history_param_embedding_j，等 V1 跑通后做 ablation。
9. 第一版只处理 current op 为 extrude / revolve 的样本。
10. 所有路径必须可配置，不要写死在多个脚本里。
11. 训练集合和测试集合中不一定所有数据都满足所有路径都存在，当不存在的时候你可以先通过查重表看一下有没有对应group_index找一遍，实在不存在就舍弃这条数据。
12. 训练平台在octo rlcad和rlcad2以及jiangh200上，他们的数据路径都是共享的，你启动实验的时候可以看哪个是空白的用，上面所有的数据的路径也都是这些平台上的。

---

## 14. 推荐命令模板

以下命令仅为模板，具体参数按实际代码实现调整。

```bash
cd /home/baiyixue/project/jepa-cad-stage2-train

# 1. 构建 selector manifest
python -m stage2_code_decoder.history_selector.build_selector_manifest \
  --train_manifest /home/baiyixue/project/jepa-cad-stage2-train/stage2_code_decoder/outputs/manifests/train_stage2_manifest.jsonl \
  --test_manifest /home/baiyixue/project/jepa-cad-stage2-train/stage2_code_decoder/outputs/manifests/test_stage2_manifest.jsonl \
  --interaction_labels /path/to/interaction_labels.jsonl \
  --output_dir /home/baiyixue/project/history_selector \
  --ops extrude revolve

# 2. 训练 supervised selector
python -m stage2_code_decoder.history_selector.train_selector \
  --train_manifest /home/baiyixue/project/history_selector/selector_train_extrude_revolve.jsonl \
  --test_manifest /home/baiyixue/project/history_selector/selector_test_extrude_revolve.jsonl \
  --output_dir /home/baiyixue/project/history_selector/checkpoints/mlp_selector_v1 \
  --top_k 8 \
  --max_candidate_steps 64

# 3. 评估 selector
python -m stage2_code_decoder.history_selector.eval_selector \
  --manifest /home/baiyixue/project/history_selector/selector_test_extrude_revolve.jsonl \
  --checkpoint /home/baiyixue/project/history_selector/checkpoints/mlp_selector_v1/best.pt \
  --top_k 8

# 4. 生成 selected history manifest
python -m stage2_code_decoder.history_selector.build_stage2_selected_manifest \
  --stage2_manifest /home/baiyixue/project/jepa-cad-stage2-train/stage2_code_decoder/outputs/manifests/train_stage2_manifest.jsonl \
  --selector_manifest /home/baiyixue/project/history_selector/selector_train_extrude_revolve.jsonl \
  --checkpoint /home/baiyixue/project/history_selector/checkpoints/mlp_selector_v1/best.pt \
  --output /home/baiyixue/project/history_selector/train_stage2_selected_history_extrude_revolve.jsonl \
  --top_k 8 \
  --mandatory_recent_step
```
