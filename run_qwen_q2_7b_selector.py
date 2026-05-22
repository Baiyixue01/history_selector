from copy import deepcopy

from stage2_code_decoder import config
from stage2_code_decoder.train import run_experiment_cli


STAGE2_QWEN25_CODER_7B_Q2_SELECTOR = deepcopy(config.STAGE2_QWEN_Q2)
STAGE2_QWEN25_CODER_7B_Q2_SELECTOR.update(
    {
        "name": "stage2_qwen25_coder_7b_q2_gt_embed_selector_dpo_mixed_copstyle",
        "base_model_name": "/data/baiyixue/inference_model/Qwen2.5-Coder-7B-Instruct",
        "train_manifest": config.TRAIN_MANIFEST_SELECTOR_DPO_MIXED_COPSTYLE,
        **config.experiment_paths(
            "stage2_qwen25_coder_7b_q2_gt_embed_selector_dpo_mixed_copstyle"
        ),
    }
)


if __name__ == "__main__":
    run_experiment_cli(STAGE2_QWEN25_CODER_7B_Q2_SELECTOR)
