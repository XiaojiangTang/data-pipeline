# from olmo_core.distributed.checkpoint import unshard_checkpoint

# unshard_checkpoint(
#     "outputs/step30/model_and_optim",
#     "outputs/step30_unsharded",
#     use_safetensors=False,   # 或 False
# )


import os

import torch
from olmo_core.distributed.checkpoint import load_model_and_optim_state
from olmoearth_pretrain.model_loader import load_model_from_path

ckpt_dir = "local_output/checkpoints/anonymous/my_debug_run_gpu2_nano/step0"

# 1) 按训练时相同配置创建模型
model = load_model_from_path(ckpt_dir,load_weights=False)

# 2) 从分片 checkpoint 恢复
load_model_and_optim_state(os.path.join(ckpt_dir, "model_and_optim"), model)

# 3) 只导出模型权重
torch.save(model.state_dict(), os.path.join(ckpt_dir, "weights.pth"))
print("saved to weights.pth")