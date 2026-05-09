import os
import torch
from olmo_core.distributed.checkpoint import load_model_and_optim_state
from olmoearth_pretrain.model_loader import load_model_from_path

ckpt_dir = "outputs/step30"
sharded_dir = os.path.join(ckpt_dir, "model_and_optim")
weights_path = os.path.join(ckpt_dir, "weights.pth")

# A. 从原始 sharded checkpoint 恢复
model_a = load_model_from_path(ckpt_dir, load_weights=False)
load_model_and_optim_state(sharded_dir, model_a)
model_a.eval()

# 导出时建议转到 CPU，更通用
state_a = {k: v.detach().cpu() for k, v in model_a.state_dict().items()}
torch.save(state_a, weights_path)

# B. 从导出的 weights.pth 重新加载
model_b = load_model_from_path(ckpt_dir, load_weights=False)
state_b_file = torch.load(weights_path, map_location="cpu")

info = model_b.load_state_dict(state_b_file, strict=True)
print("missing_keys:", info.missing_keys)
print("unexpected_keys:", info.unexpected_keys)

assert len(info.missing_keys) == 0
assert len(info.unexpected_keys) == 0

model_b.eval()
state_b = {k: v.detach().cpu() for k, v in model_b.state_dict().items()}

# C. 逐参数精确比较
assert state_a.keys() == state_b.keys(), "state_dict keys 不一致"

max_diff = 0.0
bad_keys = []

for k in state_a:
    ta = state_a[k]
    tb = state_b[k]

    if ta.shape != tb.shape or ta.dtype != tb.dtype:
        bad_keys.append((k, ta.shape, tb.shape, ta.dtype, tb.dtype))
        continue

    if ta.numel() == 0:
        continue

    if ta.is_floating_point():
        diff = (ta - tb).abs().max().item()
        max_diff = max(max_diff, diff)
        if not torch.equal(ta, tb):
            bad_keys.append((k, diff))
    else:
        if not torch.equal(ta, tb):
            bad_keys.append((k, "non-float tensor mismatch"))

print("num_bad_keys:", len(bad_keys))
print("max_diff:", max_diff)

if bad_keys:
    print("example bad key:", bad_keys[0])
else:
    print("Parameter check passed: exported weights.pth 与原 sharded checkpoint 完全一致")