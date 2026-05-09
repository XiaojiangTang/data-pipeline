import glob
import numpy as np
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.windows import Window
from affine import Affine

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.data.normalize import Normalizer, Strategy
from olmoearth_pretrain.model_loader import load_model_from_path
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue

import torch


# =========================
# 1. 读取 Sentinel-2 JP2
# =========================
fnames = []
for band_name in Modality.SENTINEL2_L2A.band_order:
    fname = glob.glob(
        f"/mnt_llm_A100_V1/yangsen/datasets/olmo_earth/embedding_testdata/*.SAFE/GRANULE/*/IMG_DATA/*/*_{band_name}_*.jp2"
    )[0]
    fnames.append(fname)

# 从第一个 band（B02）拿参考 CRS / transform
with rasterio.open(fnames[0]) as src:
    crs = src.crs
    base_transform = src.transform
    base_width = src.width
    base_height = src.height

# 这里限制到 512x512，表示只处理左上角 512x512 区域
width = 512
height = 512

image = np.zeros((len(fnames), height, width), dtype=np.int32)
for band_idx, fname in enumerate(fnames):
    with rasterio.open(fname) as src:
        with WarpedVRT(
            src,
            crs=crs,
            transform=base_transform,
            width=width,
            height=height,
            resampling=Resampling.bilinear,
        ) as vrt:
            image[band_idx, :, :] = vrt.read(1)

out_tif = "output.tif"

with rasterio.open(
    out_tif,
    "w",
    driver="GTiff",
    height=height,
    width=width,
    count=image.shape[0],   # 波段数
    dtype=image.dtype,
    crs=crs,
    transform=base_transform,
) as dst:
    dst.write(image)

print(f"saved to {out_tif}")

# (C,H,W) -> (B,H,W,T,C)
image = image.transpose(1, 2, 0)[None, :, :, None, :]

normalizer = Normalizer(Strategy.COMPUTED)
image = normalizer.normalize(Modality.SENTINEL2_L2A, image)


# =========================
# 2. 模型推理
# =========================
ckpt_path = "pretrain_weights/OlmoEarth-v1-Base"
model = load_model_from_path(ckpt_path)
device = torch.device("cuda")
model.to(device)
model.eval()

# 这里还是取左上角 512x512 输入模型
row_off = 0
col_off = 0
in_h = 512
in_w = 512
patch_size = 4

sample = MaskedOlmoEarthSample(
    sentinel2_l2a=torch.tensor(
        image[:, row_off:row_off + in_h, col_off:col_off + in_w, :, :],
        dtype=torch.float32,
        device=device,
    ),
    sentinel2_l2a_mask=torch.ones(
        (1, in_h, in_w, 1, 3),
        dtype=torch.float32,
        device=device,
    ) * MaskValue.ONLINE_ENCODER.value,
    timestamps=torch.tensor([22, 7, 2025], device=device)[None, None, :],
)

with torch.inference_mode():
    tokens_and_masks = model.encoder(
        sample,
        fast_pass=True,
        patch_size=patch_size,
    )["tokens_and_masks"]

modality_features = tokens_and_masks.sentinel2_l2a

# (B,H,W,T,S,D) -> (B,H,W,D)
pooled = modality_features.mean(dim=[3, 4])

print("pooled shape:", pooled.shape)


# =========================
# 3. 转成 numpy
# =========================
embedding = pooled[0].detach().cpu().numpy()   # (H_out, W_out, D)
h_out, w_out, d = embedding.shape
print("embedding numpy shape:", embedding.shape)


# =========================
# 4. 计算输出 GeoTIFF 的 transform
# =========================
# 先得到输入 512x512 窗口对应的 transform
input_window = Window(col_off, row_off, in_w, in_h)
input_transform = rasterio.windows.transform(input_window, base_transform)

# 如果输出分辨率比输入更粗（例如 patch_size=4），要放大像元大小
scale_x = in_w / w_out
scale_y = in_h / h_out
output_transform = input_transform * Affine.scale(scale_x, scale_y)


# =========================
# 5. 保存成多波段 GeoTIFF
# =========================
# GeoTIFF 需要 (bands, H, W)
embedding_chw = np.moveaxis(embedding.astype(np.float32), -1, 0)

save_path = "embedding_pooled.tif"

profile = {
    "driver": "GTiff",
    "height": h_out,
    "width": w_out,
    "count": d,
    "dtype": "float32",
    "crs": crs,
    "transform": output_transform,
    "compress": "deflate",
    "predictor": 3,
    "tiled": True,
    "BIGTIFF": "IF_SAFER",
}

# tile 大小别超过图像大小
profile["blockxsize"] = min(256, w_out)
profile["blockysize"] = min(256, h_out)

with rasterio.open(save_path, "w", **profile) as dst:
    dst.write(embedding_chw)
    dst.descriptions = tuple(f"embed_{i:04d}" for i in range(d))
    dst.update_tags(
        model_ckpt=ckpt_path,
        modality="sentinel2_l2a",
        source="OlmoEarth pooled embedding",
        input_window=f"{col_off},{row_off},{in_w},{in_h}",
        output_shape=f"{h_out},{w_out},{d}",
        patch_size=str(patch_size),
        timestamp="2025-08-22",
    )

print("saved to:", save_path)