import gc
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import rasterio
import torch
from rasterio.windows import Window
from rasterio.warp import transform_bounds

from olmoearth_pretrain.data.normalize import Normalizer, Strategy
from olmoearth_pretrain.datatypes import MaskValue, MaskedOlmoEarthSample
from olmoearth_pretrain.model_loader import load_model_from_path

from affine import Affine


BandMapKey = Union[str, int]
WindowLike = Union[Window, Tuple[int, int, int, int], List[int]]


def has_gpu() -> bool:
    if torch.cuda.is_available():
        return True
    if hasattr(torch, "musa") and torch.musa.is_available():
        return True
    return False


def get_mem_backend():
    if hasattr(torch, "musa") and torch.musa.is_available():
        return torch.musa, "musa"
    if torch.cuda.is_available():
        return torch.cuda, "cuda"
    raise RuntimeError("No CUDA/MUSA GPU available")


def normalize_band_key(x: BandMapKey) -> int:
    if isinstance(x, int):
        if x < 1:
            raise ValueError(f"Band index must be >= 1, got {x}")
        return x - 1

    s = str(x).strip().upper().replace("_", "").replace(" ", "")
    if s.startswith("BAND"):
        s = s[4:]

    if not s.isdigit():
        raise ValueError(f"Unsupported band_map key: {x}")

    idx_1based = int(s)
    if idx_1based < 1:
        raise ValueError(f"Band index must be >= 1, got {x}")
    return idx_1based - 1


def normalize_band_name(x: str) -> str:
    return str(x).strip().upper().replace("_", "").replace(" ", "")


def get_modality_band_order(modality: Any) -> List[str]:
    if not hasattr(modality, "band_order"):
        raise AttributeError(
            "modality must provide a 'band_order' attribute, "
            "or you should pass an object that behaves like olmoearth Modality"
        )
    return [normalize_band_name(x) for x in modality.band_order]


def get_modality_bandsets(
    modality: Any,
    band_order: Sequence[str],
    bandsets: Optional[Sequence[Sequence[str]]] = None,
) -> List[List[str]]:
    """
    优先级：
      1. 调用时显式传入的 bandsets
      2. modality 自带的 band_sets / bandsets / band_groups
      3. fallback: 每个 band 单独作为一个 bandset
    """
    if bandsets is not None:
        return [[normalize_band_name(x) for x in group] for group in bandsets]

    for attr in ("band_sets", "bandsets", "band_groups"):
        if not hasattr(modality, attr):
            continue

        val = getattr(modality, attr)
        if val is None:
            continue

        resolved = []
        for group in val:
            if hasattr(group, "bands"):
                resolved.append([normalize_band_name(x) for x in group.bands])
            else:
                resolved.append([normalize_band_name(x) for x in group])

        return resolved

    return [[band] for band in band_order]



def resolve_read_window(src, window: Optional[WindowLike]) -> Window:
    """
    window 为 None 时读取整图；否则读取指定窗口。

    支持两种写法：
      - rasterio.windows.Window(col_off, row_off, width, height)
      - (col_off, row_off, width, height)
    """
    if window is None:
        return Window(0, 0, src.width, src.height)

    if isinstance(window, Window):
        resolved = window
    elif isinstance(window, (tuple, list)) and len(window) == 4:
        col_off, row_off, width, height = window
        resolved = Window(col_off, row_off, width, height)
    else:
        raise TypeError(
            "window must be None, a rasterio.windows.Window, or a 4-element tuple/list "
            "(col_off, row_off, width, height)"
        )

    col_off = int(resolved.col_off)
    row_off = int(resolved.row_off)
    width = int(resolved.width)
    height = int(resolved.height)

    if col_off < 0 or row_off < 0:
        raise ValueError(f"window offset must be >= 0, got {(col_off, row_off)}")
    if width <= 0 or height <= 0:
        raise ValueError(f"window size must be > 0, got {(width, height)}")
    if col_off >= src.width or row_off >= src.height:
        raise ValueError(
            f"window offset {(col_off, row_off)} is outside image size {(src.width, src.height)}"
        )

    width = min(width, src.width - col_off)
    height = min(height, src.height - row_off)
    return Window(col_off, row_off, width, height)


def build_full_tensor_from_tif(
    src,
    band_map: Mapping[BandMapKey, str],
    expected_bands: Sequence[str],
    window: Optional[WindowLike] = None,
):
    expected_bands = [normalize_band_name(x) for x in expected_bands]

    input_idx_to_target: Dict[int, str] = {}
    used_targets = set()
    for k, v in band_map.items():
        in_idx = normalize_band_key(k)
        target_band = normalize_band_name(v)

        if in_idx >= src.count:
            raise ValueError(
                f"band_map 中指定了输入波段 {k}，但 TIFF 只有 {src.count} 个波段"
            )
        if target_band not in expected_bands:
            raise ValueError(
                f"band_map 中目标波段 {v} 不在 modality.band_order 中"
            )
        if in_idx in input_idx_to_target:
            raise ValueError(f"Duplicate input band mapping for band index {in_idx + 1}")
        if target_band in used_targets:
            raise ValueError(f"Duplicate target band mapping for target band {target_band}")

        input_idx_to_target[in_idx] = target_band
        used_targets.add(target_band)

    resolved_window = resolve_read_window(src, window)
    crop_w = int(resolved_window.width)
    crop_h = int(resolved_window.height)
    raw = src.read(window=resolved_window).astype(np.int32)

    target_to_input_idx = {target_band: in_idx for in_idx, target_band in input_idx_to_target.items()}

    full = np.zeros((len(expected_bands), crop_h, crop_w), dtype=np.int32)
    present_mask = np.zeros((len(expected_bands),), dtype=bool)

    for out_idx, band_name in enumerate(expected_bands):
        if band_name in target_to_input_idx:
            in_idx = target_to_input_idx[band_name]
            full[out_idx] = raw[in_idx]
            present_mask[out_idx] = True

    present_band_names = [b for b, ok in zip(expected_bands, present_mask) if ok]
    image = full.transpose(1, 2, 0)[None, :, :, None, :].astype(np.float32)
    return image, present_mask, present_band_names, resolved_window



def build_bandset_mask(
    height: int,
    width: int,
    present_band_names: Sequence[str],
    bandsets: Sequence[Sequence[str]],
) -> np.ndarray:
    present_band_names = set(normalize_band_name(x) for x in present_band_names)
    bandsets = [[normalize_band_name(x) for x in group] for group in bandsets]

    online_value = MaskValue.ONLINE_ENCODER.value
    missing_value = MaskValue.MISSING.value

    num_bandsets = len(bandsets)
    bandset_mask = np.full((1, height, width, 1, num_bandsets), missing_value, dtype=np.float32)

    for bs_idx, bands in enumerate(bandsets):
        existing = [b for b in bands if b in present_band_names]
        if existing:
            bandset_mask[..., bs_idx] = online_value

    return bandset_mask


def pad_image_and_mask_to_multiple(image, bandset_mask, multiple: int):
    _, h, w, _, _ = image.shape
    new_h = ((h + multiple - 1) // multiple) * multiple
    new_w = ((w + multiple - 1) // multiple) * multiple

    pad_h = new_h - h
    pad_w = new_w - w

    if pad_h == 0 and pad_w == 0:
        return image, bandset_mask, h, w

    padded_image = np.pad(
        image,
        pad_width=((0, 0), (0, pad_h), (0, pad_w), (0, 0), (0, 0)),
        mode="constant",
        constant_values=0.0,
    )

    padded_bandset_mask = np.pad(
        bandset_mask,
        pad_width=((0, 0), (0, pad_h), (0, pad_w), (0, 0), (0, 0)),
        mode="constant",
        constant_values=MaskValue.MISSING.value,
    )

    return padded_image, padded_bandset_mask, h, w


def masked_mean_over_time_and_bandset(features, masks):
    online = (masks == MaskValue.ONLINE_ENCODER.value).float().unsqueeze(-1)
    numerator = (features * online).sum(dim=(3, 4))
    denominator = online.sum(dim=(3, 4)).clamp(min=1.0)
    pooled = numerator / denominator
    return pooled



def get_window_lonlat_bounds_np(src, window: Window) -> np.ndarray:
    if src.crs is None:
        raise ValueError("TIFF has no CRS, cannot convert bounds to lon/lat")

    minx, miny, maxx, maxy = rasterio.windows.bounds(window, src.transform)
    min_lon, min_lat, max_lon, max_lat = transform_bounds(
        src.crs, "EPSG:4326", minx, miny, maxx, maxy, densify_pts=21
    )
    return np.array([min_lon, min_lat, max_lon, max_lat], dtype=np.float64)



def save_embedding_geotiff(
    save_path: Union[str, Path],
    embedding_np: np.ndarray,
    crs,
    transform,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if embedding_np.ndim != 3:
        raise ValueError(f"embedding_np must be (H, W, D), got shape {embedding_np.shape}")

    h, w, d = embedding_np.shape
    out_arr = np.moveaxis(embedding_np.astype(np.float32, copy=False), -1, 0)  # (D, H, W)

    profile = {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": d,
        "dtype": "float32",
        "crs": crs,
        "transform": transform,
        "compress": "deflate",
        "predictor": 3,
        "tiled": True,
        "BIGTIFF": "IF_SAFER",
        "nodata": None,
    }

    if w >= 16 and h >= 16:
        profile["tiled"] = True
        blockx = min(512, (w // 16) * 16)
        blocky = min(512, (h // 16) * 16)
        profile["blockxsize"] = max(blockx, 16)
        profile["blockysize"] = max(blocky, 16)
    else:
        profile["tiled"] = False
        profile.pop("blockxsize", None)
        profile.pop("blockysize", None)

    with rasterio.open(save_path, "w", **profile) as dst:
        dst.write(out_arr)
        dst.descriptions = tuple(f"embedding_{i:04d}" for i in range(d))
        if metadata:
            dst.update_tags(**{k: str(v) for k, v in metadata.items()})

    return str(save_path)


class GenericOlmoEarthTiffEmbedder:
    def __init__(
        self,
        ckpt_path: str,
        patch_size: int = 4,
        device: Optional[str] = None,
        normalization_strategy: Strategy = Strategy.COMPUTED,
    ):
        if device is None:
            if not has_gpu():
                raise RuntimeError("No CUDA/MUSA GPU available")
            _, backend_name = get_mem_backend()
            device = backend_name

        self.device = torch.device(device)
        self.patch_size = patch_size
        self.normalizer = Normalizer(normalization_strategy)
        self.model = load_model_from_path(ckpt_path).to(self.device)
        self.model.eval()

        if device == "cuda":
            self.backend = torch.cuda
        elif device == "musa":
            self.backend = torch.musa
        else:
            self.backend = None

    def embed_tiff(
        self,
        tif_path: str,
        modality: Any,
        sample_field_name: str,
        band_map: Mapping[BandMapKey, str],
        timestamp_day_month_year: Tuple[int, int, int] = (1, 1, 2025),
        window: Optional[WindowLike] = None,
        fast_pass: bool = False,
        bandsets: Optional[Sequence[Sequence[str]]] = None,
        save_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        gc.collect()
        if self.backend is not None and hasattr(self.backend, "empty_cache"):
            self.backend.empty_cache()

        expected_bands = get_modality_band_order(modality)
        resolved_bandsets = get_modality_bandsets(modality, expected_bands, bandsets)

        with rasterio.open(tif_path) as src:
            image, present_mask, present_band_names, resolved_window = build_full_tensor_from_tif(
                src=src,
                band_map=band_map,
                expected_bands=expected_bands,
                window=window,
            )

            output_crs = src.crs
            output_transform = src.window_transform(resolved_window)
            lonlat_bounds_np = get_window_lonlat_bounds_np(src, resolved_window)
            crs_str = output_crs.to_string() if output_crs is not None else None
        
        if modality == Modality.SENTINEL2_L2A:
            if image.max() <= 255.0:
                image = image * (10000.0 / 255.0)
        print("before normalization: max = ", image.max(axis=(0,1,2,3)))
        image = self.normalizer.normalize(modality, image)
        print("after normalization: max = ", image.max(axis=(0,1,2,3)))
        image[..., ~present_mask] = 0.0

        height, width = image.shape[1], image.shape[2]
        bandset_mask = build_bandset_mask(
            height=height,
            width=width,
            present_band_names=present_band_names,
            bandsets=resolved_bandsets,
        )

        pad_multiple = self.patch_size
        if modality == Modality.RGB2_5_10:
            pad_multiple *= 4 
        
        image, bandset_mask, orig_h, orig_w = pad_image_and_mask_to_multiple(
            image=image,
            bandset_mask=bandset_mask,
            multiple=pad_multiple,
        )

        sample_kwargs = {
            sample_field_name: torch.tensor(image, dtype=torch.float32, device=self.device),
            f"{sample_field_name}_mask": torch.tensor(bandset_mask, dtype=torch.float32, device=self.device),
            "timestamps": torch.tensor(
                timestamp_day_month_year,
                dtype=torch.long,
                device=self.device,
            )[None, None, :],
        }

        try:
            sample = MaskedOlmoEarthSample(**sample_kwargs)
        except TypeError as e:
            raise TypeError(
                f"Failed to construct MaskedOlmoEarthSample with sample_field_name='{sample_field_name}'. "
                f"Please confirm this field exists in your current olmoearth version. Original error: {e}"
            ) from e

        with torch.inference_mode():
            encoder_out = self.model.encoder(
                sample,
                fast_pass=fast_pass,
                patch_size=self.patch_size,
            )
            tokens_and_masks = encoder_out["tokens_and_masks"]

        if not hasattr(tokens_and_masks, sample_field_name):
            raise AttributeError(
                f"encoder output does not contain attribute '{sample_field_name}'"
            )
        if not hasattr(tokens_and_masks, f"{sample_field_name}_mask"):
            raise AttributeError(
                f"encoder output does not contain attribute '{sample_field_name}_mask'"
            )

        modality_features = getattr(tokens_and_masks, sample_field_name)
        modality_masks = getattr(tokens_and_masks, f"{sample_field_name}_mask")

        pooled = masked_mean_over_time_and_bandset(modality_features, modality_masks)
        pooled = pooled[:, :orig_h, :orig_w, :]

        embedding_np = pooled[0].detach().cpu().numpy()

        result: Dict[str, Any] = {
            "embedding": embedding_np,
            "crs": crs_str,
            "lonlat_bounds": lonlat_bounds_np,
            "expected_bands": expected_bands,
            "present_bands": present_band_names,
            "bandsets": resolved_bandsets,
            "saved_path": None,
        }

        if save_path is not None:
            metadata = {
                "tif_path": str(tif_path),
                "sample_field_name": sample_field_name,
                "timestamp_day_month_year": list(timestamp_day_month_year),
                "window": [
                    int(resolved_window.col_off),
                    int(resolved_window.row_off),
                    int(resolved_window.width),
                    int(resolved_window.height),
                ],
                "fast_pass": fast_pass,
                "patch_size": self.patch_size,
                "expected_bands": expected_bands,
                "present_bands": present_band_names,
                "bandsets": resolved_bandsets,
                "band_map": {str(k): str(v) for k, v in band_map.items()},
                "crs": crs_str,
                "lonlat_bounds": lonlat_bounds_np.tolist(),
                "embedding_shape": list(embedding_np.shape),
            }

            output_transform = output_transform * Affine.scale(pad_multiple, pad_multiple)

            saved_path = save_embedding_geotiff(
                save_path=save_path,
                embedding_np=embedding_np,
                crs=output_crs,
                transform=output_transform,
                metadata=metadata,
            )
            result["saved_path"] = saved_path

        return result


if __name__ == "__main__":
    from olmoearth_pretrain.data.constants import Modality

    ckpt_path = "./local_output/checkpoints/anonymous/my_debug_run_gpu2_nano/step0/"
    tif_path = "/mnt_llm_A100_V1/rs-segment-datasets/jinglianwen/Copernicus/Copernicus-FM-main/cd_dataset/SpaceNet/SN7_buildings_train/train/L15-0331E-1257N_1327_3160_13/images/global_monthly_2018_01_mosaic_L15-0331E-1257N_1327_3160_13.tif"

    band_map = {
        "Band1": "B04",
        "Band2": "B03",
        "Band3": "B02",
    }

    embedder = GenericOlmoEarthTiffEmbedder(
        ckpt_path=ckpt_path,
        patch_size=4,
    )

    result = embedder.embed_tiff(
        tif_path=tif_path,
        modality=Modality.SENTINEL2_L2A,
        sample_field_name="sentinel2_l2a",
        band_map=band_map,
        timestamp_day_month_year=(22, 7, 2025),
        save_path=f"./embed_outputs/{Path(tif_path).stem}.tif",
    )

    print("embedding shape:", result["embedding"].shape)
    print("crs:", result["crs"])
    print("lonlat bounds:", result["lonlat_bounds"])
    print("saved path:", result["saved_path"])

    # tif_path = "/mnt_llm_A100_V1/googlemap_dataset/shuijingweitu_c40/Tokyo/tokyo-results/tokyo-slices/tokyo-01-01-slices/tokyo-01-01_chip_9216_9216_000460.tif"
    band_map = {
        "Band1": "R",
        "Band2": "G",
        "Band3": "B",
    }
    embedder.patch_size = 1

    result = embedder.embed_tiff(
        tif_path=tif_path,
        modality=Modality.RGB2_5_10,
        sample_field_name="rgb2_5_10",
        band_map=band_map,
        timestamp_day_month_year=(22, 7, 2025),
        save_path=f"./embed_outputs/{Path(tif_path).stem}_RGB.tif",
    )

    print("embedding shape:", result["embedding"].shape)
    print("crs:", result["crs"])
    print("lonlat bounds:", result["lonlat_bounds"])
    print("saved path:", result["saved_path"])
