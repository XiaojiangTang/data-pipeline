import os
import glob
import numpy as np
import torchada
import torch
import rasterio

from tqdm import tqdm
from rasterio.enums import Resampling
from olmoearth_pretrain.model_loader import load_model_from_path
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.data.normalize import Normalizer, Strategy


def get_device(local_rank: int):
    # torchada 兼容层下，MUSA 可能也走 cuda 语义
    if torch.cuda.is_available():
        return torch.device(f"cuda:{local_rank}")
    elif hasattr(torch, "musa") and torch.musa.is_available():
        return torch.device(f"musa:{local_rank}")
    else:
        raise RuntimeError("No CUDA/MUSA GPU available")


def load_s2_image(limit_hw=512):
    fnames = []
    for band_name in Modality.SENTINEL2_L2A.band_order:
        matches = glob.glob(f"*.SAFE/GRANULE/*/IMG_DATA/*/*_{band_name}_*.jp2")
        if not matches:
            raise FileNotFoundError(f"Cannot find JP2 for band {band_name}")
        fnames.append(matches[0])

    with rasterio.open(fnames[0]) as src:
        crs = src.crs
        transform = src.transform

    width = limit_hw
    height = limit_hw

    image = np.zeros((len(fnames), height, width), dtype=np.int32)

    for band_idx, fname in tqdm(enumerate(fnames), total=len(fnames), desc="Reading bands"):
        with rasterio.open(fname) as src:
            with rasterio.vrt.WarpedVRT(
                src,
                crs=crs,
                transform=transform,
                width=width,
                height=height,
                resampling=Resampling.bilinear,
            ) as vrt:
                image[band_idx] = vrt.read(1)

    # CHW -> BHWTC
    image = image.transpose(1, 2, 0)[None, :, :, None, :]
    normalizer = Normalizer(Strategy.COMPUTED)
    image = normalizer.normalize(Modality.SENTINEL2_L2A, image)
    return image


def build_tiles(image, tile_size=64, stride=64):
    # image: [1, H, W, 1, C]
    H, W = image.shape[1], image.shape[2]
    tiles = []
    coords = []
    for y in range(0, H - tile_size + 1, stride):
        for x in range(0, W - tile_size + 1, stride):
            tiles.append(image[:, y:y+tile_size, x:x+tile_size, :, :])
            coords.append((y, x))
    tiles = np.concatenate(tiles, axis=0)  # [N, 64, 64, 1, C]
    return tiles, coords


def run_local_shard(model, device, tiles, coords, rank, world_size, batch_size=8):
    local_indices = list(range(rank, len(coords), world_size))
    local_tiles = tiles[local_indices]
    local_coords = [coords[i] for i in local_indices]

    outputs = []

    for start in range(0, len(local_tiles), batch_size):
        batch_np = local_tiles[start:start+batch_size]
        b = batch_np.shape[0]

        x = torch.from_numpy(batch_np).to(device=device, dtype=torch.float32)
        mask = torch.ones((b, 64, 64, 1, 3), dtype=torch.float32, device=device) * MaskValue.ONLINE_ENCODER.value
        timestamps = torch.tensor([22, 7, 2025], device=device).view(1, 1, 3).repeat(b, 1, 1)

        sample = MaskedOlmoEarthSample(
            sentinel2_l2a=x,
            sentinel2_l2a_mask=mask,
            timestamps=timestamps,
        )

        with torch.no_grad():
            tokens_and_masks = model.encoder(
                sample,
                fast_pass=True,
                patch_size=4,
            )["tokens_and_masks"]

            modality_features = tokens_and_masks.sentinel2_l2a
            pooled = modality_features.mean(dim=[3, 4])  # [B, 16, 16, D]

        outputs.append(pooled.cpu())

    if outputs:
        outputs = torch.cat(outputs, dim=0)
    else:
        outputs = torch.empty(0)

    return local_coords, outputs


def main():
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    device = get_device(local_rank)

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    elif hasattr(torch, "musa") and torch.musa.is_available():
        torch.musa.set_device(local_rank)

    model = load_model_from_path("./OlmoEarth-v1-Base").to(device)
    model.eval()

    image = load_s2_image(limit_hw=512)
    tiles, coords = build_tiles(image, tile_size=64, stride=64)

    local_coords, local_feats = run_local_shard(
        model=model,
        device=device,
        tiles=tiles,
        coords=coords,
        rank=rank,
        world_size=world_size,
        batch_size=8,
    )

    save_path = f"features_rank{rank}.pt"
    torch.save(
        {
            "coords": local_coords,
            "features": local_feats,   # [N_local, 16, 16, D]
        },
        save_path,
    )
    print(f"[rank {rank}] saved to {save_path}, num_tiles={len(local_coords)}")


if __name__ == "__main__":
    main()