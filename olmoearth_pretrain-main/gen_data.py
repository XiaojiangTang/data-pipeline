import os
import glob
import argparse
import random
from pathlib import Path
import re
from typing import Sequence

import hdf5plugin  # noqa: F401  # 注册常见 HDF5 filter 插件
import cv2
import h5py
import numpy as np
import pandas as pd


def choose_month_indices(num_total_months: int, num_pick: int, rng: random.Random) -> np.ndarray:
    if num_pick <= 0:
        raise ValueError(f"num_pick must be > 0, got {num_pick}")
    if num_pick > num_total_months:
        raise ValueError(
            f"num_pick ({num_pick}) cannot be larger than total months ({num_total_months})"
        )

    picked = sorted(rng.sample(list(range(num_total_months)), num_pick))
    return np.array(picked, dtype=np.int32)


def resize_s2_rgb_to_512(
    s2: np.ndarray,
    rgb_indices: Sequence[int] = (2, 1, 0),
) -> np.ndarray:
    """
    s2: (H, W, T, C)

    默认 Sentinel-2 L2A band 顺序:
      [B02, B03, B04, B08, B05, B06, B07, B8A, B11, B12, B01, B09]

    RGB:
      R = B04 -> 2
      G = B03 -> 1
      B = B02 -> 0

    返回:
      rgb_512: (512, 512, T, 3)
    """
    if s2.ndim != 4:
        raise ValueError(f"Expected s2 shape (H, W, T, C), got {s2.shape}")

    _, _, t, c = s2.shape
    if max(rgb_indices) >= c:
        raise ValueError(f"RGB indices {rgb_indices} out of range for C={c}")

    rgb = s2[..., rgb_indices] / 1000 * 255  # (H, W, T, 3)
    out = np.empty((512, 512, t, 3), dtype=rgb.dtype)

    for i in range(t):
        out[..., i, :] = cv2.resize(
            rgb[..., i, :],
            (512, 512),
            interpolation=cv2.INTER_LINEAR,
        )

    return out


def write_or_replace_dataset(
    parent: h5py.Group | h5py.File,
    key: str,
    data: np.ndarray,
    compression: str = "gzip",
    compression_opts: int = 4,
    shuffle: bool = False,
) -> h5py.Dataset:
    if key in parent:
        del parent[key]

    return parent.create_dataset(
        key,
        data=data,
        compression=compression,
        compression_opts=compression_opts,
        shuffle=shuffle,
    )


def get_or_create_group(parent: h5py.Group | h5py.File, name: str) -> h5py.Group:
    if name in parent:
        obj = parent[name]
        if not isinstance(obj, h5py.Group):
            raise TypeError(f"{name} exists but is not a group")
        return obj
    return parent.create_group(name)


def process_h5(
    h5_path: str,
    rng: random.Random,
    s2_key: str = "sentinel2_l2a",
    timestamps_key: str = "timestamps",
    out_key: str = "rgb2_5_10",
    num_pick: int = 4,
) -> None:
    with h5py.File(h5_path, "a") as f:
        if s2_key not in f:
            raise KeyError(f"'{s2_key}' not found in {h5_path}")
        if timestamps_key not in f:
            raise KeyError(f"'{timestamps_key}' not found in {h5_path}")

        s2 = f[s2_key][...]
        timestamps = f[timestamps_key][...]

        if s2.ndim != 4:
            raise ValueError(f"{s2_key} shape must be (H, W, T, C), got {s2.shape}")
        if timestamps.ndim != 2 or timestamps.shape[1] != 3:
            raise ValueError(
                f"{timestamps_key} shape must be (T, 3), got {timestamps.shape}"
            )

        h, w, t, c = s2.shape
        if timestamps.shape[0] != t:
            raise ValueError(
                f"Time dimension mismatch: {s2_key}.shape[2]={t}, "
                f"{timestamps_key}.shape[0]={timestamps.shape[0]}"
            )

        missing_group = get_or_create_group(f, "missing_timesteps_masks")
        if s2_key in missing_group:
            s2_missing_mask = missing_group[s2_key][...]
            if s2_missing_mask.shape != (t,):
                raise ValueError(
                    f"missing_timesteps_masks/{s2_key} shape must be ({t},), "
                    f"got {s2_missing_mask.shape}"
                )
        else:
            s2_missing_mask = np.ones((t,), dtype=bool)

        rgb_512_all = resize_s2_rgb_to_512(s2, rgb_indices=(2, 1, 0))
        picked_indices = choose_month_indices(t, num_pick=num_pick, rng=rng)

        rgb_subset = rgb_512_all[:, :, picked_indices, :]
        timestamps_subset = timestamps[picked_indices]

        # 长度仍然保持原始 12 个月，选中的为 True，其余为 False
        full_subset_mask = np.zeros((t,), dtype=bool)
        full_subset_mask[picked_indices] = True

        dset_rgb = write_or_replace_dataset(
            f,
            out_key,
            rgb_subset,
            compression="gzip",
            compression_opts=4,
            shuffle=False,
        )
        dset_rgb.attrs["source_modality"] = s2_key
        dset_rgb.attrs["source_bands"] = np.array(["B04", "B03", "B02"], dtype="S3")
        dset_rgb.attrs["band_order"] = np.array(["R", "G", "B"], dtype="S1")
        dset_rgb.attrs["description"] = (
            "Randomly selected monthly subset of Sentinel-2 RGB (B04,B03,B02), "
            "resized to 512x512"
        )
        dset_rgb.attrs["original_shape"] = np.array([h, w, t, c], dtype=np.int32)
        dset_rgb.attrs["picked_from_total_months"] = np.int32(t)
        dset_rgb.attrs["num_picked_months"] = np.int32(num_pick)
        dset_rgb.attrs["month_indices"] = picked_indices

        # 这里按你之前的需求，直接覆盖成子集 timestamps
        dset_ts = write_or_replace_dataset(
            f,
            timestamps_key,
            timestamps_subset,
            compression="gzip",
            compression_opts=4,
            shuffle=False,
        )
        dset_ts.attrs["description"] = f"Timestamps corresponding to {out_key}"
        dset_ts.attrs["picked_from_total_months"] = np.int32(t)
        dset_ts.attrs["num_picked_months"] = np.int32(num_pick)
        dset_ts.attrs["month_indices"] = picked_indices

        dset_mask = write_or_replace_dataset(
            missing_group,
            out_key,
            full_subset_mask,
            compression="gzip",
            compression_opts=4,
            shuffle=False,
        )
        dset_mask.attrs["source_modality"] = s2_key
        dset_mask.attrs["description"] = (
            "12-month boolean mask for rgb2_5_10: selected months are True, unselected months are False"
        )
        dset_mask.attrs["month_indices"] = picked_indices

        print(f"Done: {h5_path}")
        print(f"  Added dataset: {out_key}, shape={rgb_subset.shape}, dtype={rgb_subset.dtype}")
        print(f"  Replaced dataset: {timestamps_key}, shape={timestamps_subset.shape}, dtype={timestamps_subset.dtype}")
        print(f"  Added dataset: missing_timesteps_masks/{out_key}, shape={full_subset_mask.shape}")
        print(f"  Picked month indices (0-based): {picked_indices.tolist()}")


def find_h5_files(h5_dir: str, recursive: bool = False) -> list[str]:
    pattern = "**/*.h5" if recursive else "*.h5"
    files = glob.glob(os.path.join(h5_dir, pattern), recursive=recursive)
    return sorted(files)


def update_sample_metadata(
    csv_path: str,
    executed_flags: dict[int, int],
    column_name: str = "rgb2_5_10",
    output_csv_path: str | None = None,
) -> None:
    df = pd.read_csv(csv_path)

    if "sample_index" not in df.columns:
        raise KeyError(f"'sample_index' not found in csv columns: {df.columns.tolist()}")

    # 保证 sample_index 可比较
    df["sample_index"] = df["sample_index"].astype(int)

    # 如果列不存在就新建；如果存在就保留原值
    if column_name not in df.columns:
        df[column_name] = 0
    else:
        df[column_name] = df[column_name].fillna(0).astype(int)

    # 只更新本次运行涉及到的 sample
    missing_in_csv = []
    for sample_index, flag in executed_flags.items():
        mask = df["sample_index"] == int(sample_index)
        if mask.any():
            df.loc[mask, column_name] = int(flag)
        else:
            missing_in_csv.append(sample_index)

    save_path = output_csv_path if output_csv_path is not None else csv_path
    df.to_csv(save_path, index=False)

    print(f"Updated sample metadata saved to: {save_path}")
    if missing_in_csv:
        print(f"[WARN] sample_index not found in CSV: {sorted(missing_in_csv)}")
        

def extract_sample_index_from_h5(h5_path: str) -> int:
    """
    支持:
      0.h5        -> 0
      123.h5      -> 123
      sample_0.h5 -> 0
      sample_123.h5 -> 123
    """
    stem = Path(h5_path).stem
    m = re.search(r"(\d+)$", stem)
    if m is None:
        raise ValueError(f"Cannot parse sample_index from h5 filename: {h5_path}")
    return int(m.group(1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5-dir", type=str, required=True, help="Folder containing h5 files")
    parser.add_argument("--csv-path", type=str, required=True, help="Path to sample_metadata.csv")
    parser.add_argument(
        "--prob",
        type=float,
        default=1,
        help="Probability of executing logic for each h5 file, in [0, 1]",
    )
    parser.add_argument(
        "--min-pick",
        type=int,
        default=12,
        help="Minimum number of months to randomly select",
    )
    parser.add_argument(
        "--max-pick",
        type=int,
        default=12,
        help="Maximum number of months to randomly select",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively traverse h5-dir",
    )
    parser.add_argument(
        "--output-csv-path",
        type=str,
        default=None,
        help="Optional output csv path; default is overwrite csv-path",
    )
    args = parser.parse_args()

    if not (0.0 <= args.prob <= 1.0):
        raise ValueError(f"--prob must be in [0, 1], got {args.prob}")

    if args.min_pick <= 0:
        raise ValueError(f"--min-pick must be > 0, got {args.min_pick}")
    if args.max_pick < args.min_pick:
        raise ValueError(
            f"--max-pick must be >= --min-pick, got min={args.min_pick}, max={args.max_pick}"
        )

    h5_files = find_h5_files(args.h5_dir, recursive=args.recursive)
    if not h5_files:
        raise FileNotFoundError(f"No .h5 files found under: {args.h5_dir}")

    rng = random.Random(args.seed)

    # 用 h5 文件名 stem 映射到 sample_metadata.csv 的 sample_index
    # 例如 123.h5 -> sample_index == "123"
    executed_flags: dict[str, int] = {}

    for h5_path in h5_files:
        sample_index = extract_sample_index_from_h5(h5_path)
        do_process = rng.random() < args.prob

        if do_process:
            try:
                num_pick_this_file = rng.randint(args.min_pick, args.max_pick)

                process_h5(
                    h5_path=h5_path,
                    rng=rng,
                    num_pick=num_pick_this_file,
                )
                executed_flags[sample_index] = 1
            except Exception as e:
                print(f"[ERROR] Failed processing {h5_path}: {e}")
                executed_flags[sample_index] = 0
        else:
            print(f"[SKIP] {h5_path}")
            executed_flags[sample_index] = 0

    update_sample_metadata(
        csv_path=args.csv_path,
        executed_flags=executed_flags,
        column_name="rgb2_5_10",
        output_csv_path=args.output_csv_path,
    )

    num_exec = sum(executed_flags.values())
    print(f"Total h5 files: {len(h5_files)}")
    print(f"Processed: {num_exec}")
    print(f"Skipped/failed: {len(h5_files) - num_exec}")


if __name__ == "__main__":
    main()