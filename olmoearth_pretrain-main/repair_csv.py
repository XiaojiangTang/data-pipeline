import os
import glob
from pathlib import Path

import hdf5plugin  # noqa: F401
import h5py
import pandas as pd
from tqdm import tqdm

def find_h5_files(h5_dir: str, recursive: bool = False) -> list[str]:
    pattern = "**/*.h5" if recursive else "*.h5"
    return sorted(glob.glob(os.path.join(h5_dir, pattern), recursive=recursive))


def has_rgb2_5_10(h5_path: str, key: str = "rgb2_5_10") -> int:
    try:
        with h5py.File(h5_path, "r") as f:
            return 1 if key in f else 0
    except Exception as e:
        print(f"[WARN] failed to inspect {h5_path}: {e}")
        return 0


def repair_sample_metadata(
    h5_dir: str,
    csv_path: str,
    output_csv_path: str | None = None,
    recursive: bool = False,
    csv_column_name: str = "rgb2_5_10",
    old_column_name: str = "rgb_2_5_10",
) -> None:
    df = pd.read_csv(csv_path)

    if "sample_index" not in df.columns:
        raise KeyError(f"'sample_index' not found in csv columns: {df.columns.tolist()}")

    # 如果旧列名存在，先删掉，避免名字冲突
    if old_column_name in df.columns and old_column_name != csv_column_name:
        df = df.drop(columns=[old_column_name])

    h5_files = find_h5_files(h5_dir, recursive=recursive)
    if not h5_files:
        raise FileNotFoundError(f"No .h5 files found under: {h5_dir}")

    flags = {}
    for  h5_path in tqdm(h5_files):
        sample_index = Path(h5_path).stem[len("sample_"):]
            
        flags[str(sample_index)] = has_rgb2_5_10(h5_path, key="rgb2_5_10")

    df[csv_column_name] = (
        df["sample_index"].astype(str).map(flags).fillna(0).astype(int)
    )

    save_path = output_csv_path if output_csv_path is not None else csv_path
    df.to_csv(save_path, index=False)

    num_pos = int(df[csv_column_name].sum())
    print(f"Saved to: {save_path}")
    print(f"Total rows: {len(df)}")
    print(f"{csv_column_name}=1 rows: {num_pos}")
    print(f"{csv_column_name}=0 rows: {len(df) - num_pos}")


if __name__ == "__main__":
    h5_dir = "h5py_data_w_missing_timesteps_zstd_3_128_x_4_new/cdl_landsat_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcereal_worldcover_wri_canopy_height_map/3996"
    csv_path = "h5py_data_w_missing_timesteps_zstd_3_128_x_4_new/cdl_landsat_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcereal_worldcover_wri_canopy_height_map/3996/sample_metadata.csv"

    repair_sample_metadata(
        h5_dir=h5_dir,
        csv_path=csv_path,
        output_csv_path=None,   # None 表示直接覆盖原 csv
        recursive=False,
        csv_column_name="rgb2_5_10",
        old_column_name="rgb_2_5_10",
    )