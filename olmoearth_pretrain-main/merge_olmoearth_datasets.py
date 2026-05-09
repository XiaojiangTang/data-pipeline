#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import csv
import json
import shutil
import argparse
from pathlib import Path

import numpy as np


# 列名到目录名的映射
COLUMN_ALIAS = {
    "rgb2_5_10": "rgb",
}


def load_metadata_csv(csv_path):
    """
    读取 sample_metadata.csv
    保留原始行顺序，不排序。
    """
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        if fieldnames is None:
            raise ValueError(f"CSV 为空或格式错误: {csv_path}")
        rows = list(reader)

    if "sample_index" not in fieldnames:
        raise ValueError(f"缺少 sample_index 列: {csv_path}")

    return rows, fieldnames


def load_json(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def safe_link_or_copy(src, dst, mode="copy"):
    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "symlink":
        os.symlink(os.path.abspath(src), dst)
    elif mode == "hardlink":
        os.link(src, dst)
    else:
        raise ValueError(f"不支持的 mode: {mode}")


def build_union_fieldnames(all_fieldnames_list):
    """
    对多个 CSV 的列做并集。
    规则：
    - sample_index 固定放第一列
    - 其他列按“首次出现顺序”追加，保证输出稳定
    """
    seen = set()
    union_cols = []

    for fieldnames in all_fieldnames_list:
        for col in fieldnames:
            if col == "sample_index":
                continue
            if col not in seen:
                seen.add(col)
                union_cols.append(col)

    return ["sample_index"] + union_cols


def build_dataset_name(union_fieldnames):
    modality_names = [x for x in union_fieldnames if x != "sample_index"]
    modality_names = [COLUMN_ALIAS.get(x, x) for x in modality_names]
    return "_".join(modality_names)


def normalize_row(row, union_fieldnames):
    """
    将某一行补齐到并集列：
    - sample_index 保留，之后会被重写
    - 缺失列补 '0'
    """
    out = {}
    for col in union_fieldnames:
        if col == "sample_index":
            out[col] = row.get(col, "")
        else:
            v = row.get(col, "")
            if v is None or v == "":
                v = "0"
            out[col] = str(v)
    return out


def pre_scan(input_dirs):
    """
    预扫描：
    - 收集所有 fieldnames
    - 统计总样本数
    - 读取第一个 compression_settings.json 作为输出
    """
    all_fieldnames_list = []
    total_samples = 0
    first_compression = None

    for ds_dir in input_dirs:
        ds_dir = Path(ds_dir)
        metadata_path = ds_dir / "sample_metadata.csv"
        latlon_path = ds_dir / "latlon_distribution.npy"
        compression_path = ds_dir / "compression_settings.json"

        if not metadata_path.exists():
            raise FileNotFoundError(f"缺少文件: {metadata_path}")
        if not latlon_path.exists():
            raise FileNotFoundError(f"缺少文件: {latlon_path}")
        if not compression_path.exists():
            raise FileNotFoundError(f"缺少文件: {compression_path}")

        rows, fieldnames = load_metadata_csv(metadata_path)
        latlons = np.load(latlon_path)

        if len(latlons) != len(rows):
            raise ValueError(
                f"latlon_distribution.npy 长度与 metadata 行数不一致: {ds_dir}\n"
                f"latlon 数量={len(latlons)}, metadata 行数={len(rows)}"
            )

        all_fieldnames_list.append(fieldnames)
        total_samples += len(rows)

        if first_compression is None:
            first_compression = load_json(compression_path)

    union_fieldnames = build_union_fieldnames(all_fieldnames_list)
    return union_fieldnames, first_compression, total_samples


def merge_datasets(input_dirs, output_root, mode="copy"):
    input_dirs = [Path(x) for x in input_dirs]
    output_root = Path(output_root)

    union_fieldnames, compression_settings, total_samples = pre_scan(input_dirs)

    dataset_name = build_dataset_name(union_fieldnames)
    final_output_dir = output_root / dataset_name / str(total_samples)
    final_output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] 合并后的列: {union_fieldnames}")
    print(f"[INFO] 数据集目录名: {dataset_name}")
    print(f"[INFO] 总样本数: {total_samples}")
    print(f"[INFO] 输出目录: {final_output_dir}")

    merged_rows = []
    merged_latlons = []
    new_index = 0

    for ds_dir in input_dirs:
        metadata_path = ds_dir / "sample_metadata.csv"
        latlon_path = ds_dir / "latlon_distribution.npy"

        rows, fieldnames = load_metadata_csv(metadata_path)
        latlons = np.load(latlon_path)

        print(f"[INFO] 正在处理: {ds_dir}，样本数={len(rows)}")

        for i, row in enumerate(rows):
            old_index = int(row["sample_index"])
            src_h5 = ds_dir / f"sample_{old_index}.h5"
            if not src_h5.exists():
                raise FileNotFoundError(f"缺少 H5 文件: {src_h5}")

            dst_h5 = final_output_dir / f"sample_{new_index}.h5"
            safe_link_or_copy(src_h5, dst_h5, mode=mode)

            new_row = normalize_row(row, union_fieldnames)
            new_row["sample_index"] = str(new_index)
            merged_rows.append(new_row)

            merged_latlons.append(latlons[i])
            new_index += 1

    # 写 sample_metadata.csv
    metadata_out = final_output_dir / "sample_metadata.csv"
    with open(metadata_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=union_fieldnames)
        writer.writeheader()
        writer.writerows(merged_rows)

    # 写 latlon_distribution.npy
    latlon_out = final_output_dir / "latlon_distribution.npy"
    np.save(latlon_out, np.asarray(merged_latlons))

    # 写 compression_settings.json（直接使用第一个）
    compression_out = final_output_dir / "compression_settings.json"
    with open(compression_out, "w", encoding="utf-8") as f:
        json.dump(compression_settings, f, indent=2, ensure_ascii=False)

    print("[INFO] 合并完成")
    print(f"[INFO] 最终输出目录: {final_output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="合并多个 OlmoEarth 数据集（CSV 列取并集，缺失补 0）")
    parser.add_argument(
        "--input-dirs",
        nargs="+",
        required=True,
        help="多个输入数据集目录"
    )
    parser.add_argument(
        "--output-root",
        required=True,
        help="输出根目录"
    )
    parser.add_argument(
        "--mode",
        choices=["copy", "symlink", "hardlink"],
        default="copy",
        help="sample_*.h5 的处理方式: copy / symlink / hardlink"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    merge_datasets(
        input_dirs=args.input_dirs,
        output_root=args.output_root,
        mode=args.mode
    )


if __name__ == "__main__":
    main()