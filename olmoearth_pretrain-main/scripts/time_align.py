#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import pandas as pd
import rasterio
import numpy as np
from collections import defaultdict
import argparse
import os
import sys
from datetime import datetime


def get_month_sequence1(time_str):
    from datetime import datetime, timedelta

    # 解析时间字符串
    from dateutil import parser
    # 或者使用 datetime.fromisoformat（Python 3.7+）
    # 注意：fromisoformat 对带时区的格式支持有限
    dt = parser.parse(time_str)

    # 或者手动处理时区
    from datetime import timezone
    dt = datetime.fromisoformat(time_str.replace('+00:00', ''))
    dt = dt.replace(tzinfo=timezone.utc)

    # 向前数187天
    new_dt = dt - timedelta(days=187)

    #     # 格式化为字符串
    #     new_time_str = new_dt.isoformat()
    start_month = new_dt.month
    for i in range(12):
        target_month = start_month + i
        # 处理月份循环（1-12）
        while target_month > 12:
            target_month -= 12
        months.append(target_month)
    return months


def get_month_sequence(month, forward=6, backward=5):
    """
    给定月份，向前找forward个月，向后找backward个月

    Args:
        month: 当前月份 (1-12)
        forward: 向前找的月份数（默认6）
        backward: 向后找的月份数（默认5）

    Returns:
        list: 月份序列（包含当前月份）
    """
    months = []

    # 向前找
    for i in range(forward, 0, -1):
        target_month = month - i
        # 处理月份循环（1-12）
        while target_month < 1:
            target_month += 12
        months.append(target_month)

    # 添加当前月份
    months.append(month)

    # 向后找
    for i in range(1, backward + 1):
        target_month = month + i
        # 处理月份循环（1-12）
        while target_month > 12:
            target_month -= 12
        months.append(target_month)

    return months


def reorder_bandsets(input_tif, output_tif, bandset_size, new_bandset_order):
    """
    对多通道TIF文件进行bandset重排序

    Args:
        input_tif: 输入TIF文件路径
        output_tif: 输出TIF文件路径
        bandset_size: 每个bandset的通道数（m）
        new_bandset_order: 新的bandset顺序列表，例如 [2, 0, 1] 表示先取bandset2，再取bandset0，再取bandset1

    Returns:
        list: 新的通道顺序
    """
    with rasterio.open(input_tif) as src:
        # 计算bandset数量
        n_channels = src.count
        num_bandsets = n_channels // bandset_size

        #         print(f"总通道数: {n_channels}")
        #         print(f"Bandset大小: {bandset_size}")
        #         print(f"Bandset数量: {num_bandsets}")

        # 验证输入
        if len(new_bandset_order) != num_bandsets:
            raise ValueError(f"新顺序长度{len(new_bandset_order)}与bandset数量{num_bandsets}不匹配")

        # 构建新的通道顺序
        new_band_order = []
        for bandset_idx in new_bandset_order:
            # 计算该bandset的通道范围
            start_band = bandset_idx * bandset_size + 1  # rasterio使用1-based索引
            end_band = start_band + bandset_size
            new_band_order.extend(range(start_band, end_band))

        # 读取所有通道（按新顺序）
        bands_data = []
        for band_idx in new_band_order:
            band_data = src.read(band_idx)
            bands_data.append(band_data)

        # 堆叠为多通道数组
        new_data = np.stack(bands_data, axis=0)

        # 保存新文件
        profile = src.profile
        profile.update(count=n_channels, dtype=src.dtypes[0])

        with rasterio.open(output_tif, 'w', **profile) as dst:
            dst.write(new_data)

        return new_band_order


def resolve_month_conflicts(data_list, max_iterations=12):
    """
    处理5元组列表中month_id冲突的问题（支持多次冲突解决）

    规则：按start_time排序，对于相同month_id的元素，保留第一个（最早的），
         将其后的所有冲突元素的month_id都加1，重复直到没有冲突

    Args:
        data_list: 包含5元组的列表，每个元组格式为 (image_idx, tile_time, start_time, end_time, month_id)
        max_iterations: 最大迭代次数，防止无限循环（默认12）

    Returns:
        list: 处理后的新列表
    """
    if not data_list:
        return data_list

    # 按start_time排序（索引2是start_time）
    sorted_data = sorted(data_list, key=lambda x: x[2])

    # 转换为列表以便修改
    result = [list(item) for item in sorted_data]

    iteration = 0
    has_conflict = True

    while has_conflict and iteration < max_iterations:
        has_conflict = False
        iteration += 1
        seen_months = {}

        for i in range(len(result)):
            current_month = result[i][4]

            # 如果这个month_id已经出现过，说明是冲突的
            if current_month in seen_months:
                has_conflict = True
                old_month = result[i][4]
                new_month = old_month + 1
                # 处理月份循环（1-12）
                if new_month > 12:
                    new_month = new_month - 12
                result[i][4] = new_month
                # 注意：修改后不立即加入seen_months，让下一轮循环处理
            else:
                # 第一次出现，记录位置
                seen_months[current_month] = i

    # 转换回元组格式
    result = [tuple(item) for item in result]

    return result


def csv_info_to_dict(csv_path):
    """
    读取CSV文件并转换为字典格式

    Args:
        csv_path: CSV文件路径

    Returns:
        dict: 键为(crs, col, row)，值为(image_idx, tile_time, start_time, end_time, middle_month)的列表
    """
    # 读取CSV文件
    df = pd.read_csv(csv_path)

    # 创建字典，key为(crs, col, row)，value为(row, tile_time, start_time, end_time)的列表
    data_dict = defaultdict(list)

    for _, row in df.iterrows():
        key = (row['crs'], row['col'], row['row'])
        # 计算中间时间
        start_time = datetime.fromisoformat(row['start_time'].replace('+00:00', ''))
        end_time = datetime.fromisoformat(row['end_time'].replace('+00:00', ''))

        # 提取月份（1-12的整数）
        month_id = start_time.month
        value = (row['image_idx'], row['tile_time'], row['start_time'], row['end_time'], month_id)
        data_dict[key].append(value)

    res_dict = defaultdict(list)
    for key, item in data_dict.items():
        res_dict[key] = resolve_month_conflicts(item)

    # 转换为普通字典（可选）
    res_dict = dict(res_dict)
    return res_dict


def process_csv(data_dict, input_file):
    """
    使用pandas读取CSV文件，将crs,col,row作为key，
    将(tile_time, start_time, end_time)作为value，
    并按start_time排序

    Args:
        data_dict: defaultdict(list) 用于存储数据
        input_file: CSV文件路径

    Returns:
        dict: 键为(crs, col, row)元组，
              值为按start_time排序后的[(tile_time, start_time, end_time), ...]列表
    """
    # 读取CSV文件
    df = pd.read_csv(input_file)

    # 验证必需的字段是否存在
    required_fields = {'crs', 'col', 'row', 'tile_time', 'start_time', 'end_time'}
    if not required_fields.issubset(set(df.columns)):
        missing = required_fields - set(df.columns)
        raise ValueError(f"CSV文件缺少必需字段: {missing}")

    # 按key分组处理
    for (crs, col, row), group in df.groupby(['crs', 'col', 'row']):
        key = (crs, col, row)
        # 提取需要的列并转换为元组列表
        values = list(zip(group['tile_time'], group['start_time'], group['end_time']))
        # 按start_time排序（元组的第二个元素）
        values.sort(key=lambda x: x[1])
        data_dict[key] = values

    return data_dict


def baseline_csv_info_to_dict(csv_paths):
    """
    读取CSV文件并转换为字典格式

    Args:
        csv_path: CSV文件路径

    Returns:
        dict: 键为(crs, col, row)，值为(image_idx, tile_time, start_time, end_time, middle_month)的列表
    """

    # 创建字典，key为(crs, col, row)，value为(row, tile_time, start_time, end_time)的列表
    data_dict = defaultdict(list)
    for csv_path in csv_paths:
        data_dict = process_csv(data_dict, csv_path)
    return data_dict


def tif_file_name(epsg_info):
    """
    根据EPSG信息生成TIFF文件名

    Args:
        epsg_info: 包含(crs, col, row)的元组

    Returns:
        str: 生成的文件名
    """
    file_name = epsg_info[0].replace(":", "_") + "_" + str(epsg_info[1]) + "_" + str(epsg_info[2]) + "_10.tif"
    return file_name


from datetime import datetime, timedelta
from dateutil import parser


def range_time_generate(time_str, index, start_end_tag):
    gap_days = 0
    if start_end_tag == 0:
        gap_days = (index - 6) * 30 - 7
    else:
        gap_days = (index - 5) * 30 - 7

    dt = parser.parse(time_str)
    # 计算新时间
    new_dt = dt + timedelta(days=gap_days)

    # 返回ISO格式字符串
    return new_dt.isoformat()


def main():
    # 1. 创建参数解析器
    parser = argparse.ArgumentParser(description="处理 CSV 和 TIFF 文件的重排序与对齐工具")

    # 2. 定义命令行参数
    # 关于 baseline 路径：原代码是一个列表，这里允许用户输入多个路径，或者只输入一个
    parser.add_argument(
        "--time_baseline_csv_paths",
        type=str,
        nargs='+', # 允许输入一个或多个路径，用空格分隔
        required=True,
        help="基准 CSV 文件的路径列表（支持传入多个路径）"
    )

    parser.add_argument(
        "--time_to_align_csv_path",
        type=str,
        required=True,
        help="需要对齐的目标 CSV 文件路径"
    )

    parser.add_argument(
        "--time_aligned_csv_path",
        type=str,
        required=True,
        help="对齐后保存的 CSV 文件输出路径"
    )

    parser.add_argument(
        "--input_tif_root_path",
        type=str,
        required=True,
        help="输入 TIFF 文件的根目录路径"
    )

    parser.add_argument(
        "--output_tif_root_path",
        type=str,
        required=True,
        help="输出 TIFF 文件的根目录路径"
    )

    # 3. 解析参数
    args = parser.parse_args()

    # 4. 将参数赋值给变量（保持原有逻辑变量名一致）
    time_baseline_csv_paths = args.time_baseline_csv_paths
    time_to_align_csv_path = args.time_to_align_csv_path
    time_aligned_csv_path = args.time_aligned_csv_path
    input_tif_root_path = args.input_tif_root_path
    output_tif_root_path = args.output_tif_root_path

    # --- 调试打印：确认参数接收是否正确 ---
    print("=== 接收到的配置参数 ===")
    print(f"基准 CSV 列表: {time_baseline_csv_paths}")
    print(f"目标 CSV: {time_to_align_csv_path}")
    print(f"输出 CSV: {time_aligned_csv_path}")
    print(f"输入 TIF 目录: {input_tif_root_path}")
    print(f"输出 TIF 目录: {output_tif_root_path}")
    print("========================")

    # 读取CSV文件
    print("正在读取原始数据...")
    # key为(crs, col, row)，value为[(tile_time, start_time, end_time)]
    baseline_data = baseline_csv_info_to_dict(time_baseline_csv_paths)

    print("正在读取源数据...")
    align_data = csv_info_to_dict(time_to_align_csv_path)
    # 准备CSV输出数据
    aligned_csv_info_list = [['crs', 'col', 'row', 'tile_time', 'image_idx', 'start_time', 'end_time']]

    # 处理每个键
    for align_key, align_values in align_data.items():
        if align_key in baseline_data:
            #             print(f"\n处理键: {align_key}")
            #             print(f"源数据值: {align_values}")
            #             print(baseline_data[align_key])
            tile_time = baseline_data[align_key][0][0]

            # 构建源数据的月份映射
            align_month_map = {}
            for item in align_data[align_key]:
                image_idx, tile_time_val, start_time, end_time, month_id = item
                rest_tuple = (image_idx, tile_time_val, start_time, end_time)
                align_month_map[month_id] = rest_tuple

            # 获取目标月份序列
            # title_month = tile_time.month  # 如果tile_time是datetime对象
            title_month = int(tile_time[5:7])  # 从字符串中提取月份
            target_month_seq = get_month_sequence(title_month)
            #             print(f"目标月份序列长度: {len(target_month_seq)}")
            #             print(f"目标月份序列: {target_month_seq}")

            # 构建新的顺序
            index = 0
            tif_index = []

            for target_month in target_month_seq:
                if target_month not in align_month_map:
                    index += 1
                    continue
                csv_info = [align_key[0], align_key[1], align_key[2]]
                csv_info.append(tile_time)
                csv_info.append(str(index))
                csv_info.append(range_time_generate(tile_time, index, 0))
                csv_info.append(range_time_generate(tile_time, index, 1))
                tif_index.append(align_month_map[target_month][0])
                aligned_csv_info_list.append(csv_info)
                index += 1

            #             print(f"TIFF索引长度: {len(tif_index)}")
            #             print(f"TIFF索引: {tif_index}")

            # 如果存在有效的索引，进行TIFF重排序
            if len(tif_index) > 0:
                input_path = input_tif_root_path + tif_file_name(align_key)
                output_path = output_tif_root_path + tif_file_name(align_key)

                reorder_bandsets(input_path, output_path, 3, tif_index)

    # 写入CSV文件
    with open(time_aligned_csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerows(aligned_csv_info_list)

    print("\n处理完成！")


if __name__ == "__main__":
    main()