import os
import numpy as np
import rasterio
import pandas as pd
from rasterio.windows import Window
from typing import List, Dict, Tuple, Optional

import re

class TIFBandGroupProcessor:
    """TIF文件波段分组处理器"""
    
    def __init__(self, bands_per_group: int, invalid_value: int = 0, 
                 threshold: float = 0.3, chunk_size: int = 1024):
        """
        初始化处理器
        
        Args:
            bands_per_group: 每个组的波段数量
            invalid_value: 无效像素值
            threshold: 有效像素占比阈值 (0-1)
            chunk_size: 分块处理时的块大小
        """
        self.bands_per_group = bands_per_group
        self.invalid_value = invalid_value
        self.threshold = threshold
        self.chunk_size = chunk_size
        
    def _calculate_valid_pixel_ratio(self, band_data: np.ndarray) -> float:
        """
        计算单个波段的有效像素比例
        
        Args:
            band_data: 波段数据
            
        Returns:
            有效像素比例
        """
        valid_mask = band_data != self.invalid_value
        return np.sum(valid_mask) / valid_mask.size
    
    def _process_single_group(self, group_bands: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        处理单个波段组
        
        Args:
            group_bands: 波段组数据，形状为(bands, height, width)
            
        Returns:
            (有效像素比例, 处理后的波段组数据)
        """
        if group_bands.ndim != 3:
            group_bands = np.expand_dims(group_bands, axis=0)
            
        # 计算组内所有波段的有效像素比例
        valid_ratios = []
        for i in range(group_bands.shape[0]):
            ratio = self._calculate_valid_pixel_ratio(group_bands[i])
            valid_ratios.append(ratio)
        
        # 取组内所有波段的平均有效像素比例
        avg_ratio = np.mean(valid_ratios)
        
        return avg_ratio, group_bands
    
    def _process_tif_chunk(self, src: rasterio.DatasetReader, 
                          start_row: int, end_row: int) -> Dict[int, Tuple[float, np.ndarray]]:
        """
        处理TIF文件的一个数据块
        
        Args:
            src: 打开的rasterio数据集
            start_row: 起始行
            end_row: 结束行
            
        Returns:
            字典: {组索引: (有效像素比例, 波段组数据)}
        """
        height = end_row - start_row
        width = src.width
        num_bands = src.count
        
        # 读取当前块的所有数据
        window = Window(0, start_row, width, height)
        all_data = src.read(window=window)  # 形状: (bands, height, width)
        
        results = {}
        num_groups = num_bands // self.bands_per_group
        
        for group_idx in range(num_groups):
            start_band = group_idx * self.bands_per_group
            end_band = (group_idx + 1) * self.bands_per_group
            
            if end_band <= num_bands:
                group_data = all_data[start_band:end_band]
                avg_ratio, processed_data = self._process_single_group(group_data)
                results[group_idx] = (avg_ratio, processed_data)
        
        return results

class CSVProcessor:
    """CSV文件处理器"""
    
    def __init__(self, bands_per_group: int):
        """
        初始化CSV处理器
        
        Args:
            bands_per_group: 每个组的波段数量
        """
        self.bands_per_group = bands_per_group
    
    def parse_tif_filename(self, tif_filename: str) -> Dict[str, str]:
        """
        解析TIF文件名，提取各部分信息
        
        Args:
            tif_filename: TIF文件名（不包括路径）
            
        Returns:
            字典: {epsgcode, row, col, gsd}
        """
        # 移除扩展名
        basename = os.path.splitext(tif_filename)[0]
        
        # 使用正则表达式解析文件名格式: EPSG:32651_137_-1293_10
        # 支持GSD为整数或小数，如10或2.5
        pattern = r'([^_]+)_(-?\d+)_(-?\d+)_([\d\.]+)'
        match = re.match(pattern, basename)
        
        if not match:
            raise ValueError(f"无法解析TIF文件名: {tif_filename}")
        
        return {
            'epsgcode': match.group(1),  # EPSG:32651
            'row': match.group(2),       # 137
            'col': match.group(3),       # -1293
            'gsd': match.group(4)        # 10 或 2.5
        }
    
    def get_csv_filename(self, tif_filename: str) -> str:
        """
        根据TIF文件名生成对应的CSV文件名
        
        Args:
            tif_filename: TIF文件名
            
        Returns:
            CSV文件名
        """
        parts = self.parse_tif_filename(tif_filename)
        return f"{parts['epsgcode']}_{parts['gsd']}_{parts['row']}_{parts['col']}.csv"
    
    def get_meta_dir(self, input_dir: str) -> str:
        """
        根据输入目录获取对应的metadata目录
        
        Args:
            input_dir: 输入目录
            
        Returns:
            metadata目录路径
        """
        return input_dir.rstrip('/') + '_meta'
    
    def get_output_meta_dir(self, output_dir: str) -> str:
        """
        根据输出目录获取对应的metadata输出目录
        
        Args:
            output_dir: 输出目录
            
        Returns:
            metadata输出目录路径
        """
        return output_dir.rstrip('/') + '_meta'
    
    def load_csv_file(self, csv_path: str) -> pd.DataFrame:
        """
        加载CSV文件
        
        Args:
            csv_path: CSV文件路径
            
        Returns:
            DataFrame
        """
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV文件不存在: {csv_path}")
        
        return pd.read_csv(csv_path)
    
    def filter_csv_data(self, df: pd.DataFrame, valid_groups: List[int]) -> pd.DataFrame:
        """
        根据有效的group索引过滤CSV数据，并重新编号image_idx
        
        Args:
            df: 原始CSV数据
            valid_groups: 有效的group索引列表
            
        Returns:
            过滤并重新编号后的CSV数据
        """
        if len(valid_groups) == 0:
            return pd.DataFrame(columns=df.columns)
        
        # 过滤出有效的行
        filtered_df = df[df['image_idx'].isin(valid_groups)].copy()
        
        if filtered_df.empty:
            return pd.DataFrame(columns=df.columns)
        
        # 按照原始顺序排序
        filtered_df = filtered_df.sort_values('image_idx')
        
        # 重新编号image_idx
        idx_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(valid_groups)}
        filtered_df['image_idx'] = filtered_df['image_idx'].map(idx_mapping)
        
        return filtered_df
    
    def save_csv_file(self, df: pd.DataFrame, output_path: str) -> None:
        """
        保存CSV文件
        
        Args:
            df: DataFrame数据
            output_path: 输出路径
        """
        # 确保目录存在
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        
        # 保存CSV文件
        df.to_csv(output_path, index=False)

class TIFAndCSVProcessor:
    """TIF和CSV联合处理器"""
    
    def __init__(self, bands_per_group: int, invalid_value: int = 0, 
                 threshold: float = 0.3, chunk_size: int = 1024):
        """
        初始化联合处理器
        
        Args:
            bands_per_group: 每个组的波段数量
            invalid_value: 无效像素值
            threshold: 有效像素占比阈值
            chunk_size: 分块处理时的块大小
        """
        self.bands_per_group = bands_per_group
        self.tif_processor = TIFBandGroupProcessor(
            bands_per_group=bands_per_group,
            invalid_value=invalid_value,
            threshold=threshold,
            chunk_size=chunk_size
        )
        self.csv_processor = CSVProcessor(bands_per_group=bands_per_group)
        self.chunk_size = chunk_size
    
    def _find_csv_path(self, tif_path: str, input_dir: str) -> Optional[str]:
        """
        根据TIF文件路径找到对应的CSV文件路径
        
        Args:
            tif_path: TIF文件路径
            input_dir: 输入目录
            
        Returns:
            CSV文件路径，如果找不到返回None
        """
        try:
            tif_filename = os.path.basename(tif_path)
            csv_filename = self.csv_processor.get_csv_filename(tif_filename)
            meta_dir = self.csv_processor.get_meta_dir(input_dir)
            csv_path = os.path.join(meta_dir, csv_filename)
            
            if os.path.exists(csv_path):
                return csv_path
            else:
                print(f"警告: 找不到对应的CSV文件: {csv_path}")
                return None
                
        except Exception as e:
            print(f"查找CSV文件时出错: {str(e)}")
            return None
    
    def _get_output_paths(self, tif_path: str, input_dir: str, output_dir: str) -> Tuple[str, str]:
        """
        获取输出文件路径
        
        Args:
            tif_path: 输入TIF文件路径
            input_dir: 输入目录
            output_dir: 输出目录
            
        Returns:
            (输出TIF路径, 输出CSV路径)
        """
        # 获取相对路径
        rel_path = os.path.relpath(tif_path, input_dir)
        
        # TIF输出路径
        tif_output_path = os.path.join(output_dir, rel_path)
        
        # CSV输出路径
        output_meta_dir = self.csv_processor.get_output_meta_dir(output_dir)
        tif_filename = os.path.basename(tif_path)
        csv_filename = self.csv_processor.get_csv_filename(tif_filename)
        csv_output_path = os.path.join(output_meta_dir, csv_filename)
        
        return tif_output_path, csv_output_path
    
    def _write_output_tif(self, src: rasterio.DatasetReader, data: np.ndarray, 
                         output_path: str, valid_groups: List[int]) -> None:
        """
        写入输出TIF文件
        
        Args:
            src: 原始文件的rasterio数据集
            data: 要写入的数据
            output_path: 输出文件路径
            valid_groups: 有效组的索引列表
        """
        # 创建输出文件的元数据
        out_meta = src.meta.copy()
        out_meta.update({
            'driver': 'GTiff',
            'height': data.shape[1],
            'width': data.shape[2],
            'count': data.shape[0],
            'dtype': data.dtype
        })
        
        # 确保输出目录存在
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        
        # 写入数据
        with rasterio.open(output_path, 'w', **out_meta) as dst:
            for i in range(data.shape[0]):
                dst.write(data[i], i + 1)
    
    def process_file_pair(self, tif_path: str, input_dir: str, output_dir: str) -> bool:
        """
        处理TIF和CSV文件对
        
        Args:
            tif_path: TIF文件路径
            input_dir: 输入目录
            output_dir: 输出目录
            
        Returns:
            bool: 是否成功处理
        """
        try:
            # 找到对应的CSV文件
            csv_path = self._find_csv_path(tif_path, input_dir)
            if csv_path is None:
                print(f"跳过文件 {tif_path}: 找不到对应的CSV文件")
                return False
            
            # 加载CSV数据
            csv_df = self.csv_processor.load_csv_file(csv_path)
            
            with rasterio.open(tif_path) as src:
                # 检查波段数是否能被分组
                if src.count % self.bands_per_group != 0:
                    print(f"警告: 文件 {tif_path} 的波段数 {src.count} 不能被 {self.bands_per_group} 整除")
                    return False
                
                height, width = src.height, src.width
                num_groups = src.count // self.bands_per_group
                
                # 检查CSV行数是否匹配
                if len(csv_df) != num_groups:
                    print(f"警告: CSV行数 {len(csv_df)} 与TIF组数 {num_groups} 不匹配")
                    return False
                
                # 分块处理文件
                chunks = []
                for start_row in range(0, height, self.chunk_size):
                    end_row = min(start_row + self.chunk_size, height)
                    chunks.append((start_row, end_row))
                
                # 收集所有分组的结果
                all_groups_results = {i: [] for i in range(num_groups)}
                
                for start_row, end_row in chunks:
                    chunk_results = self.tif_processor._process_tif_chunk(src, start_row, end_row)
                    
                    for group_idx, (ratio, data) in chunk_results.items():
                        all_groups_results[group_idx].append((ratio, data))
                
                # 合并每个组的结果
                final_groups = []
                valid_groups_indices = []
                
                for group_idx in range(num_groups):
                    if not all_groups_results[group_idx]:
                        continue
                    
                    # 计算整个组的平均有效像素比例
                    all_ratios = [r for r, _ in all_groups_results[group_idx]]
                    avg_ratio = np.mean(all_ratios)
                    
                    # 检查是否超过阈值
                    if avg_ratio >= self.tif_processor.threshold:
                        valid_groups_indices.append(group_idx)
                        # 合并该组的所有数据块
                        group_data_blocks = [d for _, d in all_groups_results[group_idx]]
                        combined_data = np.concatenate(group_data_blocks, axis=1)
                        final_groups.append(combined_data)
                
                # 如果没有有效的组，不生成输出文件
                if not final_groups:
                    print(f"没有有效组，跳过文件: {tif_path}")
                    return False
                
                # 过滤并重新编号CSV数据
                filtered_csv_df = self.csv_processor.filter_csv_data(csv_df, valid_groups_indices)
                
                if filtered_csv_df.empty:
                    print(f"CSV过滤后为空，跳过文件: {tif_path}")
                    return False
                
                # 获取输出路径
                tif_output_path, csv_output_path = self._get_output_paths(tif_path, input_dir, output_dir)
                
                # 合并所有有效组的数据
                if len(final_groups) > 1:
                    output_data = np.concatenate(final_groups, axis=0)
                else:
                    output_data = final_groups[0]
                
                # 写入输出TIF文件
                self._write_output_tif(src, output_data, tif_output_path, valid_groups_indices)
                
                # 写入输出CSV文件
                self.csv_processor.save_csv_file(filtered_csv_df, csv_output_path)
                
                print(f"处理完成: {tif_path} -> {tif_output_path}")
                print(f"CSV处理完成: {csv_path} -> {csv_output_path}")
                print(f"保留的组: {valid_groups_indices} (原始编号)")
                print(f"重新编号后的image_idx: {filtered_csv_df['image_idx'].tolist()}")
                return True
                
        except Exception as e:
            print(f"处理文件 {tif_path} 时出错: {str(e)}")
            return False

