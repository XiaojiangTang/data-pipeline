import rasterio
from rasterio.windows import Window
import numpy as np
import os
import glob
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from tqdm import tqdm
import json


class TiffTiler:
    """TIFF文件分块处理器"""
    
    def __init__(self, tile_size=1024, overlap=128, internal_block_size=256, 
                 compress='deflate', num_workers=None, min_remain_ratio=0.3):
        """
        初始化TIFF分块处理器
        
        Parameters:
        -----------
        tile_size : int
            外部文件分块大小
        overlap : int
            重叠区域大小
        internal_block_size : int
            文件内部瓦块大小（默认: 256）
        compress : str
            压缩算法
        num_workers : int
            并行处理的工作进程数，None表示使用CPU核心数
        min_remain_ratio : float
            最小剩余部分比例，小于此值则合并到前一块
        """
        self.tile_size = tile_size
        self.overlap = overlap
        self.internal_block_size = internal_block_size
        self.compress = compress
        self.num_workers = num_workers or multiprocessing.cpu_count()
        self.min_remain_ratio = min_remain_ratio
        
    def _create_tile_profile(self, src, window, profile):
        """为分块创建配置文件"""
        tile_profile = profile.copy()
        
        # 获取窗口尺寸
        win_width = window.width
        win_height = window.height
        
        # 获取地理变换
        transform = src.window_transform(window)
        
        # 计算内部瓦块大小（不超过实际窗口尺寸）
        block_xsize = min(self.internal_block_size, win_width)
        block_ysize = min(self.internal_block_size, win_height)
        
        # 更新profile
        tile_profile.update({
            'driver': 'GTiff',
            'width': win_width,
            'height': win_height,
            'transform': transform,
            'tiled': True,
            'blockxsize': block_xsize,  # 使用内部瓦块大小
            'blockysize': block_ysize,  # 使用内部瓦块大小
            'compress': self.compress,
            'predictor': 2 if self.compress in ['deflate', 'lzw', 'zstd'] else None,
            'bigtiff': True,
            'num_threads': 'all_cpus'
        })
        
        return tile_profile
    
    def _process_tile(self, src_path, tile_info, output_dir, base_name):
        """处理单个分块"""
        try:
            tile_y, tile_x, window = tile_info
            
            with rasterio.open(src_path) as src:
                # 读取数据
                data = src.read(window=window)
                
                # 获取原始profile
                profile = src.profile.copy()
                
                # 创建tile profile
                tile_profile = self._create_tile_profile(src, window, profile)
                
                # 生成输出文件名
                output_filename = f"{base_name}_tile_{tile_y:03d}_{tile_x:03d}.tif"
                output_path = os.path.join(output_dir, output_filename)
                
                # 写入文件
                with rasterio.open(output_path, 'w', **tile_profile) as dst:
                    dst.write(data)
                    
                    # 复制nodata值
                    if src.nodata is not None:
                        dst.nodata = src.nodata
                
                return True, (tile_y, tile_x, output_path, window.width, window.height)
        except Exception as e:
            return False, (tile_y, tile_x, str(e))
    
    def _calculate_tile_windows(self, width, height):
        """
        计算分块窗口，避免过小的边角块
        
        策略：
        1. 先按标准尺寸计算分块
        2. 如果最后一列/行的剩余部分太小，就合并到前一个块
        3. 确保所有块都足够大，避免过小的碎片
        """
        tiles_info = []
        
        # 计算基本分块数量
        num_tiles_x = int(np.ceil(width / self.tile_size))
        num_tiles_y = int(np.ceil(height / self.tile_size))
        
        # 存储每个块的x偏移量和宽度
        x_offsets = []
        x_widths = []
        
        # 计算X方向的分块
        for i in range(num_tiles_x):
            x_off = i * self.tile_size
            
            # 计算这个块的宽度
            if i < num_tiles_x - 1:
                # 不是最后一列，使用标准宽度
                win_width = self.tile_size
            else:
                # 最后一列，使用剩余所有宽度
                win_width = width - x_off
                
                # 如果最后一列太小，合并到前一列
                if win_width < self.tile_size * self.min_remain_ratio and num_tiles_x > 1:
                    # 调整前一列的宽度
                    if i > 0:
                        x_widths[-1] += win_width
                        # 跳过这个块
                        num_tiles_x -= 1
                        continue
            
            x_offsets.append(x_off)
            x_widths.append(win_width)
        
        # 存储每个块的y偏移量和高度
        y_offsets = []
        y_heights = []
        
        # 计算Y方向的分块
        for j in range(num_tiles_y):
            y_off = j * self.tile_size
            
            # 计算这个块的高度
            if j < num_tiles_y - 1:
                # 不是最后一行，使用标准高度
                win_height = self.tile_size
            else:
                # 最后一行，使用剩余所有高度
                win_height = height - y_off
                
                # 如果最后一行太小，合并到前一行
                if win_height < self.tile_size * self.min_remain_ratio and num_tiles_y > 1:
                    # 调整前一列的高度
                    if j > 0:
                        y_heights[-1] += win_height
                        # 跳过这个块
                        num_tiles_y -= 1
                        continue
            
            y_offsets.append(y_off)
            y_heights.append(win_height)
        
        # 生成所有分块
        tile_index = 0
        for tile_y in range(num_tiles_y):
            for tile_x in range(num_tiles_x):
                x_off = x_offsets[tile_x]
                y_off = y_offsets[tile_y]
                win_width = x_widths[tile_x]
                win_height = y_heights[tile_y]
                
                # 确保窗口不超出图像边界
                if x_off + win_width > width:
                    win_width = width - x_off
                if y_off + win_height > height:
                    win_height = height - y_off
                
                # 应用重叠（如果设置的话）
                if self.overlap > 0:
                    # 计算扩展后的窗口
                    x_start = max(0, x_off - self.overlap)
                    y_start = max(0, y_off - self.overlap)
                    x_end = min(width, x_off + win_width + self.overlap)
                    y_end = min(height, y_off + win_height + self.overlap)
                    
                    # 创建扩展窗口
                    win_width = x_end - x_start
                    win_height = y_end - y_start
                    window = Window(x_start, y_start, win_width, win_height)
                else:
                    window = Window(x_off, y_off, win_width, win_height)
                
                tiles_info.append((tile_y, tile_x, window))
                tile_index += 1
        
        return tiles_info, num_tiles_x, num_tiles_y
    
    def process_file(self, input_path, output_dir, parallel=True):
        """
        处理单个TIFF文件
        
        Parameters:
        -----------
        input_path : str
            输入文件路径
        output_dir : str
            输出目录
        parallel : bool
            是否使用并行处理
        """
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        base_name = Path(input_path).stem
        
        # 获取文件基本信息
        with rasterio.open(input_path) as src:
            width = src.width
            height = src.height
            num_bands = src.count
            profile = src.profile.copy()
            
            # 计算分块（使用新的避免小块的策略）
            tiles_info, num_tiles_x, num_tiles_y = self._calculate_tile_windows(width, height)
        
        print(f"处理文件: {input_path}")
        print(f"原始尺寸: {width} x {height}, 波段数: {num_bands}")
        print(f"分块数量: {num_tiles_x} x {num_tiles_y} = {len(tiles_info)}")
        print(f"外部tile尺寸: {self.tile_size}, 重叠: {self.overlap}")
        print(f"内部瓦块尺寸: {self.internal_block_size}")
        print(f"最小剩余部分比例: {self.min_remain_ratio}")
        print(f"合并阈值: {int(self.tile_size * self.min_remain_ratio)} 像素")
        print(f"并行处理: {'启用' if parallel else '禁用'}")
        
        # 打印每个块的尺寸信息
        print(f"分块详情:")
        for i, (tile_y, tile_x, window) in enumerate(tiles_info[:5]):  # 只显示前5个块的信息
            print(f"  块({tile_y},{tile_x}): 位置({window.col_off},{window.row_off}), 尺寸({window.width}x{window.height})")
        if len(tiles_info) > 5:
            print(f"  ... 还有 {len(tiles_info) - 5} 个块")
        
        # 处理分块
        successful_tiles = 0
        failed_tiles = []
        
        if parallel and len(tiles_info) > 1:
            # 并行处理
            with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
                # 提交所有任务
                future_to_tile = {}
                for tile_info in tiles_info:
                    future = executor.submit(
                        self._process_tile, input_path, tile_info, output_dir, base_name
                    )
                    future_to_tile[future] = tile_info
                
                # 处理结果
                with tqdm(total=len(tiles_info), desc="处理分块") as pbar:
                    for future in as_completed(future_to_tile):
                        success, result = future.result()
                        if success:
                            successful_tiles += 1
                        else:
                            failed_tiles.append(result)
                        pbar.update(1)
        else:
            # 串行处理
            for tile_info in tqdm(tiles_info, desc="处理分块"):
                success, result = self._process_tile(input_path, tile_info, output_dir, base_name)
                if success:
                    successful_tiles += 1
                else:
                    failed_tiles.append(result)
        
        # 生成元数据文件
        metadata = {
            'source_file': input_path,
            'original_size': [width, height],
            'num_bands': num_bands,
            'tile_size': self.tile_size,
            'internal_block_size': self.internal_block_size,
            'overlap': self.overlap,
            'min_remain_ratio': self.min_remain_ratio,
            'num_tiles': [num_tiles_x, num_tiles_y],
            'successful_tiles': successful_tiles,
            'failed_tiles': len(failed_tiles),
            'tile_details': [
                {
                    'tile_y': tile_y,
                    'tile_x': tile_x,
                    'col_off': window.col_off,
                    'row_off': window.row_off,
                    'width': window.width,
                    'height': window.height
                }
                for tile_y, tile_x, window in tiles_info
            ],
            'profile': {
                'crs': str(profile.get('crs', '')) if profile.get('crs') else None,
                'dtype': str(profile.get('dtype', '')),
                'nodata': profile.get('nodata'),
                'transform': list(profile.get('transform', [0]*6))
            }
        }
        
        # 保存元数据
        metadata_file = os.path.join(output_dir, f"{base_name}_metadata.json")
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # 如果有失败的分块，保存错误信息
        if failed_tiles:
            error_file = os.path.join(output_dir, f"{base_name}_errors.txt")
            with open(error_file, 'w') as f:
                for error in failed_tiles:
                    f.write(f"Tile {error[0]}_{error[1]}: {error[2]}\n")
        
        # 打印汇总信息
        print(f"\n处理完成:")
        print(f"  ✓ 成功分块: {successful_tiles}/{len(tiles_info)}")
        print(f"  ✗ 失败分块: {len(failed_tiles)}")
        if failed_tiles:
            print(f"  错误信息已保存到: {os.path.join(output_dir, f'{base_name}_errors.txt')}")
        print(f"  元数据已保存到: {metadata_file}")
        
        return successful_tiles, len(failed_tiles)


def main():
    parser = argparse.ArgumentParser(description='高性能TIFF文件分块处理器')
    parser.add_argument('input', help='输入文件或匹配模式，如 "*.tif" 或 "/path/to/files/*.tif"')
    parser.add_argument('output_dir', help='输出目录')
    parser.add_argument('--tile-size', type=int, default=1024, 
                       help='外部文件分块大小（默认: 1024）')
    parser.add_argument('--internal-block-size', type=int, default=256,
                       help='文件内部瓦块大小（默认: 256）')
    parser.add_argument('--overlap', type=int, default=0,
                       help='重叠区域大小（默认: 0，不重叠）')
    parser.add_argument('--compress', choices=['deflate', 'lzw', 'jpeg', 'packbits', 'zstd'],
                       default='deflate', help='压缩算法（默认: deflate）')
    parser.add_argument('--workers', type=int, default=None,
                       help='并行工作进程数（默认: CPU核心数）')
    parser.add_argument('--no-parallel', action='store_true',
                       help='禁用并行处理')
    parser.add_argument('--min-remain-ratio', type=float, default=0.3,
                       help='最小剩余部分比例，小于此值则合并到前一块（默认: 0.3）')
    
    args = parser.parse_args()
    
    # 创建处理器
    tiler = TiffTiler(
        tile_size=args.tile_size,
        overlap=args.overlap,
        internal_block_size=args.internal_block_size,
        compress=args.compress,
        num_workers=args.workers,
        min_remain_ratio=args.min_remain_ratio
    )
    
    # 参数验证
    if args.internal_block_size > args.tile_size:
        print(f"警告: 内部瓦块大小({args.internal_block_size})大于外部tile尺寸({args.tile_size})")
        print("这可能导致文件内部无有效分块，建议调整参数")
    
    if args.min_remain_ratio < 0 or args.min_remain_ratio > 1:
        print(f"警告: 最小剩余部分比例({args.min_remain_ratio})应在0-1之间，已自动调整为0.3")
        tiler.min_remain_ratio = 0.3
    
    # 查找文件
    tiff_files = glob.glob(args.input)
    
    if not tiff_files:
        print(f"未找到匹配的文件: {args.input}")
        return
    
    print(f"找到 {len(tiff_files)} 个TIFF文件需要处理")
    print(f"外部tile尺寸: {args.tile_size}, 内部瓦块尺寸: {args.internal_block_size}")
    print(f"最小剩余部分比例: {args.min_remain_ratio}")
    print(f"合并阈值: {int(args.tile_size * args.min_remain_ratio)} 像素")
    
    # 处理每个文件
    for i, tiff_file in enumerate(tiff_files, 1):
        print(f"\n{'='*60}")
        print(f"处理文件 {i}/{len(tiff_files)}: {tiff_file}")
        
        # 创建输出子目录
        base_name = Path(tiff_file).stem
        output_subdir = os.path.join(args.output_dir, base_name)
        
        try:
            successful, failed = tiler.process_file(
                tiff_file, 
                output_subdir, 
                parallel=not args.no_parallel
            )
        except Exception as e:
            print(f"❌ 处理文件 {tiff_file} 时出错: {e}")
            continue
    
    print(f"\n{'='*60}")
    print("✅ 批处理完成！")


if __name__ == "__main__":
    main()