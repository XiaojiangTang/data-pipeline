import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Tuple, Optional
from .proc import CSVProcessor,TIFAndCSVProcessor
import warnings
#warnings.filterwarnings('ignore')

class BatchTIFAndCSVProcessor:
    """批量TIF和CSV文件处理器"""
    
    def __init__(self, input_dir: str, output_dir: str, 
                 bands_per_group: int, invalid_value: int = 0,
                 threshold: float = 0.3, chunk_size: int = 1024,
                 max_workers: int = 4):
        """
        初始化批量处理器
        
        Args:
            input_dir: 输入目录
            output_dir: 输出目录
            bands_per_group: 每个组的波段数量
            invalid_value: 无效像素值
            threshold: 有效像素占比阈值
            chunk_size: 分块处理时的块大小
            max_workers: 最大工作线程数
        """
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.bands_per_group = bands_per_group
        self.invalid_value = invalid_value
        self.threshold = threshold
        self.chunk_size = chunk_size
        self.max_workers = max_workers
        
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)
        
        # 确保metadata输出目录存在
        csv_processor = CSVProcessor(bands_per_group)
        output_meta_dir = csv_processor.get_output_meta_dir(output_dir)
        os.makedirs(output_meta_dir, exist_ok=True)
        
        # 创建联合处理器
        self.joint_processor = TIFAndCSVProcessor(
            bands_per_group=bands_per_group,
            invalid_value=invalid_value,
            threshold=threshold,
            chunk_size=chunk_size
        )
    
    def _find_tif_files(self) -> List[str]:
        """
        查找输入目录中的所有TIF文件
        
        Returns:
            TIF文件路径列表
        """
        tif_files = []
        for root, _, files in os.walk(self.input_dir):
            for file in files:
                if file.lower().endswith(('.tif', '.tiff')):
                    tif_files.append(os.path.join(root, file))
        return tif_files
    
    def _process_single_file_wrapper(self, tif_path: str) -> Tuple[str, bool]:
        """
        处理单个文件的包装函数（用于多线程）
        
        Args:
            tif_path: 输入TIF文件路径
            
        Returns:
            (输入文件路径, 处理结果)
        """
        success = self.joint_processor.process_file_pair(tif_path, self.input_dir, self.output_dir)
        return tif_path, success
    
    def process_batch(self) -> Dict[str, bool]:
        """
        批量处理TIF文件
        
        Returns:
            字典: {文件路径: 处理结果}
        """
        # 查找所有TIF文件
        tif_files = self._find_tif_files()
        
        if not tif_files:
            print(f"在 {self.input_dir} 中没有找到TIF文件")
            return {}
        
        print(f"找到 {len(tif_files)} 个TIF文件，开始处理...")
        
        results = {}
        
        # 使用线程池并行处理
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # 提交所有任务
            future_to_file = {
                executor.submit(self._process_single_file_wrapper, file_path): file_path
                for file_path in tif_files
            }
            
            # 处理完成的任务
            completed = 0
            for future in as_completed(future_to_file):
                try:
                    file_path, success = future.result()
                    results[file_path] = success
                    completed += 1
                    
                    if completed % 10 == 0 or completed == len(tif_files):
                        print(f"进度: {completed}/{len(tif_files)} 文件处理完成")
                        
                except Exception as e:
                    file_path = future_to_file[future]
                    print(f"处理文件 {file_path} 时发生错误: {str(e)}")
                    results[file_path] = False
        
        # 统计处理结果
        successful = sum(1 for result in results.values() if result)
        failed = len(results) - successful
        
        print(f"\n处理完成!")
        print(f"成功处理: {successful} 个文件对(TIF+CSV)")
        print(f"处理失败: {failed} 个文件")
        
        return results