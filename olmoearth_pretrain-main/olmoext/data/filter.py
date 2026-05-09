import os
import warnings
import argparse
from .filterproc.bat import BatchTIFAndCSVProcessor

warnings.filterwarnings('ignore')

def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='TIF和CSV联合处理器 - 按照波段分组过滤TIF文件并同步更新CSV文件',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 基本用法
  python tif_csv_processor.py --input /mnt/dataset/rgb2d5 --output /mnt/output/rgb2d5 --bands 5
  
  # 指定所有参数
  python tif_csv_processor.py -i ./input -o ./output -b 7 -t 0.4 -v 0 -w 8
  
  # 使用短参数
  python tif_csv_processor.py -i ./tifs -o ./results -b 3 -t 0.25
        """
    )
    # 必需参数
    parser.add_argument('--input', '-i', type=str, required=True, 
                       help='输入TIF文件目录路径')
    parser.add_argument('--output', '-o', type=str, required=True, 
                       help='输出目录路径')
    parser.add_argument('--bands', '-b', type=int, required=True, 
                       help='每个组的波段数量')
    
    # 可选参数
    parser.add_argument('--threshold', '-t', type=float, default=0.3,
                       help='有效像素占比阈值 (0-1之间，默认: 0.3)')
    parser.add_argument('--invalid_value', '-v', type=int, default=0,
                       help='无效像素值 (默认: 0)')
    parser.add_argument('--workers', '-w', type=int, default=4,
                       help='最大工作线程数 (默认: 4)')
    parser.add_argument('--chunk_size', '-c', type=int, default=1024,
                       help='分块处理时的块大小 (默认: 1024)')
    parser.add_argument('--verbose', action='store_true',
                       help='启用详细输出模式')
    
    return parser.parse_args()


def main():
    """主函数 - 从命令行参数启动处理器"""
    # 解析命令行参数
    args = parse_arguments()
    
    # 显示参数信息
    if args.verbose:
        print("=" * 60)
        print("TIF和CSV联合处理器")
        print("=" * 60)
        print(f"输入目录: {args.input}")
        print(f"输出目录: {args.output}")
        print(f"metadata输出目录: {args.output}_meta")
        print(f"每组波段数: {args.bands}")
        print(f"有效像素阈值: {args.threshold}")
        print(f"无效像素值: {args.invalid_value}")
        print(f"工作线程数: {args.workers}")
        print(f"分块大小: {args.chunk_size}")
        print("=" * 60)
        print("开始处理...\n")
    
    # 检查输入目录是否存在
    if not os.path.exists(args.input):
        print(f"错误: 输入目录不存在: {args.input}")
        return

    # 检查参数有效性
    if args.bands <= 0:
        print("错误: 每组波段数必须大于0")
        return
    
    if not 0 <= args.threshold <= 1:
        print("错误: 阈值必须在0到1之间")
        return
    
    if args.workers <= 0:
        print("错误: 工作线程数必须大于0")
        return
    
    if args.chunk_size <= 0:
        print("错误: 分块大小必须大于0")
        return
    
    try:
        # 创建批量处理器
        batch_processor = BatchTIFAndCSVProcessor(
            input_dir=args.input,
            output_dir=args.output,
            bands_per_group=args.bands,
            invalid_value=args.invalid_value,
            threshold=args.threshold,
            chunk_size=args.chunk_size,
            max_workers=args.workers
        )
        
        # 批量处理
        batch_processor.process_batch()
             
    except KeyboardInterrupt:
        print("\n\n用户中断处理")
    except Exception as e:
        print(f"\n处理过程中发生错误: {str(e)}")
        import traceback
        if args.verbose:
            traceback.print_exc()


if __name__ == "__main__":
    main()