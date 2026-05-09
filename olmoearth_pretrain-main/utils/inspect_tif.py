"""
查看 GeoTIFF 文件的基本信息，包括波段数、数据类型、空间参考、统计信息等。

用法:
    python utils/inspect_tif.py path/to/file.tif
    python utils/inspect_tif.py path/to/file.tif --stats        # 显示每波段统计信息（min/max/mean/std）
    python utils/inspect_tif.py path/to/file.tif --sample       # 打印左上角 5x5 的像素值
    python utils/inspect_tif.py path/to/file.tif --band 1       # 只看指定波段
"""

import argparse
import sys

import numpy as np
import rasterio
from rasterio.crs import CRS


def format_nodata(val):
    if val is None:
        return "None"
    return str(val)


def inspect_tif(path: str, show_stats: bool, show_sample: bool, band_filter: int | None):
    with rasterio.open(path) as ds:
        print(f"\n{'='*60}")
        print(f"  文件: {path}")
        print(f"{'='*60}")

        # --- 基本信息 ---
        print(f"\n[基本信息]")
        print(f"  驱动格式   : {ds.driver}")
        print(f"  宽 x 高    : {ds.width} x {ds.height} px")
        print(f"  波段数     : {ds.count}")
        print(f"  数据类型   : {', '.join(set(ds.dtypes))}")
        print(f"  压缩方式   : {ds.compression or 'None'}")
        print(f"  分块大小   : {ds.block_shapes}")

        # --- 空间参考 ---
        print(f"\n[空间参考]")
        crs: CRS = ds.crs
        if crs:
            print(f"  CRS        : {crs.to_string()}")
            print(f"  EPSG       : {crs.to_epsg() or '未知'}")
        else:
            print(f"  CRS        : 无")

        # --- 地理变换 ---
        t = ds.transform
        print(f"\n[地理变换 (Affine Transform)]")
        print(f"  像素分辨率 : {t.a:.6f} x {abs(t.e):.6f} (x_res, y_res)")
        print(f"  左上角坐标 : ({t.c:.4f}, {t.f:.4f})")
        print(f"  Bounds     : left={ds.bounds.left:.4f}, bottom={ds.bounds.bottom:.4f}, "
              f"right={ds.bounds.right:.4f}, top={ds.bounds.top:.4f}")

        # --- 波段信息 ---
        bands = [band_filter] if band_filter else list(range(1, ds.count + 1))
        print(f"\n[波段信息]")
        for i in bands:
            tags = ds.tags(i)
            colorinterp = ds.colorinterp[i - 1].name
            nodata = format_nodata(ds.nodata)
            desc = ds.descriptions[i - 1] or ""
            print(f"  Band {i:2d} | 类型={ds.dtypes[i-1]:8s} | nodata={nodata:10s} "
                  f"| colorinterp={colorinterp:10s} | desc={desc}")
            if tags:
                for k, v in tags.items():
                    print(f"          tag: {k} = {v}")

        # --- 统计信息（可选）---
        if show_stats:
            print(f"\n[波段统计 (忽略 nodata)]")
            for i in bands:
                data = ds.read(i).astype(np.float32)
                nodata_val = ds.nodata
                if nodata_val is not None:
                    mask = data != nodata_val
                else:
                    mask = np.ones(data.shape, dtype=bool)
                valid = data[mask]
                if valid.size == 0:
                    print(f"  Band {i:2d} | 全为 nodata，无有效像素")
                else:
                    print(f"  Band {i:2d} | min={valid.min():.4f}  max={valid.max():.4f}  "
                          f"mean={valid.mean():.4f}  std={valid.std():.4f}  "
                          f"valid_pixels={valid.size:,}")

        # --- 像素采样（可选）---
        if show_sample:
            size = 5
            print(f"\n[左上角 {size}x{size} 像素采样]")
            for i in bands:
                data = ds.read(i, window=rasterio.windows.Window(0, 0, size, size))
                print(f"  Band {i:2d}:")
                print(np.array2string(data, precision=4, separator=", ", prefix="    "))

        # --- 元数据标签 ---
        meta_tags = ds.tags()
        if meta_tags:
            print(f"\n[文件级 Tags]")
            for k, v in meta_tags.items():
                print(f"  {k} = {v}")

        print()


def main():
    parser = argparse.ArgumentParser(description="查看 GeoTIFF 文件信息")
    parser.add_argument("path", help="TIF 文件路径")
    parser.add_argument("--stats", action="store_true", help="显示每波段统计信息")
    parser.add_argument("--sample", action="store_true", help="打印左上角 5x5 像素值")
    parser.add_argument("--band", type=int, default=None, help="只查看指定波段（从 1 开始）")
    args = parser.parse_args()

    try:
        inspect_tif(args.path, args.stats, args.sample, args.band)
    except rasterio.errors.RasterioIOError as e:
        print(f"[错误] 无法打开文件: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
